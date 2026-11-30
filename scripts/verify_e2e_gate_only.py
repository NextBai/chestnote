"""500 張 (250N + 250A) gate_only 評估 — 不需 CURE,只測 gate structural score。

vs production: CURE pipeline 500 張 = 78% [CI 74.2-81.4]
比較: gate_only (bypass CURE) 500 張 score 是?
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
IMG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"
SAMPLE_SEED = 42


def stratified_sample(n_normal: int, n_abnormal: int) -> list[tuple[Path, int]]:
    df = pd.read_csv(TRAIN_CSV)
    image_labels: dict[str, int] = {}
    for img_id, group in df.groupby("image_id"):
        is_normal = (group["class_name"] == "No finding").all()
        image_labels[str(img_id)] = 0 if is_normal else 1
    normals = [k for k, v in image_labels.items() if v == 0]
    abnormals = [k for k, v in image_labels.items() if v == 1]
    rng = np.random.RandomState(SAMPLE_SEED)
    n_pick = rng.choice(len(normals), n_normal, replace=False)
    a_pick = rng.choice(len(abnormals), n_abnormal, replace=False)
    out: list[tuple[Path, int]] = []
    for i in n_pick:
        out.append((IMG_DIR / f"{normals[i]}.jpg", 0))
    for i in a_pick:
        out.append((IMG_DIR / f"{abnormals[i]}.jpg", 1))
    return out


def main() -> None:
    from cxrxvlm.inference.preprocess import load_image_unicode_safe

    ap = argparse.ArgumentParser(description="gate_only 500 張評估")
    ap.add_argument("--gate_ckpt", default="results/gate/gate_model.pt")
    ap.add_argument("--n_normal", type=int, default=250)
    ap.add_argument("--n_abnormal", type=int, default=250)
    ap.add_argument("--output_dir", type=Path, default=REPO / "results" / "e2e_500_gate_only")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = stratified_sample(args.n_normal, args.n_abnormal)
    logger.info(f"loaded {len(samples)} samples (N={args.n_normal} A={args.n_abnormal})")

    # Load Rad-DINO + gate
    logger.info("loading Rad-DINO + linear probe ...")
    rd_processor = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    rd_encoder = AutoModel.from_pretrained("microsoft/rad-dino").to("cuda").eval()
    for p in rd_encoder.parameters():
        p.requires_grad = False
    # gate_model.pt 是 sklearn LogisticRegression 匯出,安全; weights_only=True 阻擋任意 pickle RCE
    ckpt = torch.load(args.gate_ckpt, map_location="cuda", weights_only=True)
    weight, bias = ckpt["weight"], ckpt.get("bias")
    gate = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None).to("cuda")
    with torch.no_grad():
        gate.weight.copy_(weight)
        if bias is not None:
            gate.bias.copy_(bias)
    gate.eval()
    gate_threshold = 0.0557
    logger.info(f"gate threshold: {gate_threshold}")

    per_image = []
    t0 = time.time()
    for i, (img_path, gt) in enumerate(samples):
        try:
            if not img_path.exists():
                for ext in [".png", ".jpeg", ".PNG"]:
                    p = img_path.with_suffix(ext)
                    if p.exists():
                        img_path = p
                        break
            img = load_image_unicode_safe(img_path)
            inp = rd_processor(images=img, return_tensors="pt").to("cuda")
            with torch.no_grad():
                cls = rd_encoder(**inp).last_hidden_state[:, 0].float()
            p_abn = torch.sigmoid(gate(cls)).item()
            is_abn = p_abn >= gate_threshold
            per_image.append({
                "image": img_path.name,
                "gt": gt,
                "gate_p": round(p_abn, 4),
                "gate_decision": "abnormal" if is_abn else "normal",
                "gate_correct": (is_abn == (gt == 1)),
                "n_bbox": 1 if is_abn else 0,  # gate_only: abnormal → 1 placeholder bbox
            })
        except Exception as e:
            per_image.append({"image": img_path.name, "gt": gt, "error": str(e)[:100]})
        if (i + 1) % 50 == 0:
            logger.info(f"  {i+1}/{len(samples)} | elapsed {time.time()-t0:.0f}s")

    # Compute metrics
    norm_cases = [r for r in per_image if r.get("gt") == 0 and "error" not in r]
    abn_cases = [r for r in per_image if r.get("gt") == 1 and "error" not in r]
    norm_no_bbox = sum(1 for r in norm_cases if r.get("n_bbox", -1) == 0)
    abn_with_bbox = sum(1 for r in abn_cases if r.get("n_bbox", 0) > 0)
    gate_correct_n = sum(1 for r in norm_cases if r.get("gate_correct", False))
    gate_correct_a = sum(1 for r in abn_cases if r.get("gate_correct", False))
    errors = [r for r in per_image if "error" in r]

    n_pct = 100 * norm_no_bbox / max(1, len(norm_cases))
    a_pct = 100 * abn_with_bbox / max(1, len(abn_cases))
    score = (n_pct + a_pct) / 2

    # Wilson 95% CI for n=250 binary
    from math import sqrt
    def wilson(p, n, z=1.96):
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        spread = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        return max(0, center - spread), min(1, center + spread)

    lo_n, hi_n = wilson(n_pct / 100, len(norm_cases))
    lo_a, hi_a = wilson(a_pct / 100, len(abn_cases))
    lo_s, hi_s = wilson(score / 100, len(norm_cases))  # approx

    summary = {
        "config": "gate_only (bypass CURE, 1 bbox placeholder on abnormal)",
        "n_total": len(per_image),
        "n_normal": len(norm_cases),
        "n_abnormal": len(abn_cases),
        "n_errors": len(errors),
        "norm_no_bbox": norm_no_bbox,
        "norm_no_bbox_pct": n_pct,
        "norm_no_bbox_ci": [round(lo_n * 100, 2), round(hi_n * 100, 2)],
        "abn_with_bbox": abn_with_bbox,
        "abn_with_bbox_pct": a_pct,
        "abn_with_bbox_ci": [round(lo_a * 100, 2), round(hi_a * 100, 2)],
        "structural_score": score,
        "structural_score_ci": [round(lo_s * 100, 2), round(hi_s * 100, 2)],
        "gate_recall_normal": 100 * gate_correct_n / max(1, len(norm_cases)),
        "gate_recall_abnormal": 100 * gate_correct_a / max(1, len(abn_cases)),
        "elapsed_s": time.time() - t0,
    }

    out_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(per_image).to_json(out_dir / "per_image.jsonl", orient="records", lines=True)
    logger.info(f"\n=== gate_only 500 張 (250N+250A) ===")
    logger.info(f"  NORM n_bbox=0: {n_pct:.1f}% CI [{summary['norm_no_bbox_ci']}]")
    logger.info(f"  ABN bbox>=1:   {a_pct:.1f}% CI [{summary['abn_with_bbox_ci']}]")
    logger.info(f"  STRUCT score:  {score:.1f}% CI [{summary['structural_score_ci']}]")
    logger.info(f"  Elapsed: {summary['elapsed_s']:.0f}s")
    logger.info(f"  Output: {out_dir}")
    logger.info(f"\nReference: CURE production 500 張 = 78.0% [CI 74.2-81.4]")


if __name__ == "__main__":
    main()
