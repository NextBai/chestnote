"""R34 — Lingshu-7B (Alibaba DAMO 2026 SOTA medical MLLM, Qwen2.5-VL based) e2e 500 張 eval.

Compares to CURE production 78% [CI 74.2-81.4].
Hypothesis: Lingshu-7B zero-shot + structured JSON output >= 78% structural score.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
IMG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"
SAMPLE_SEED = 42

LINGSHU_PROMPT = '''You are a radiologist analyzing a chest X-ray.
Output format (JSON only, no preamble):
- If normal: {"is_normal": true, "findings": []}
- If abnormal: {"is_normal": false, "findings": [{"name": "finding_name", "box": [y0, x0, y1, x1]}]}
Where box uses [y0, x0, y1, x1] normalized 0-1000 (top-left to bottom-right).
Be concise.'''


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


def parse_lingshu_json(text: str) -> tuple[bool | None, list[dict], str]:
    """Parse Lingshu JSON output. Returns (is_normal, findings, raw)."""
    text_clean = text.split("assistant\n")[-1] if "assistant\n" in text else text
    text_clean = text_clean.strip()
    m = re.search(r"\{[\s\S]*\}", text_clean)
    if not m:
        return None, [], text_clean
    try:
        d = json.loads(m.group())
        is_normal = bool(d.get("is_normal", False))
        findings = d.get("findings", []) or []
        return is_normal, findings, text_clean
    except Exception:
        return None, [], text_clean


def main() -> None:
    from cxrxvlm.inference.preprocess import load_image_unicode_safe

    ap = argparse.ArgumentParser()
    ap.add_argument("--n_normal", type=int, default=250)
    ap.add_argument("--n_abnormal", type=int, default=250)
    ap.add_argument("--output_dir", type=Path, default=REPO / "results" / "e2e_500_lingshu7b")
    ap.add_argument("--max_new_tokens", type=int, default=800)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = stratified_sample(args.n_normal, args.n_abnormal)
    logger.info(f"samples: {len(samples)} (N={args.n_normal} A={args.n_abnormal})")

    # Load Lingshu-7B
    logger.info("loading Lingshu-7B ...")
    t0 = time.time()
    model_id = "lingshu-medical-mllm/Lingshu-7B"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    model.eval()
    logger.info(f"  loaded {time.time()-t0:.1f}s | VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    per_image = []
    t0 = time.time()
    for i, (img_path, gt) in enumerate(samples):
        rec = {"image": img_path.name, "gt": gt}
        try:
            if not img_path.exists():
                for ext in [".png", ".jpeg", ".PNG"]:
                    p = img_path.with_suffix(ext)
                    if p.exists():
                        img_path = p
                        break
            img = load_image_unicode_safe(img_path)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": LINGSHU_PROMPT},
            ]}]
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            ).to(model.device)
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
            elapsed = time.time() - t1
            resp = processor.batch_decode(out, skip_special_tokens=True)[0]
            is_normal, findings, raw = parse_lingshu_json(resp)
            n_boxes = len(findings) if is_normal is False else 0
            if is_normal is True:
                n_boxes = 0
            rec["elapsed_ms"] = round(elapsed * 1000, 1)
            rec["is_normal"] = is_normal
            rec["n_bbox"] = n_boxes
            rec["findings"] = findings[:5]
            rec["raw_text"] = raw[:300]
            rec["correct"] = (n_boxes > 0) == (gt == 1)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        per_image.append(rec)
        if (i + 1) % 50 == 0:
            logger.info(f"  {i+1}/{len(samples)} | elapsed {time.time()-t0:.0f}s")

    # Compute metrics
    norm_cases = [r for r in per_image if r.get("gt") == 0 and "error" not in r]
    abn_cases = [r for r in per_image if r.get("gt") == 1 and "error" not in r]
    norm_no_bbox = sum(1 for r in norm_cases if r.get("n_bbox", -1) == 0)
    abn_with_bbox = sum(1 for r in abn_cases if r.get("n_bbox", 0) > 0)
    errors = [r for r in per_image if "error" in r]
    n_pct = 100 * norm_no_bbox / max(1, len(norm_cases))
    a_pct = 100 * abn_with_bbox / max(1, len(abn_cases))
    score = (n_pct + a_pct) / 2

    from math import sqrt
    def wilson(p, n, z=1.96):
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        spread = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        return max(0, center - spread), min(1, center + spread)
    lo_n, hi_n = wilson(n_pct / 100, len(norm_cases))
    lo_a, hi_a = wilson(a_pct / 100, len(abn_cases))
    lo_s, hi_s = wilson(score / 100, len(norm_cases))

    summary = {
        "config": f"lingshu-7b_qwen2_5_vl (zero-shot, max_new={args.max_new_tokens})",
        "model": "lingshu-medical-mllm/Lingshu-7B",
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
        "elapsed_s": time.time() - t0,
    }
    out_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(per_image).to_json(out_dir / "per_image.jsonl", orient="records", lines=True)
    logger.info(f"\n=== Lingshu-7B e2e {len(per_image)} 張 ===")
    logger.info(f"  NORM n_bbox=0: {n_pct:.1f}% CI {summary['norm_no_bbox_ci']}")
    logger.info(f"  ABN bbox>=1:   {a_pct:.1f}% CI {summary['abn_with_bbox_ci']}")
    logger.info(f"  STRUCT score:  {score:.1f}% CI {summary['structural_score_ci']}")
    logger.info(f"  Elapsed: {summary['elapsed_s']:.0f}s")
    logger.info(f"  Output: {out_dir}")
    logger.info(f"\nReference:")
    logger.info(f"  CURE production 500 張: 78.0% [CI 74.2-81.4]")
    logger.info(f"  Gate-Only (Rad-DINO 768-d) 500 張: 76.2% [CI 70.6-81.1]")


if __name__ == "__main__":
    main()
