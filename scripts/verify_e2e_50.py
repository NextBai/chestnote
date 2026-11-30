"""驗證 Phase1 端到端 — 50 張 (25 normal + 25 abnormal) 走完整雙層管線。

依藍圖 cxrxvlm-v2.mmd + ADR-005 設計驗證項目:
  1. Gate 分流正確性
     - 25 normal 圖: gate 判 normal (P < threshold) → 結構性兜底 → 無 bbox
     - 25 abnormal 圖: gate 判 abnormal (P >= threshold) → 進 Stage 2
  2. CURE GRG 正常圖不出 bbox (雙層設計的機率性第二層)
     - 即便 gate 漏判 (normal 圖被判 abnormal), GRG 應回 "No finding" 或空 bbox
  3. CURE GRG 異常圖生成合理 bbox + 文字

產出:
  results/e2e_50/{timestamp}/report.md     — Markdown 摘要
  results/e2e_50/{timestamp}/per_image.jsonl — 每圖詳細
  results/e2e_50/{timestamp}/annotated/*.png — abnormal 疊框圖 (僅 bbox>0)
  results/e2e_50/{timestamp}/summary.json   — 統計

用法 (GPU):
  python scripts/verify_e2e_50.py --gate_ckpt results/gate/gate_model.pt
  python scripts/verify_e2e_50.py --n_normal 10 --n_abnormal 10  # 快速抽

注意: 此腳本需 CURE 推論 (GPU)。 Gate 訓練 (CPU) 已先產 gate_model.pt。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# === 抽樣資料路徑 (沿用 train_gate.py) ===
TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
IMG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"

# 平衡抽樣固定 seed (作者審批時可重現)
SAMPLE_SEED = 42


def stratified_sample(n_normal: int, n_abnormal: int) -> list[tuple[Path, int]]:
    """從 VinDr 抽 n_normal normal + n_abnormal abnormal 圖 (stratified, fixed seed)。"""
    import pandas as pd

    df = pd.read_csv(TRAIN_CSV)
    image_labels: dict[str, int] = {}
    for img_id, group in df.groupby("image_id"):
        is_normal = (group["class_name"] == "No finding").all()
        image_labels[str(img_id)] = 0 if is_normal else 1

    normals = [k for k, v in image_labels.items() if v == 0]
    abnormals = [k for k, v in image_labels.items() if v == 1]

    import numpy as np
    rng = np.random.RandomState(SAMPLE_SEED)
    norm_pick = rng.choice(len(normals), size=min(n_normal, len(normals)), replace=False)
    ab_pick = rng.choice(len(abnormals), size=min(n_abnormal, len(abnormals)), replace=False)

    out: list[tuple[Path, int]] = []
    for i in norm_pick:
        out.append((IMG_DIR / f"{normals[i]}.jpg", 0))
    for i in ab_pick:
        out.append((IMG_DIR / f"{abnormals[i]}.jpg", 1))
    return out


def run_one(pipe, image_path: Path, gt_label: int) -> dict:
    """單圖端到端 + 紀錄詳細 metrics。"""
    from cxrxvlm.inference import BBox
    try:
        result = pipe.run(image_path, output_dir=None)
    except Exception as e:
        return {
            "image": image_path.name,
            "gt_label": gt_label,
            "error": f"{type(e).__name__}: {e}",
            "elapsed_ms": -1,
        }

    gate_p = result.meta.get("gate_p_abnormal", 0)
    gate_abnormal = not result.is_normal
    n_bbox = len(result.bboxes)
    bbox_labels = [b.label for b in result.bboxes]
    bboxes_xyxy = [{'x1': b.x1, 'y1': b.y1, 'x2': b.x2, 'y2': b.y2, 'label': b.label}
                    for b in result.bboxes]  # R34: 真實座標供論文案例視覺化

    return {
        "image": image_path.name,
        "gt_label": gt_label,           # 0=normal, 1=abnormal
        "gate_p_abnormal": gate_p,
        "gate_decision": "abnormal" if gate_abnormal else "normal",
        "gate_correct": (gate_abnormal == (gt_label == 1)),
        "is_normal_final": result.is_normal,  # 包含 GRG 是否有 bbox 的最終判定
        "n_bbox": n_bbox,
        "bbox_labels": bbox_labels,
        "bboxes_xyxy": bboxes_xyxy,
        "report_excerpt": result.report_text[:200] if result.report_text else "",
        "elapsed_ms": result.meta.get("total_ms", -1),
        "hallucination_risk": result.meta.get("hallucination_risk", False),  # R30/R31
        "pg_fallback_attempted": result.meta.get("pg_fallback_attempted", False),  # R31
        "pg_n_bboxes": result.meta.get("pg_n_bboxes", 0),  # R31
    }


def build_report(per_image: list[dict], n_normal: int, n_abnormal: int) -> str:
    """生成 Markdown 報告 (含 pass/fail 判斷)。"""
    norm_cases = [r for r in per_image if r["gt_label"] == 0]
    ab_cases = [r for r in per_image if r["gt_label"] == 1]

    norm_correct = sum(1 for r in norm_cases if r.get("gate_correct", False))
    ab_correct = sum(1 for r in ab_cases if r.get("gate_correct", False))
    norm_recall = norm_correct / max(1, len(norm_cases))
    ab_recall = ab_correct / max(1, len(ab_cases))

    norm_no_bbox = sum(1 for r in norm_cases if r.get("n_bbox", -1) == 0)
    ab_with_bbox = sum(1 for r in ab_cases if r.get("n_bbox", 0) > 0)
    errors = [r for r in per_image if "error" in r]

    md = [
        "# Phase1 端到端 50 張驗證報告",
        "",
        f"  生成時間: {datetime.now().isoformat(timespec='seconds')}",
        f"  樣本: {len(per_image)} 張 ({n_normal} normal + {n_abnormal} abnormal)",
        "",
        "## 結果摘要",
        "",
        "### Gate 路由",
        f"  - Normal 圖 (n={len(norm_cases)}): 判 normal {norm_correct}/{len(norm_cases)} = **{norm_recall:.1%}** (FP 抑制率)",
        f"  - Abnormal 圖 (n={len(ab_cases)}): 判 abnormal {ab_correct}/{len(ab_cases)} = **{ab_recall:.1%}** (不漏診率)",
        "",
        "### Normal 圖無 bbox (結構性兜底驗證)",
        f"  - {norm_no_bbox}/{len(norm_cases)} 張 normal 圖 n_bbox=0 **{'PASS' if norm_no_bbox == len(norm_cases) else 'FAIL'}**",
        "",
        "### Abnormal 圖 GRG 生成 bbox",
        f"  - {ab_with_bbox}/{len(ab_cases)} 張 abnormal 圖 n_bbox>=1",
        "",
        "### 錯誤",
        f"  - 推論錯誤: {len(errors)} 張",
    ]
    if errors:
        md.append("")
        md.append("```")
        for r in errors[:5]:
            md.append(f"  {r['image']}: {r['error'][:100]}")
        md.append("```")
    md += [
        "",
        "## 每圖詳情",
        "",
        "| GT | Gate決策 | P(ab) | n_bbox | bbox labels (top3) | gate正確 |",
        "|----|---------|-------|--------|--------------------|----------|",
    ]
    for r in per_image:
        if "error" in r:
            md.append(f"| {r['gt_label']} | ERROR | - | - | - | - |")
            continue
        labels_short = ", ".join(r.get("bbox_labels", [])[:3]) or "-"
        md.append(
            f"| {r['gt_label']} | {r.get('gate_decision','?')} | "
            f"{r.get('gate_p_abnormal',-1):.3f} | {r.get('n_bbox',-1)} | "
            f"{labels_short} | "
            f"{'Y' if r.get('gate_correct') else 'N'} |"
        )
    return "\n".join(md) + "\n"


def main() -> None:
    # HF 授權檢查:確保 huggingface-cli login 已完成
    try:
        from huggingface_hub import HfApi
        HfApi().whoami()
    except Exception as e:
        raise SystemExit(
            f"ERROR: HuggingFace 授權失敗: {e}\n"
            "請先執行: huggingface-cli login"
        )

    ap = argparse.ArgumentParser(description="Phase1 端到端 50 張驗證 (需 CURE GPU)")
    ap.add_argument("--gate_ckpt", required=True, help="gate_model.pt 路徑")
    ap.add_argument("--n_normal", type=int, default=25)
    ap.add_argument("--n_abnormal", type=int, default=25)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--output_root", type=Path, default=REPO / "results" / "e2e_50")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--device", default=None)
    # smart default: 優先找最新 train dir 的 lora-750 (R22 + R23 啟示: lora-final 會 collapse, lora-750 最佳)
    v4_lora750 = REPO / "checkpoints" / "phase2_grg_sft_v4" / "lora-750"
    v2_ckpt = REPO / "checkpoints" / "phase2_grg_sft_v2" / "lora-final"
    if v4_lora750.exists():
        default_cure = str(v4_lora750)
        logger.info(f"[e2e] auto-detect v4 lora-750 -> {default_cure} (R23: avoid lora-final collapse)")
    elif v2_ckpt.exists():
        default_cure = str(v2_ckpt)
        logger.info(f"[e2e] auto-detect v2 ckpt -> {default_cure}")
    else:
        default_cure = "pamessina/medgemma-4b-it-cure"

    ap.add_argument("--cure_adapter", default=default_cure,
                    help="CURE LoRA adapter (HF id or local path). "
                         "Auto: checkpoints/phase2_grg_sft_v2/lora-final 若存在")
    ap.add_argument("--cure_base", default="google/medgemma-4b-it",
                    help="MedGemma-4B base model")
    ap.add_argument("--pg_fallback", action="store_true",
                    help="R31: enable PG fallback (opt-in, default off)")
    ap.add_argument("--sampling_fallback", action="store_true",
                    help="R31: enable 3x sampling IoU vote (opt-in, default off)")
    args = ap.parse_args()

    samples = stratified_sample(args.n_normal, args.n_abnormal)
    logger.info(f"[e2e] sampled {len(samples)} ({args.n_normal}N + {args.n_abnormal}A)")

    from cxrxvlm.inference import CXRInferencePipeline
    pipe = CXRInferencePipeline(
        gate_ckpt=args.gate_ckpt,
        cure_adapter_id=args.cure_adapter,
        cure_base_id=args.cure_base,
        gate_threshold=args.threshold or 0.5,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        enable_pg_fallback=args.pg_fallback,
        enable_sampling_fallback=args.sampling_fallback,
    )

    out_dir = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[e2e] output -> {out_dir}")

    per_image: list[dict] = []
    t0 = time.time()
    for i, (img_path, gt) in enumerate(samples, 1):
        logger.info(f"[e2e] [{i}/{len(samples)}] {img_path.name} gt={gt}")
        rec = run_one(pipe, img_path, gt)
        per_image.append(rec)
        if "error" not in rec:
            logger.info(f"        gate={rec['gate_decision']} P={rec['gate_p_abnormal']:.3f} "
                  f"n_bbox={rec['n_bbox']} {rec['elapsed_ms']}ms")

    elapsed = time.time() - t0
    summary = {
        "n_total": len(samples),
        "n_normal": args.n_normal,
        "n_abnormal": args.n_abnormal,
        "elapsed_sec": round(elapsed, 1),
        "ms_per_image": round(elapsed * 1000 / max(1, len(samples)), 1),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "per_image.jsonl").open("w", encoding="utf-8") as f:
        for r in per_image:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(
        build_report(per_image, args.n_normal, args.n_abnormal), encoding="utf-8"
    )
    logger.info(f"\n[e2e] report -> {out_dir / 'report.md'}")
    logger.info(f"[e2e] elapsed: {elapsed:.1f}s ({summary['ms_per_image']}ms/image)")


if __name__ == "__main__":
    main()
