"""infer.run — 隨地部署 CLI (單張 / 批次推論)。

用法:
    python -m infer.run --image chest_xray.jpg --output results/
    python -m infer.run --image_dir ./imgs/ --output results/
    python -m infer.run --image x.jpg --gate_ckpt infer/models/gate_model.pt --pg_fallback
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# 確保 infer/ 內的 cxrxvlm 套件可 import
_INFER_DIR = Path(__file__).resolve().parent
if str(_INFER_DIR) not in sys.path:
    sys.path.insert(0, str(_INFER_DIR))

from cxrxvlm.inference import CXRInferencePipeline, InferenceResult  # noqa: E402


def _resolve_image_paths(args) -> list[Path]:
    if args.image:
        return [Path(args.image)]
    if args.image_dir:
        exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
        return sorted([p for p in Path(args.image_dir).rglob("*") if p.suffix in exts])
    raise SystemExit("ERROR: --image 或 --image_dir 二擇一")


def _print_result(result: InferenceResult) -> None:
    logger.info(f"  verdict       : {'NORMAL' if result.is_normal else 'ABNORMAL'}")
    logger.info(f"  gate_p_abn    : {result.meta.get('gate_p_abnormal')}")
    logger.info(f"  n_bbox        : {len(result.bboxes)}")
    logger.info(f"  report        : {result.report_text[:120]}")
    if result.bboxes:
        for b in result.bboxes:
            logger.info(f"    - {b.label[:30]:30s}  [{b.x1:.3f},{b.y1:.3f}]→[{b.x2:.3f},{b.y2:.3f}]")
    if "hallucination_risk" in result.meta:
        logger.info(f"  ⚠ hallucination_risk: {result.meta['hallucination_risk']}")
    logger.info(f"  latency       : gate={result.meta.get('gate_ms',0)}ms "
          f"cure={result.meta.get('cure_ms',0)}ms total={result.meta.get('total_ms',0)}ms")


def main() -> int:
    p = argparse.ArgumentParser(
        description="CXRxVLM v2 inference (Gate-Before-Generate, R30 production)"
    )
    p.add_argument("--image", help="單張影像路徑")
    p.add_argument("--image_dir", help="批次推論資料夾 (遞迴找 jpg/png)")
    p.add_argument("--gate_ckpt", default=str(_INFER_DIR / "models" / "gate_model.pt"),
                   help="Rad-DINO linear probe ckpt")
    p.add_argument("--cure_adapter", default="pamessina/medgemma-4b-it-cure",
                   help="HuggingFace CURE LoRA adapter id")
    p.add_argument("--cure_base", default="google/medgemma-4b-it",
                   help="HuggingFace MedGemma base id")
    p.add_argument("--output", help="輸出資料夾 (存 jsonl + 疊框圖)")
    p.add_argument("--no_4bit", action="store_true", help="關閉 4-bit 量化 (需 ~16GB VRAM)")
    p.add_argument("--pg_fallback", action="store_true",
                   help="R31 opt-in: 啟用 PG fallback (救 hallucination 案例)")
    p.add_argument("--sampling_fallback", action="store_true",
                   help="R31 opt-in: 啟用 Sampling IoU vote")
    p.add_argument("--device", default=None, help="cuda / cpu (預設自動)")
    args = p.parse_args()

    if not Path(args.gate_ckpt).exists():
        logger.error(f"ERROR: gate ckpt 不存在: {args.gate_ckpt}")
        logger.info(f"請從 CXRxVLM 專案複製 results/gate/gate_model.pt 到 infer/models/")
        return 2

    paths = _resolve_image_paths(args)
    if not paths:
        logger.error("ERROR: 找不到影像")
        return 2

    out_dir = Path(args.output) if args.output else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[init] CXRxVLM pipeline ...")
    pipe = CXRInferencePipeline(
        gate_ckpt=args.gate_ckpt,
        cure_adapter_id=args.cure_adapter,
        cure_base_id=args.cure_base,
        device=args.device,
        load_cure_in_4bit=not args.no_4bit,
        enable_pg_fallback=args.pg_fallback,
        enable_sampling_fallback=args.sampling_fallback,
    )

    results_jsonl = []
    for i, img_path in enumerate(paths, 1):
        logger.info(f"\n[{i}/{len(paths)}] {img_path.name}")
        result = pipe.run(img_path, output_dir=str(out_dir) if out_dir else None)
        _print_result(result)
        d = result.to_dict()
        d["image"] = str(img_path)
        results_jsonl.append(d)

        if out_dir:
            (out_dir / f"{img_path.stem}_result.json").write_text(
                json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    if out_dir:
        with open(out_dir / "per_image.jsonl", "w", encoding="utf-8") as f:
            for d in results_jsonl:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        # summary
        n_norm = sum(1 for r in results_jsonl if r.get("is_normal"))
        n_abn = len(results_jsonl) - n_norm
        avg_ms = sum(r["meta"].get("total_ms", 0) for r in results_jsonl) / max(1, len(results_jsonl))
        summary = {
            "n_images": len(results_jsonl),
            "n_normal": n_norm,
            "n_abnormal": n_abn,
            "avg_total_ms": round(avg_ms, 1),
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(f"\n[summary] {summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
