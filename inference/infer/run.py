"""infer.run — 隨地部署 CLI (單張 / 批次推論)。

用法:
    python -m infer.run --image chest_xray.jpg --output results/
    python -m infer.run --image_dir ./imgs/ --output results/
    python -m infer.run --image x.jpg --gate_ckpt infer/models/gate_model.pt --pg_fallback
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# 確保 infer/ 內的 cxrxvlm 套件可 import
_INFER_DIR = Path(__file__).resolve().parent
if str(_INFER_DIR) not in sys.path:
    sys.path.insert(0, str(_INFER_DIR))

from cxrxvlm.inference import CXRInferencePipeline, InferenceResult  # noqa: E402

# F-13: case-insensitive 副檔名比對
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _resolve_image_paths(args) -> list[Path]:
    if args.image:
        return [Path(args.image)]
    if args.image_dir:
        return sorted(
            p for p in Path(args.image_dir).rglob("*")
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
    raise SystemExit("ERROR: --image 或 --image_dir 二擇一")


def _percentile(values: list[float], pct: float) -> float:
    """線性內插百分位數。pct ∈ [0, 100]."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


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
    # HF 授權檢查:確保 huggingface-cli login 已完成
    try:
        from huggingface_hub import HfApi
        HfApi().whoami()
    except Exception as e:
        logger.error(f"ERROR: HuggingFace 授權失敗: {e}")
        logger.info("請先執行: huggingface-cli login")
        return 1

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
    p.add_argument("--seed", type=int, default=42, help="隨機種子 (預設 42)")
    p.add_argument("--append", action="store_true",
                   help="append 到現有 per_image.jsonl (預設覆蓋)")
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
        seed=args.seed,
    )

    results_jsonl = []
    import time as _time
    t_wall_start = _time.time()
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

    t_wall_total = _time.time() - t_wall_start

    if out_dir:
        # F-19: append 模式避免覆蓋先前批次結果
        jsonl_mode = "a" if args.append else "w"
        jsonl_path = out_dir / "per_image.jsonl"
        with open(jsonl_path, jsonl_mode, encoding="utf-8") as f:
            for d in results_jsonl:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

        # F-22: summary 加 p50/p95/p99/stddev + throughput (F-21 量測盲點緩解)
        n_norm = sum(1 for r in results_jsonl if r.get("is_normal"))
        n_abn = len(results_jsonl) - n_norm
        total_ms_list = [r["meta"].get("total_ms", 0.0) for r in results_jsonl]
        gate_ms_list = [r["meta"].get("gate_ms", 0.0) for r in results_jsonl]
        cure_ms_list = [r["meta"].get("cure_ms", 0.0) for r in results_jsonl]

        summary = {
            "n_images": len(results_jsonl),
            "n_normal": n_norm,
            "n_abnormal": n_abn,
            "wall_clock_sec": round(t_wall_total, 2),
            "throughput_img_per_sec": round(len(results_jsonl) / t_wall_total, 3) if t_wall_total > 0 else 0.0,
            "latency_total_ms": {
                "avg": round(statistics.fmean(total_ms_list), 1) if total_ms_list else 0.0,
                "stddev": round(statistics.pstdev(total_ms_list), 1) if len(total_ms_list) > 1 else 0.0,
                "p50": round(_percentile(total_ms_list, 50), 1),
                "p95": round(_percentile(total_ms_list, 95), 1),
                "p99": round(_percentile(total_ms_list, 99), 1),
            },
            "latency_gate_ms": {
                "avg": round(statistics.fmean(gate_ms_list), 1) if gate_ms_list else 0.0,
            },
            "latency_cure_ms": {
                "avg": round(statistics.fmean(cure_ms_list), 1) if cure_ms_list else 0.0,
                "p50": round(_percentile(cure_ms_list, 50), 1),
                "p95": round(_percentile(cure_ms_list, 95), 1),
            },
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(f"\n[summary] {summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
