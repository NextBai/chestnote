"""CXR 推論 CLI — 單圖入口。

用法:
  python scripts/infer_cxr.py --image path/to/xray.jpg --gate_ckpt checkpoints/rad_dino_gate.pt
  python scripts/infer_cxr.py --image path/to/xray.jpg --gate_ckpt checkpoints/rad_dino_gate.pt --output_dir results/

流程:
  image → [Rad-DINO gate] → normal 空輸出 / abnormal → [CURE GRG] → bbox parse → NMS → 視覺化
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# 確保 src/ 在 path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    # HF 授權檢查:確保 huggingface-cli login 已完成
    try:
        from huggingface_hub import HfApi
        HfApi().whoami()
    except Exception as e:
        raise SystemExit(
            f"ERROR: HuggingFace 授權失敗: {e}\n"
            "請先執行: huggingface-cli login"
        )

    ap = argparse.ArgumentParser(description="CXR inference: image → text + annotated bbox")
    ap.add_argument("--image", required=True, help="輸入 X 光影像路徑")
    ap.add_argument("--gate_ckpt", required=True, help="Rad-DINO linear probe gate checkpoint (.pt)")
    ap.add_argument("--cure_adapter", default="pamessina/medgemma-4b-it-cure",
                    help="CURE LoRA adapter ID (HuggingFace or local path)")
    ap.add_argument("--cure_base", default="google/medgemma-4b-it",
                    help="MedGemma-4B base model ID")
    ap.add_argument("--output_dir", default="results/inference", help="輸出目錄")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="gate P(abnormal) threshold (ckpt 內含校準值時以其為準)")
    ap.add_argument("--max_new_tokens", type=int, default=512, help="CURE max new tokens")
    ap.add_argument("--no_4bit", action="store_true", help="停用 4-bit 量化 (需更多 VRAM)")
    ap.add_argument("--json_only", action="store_true", help="只輸出 JSON, 不存 annotated image")
    ap.add_argument("--device", default=None, help="device (default: cuda if available)")
    args = ap.parse_args()

    from cxrxvlm.inference import CXRInferencePipeline

    pipe = CXRInferencePipeline(
        gate_ckpt=args.gate_ckpt,
        cure_adapter_id=args.cure_adapter,
        cure_base_id=args.cure_base,
        gate_threshold=args.threshold,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        load_cure_in_4bit=not args.no_4bit,
    )

    output_dir = None if args.json_only else args.output_dir
    t0 = time.time()
    result = pipe.run(args.image, output_dir=output_dir)
    elapsed = time.time() - t0

    # 輸出
    logger.info(f"\n{'='*60}")
    logger.info(f"Image: {args.image}")
    logger.info(f"Gate:  {'ABNORMAL' if not result.is_normal else 'NORMAL'} "
          f"(P={result.meta.get('gate_p_abnormal', '?')})")
    logger.info(f"Time:  {elapsed:.1f}s")
    logger.info(f"{'='*60}")
    logger.info(f"\nReport:\n{result.report_text}\n")
    if result.bboxes:
        logger.info(f"Bboxes ({len(result.bboxes)}):")
        for bb in result.bboxes:
            logger.info(f"  [{bb.label}] ({bb.x1:.3f},{bb.y1:.3f})-({bb.x2:.3f},{bb.y2:.3f})")
    if result.annotated_image_path:
        logger.info(f"\nAnnotated: {result.annotated_image_path}")

    # JSON export
    json_path = Path(args.output_dir) / Path(args.image).stem / "result.json"
    result.save_json(json_path)
    logger.info(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
