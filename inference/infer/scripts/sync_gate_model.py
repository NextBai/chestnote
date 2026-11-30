"""gate_model.pt 同步腳本 — 從研究側複製到部署側,含 SHA256 校驗。

用法:
    python infer/scripts/sync_gate_model.py

流程:
  1. 讀取 source (CXRxVLM/results/gate/gate_model.pt) SHA256
  2. 若 target (infer/models/gate_model.pt) 已存在且相同 → 跳過
  3. 否則複製 + 驗證
  4. 漂移時印出警告
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

INFER_DIR = Path(__file__).resolve().parent.parent
REPO = INFER_DIR.parent  # CXRxVLM_Inference
CXRVLM_REPO = REPO.parent / "CXRxVLM"
SOURCE = CXRVLM_REPO / "results" / "gate" / "gate_model.pt"
TARGET = INFER_DIR / "models" / "gate_model.pt"


def sha256_of(path: Path) -> str:
    """計算檔案 SHA256。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not SOURCE.exists():
        logger.error(f"ERROR: source 不存在: {SOURCE}")
        logger.info("請先從 CXRxVLM 專案執行 gate 訓練")
        return 1

    source_hash = sha256_of(SOURCE)
    logger.info(f"[source] {SOURCE}")
    logger.info(f"  SHA256: {source_hash}")
    logger.info(f"  size: {SOURCE.stat().st_size:,} bytes")

    if TARGET.exists():
        target_hash = sha256_of(TARGET)
        logger.info(f"\n[target] {TARGET}")
        logger.info(f"  SHA256: {target_hash}")

        if source_hash == target_hash:
            logger.info("\n[OK] gate_model.pt 已同步,SHA256 一致")
            return 0
        else:
            logger.info(f"\n[DRIFT] SHA256 不一致!")
            logger.info(f"  source: {source_hash}")
            logger.info(f"  target: {target_hash}")
            logger.info("  進行同步...")
    else:
        logger.info(f"\n[target] {TARGET} 不存在,建立中...")
        TARGET.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(SOURCE, TARGET)
    verify_hash = sha256_of(TARGET)

    if verify_hash != source_hash:
        logger.error(f"\n[FATAL] 複製後 SHA256 驗證失敗!")
        logger.info(f"  expected: {source_hash}")
        logger.info(f"  got:      {verify_hash}")
        return 1

    logger.info(f"\n[DONE] gate_model.pt 已同步到 {TARGET}")
    logger.info(f"  SHA256: {verify_hash}")
    logger.info(f"  size: {TARGET.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
