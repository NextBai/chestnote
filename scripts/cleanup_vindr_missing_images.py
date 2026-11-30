"""VinDr-CXR 資料缺漏清理 (R19 風險控管)。

問題: data/vinbigdata/train.csv 標註 15000 image_id, 但 vindrcxr/vinbigdata-cxr-ad-coco
      轉檔的 .jpg 只有 12000 個 (3000 缺漏, 20% 樣本 ERROR 風險)。

修法:
  1. 備份原 train.csv -> train.csv.full (可恢復)
  2. 產生 train.csv (只含 12000 圖的 annotations, 13447 annotations 被剔除)
  3. 寫 audit report: data/vinbigdata/cleanup_audit.json

效果: 後續 e2e_50 / sweep / SFT 全部用清理後 train.csv, 0 個 FileNotFoundError。
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
TRAIN_CSV_FULL = REPO / "data" / "vinbigdata" / "train.csv.full"
JPG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"
AUDIT_PATH = REPO / "data" / "vinbigdata" / "cleanup_audit.json"


def main() -> None:
    assert TRAIN_CSV.exists(), f"missing {TRAIN_CSV}"
    assert JPG_DIR.exists(), f"missing {JPG_DIR}"

    df = pd.read_csv(TRAIN_CSV)
    n_ann_before = len(df)
    n_img_before = df["image_id"].nunique()

    exists = {p.stem for p in JPG_DIR.glob("*.jpg")}
    df_clean = df[df["image_id"].astype(str).isin(exists)].copy()
    n_ann_after = len(df_clean)
    n_img_after = df_clean["image_id"].nunique()

    # 備份 (僅一次, 已存在則跳過)
    if not TRAIN_CSV_FULL.exists():
        shutil.copy2(TRAIN_CSV, TRAIN_CSV_FULL)
        backed_up = True
    else:
        backed_up = False

    # 寫清理後 train.csv
    df_clean.to_csv(TRAIN_CSV, index=False)

    # audit
    audit = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "jpg_dir": str(JPG_DIR.relative_to(REPO)),
        "before": {
            "n_image_id": n_img_before,
            "n_annotations": n_ann_before,
            "jpg_on_disk": len(exists),
        },
        "after": {
            "n_image_id": n_img_after,
            "n_annotations": n_ann_after,
            "n_removed_image_id": n_img_before - n_img_after,
            "n_removed_annotations": n_ann_before - n_ann_after,
        },
        "backup": {
            "path": str(TRAIN_CSV_FULL.relative_to(REPO)),
            "created_now": backed_up,
        },
        "verify": {
            "all_image_id_have_jpg": all(
                (JPG_DIR / f"{i}.jpg").exists() for i in df_clean["image_id"].unique()
            )
        },
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(f"[cleanup] {n_img_before} -> {n_img_after} image_id "
          f"(removed {n_img_before - n_img_after}, {(n_img_before - n_img_after) / n_img_before:.1%})")
    logger.info(f"[cleanup] {n_ann_before} -> {n_ann_after} annotations "
          f"(removed {n_ann_before - n_ann_after})")
    logger.info(f"[cleanup] backup -> {TRAIN_CSV_FULL.name} ({'created' if backed_up else 'kept'})")
    logger.info(f"[cleanup] audit  -> {AUDIT_PATH.relative_to(REPO)}")
    logger.info(f"[cleanup] verify: 100% jpg exists = {audit['verify']['all_image_id_have_jpg']}")


if __name__ == "__main__":
    main()
