"""PadChest-GR dataloader — Phase 3 grounding 核心 (ADR-001)。

兩份 parquet 配對:
- 純標註: data/padchest_gr/data/train-00000-of-00001.parquet (12,694 行)
  cols: image_id, study_id, patient_id, label, sentence_en, bbox(xyxy norm),
        grounding, abnormal, split
- 影像: data/padchest_gr/xray_images/data/{train,valid,test}/*.parquet (200 檔, 70GB)
  cols: image(PNG bytes), label, locations, sentence_en, PatientID

配對鍵: (patient_id, label, sentence_en) ↔ (PatientID, label, sentence_en)
  — row 1 兩邊同值驗證 (44945..., air fluid level, "With formation of an air-fluid level.")
bbox: normalized xyxy; Normal 行 None（require_bbox 預設篩除）

回傳 raw PIL + raw text, preprocess (Rad-DINO processor / LLaMA tokenizer) 分離。
70GB 影像 lazy load: 記憶體只放標註(1.2MB)+索引, getitem 用 row group 定位精確取行。
"""
from __future__ import annotations

import glob
import io
import os
import pickle
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
import logging

logger = logging.getLogger(__name__)

PADCHEST_ANN = "data/padchest_gr/data/train-00000-of-00001.parquet"
PADCHEST_IMG_DIR = "data/padchest_gr/xray_images"
# ★ split → 標註 parquet 映射 (2026/07/19 補齊 valid/test, 原只下載 train)
# 原論文 arXiv 2411.05085v2 70/10/20 split, HF YeonJuJean/PadChest-GR 公開三 split parquet
PADCHEST_ANN_BY_SPLIT = {
    "train": "data/padchest_gr/data/train-00000-of-00001.parquet",
    "validation": "data/padchest_gr/data/validation-00000-of-00001.parquet",
    "test": "data/padchest_gr/data/test-00000-of-00001.parquet",
}
# ponytail: img_index 掃 200 parquet (~23min)。disk cache 秒載, mtime 比對失效才重建。
PADCHEST_INDEX_CACHE = "data/padchest_gr/img_index.pkl"


class PadChestGRDataset(Dataset):
    """Phase 3 grounding 資料集。grounding prompt + sentence_en + bbox 三件組齊。

    split: train/validation/test (2026/07/19 補齊, 標準 ML: val=early stop, test=in-domain eval)。
    """

    def __init__(
        self,
        ann_parquet: str | Path | None = None,
        img_dir: str | Path = PADCHEST_IMG_DIR,
        split: str | None = "train",
        require_bbox: bool = True,
        max_samples: int | None = None,
    ):
        # ★ split 決定讀哪個標註 parquet (ann_parquet 未指定時依 split 映射, 向後相容)
        if ann_parquet is None:
            ann_parquet = PADCHEST_ANN_BY_SPLIT.get(split or "train", PADCHEST_ANN)
        self.ann = pq.read_table(str(ann_parquet)).to_pandas()
        if split and "split" in self.ann.columns:
            self.ann = self.ann[self.ann["split"] == split]
        if require_bbox:
            self.ann = self.ann[self.ann["bbox"].notna()]
        self.ann = self.ann.reset_index(drop=True)
        if max_samples:
            self.ann = self.ann.head(max_samples).reset_index(drop=True)

        # 影像索引: (PatientID, label, sentence_en) -> (parquet_file, row_group, row_in_group)
        # row group 定位 → getitem 只讀該 group image 欄 (~8MB), 不讀整檔 350MB
        self.img_index: dict[tuple[str, str, str], tuple[str, int, int]] = {}
        self._build_img_index(img_dir)

        self._matched = sum(
            1 for r in self.ann.itertuples() if self._key(r) in self.img_index
        )
        rate = self._matched / max(len(self.ann), 1)
        logger.info(f"[PadChestGR] ann={len(self.ann)} | img_index={len(self.img_index)} "
            f"| matched={self._matched} ({rate:.1%})")
        if rate < 0.9:
            logger.warning(f"[PadChestGR] WARNING: 配對率 {rate:.1%} < 90%, 檢查配對鍵")

    @staticmethod
    def _key(row: Any) -> tuple[str, str, str]:
        return (str(row.patient_id), str(row.label), str(row.sentence_en))

    def _build_img_index(self, img_dir: str | Path) -> None:
        # ponytail: disk cache 秒載。失效條件: cache 不存在 / ann_parquet 較新。
        # img parquet 70GB 不會變動, 不逐一比 mtime (省掃)。
        cache = Path(PADCHEST_INDEX_CACHE)
        ann_mtime = os.path.getmtime(PADCHEST_ANN)
        if cache.exists() and cache.stat().st_mtime >= ann_mtime:
            t0 = time.time()
            with open(cache, "rb") as f:
                self.img_index = pickle.load(f)
            logger.info(f"[PadChestGR] img_index cache 載入: {len(self.img_index)} keys | {time.time()-t0:.1f}s")
            return
        t0 = time.time()
        files = sorted(glob.glob(str(Path(img_dir) / "data" / "*" / "*.parquet")))
        for f in files:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=["PatientID", "label", "sentence_en"])
                # ponytail: to_pylist 比 to_pandas+itertuples 快 (省 pandas 轉換開銷)
                pids = t.column("PatientID").to_pylist()
                labels = t.column("label").to_pylist()
                sents = t.column("sentence_en").to_pylist()
                for i in range(len(pids)):
                    k = (str(pids[i]), str(labels[i]), str(sents[i]))
                    self.img_index.setdefault(k, (f, rg, i))
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(self.img_index, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"[PadChestGR] img_index 建構: {len(self.img_index)} keys | {time.time()-t0:.1f}s | cached → {cache}")

    def __len__(self) -> int:
        return len(self.ann)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.ann.iloc[idx]
        key = (str(row["patient_id"]), str(row["label"]), str(row["sentence_en"]))
        if key not in self.img_index:
            raise KeyError(f"PadChest-GR 配對失敗: {key}")
        f, rg, i = self.img_index[key]
        pf = pq.ParquetFile(f)
        img_bytes = pf.read_row_group(rg, columns=["image"]).column("image")[i].as_py()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        bbox = torch.tensor(list(row["bbox"]), dtype=torch.float32)  # xyxy normalized
        return {
            "image": img,
            "sentence_en": str(row["sentence_en"]),
            "grounding": str(row["grounding"]),
            "bbox": bbox,
            "label": str(row["label"]),
            "patient_id": str(row["patient_id"]),
        }
