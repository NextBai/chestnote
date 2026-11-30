"""VinDr-CXR 訓練用 wrapper (ADR-003 Path A, 路線 B)。

異於 VinBigDataDataset (eval DETR-style, 多 bbox/image):
  - 訓練用: 攤平成 per-ann 樣本 (每個 bbox 一筆), 回傳 PathACollate 介面
  - 回傳 {image, sentence_en=class name, bbox xyxy norm, label=class name}
  - COCO xywh pixel → xyxy normalized (除以 image w/h)
  - 供 Phase 3 joint 加入 12000 VinDr lesion bbox (14 類)

label 用 VINBIG_CLASSES class name (英文), 與 PadChest label 同為英文 phrase,
PathACollate prompt_diversify 可直接套用 ("There is {label}." 等 4 模板)。
注意: VinDr 14 類 vs PadChest 148 類命名域不同 (僅 pleural effusion 等少數重合),
模型學習擴充 lesion 詞彙 (非崩潰, 是能力擴充)。

ponytail: per-ann 攤平避免多 bbox 序列複雜度 (E3 多 bbox 升級路徑), 單 bbox per 樣本對齊 PadChest。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset

from .vinbigdata import VINBIG_CLASSES, VINBIG_ROOT
import logging

logger = logging.getLogger(__name__)


class VinDrTrainDataset(Dataset):
    """VinDr train 攤平成 per-ann 樣本, 供 Path A Phase 3 聯合訓練。

    每筆 = 一張圖的一個 bbox (多 bbox image 會出現多次, 各帶不同 class prompt)。
    回傳介面同 PadChestGRDataset: image/sentence_en/bbox/label。
    """

    def __init__(self, root: str | Path = VINBIG_ROOT, split: str = "train",
                 max_samples: int | None = None):
        coco_json = Path(root) / "annotations" / f"instances_{split}.json"
        self.img_dir = Path(root) / "images" / split
        with open(coco_json, encoding="utf-8") as f:
            d = json.load(f)
        self.cat2idx = {c["id"]: i for i, c in enumerate(d["categories"])}
        self.img_meta = {im["id"]: im for im in d["images"]}
        # 攤平: 每個 annotation 一筆樣本 (image_id, class_idx, bbox xywh pixel)
        self.samples: list[tuple[int, int, list[float]]] = [
            (a["image_id"], self.cat2idx[a["category_id"]], a["bbox"]) for a in d["annotations"]
        ]
        if max_samples:
            self.samples = self.samples[:max_samples]
        logger.info(f"[VinDrTrain] split={split} | per-ann samples={len(self.samples)} "
              f"| images={len(self.img_meta)} | cats={len(d['categories'])}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_id, cls_idx, bbox_xywh = self.samples[idx]
        meta = self.img_meta[img_id]
        img = Image.open(self.img_dir / meta["file_name"]).convert("RGB")
        # COCO xywh pixel → xyxy normalized
        x, y, w, h = bbox_xywh
        ow, oh = meta["width"], meta["height"]
        bbox_xyxy_norm = [x / ow, y / oh, (x + w) / ow, (y + h) / oh]
        label = VINBIG_CLASSES[cls_idx]  # 英文 class name 當 phrase label
        return {
            "image": img,
            "sentence_en": label,  # PadChest 介面對齊 (PathACollate 用 label 代模板)
            "bbox": bbox_xyxy_norm,
            "label": label,
            "patient_id": str(img_id),  # 配對鍵占位 (VinDr 不需 img_index 配對)
        }
