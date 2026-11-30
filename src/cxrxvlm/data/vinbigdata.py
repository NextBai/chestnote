"""VinBigData COCO dataloader — Phase 2 偵測 (ADR-001)。

COCO 格式 instances_{split}.json: images/annotations/categories。
14 類病灶, 29k ann, 12k train img (8489 無 ann 作 negative sample)。
file_name 在 images/{split}/{file_name}; bbox xywh → xyxy。
回傳 raw PIL + DETR-style labels (class_labels + boxes xyxy), preprocess 分離。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torch.utils.data import Dataset
import logging

logger = logging.getLogger(__name__)

VINBIG_CLASSES = [
    "Aortic enlargement", "Pleural thickening", "Pleural effusion", "Cardiomegaly",
    "Lung Opacity", "Nodule/Mass", "Consolidation", "Pulmonary fibrosis",
    "Infiltration", "Atelectasis", "Other lesion", "ILD", "Pneumothorax", "Calcification",
]

VINBIG_ROOT = "data/vindrcxr/vinbigdata-cxr-ad-coco"


class VinBigDataDataset(Dataset):
    """Phase 2 偵測資料集。DETR-style labels 直餵 Deimv2Detector。"""

    def __init__(
        self,
        root: str | Path = VINBIG_ROOT,
        split: str = "train",
        max_samples: int | None = None,
    ):
        coco_json = Path(root) / "annotations" / f"instances_{split}.json"
        self.img_dir = Path(root) / "images" / split
        with open(coco_json, encoding="utf-8") as f:
            d = json.load(f)
        # category id → 0-based index (VinBigData id 已是 0-13, 保留映射防空隙)
        self.cat2idx = {c["id"]: i for i, c in enumerate(d["categories"])}
        self.img_anns: dict[int, list] = defaultdict(list)
        for a in d["annotations"]:
            self.img_anns[a["image_id"]].append(a)
        self.images = d["images"]
        if max_samples:
            self.images = self.images[:max_samples]
        n_with = sum(1 for im in self.images if im["id"] in self.img_anns)
        logger.info(f"[VinBigData] split={split} | images={len(self.images)} "
            f"| with_ann={n_with} | cats={len(d['categories'])}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.images[idx]
        img = Image.open(self.img_dir / meta["file_name"]).convert("RGB")
        anns = self.img_anns.get(meta["id"], [])
        boxes, labels = [], []
        for a in anns:
            x, y, w, h = a["bbox"]
            boxes.append([x, y, x + w, y + h])  # xywh → xyxy
            labels.append(self.cat2idx[a["category_id"]])
        return {
            "image": img,
            "labels": {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "class_labels": torch.tensor(labels, dtype=torch.long),
            },
            "image_id": meta["id"],
            "file_name": meta["file_name"],
            "orig_size": (meta["width"], meta["height"]),
        }
