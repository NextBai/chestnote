"""同圖分組 Dataset wrappers — v2 CURE GRG SFT 專用 (ADR-005)。

PadChestGroundedDataset: PadChest-GR 按圖分組, __getitem__ 回傳同圖所有 finding
  (sentence, bbox) 配對, 供 CureGRGCollate 合成 CURE 風格報告。
  影像只解碼一次 (同圖 findings 共用), findings 從所有同圖 row 收集。

VinDrGroundedDataset: VinDr train 按 image_id 分組 (非 per-ann 攤平), 回傳同圖
  多 lesion (sentence="There is {cls}.", bbox)。多 bbox 天然素材。
  v2 擴充 (R18 解): include_normal=True 把 8489 normal 圖加入 (findings=[]
  → CureGRGCollate 自動給 "No finding.")。
  R25 O1: 預先 decode + resize 所有圖到 448x448 PIL → RAM cache
  (4564 圖 × 448×448×3 bytes ≈ 2.7GB, 消除 8ms/img decode overhead)。

MIMIC 不需 wrapper (純報告, MimicCxrDataset 直接用, collate 走 text 分支)。

ponytail: 薄 wrapper 複用 PadChestGRDataset 的影像索引 (img_index.pkl), 不重複建構。
  分組邏輯 (groupby image) 與影像載入分離。
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

from PIL import Image
from torch.utils.data import Dataset

from .padchest_gr import PadChestGRDataset, PADCHEST_INDEX_CACHE
from .vindr_train import VinDrTrainDataset
from .vinbigdata import VINBIG_CLASSES
import logging

logger = logging.getLogger(__name__)


class PadChestGroundedDataset(Dataset):
    """PadChest-GR 同圖分組。每 __getitem__ = 一張圖 + 該圖所有 (sentence, bbox)。

    回傳 {"image": PIL, "findings": [(sentence_en, bbox_xyxy_norm), ...], "src":"padchest"}。
    同句多 bbox (同病灶多標註區) 各自成獨立 finding (collate 連續內嵌多 bbox)。
    """

    def __init__(self, split: str = "train", max_images: int | None = None):
        # 底層 per-row dataset (建構 img_index), 分組在 ann 層做
        self.base = PadChestGRDataset(split=split, require_bbox=True)
        # 按 (patient_id, image_id) 分組 row index
        self.groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        ann = self.base.ann
        for i, row in ann.iterrows():
            key = (str(row["patient_id"]), str(row["image_id"]))
            self.groups[key].append(i)
        self.keys = list(self.groups.keys())
        if max_images:
            self.keys = self.keys[:max_images]
        logger.info(f"[PadChestGrounded] images={len(self.keys)} | "
              f"total findings={sum(len(v) for v in self.groups.values())}")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        key = self.keys[idx]
        row_idxs = self.groups[key]
        # 影像只解碼一次: 取第一個 row 的影像 (同圖), findings 從所有 row 收集
        first = self.base[row_idxs[0]]
        img = first["image"]
        findings = []
        for ri in row_idxs:
            row = self.base.ann.iloc[ri]
            sent = str(row["sentence_en"])
            bbox = list(row["bbox"])  # xyxy normalized
            findings.append((sent, bbox))
        return {"image": img, "findings": findings, "src": "padchest"}


class VinDrGroundedDataset(Dataset):
    """VinDr train 同圖分組 (非 per-ann)。每 __getitem__ = 一張圖 + 該圖所有 lesion。

    回傳 {"image": PIL, "findings": [("There is {cls}.", bbox), ...], "src":"vindr"}。
    sentence 包成 "There is {cls}." (VinDr label 非自然句)。

    v2 擴充 (R18 解): 預設 include_normal=False (僅 abnormal), 設 True 時把 8489 normal
    圖加入 samples (findings=[] → CureGRGCollate 自動給 "No finding.")。
    """

    def __init__(self, split: str = "train", max_images: int | None = None,
                 include_normal: bool = False, normal_ratio: float | None = None,
                 pre_cache_pil: bool = True, image_size: int = 448):
        # 用底層取 img_dir/img_meta/cat2idx, 但重新按 image_id 分組 (非攤平)
        base = VinDrTrainDataset(split=split)
        self.img_dir = base.img_dir
        self.img_meta = base.img_meta
        self.samples_by_img: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
        for img_id, cls_idx, bbox_xywh in base.samples:
            self.samples_by_img[img_id].append((cls_idx, bbox_xywh))

        abnormal_ids = list(self.samples_by_img.keys())
        if include_normal:
            ann_ids = set(abnormal_ids)
            normal_ids = [i for i in self.img_meta.keys() if i not in ann_ids]
            if normal_ratio is not None:
                import numpy as np
                rng = np.random.RandomState(42)
                n_keep = int(len(abnormal_ids) * normal_ratio)
                n_keep = min(n_keep, len(normal_ids))
                keep_idx = rng.choice(len(normal_ids), size=n_keep, replace=False)
                normal_ids = [normal_ids[i] for i in sorted(keep_idx)]
            self.img_ids = sorted(abnormal_ids) + sorted(normal_ids)
        else:
            self.img_ids = abnormal_ids

        if max_images:
            # 維持 abnormal:normal 比例 (對 include_normal=True), 避免被一邊吃光
            abn = [i for i in self.img_ids if i in self.samples_by_img]
            nor = [i for i in self.img_ids if i not in self.samples_by_img]
            if nor and abn:
                half = max_images // 2
                self.img_ids = abn[:half] + nor[:max_images - half]
            else:
                self.img_ids = self.img_ids[:max_images]
        n_normal = sum(1 for i in self.img_ids if i not in self.samples_by_img)
        n_abnormal = len(self.img_ids) - n_normal
        logger.info(f"[VinDrGrounded] images={len(self.img_ids)} "
              f"(abnormal={n_abnormal}, normal={n_normal}) | "
              f"total lesions={sum(len(v) for v in self.samples_by_img.values() if v)}")

        # R25 O1: 預先 decode + resize 所有圖到 448x448 PIL → RAM cache
        # 消除 v4/v5 IO 阻塞 (step 100 卡 392s) 與每 step 8ms decode overhead
        # 4564 圖 × 448×448×3 bytes ≈ 2.7GB RAM (vs 47.6GB free, 安全)
        self._pil_cache: list[Image.Image | None] | None = None
        if pre_cache_pil:
            from PIL import Image as _PILImage
            t0 = time.time()
            self._pil_cache = []
            for img_id in self.img_ids:
                meta = self.img_meta[img_id]
                img = _PILImage.open(self.img_dir / meta["file_name"]).convert("RGB")
                if img.size != (image_size, image_size):
                    img = img.resize((image_size, image_size), _PILImage.LANCZOS)
                self._pil_cache.append(img)
            logger.info(f"[VinDrGrounded] R25 O1: pre-cached {len(self._pil_cache)} PIL "
                  f"images @ {image_size}x{image_size} in {time.time()-t0:.1f}s")

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_id = self.img_ids[idx]
        meta = self.img_meta[img_id]
        # R25 O1: 從 RAM cache 取 PIL,跳過每 step 8ms decode
        if self._pil_cache is not None:
            img = self._pil_cache[idx]
        else:
            img = Image.open(self.img_dir / meta["file_name"]).convert("RGB")
        ow, oh = meta["width"], meta["height"]
        findings = []
        for cls_idx, bbox_xywh in self.samples_by_img[img_id]:
            x, y, w, h = bbox_xywh
            bbox_xyxy_norm = [x / ow, y / oh, (x + w) / ow, (y + h) / oh]
            cls = VINBIG_CLASSES[cls_idx]
            findings.append((f"There is {cls}.", bbox_xyxy_norm))
        return {"image": img, "findings": findings, "src": "vindr"}
