"""MIMIC-CXR dataloader — Phase 1 報告生成預訓 (ADR-001)。

Kaggle ICCV 子集: mimic_cxr_aug_train.csv (235MB, text 報告 + image 路徑 list)。
回傳 raw PIL + raw text, preprocess (Rad-DINO processor + LLaMA tokenizer) 分離。

CSV cols: subject_id, image (list of 'files/p10/.../xxx.jpg'), view, AP, PA, Lateral, text (list 報告)
每行一個 study, 多張影像 (AP/PA/Lateral); 取 AP/PA 正位當主圖 + 對應 text[0] 報告。
"""
from __future__ import annotations

import ast
import csv
import random
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset
import logging

logger = logging.getLogger(__name__)

MIMIC_ROOT = "data/mimic/official_data_iccv_final"
MIMIC_TRAIN_CSV = "data/mimic_meta/mimic_cxr_aug_train.csv"


class MimicCxrDataset(Dataset):
    """Phase 1 報告生成。image + 自由文字報告配對, 無 bbox (純語言底)。"""

    def __init__(
        self,
        root: str | Path = MIMIC_ROOT,
        csv_path: str | Path = MIMIC_TRAIN_CSV,
        view: str = "PA",  # PA 正位優先; 無則 AP
        max_samples: int | None = None,
        seed: int = 42,
        prescan: bool = True,  # ★ 啟動時預掃檔案存在性, 移除執行期跳躍開銷
    ):
        self.root = Path(root)
        self.view = view
        self.records: list[dict[str, Any]] = []
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.records.append(row)
        if max_samples:
            rng = random.Random(seed)
            rng.shuffle(self.records)
            self.records = self.records[:max_samples]
        # _valid: 路徑非空 + (prescan 時) 檔案實際存在
        if prescan:
            self._valid = [
                i for i, r in enumerate(self.records)
                if self._pick_image(r) and (self.root / self._pick_image(r)).exists()
            ]
            logger.info(f"[MIMIC] prescan done | records={len(self.records)} | valid={len(self._valid)} | view={view}")
        else:
            self._valid = [i for i, r in enumerate(self.records) if self._pick_image(r)]
            logger.info(f"[MIMIC] records={len(self.records)} | valid={len(self._valid)} (path-only) | view={view}")

    def _pick_image(self, row: dict[str, Any]) -> str | None:
        """優先取指定 view 影像路徑, 無則 AP fallback。"""
        try:
            paths = ast.literal_eval(row.get(self.view, "[]")) or ast.literal_eval(
                row.get("AP", "[]")
            )
        except (ValueError, SyntaxError):
            return None
        return paths[0] if paths else None

    def _pick_text(self, row: dict[str, Any]) -> str:
        try:
            texts = ast.literal_eval(row.get("text", "[]"))
            return texts[0] if texts else ""
        except (ValueError, SyntaxError):
            return ""

    def __len__(self) -> int:
        return len(self._valid)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # ponytail: prescan 已濾除缺失檔, 正常路徑直接開; 保留跳躍 fallback 防 race/邊緣缺失。
        # ceiling: 連續缺失下最多 8 次跳躍; prescan 後幾乎不觸發。
        step = 7919  # 質數跳躍, 避免局部缺失聚集
        for _ in range(8):
            row = self.records[self._valid[idx]]
            img_rel = self._pick_image(row)
            try:
                img = Image.open(self.root / img_rel).convert("RGB")
                break
            except (FileNotFoundError, OSError):
                idx = (idx + step) % len(self._valid)
        else:
            raise RuntimeError("MIMIC: 8 次跳躍仍無有效樣本, 資料嚴重缺失")
        text = self._pick_text(row)
        return {
            "image": img,
            "text": text,
            "subject_id": row.get("subject_id", ""),
            "img_path": img_rel,
        }
