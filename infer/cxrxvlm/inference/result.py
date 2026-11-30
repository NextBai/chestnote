"""Inference result data structures.

InferenceResult: 統一推論產出。report_text=文字診斷, bboxes=陽性病灶座標,
  annotated_image_path=疊加 bbox 的原圖路徑 (None=normal 無標註), is_normal=gate 判定。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass(frozen=True)
class BBox:
    """Normalized xyxy bounding box + class label.

    x1,y1,x2,y2 ∈ [0,1], 原圖座標空間 (乘原圖 w/h 即 pixel)。
    """
    x1: float
    y1: float
    x2: float
    y2: float
    label: str

    def to_xyxy_pixel(self, width: int, height: int) -> tuple[int, int, int, int]:
        """轉 pixel 座標, clip to image bounds, 回傳 (x1,y1,x2,y2) int。"""
        return (
            max(0, int(self.x1 * width)),
            max(0, int(self.y1 * height)),
            min(width, int(self.x2 * width)),
            min(height, int(self.y2 * height)),
        )

    @property
    def area(self) -> float:
        """Normalized area (w*h)。"""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class InferenceResult:
    """推論統一輸出。"""
    report_text: str
    bboxes: list[BBox] = field(default_factory=list)
    annotated_image_path: str | None = None
    is_normal: bool = False
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bboxes"] = [asdict(b) for b in self.bboxes]
        return d

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p
