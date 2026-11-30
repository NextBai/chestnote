"""CXRxVLM v2 inference — 雙層 Gate-Before-Generate 推論包 (隨地部署版)。

包含:
- result: BBox / InferenceResult 資料結構
- pipeline: CXRInferencePipeline (Rad-DINO gate + MedGemma CURE)
- preprocess: 中文路徑安全 + CURE CLAHE 對齊
- postprocess: cxcywh 解析 + NMS
- visualize: PIL bbox 疊框
"""
from .result import BBox, InferenceResult
from .pipeline import CXRInferencePipeline
from .preprocess import load_image_unicode_safe, cure_preprocess
from .postprocess import parse_grg_output, nms_filter
from .visualize import draw_bboxes, save_annotated

__all__ = [
    "BBox",
    "InferenceResult",
    "CXRInferencePipeline",
    "load_image_unicode_safe",
    "cure_preprocess",
    "parse_grg_output",
    "nms_filter",
    "draw_bboxes",
    "save_annotated",
]
