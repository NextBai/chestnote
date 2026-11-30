"""CXRxVLM v2 inference — 雙層 Gate-Before-Generate 推論包 (隨地部署版)。

包含:
- config: 集中常數 (校準值、魔術數字、disclaimer)
- result: BBox / InferenceResult 資料結構
- pipeline: CXRInferencePipeline (Rad-DINO gate + MedGemma CURE)
- preprocess: 中文路徑安全 + CURE CLAHE 對齊
- postprocess: cxcywh 解析 + NMS
- visualize: PIL bbox 疊框
"""
from .config import (
    CURE_ADAPTER_ID,
    CURE_BASE_ID,
    CURE_IMAGE_SIZE,
    GRG_PROMPT,
    MAX_NEW_TOKENS,
    MEDICAL_DISCLAIMER,
    NORMAL_REPORT,
    RAD_DINO_ID,
)
from .result import BBox, InferenceResult
from .pipeline import CXRInferencePipeline
from .preprocess import load_image_unicode_safe, cure_preprocess
from .postprocess import parse_grg_output, nms_filter
from .visualize import draw_bboxes, save_annotated

__all__ = [
    # config
    "CURE_ADAPTER_ID", "CURE_BASE_ID", "CURE_IMAGE_SIZE",
    "GRG_PROMPT", "MAX_NEW_TOKENS", "MEDICAL_DISCLAIMER", "NORMAL_REPORT",
    "RAD_DINO_ID",
    # data structures
    "BBox", "InferenceResult",
    # pipeline
    "CXRInferencePipeline",
    # utils
    "load_image_unicode_safe", "cure_preprocess",
    "parse_grg_output", "nms_filter",
    "draw_bboxes", "save_annotated",
]
