"""CXRxVLM v2 inference — 雙層 Gate-Before-Generate 推論包。"""
from .result import BBox, InferenceResult
from .pipeline import CXRInferencePipeline
from .preprocess import load_image_unicode_safe, cure_preprocess
from .postprocess import parse_grg_output, nms_filter
from .prompts import (
    CURE_ADAPTER_ID,
    CURE_BASE_ID,
    GRG_PROMPT,
    MAX_NEW_TOKENS,
    MEDICAL_DISCLAIMER,
    NORMAL_REPORT,
    RAD_DINO_ID,
    _select_cure_prompts,
)

__all__ = [
    "BBox",
    "InferenceResult",
    "CXRInferencePipeline",
    "load_image_unicode_safe",
    "cure_preprocess",
    "parse_grg_output",
    "nms_filter",
    # config constants
    "CURE_ADAPTER_ID",
    "CURE_BASE_ID",
    "GRG_PROMPT",
    "MAX_NEW_TOKENS",
    "MEDICAL_DISCLAIMER",
    "NORMAL_REPORT",
    "RAD_DINO_ID",
    "_select_cure_prompts",
]
