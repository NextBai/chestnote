"""Tests for cxrxvlm.inference.config — 集中常數。

確保所有 pipeline 模組從 config 拉的值與預期一致 (避免魔術數字漂移)。
"""
from __future__ import annotations

import pytest

from cxrxvlm.inference import config
from cxrxvlm.inference.config import (
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_DOUBLE_QUANT,
    BNB_4BIT_QUANT_STORAGE,
    BNB_4BIT_QUANT_TYPE,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    CURE_ADAPTER_ID,
    CURE_BASE_ID,
    CURE_IMAGE_SIZE,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_SEED,
    GRG_PROMPT,
    MAX_NEW_TOKENS,
    MEDICAL_DISCLAIMER,
    MIN_BBOX_AREA,
    MIN_BBOX_EDGE,
    NMS_IOU_THRESHOLD,
    NORMAL_REPORT,
    PG_LOCATE_PROMPT,
    RAD_DINO_ID,
    SAMPLING_IOU_VOTE_THRESHOLD,
)


class TestConfigLockfile:
    """R30 production 鎖定值 — 任何變更需要重跑校準 (R34 論文)。"""

    def test_gate_raddino_id(self):
        assert RAD_DINO_ID == "microsoft/rad-dino"

    def test_cure_ids(self):
        assert CURE_ADAPTER_ID == "pamessina/medgemma-4b-it-cure"
        assert CURE_BASE_ID == "google/medgemma-4b-it"

    def test_grg_prompt_unchanged(self):
        # CURE 官方 trigger,改會壞生成
        assert GRG_PROMPT == "Generate a grounded report."

    def test_pg_locate_prompt(self):
        assert PG_LOCATE_PROMPT == "Locate the most likely finding in this chest X-ray."

    def test_max_new_tokens(self):
        assert MAX_NEW_TOKENS == 512

    def test_clahe_aligned_with_cure_training(self):
        # R29: clipLimit 3.0 → 2.0 (84% → 88%)
        assert CLAHE_CLIP_LIMIT == 2.0
        assert CLAHE_TILE_GRID == (8, 8)

    def test_cure_image_size(self):
        assert CURE_IMAGE_SIZE == 448

    def test_default_gate_threshold(self):
        # 預設 fallback,實際由 ckpt 覆寫
        assert DEFAULT_GATE_THRESHOLD == 0.5

    def test_nms_iou_threshold(self):
        assert NMS_IOU_THRESHOLD == 0.5

    def test_min_bbox_dimensions(self):
        assert MIN_BBOX_EDGE == 0.005
        assert MIN_BBOX_AREA == 0.0001

    def test_sampling_constants(self):
        assert SAMPLING_IOU_VOTE_THRESHOLD == 0.3

    def test_bnb_4bit_config(self):
        assert BNB_4BIT_DOUBLE_QUANT is True
        assert BNB_4BIT_QUANT_TYPE == "nf4"
        assert BNB_4BIT_COMPUTE_DTYPE == "bfloat16"
        assert BNB_4BIT_QUANT_STORAGE == "bfloat16"

    def test_seed_default(self):
        assert DEFAULT_SEED == 42

    def test_normal_report_has_disclaimer(self):
        # F-16: 醫學聲明需 disclaimer
        assert "AI-generated" in NORMAL_REPORT
        assert "physician review" in NORMAL_REPORT

    def test_medical_disclaimer_constant(self):
        assert "AI-generated" in MEDICAL_DISCLAIMER

    def test_postprocess_uses_config_constants(self):
        # postprocess.py 從 config 拉值 (不是寫死)
        from cxrxvlm.inference.postprocess import nms_filter
        import inspect
        sig = inspect.signature(nms_filter)
        # 預設值應等於 NMS_IOU_THRESHOLD
        assert sig.parameters["iou_threshold"].default == NMS_IOU_THRESHOLD
