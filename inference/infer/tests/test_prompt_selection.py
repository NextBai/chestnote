"""Inference-side regression tests for gate-to-CURE prompt routing."""
from __future__ import annotations

import pytest

from cxrxvlm.inference.pipeline import (
    CURE_HIGH_P_THRESHOLD,
    CURE_PROMPTS,
    DEFAULT_GATE_THRESHOLD,
    _select_cure_prompts,
)


@pytest.mark.parametrize(
    ("p_abnormal", "expected"),
    [
        (0.95, "high"),
        (CURE_HIGH_P_THRESHOLD, "high"),
        (CURE_HIGH_P_THRESHOLD - 0.001, "low"),
        (DEFAULT_GATE_THRESHOLD, "low"),
        (DEFAULT_GATE_THRESHOLD - 0.001, "norm"),
        (0.0, "norm"),
        (-0.1, "norm"),
    ],
)
def test_prompt_level_boundaries(p_abnormal: float, expected: str) -> None:
    system_prompt, user_prompt, level = _select_cure_prompts(p_abnormal)
    assert level == expected
    assert system_prompt == CURE_PROMPTS[expected][0]
    assert user_prompt == CURE_PROMPTS[expected][1]
