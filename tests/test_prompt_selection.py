"""Regression tests for gate-to-CURE prompt routing.

The gate short-circuits below DEFAULT_GATE_THRESHOLD, so the prompt selector
must still honour the documented boundaries if it is called directly.

`cxrxvlm.inference.__init__` imports the torch-backed pipeline, so this
torch-free test loads `prompts.py` directly, matching the repo's existing
AST/contract test style.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PROMPTS_PATH = Path(__file__).resolve().parents[1] / "src/cxrxvlm/inference/prompts.py"
_SPEC = importlib.util.spec_from_file_location("cxrxvlm_prompts", PROMPTS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
prompts = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prompts)


@pytest.mark.parametrize(
    ("p_abnormal", "expected"),
    [
        (0.95, "high"),
        (prompts.CURE_HIGH_P_THRESHOLD, "high"),
        (prompts.CURE_HIGH_P_THRESHOLD - 0.001, "low"),
        (prompts.DEFAULT_GATE_THRESHOLD, "low"),
        (prompts.DEFAULT_GATE_THRESHOLD - 0.001, "norm"),
        (0.0, "norm"),
        (-0.1, "norm"),
    ],
)
def test_prompt_level_boundaries(p_abnormal: float, expected: str) -> None:
    system_prompt, user_prompt, level = prompts._select_cure_prompts(p_abnormal)
    assert level == expected
    assert system_prompt == prompts.CURE_PROMPTS[expected][0]
    assert user_prompt == prompts.CURE_PROMPTS[expected][1]
