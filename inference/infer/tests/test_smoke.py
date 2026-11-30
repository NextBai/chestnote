"""Smoke test — 不依賴 torch/transformers,用 ast 或檔案讀取驗證結構。

驗證項目:
  1. 所有 .py 語法正確
  2. config.py 常數存在
  3. pipeline.py 有 CXRInferencePipeline 類別
  4. pooling 使用 attention_mask (masked mean pooling)
  5. F-XX markers 都在
  6. postprocess nms_filter case-insensitive
  7. NORMAL_REPORT 含 disclaimer
"""
from __future__ import annotations

import ast
import glob
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# INFER == REPO (test_smoke.py lives at infer/tests/, so parents[1] == infer/)
INFER = REPO
SRC = INFER / "cxrxvlm" / "inference"


def test_syntax_all_py():
    """驗證所有 .py 語法正確。"""
    errors = []
    for p in glob.glob(str(REPO / "**" / "*.py"), recursive=True):
        try:
            ast.parse(Path(p).read_text(encoding="utf-8"), filename=p)
        except SyntaxError as e:
            errors.append(f"{p}: {e}")
    assert not errors, f"Syntax errors:\n" + "\n".join(errors)


def test_config_constants_exist():
    """驗證 config.py 常數存在。"""
    content = (SRC / "config.py").read_text(encoding="utf-8")
    required = [
        "CURE_ADAPTER_ID",
        "CURE_BASE_ID",
        "GRG_PROMPT",
        "MAX_NEW_TOKENS",
        "NORMAL_REPORT",
        "MEDICAL_DISCLAIMER",
        "RAD_DINO_ID",
        "CURE_PROMPTS",
        "CURE_SYSTEM_PROMPT",
        "DEFAULT_GATE_THRESHOLD",
        "NMS_IOU_THRESHOLD",
    ]
    missing = [c for c in required if c not in content]
    assert not missing, f"Missing constants in config.py: {missing}"


def test_pipeline_classes_exist():
    """驗證 pipeline.py 有 CXRInferencePipeline 類別。"""
    content = (SRC / "pipeline.py").read_text(encoding="utf-8")
    assert "class CXRInferencePipeline" in content, "CXRInferencePipeline class not found"


def test_pooling_has_attention_mask():
    """驗證 _gate_predict 使用 attention_mask (masked mean pooling)。"""
    content = (SRC / "pipeline.py").read_text(encoding="utf-8")
    assert "attention_mask" in content, "attention_mask not found in pipeline.py"
    assert "mean(dim=1)" in content, "mean pooling not found in pipeline.py"


def test_fxx_markers():
    """驗證 F-XX markers 都在 pipeline.py。"""
    content = (SRC / "pipeline.py").read_text(encoding="utf-8")
    required_markers = ["F-02", "F-03", "F-10", "F-15", "F-17", "F-21"]
    missing = [m for m in required_markers if m not in content]
    assert not missing, f"Missing F-XX markers in pipeline.py: {missing}"


def test_nms_case_insensitive():
    """驗證 nms_filter 使用 case-insensitive 比較。"""
    content = (SRC / "postprocess.py").read_text(encoding="utf-8")
    assert ".label.lower()" in content, "NMS should use case-insensitive label comparison"


def test_split_cure_response_exists():
    """驗證 F-02 _split_cure_response 函式存在。"""
    content = (SRC / "pipeline.py").read_text(encoding="utf-8")
    assert "def _split_cure_response" in content, "_split_cure_response not found"


def test_hallucination_risk_assessment():
    """驗證 F-17 _assess_hallucination_risk 函式存在。"""
    content = (SRC / "pipeline.py").read_text(encoding="utf-8")
    assert "def _assess_hallucination_risk" in content, "_assess_hallucination_risk not found"


def test_medical_disclaimer_in_normal_report():
    """驗證 NORMAL_REPORT 包含 medical disclaimer。"""
    content = (SRC / "config.py").read_text(encoding="utf-8")
    assert "AI-generated, requires physician review" in content, \
        "Medical disclaimer not found in NORMAL_REPORT"


def test_torch_load_weights_only():
    """驗證所有 torch.load 使用 weights_only=True。"""
    for p in glob.glob(str(INFER / "**" / "*.py"), recursive=True):
        content = Path(p).read_text(encoding="utf-8")
        for m in re.finditer(r"torch\.load\(", content):
            line_start = content.rfind("\n", 0, m.start()) + 1
            line_end = content.find("\n", m.end())
            line = content[line_start:line_end]
            if "weights_only=True" not in line:
                assert False, f"torch.load without weights_only=True in {p}: {line.strip()}"


def test_hf_auth_check_in_run():
    """驗證 run.py 有 HF 授權檢查。"""
    content = (INFER / "run.py").read_text(encoding="utf-8")
    assert "HfApi" in content, "HF auth check not found in run.py"
    assert "whoami" in content, "whoami check not found in run.py"


if __name__ == "__main__":
    test_syntax_all_py()
    test_config_constants_exist()
    test_pipeline_classes_exist()
    test_pooling_has_attention_mask()
    test_fxx_markers()
    test_nms_case_insensitive()
    test_split_cure_response_exists()
    test_hallucination_risk_assessment()
    test_medical_disclaimer_in_normal_report()
    test_torch_load_weights_only()
    test_hf_auth_check_in_run()
    print("ALL SMOKE TESTS PASSED")
