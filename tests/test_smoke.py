"""Smoke test — 不依賴 torch/transformers,用 ast 或檔案讀取驗證結構。

驗證項目:
  1. 9 個類別或 prompt 常數存在
  2. pool_features / _gate_predict 簽名有 attention_mask 參數
  3. prompts.py 常數存在
  4. postprocess nms_filter case-insensitive
  5. 所有 .py 語法正確
"""
from __future__ import annotations

import ast
import glob
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "cxrxvlm" / "inference"


def test_syntax_all_py():
    """驗證所有 .py 語法正確。"""
    errors = []
    for p in glob.glob(str(REPO / "**" / "*.py"), recursive=True):
        try:
            ast.parse(Path(p).read_text(encoding="utf-8"), filename=p)
        except SyntaxError as e:
            errors.append(f"{p}: {e}")
    assert not errors, f"Syntax errors:\n" + "\n".join(errors)


def test_prompts_constants_exist():
    """驗證 prompts.py 常數存在。"""
    content = (SRC / "prompts.py").read_text(encoding="utf-8")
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
        "_select_cure_prompts",
    ]
    missing = [c for c in required if c not in content]
    assert not missing, f"Missing constants in prompts.py: {missing}"


def test_pipeline_classes_exist():
    """驗證 pipeline.py 有 CXRInferencePipeline 類別。"""
    content = (SRC / "pipeline.py").read_text(encoding="utf-8")
    assert "class CXRInferencePipeline" in content, "CXRInferencePipeline class not found"


def test_pooling_has_attention_mask():
    """驗證 _gate_predict 使用 attention_mask (masked mean pooling)。"""
    content = (SRC / "pipeline.py").read_text(encoding="utf-8")
    assert "attention_mask" in content, "attention_mask not found in pipeline.py"
    assert "mean(dim=1)" in content, "mean pooling not found in pipeline.py"
    # 跳過 docstring/註解:用 ast 抓出所有 stmt 的 source line 範圍
    import ast as _ast
    tree = _ast.parse(content)
    code_lines = set()
    for node in _ast.walk(tree):
        if hasattr(node, "lineno") and hasattr(node, "end_lineno"):
            for ln in range(node.lineno, node.end_lineno + 1):
                code_lines.add(ln)
    bad_lines = [
        ln for ln, line in enumerate(content.splitlines(), start=1)
        if "last_hidden_state[:, 0]" in line and ln in code_lines
    ]
    assert not bad_lines, \
        f"CLS token pooling still in active code at lines {bad_lines} (only allowed in docstrings/comments)"


def test_nms_case_insensitive():
    """驗證 nms_filter 使用 case-insensitive 比較。"""
    content = (SRC / "postprocess.py").read_text(encoding="utf-8")
    assert ".label.lower()" in content or ".label ==" not in content, \
        "NMS should use case-insensitive label comparison"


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
    content = (SRC / "prompts.py").read_text(encoding="utf-8")
    assert "AI-generated, requires physician review" in content, \
        "Medical disclaimer not found in NORMAL_REPORT"


def test_torch_load_weights_only():
    """驗證所有 torch.load 使用 weights_only=True。"""
    for p in glob.glob(str(REPO / "src" / "**" / "*.py"), recursive=True):
        content = Path(p).read_text(encoding="utf-8")
        for m in re.finditer(r"torch\.load\(", content):
            # 找到對應的行
            line_start = content.rfind("\n", 0, m.start()) + 1
            line_end = content.find("\n", m.end())
            line = content[line_start:line_end]
            if "weights_only=True" not in line:
                assert False, f"torch.load without weights_only=True in {p}: {line.strip()}"


def test_no_coding_agent_files():
    """發布閘：倉裡不得有任何 Coding Agent 設定檔或代理產物。

    這類檔案描述的是開發者怎麼使用編碼代理，不屬於研究交付物；而且一旦進
    公開倉，清除就得改寫歷史＋force-push，已合併 PR 的 `refs/pull/N/head`
    仍會在服務端留一份可取回的物件。因此用路徑規則在前緣就擋掉，不看內容。
    """
    skip = {".git", "__pycache__", ".pytest_cache", ".venv", "venv",
             ".mypy_cache", ".ruff_cache", "node_modules"}
    agent_dirs = {
        ".claude", ".qoder", ".cursor", ".windsurf", ".aider", ".continue",
        ".augment", ".kiro", ".zed", ".opencode", ".codex", ".superpowers",
    }
    agent_dir_paths = {"docs/superpowers"}
    agent_files = {
        "CLAUDE.md", "AGENTS.md", "GEMINI.md", "QODER.md", "CURSOR.md",
        ".cursorrules", ".windsurfrules", ".clinerules", ".aider.conf.yml",
        ".mcp.json", "copilot-instructions.md",
    }
    hits = []
    for p in REPO.rglob("*"):
        if not p.is_file():
            continue
        parts = p.relative_to(REPO).parts
        if skip & set(parts):
            continue
        if agent_dirs & set(parts) or "/".join(parts[:2]) in agent_dir_paths:
            hits.append(p.relative_to(REPO).as_posix())
        elif p.name in agent_files:
            hits.append(p.relative_to(REPO).as_posix())
    assert not hits, (
        "發現 Coding Agent 檔案，本倉發布閘禁止隨倉發布：\n  " + "\n  ".join(sorted(hits))
    )


def test_repo_ships_one_inference_tree():
    """驗證推論交付物在倉內只有一份,且不在倉根。

    倉根曾經另有一棵 `infer/`（R30 部署包的較舊複製,10 個同路徑檔案已漂移）,讀者必須先判斷
    「該跑哪一個」。2026-12-01 已整棵刪除,唯一無法取代的校準快照改放 `docs/evidence/`。
    這個檢查讓重複再次出現時 CI 直接失敗,而不是在讀者的重現過程中失敗。
    """
    assert not (REPO / "infer").exists(), "倉根 infer/ 已合併到 inference/infer/,不得再出現"
    expected = {
        "run.py": "inference/infer/run.py",
        "sync_gate_model.py": "inference/infer/scripts/sync_gate_model.py",
        "config.py": "inference/infer/cxrxvlm/inference/config.py",
        "threshold.json.DEPRECATED": "docs/evidence/threshold.json.DEPRECATED",
    }
    skip = {".git", "__pycache__", ".pytest_cache"}
    for name, rel in expected.items():
        hits = sorted(p.relative_to(REPO).as_posix() for p in REPO.rglob(name)
                      if not skip & set(p.parts))
        assert hits == [rel], f"{name} 應只存在於 {rel}，實得 {hits}"


if __name__ == "__main__":
    test_syntax_all_py()
    test_prompts_constants_exist()
    test_pipeline_classes_exist()
    test_pooling_has_attention_mask()
    test_nms_case_insensitive()
    test_split_cure_response_exists()
    test_hallucination_risk_assessment()
    test_medical_disclaimer_in_normal_report()
    test_torch_load_weights_only()
    test_repo_ships_one_inference_tree()
    print("ALL SMOKE TESTS PASSED")
