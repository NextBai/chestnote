"""v2 CURE GRG collate 邏輯 smoke test (不載真實 MedGemma,只驗 token 序列邏輯)。

驗證項目:
  1. xyxy → cxcywh string 轉換正確
  2. 多 finding 去重 (同 phrase+box 視為重複)
  3. 空 findings → "No finding."
  4. 拼接格式 "{phrase} [cx,cy,w,h]. {phrase} [cx,cy,w,h]." 對齊 CURE 風格

執行: python -m pytest tests/test_cure_grg_collate.py -v
      或 python tests/test_cure_grg_collate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cxrxvlm.data.cure_grg_collate import (
    NORMAL_REPORT,
    xyxy_to_cxcywh_str,
    build_grounded_report,
)


def test_xyxy_to_cxcywh_str_basic():
    """xyxy normalized → CURE 風格 [cx,cy,w,h] (2 decimal)。"""
    out = xyxy_to_cxcywh_str(0.1, 0.2, 0.5, 0.6)
    assert out == "[0.30,0.40,0.40,0.40]", f"got {out}"


def test_xyxy_to_cxcywh_str_clamp():
    """負 w/h (bbox 退化) 應被 clamp 到 0。"""
    out = xyxy_to_cxcywh_str(0.5, 0.5, 0.4, 0.4)  # x_max < x_min
    # cx = 0.5 + 0/2 = 0.5, cy = 0.5 + 0/2 = 0.5, w=h=0
    assert out == "[0.50,0.50,0.00,0.00]", f"got {out}"


def test_build_grounded_report_empty():
    """空 findings → NORMAL_REPORT。"""
    assert build_grounded_report([]) == NORMAL_REPORT
    assert NORMAL_REPORT == "No finding."


def test_build_grounded_report_single():
    """單 finding → "{phrase} [cx,cy,w,h]."。"""
    out = build_grounded_report([("There is effusion.", [0.1, 0.2, 0.5, 0.6])])
    assert out == "There is effusion. [0.30,0.40,0.40,0.40].".replace("There is effusion. [0.30,0.40,0.40,0.40].", "There is effusion. [0.30,0.40,0.40,0.40]."), f"got {out}"


def test_build_grounded_report_multi():
    """多 finding → ". " 拼接,各加 bbox。"""
    out = build_grounded_report([
        ("There is effusion.", [0.1, 0.2, 0.5, 0.6]),
        ("Cardiomegaly is present.", [0.3, 0.4, 0.7, 0.8]),
    ])
    expected = "There is effusion. [0.30,0.40,0.40,0.40]. Cardiomegaly is present. [0.50,0.60,0.40,0.40]."
    assert out == expected, f"got {out}"


def test_build_grounded_report_dedup():
    """同 phrase+box 重複 → 只留一份 (VinDr 多 ann 同 bbox 場景)。"""
    out = build_grounded_report([
        ("There is effusion.", [0.1, 0.2, 0.5, 0.6]),
        ("There is effusion.", [0.1, 0.2, 0.5, 0.6]),  # 重複
        ("There is consolidation.", [0.3, 0.4, 0.7, 0.8]),
    ])
    # 應只剩 2 個 finding:算 "There is" 出現次數
    n_findings = out.count("There is")
    assert n_findings == 2, f"應 2 findings,得 {n_findings}: {out}"


def test_build_grounded_report_distinct_bbox_same_phrase():
    """同 phrase 不同 bbox → 視為不同 finding (同病灶多標註區)。"""
    out = build_grounded_report([
        ("There is effusion.", [0.1, 0.2, 0.3, 0.4]),
        ("There is effusion.", [0.5, 0.6, 0.7, 0.8]),  # 同 phrase 但不同 box
    ])
    n_findings = out.count("There is")
    assert n_findings == 2, f"應 2 findings,得 {n_findings}: {out}"


if __name__ == "__main__":
    # 最小自檢 (不依賴 pytest)
    test_xyxy_to_cxcywh_str_basic()
    test_xyxy_to_cxcywh_str_clamp()
    test_build_grounded_report_empty()
    test_build_grounded_report_single()
    test_build_grounded_report_multi()
    test_build_grounded_report_dedup()
    test_build_grounded_report_distinct_bbox_same_phrase()
    print("OK: 7 tests passed | CURE GRG collate 邏輯正確")
