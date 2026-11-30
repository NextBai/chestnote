"""Tests for cxrxvlm.inference.postprocess — parse_grg_output, nms_filter, _cxcywh_to_xyxy.

P0: 這些是 CURE 輸出唯一解析點,任何 regression 直接影響臨床報告正確性。
"""
from __future__ import annotations

import pytest

from cxrxvlm.inference.config import MIN_BBOX_AREA, MIN_BBOX_EDGE
from cxrxvlm.inference.postprocess import (
    _cxcywh_to_xyxy,
    _iou,
    nms_filter,
    parse_grg_output,
)
from cxrxvlm.inference.result import BBox


# ────────────────────── _cxcywh_to_xyxy ──────────────────────


class TestCxcywhToXyxy:
    def test_normal_case(self):
        x1, y1, x2, y2 = _cxcywh_to_xyxy(0.5, 0.5, 0.2, 0.2)
        assert (x1, y1, x2, y2) == (0.4, 0.4, 0.6, 0.6)

    def test_zero_size_returns_zero_box(self):
        # cx=0.5, w=0 → 退化為 0 寬度 (sorted 後 x1==x2==0.5)
        x1, y1, x2, y2 = _cxcywh_to_xyxy(0.5, 0.5, 0.0, 0.0)
        assert x1 == x2 == 0.5
        assert y1 == y2 == 0.5

    def test_clip_to_unit(self):
        # cx=1.5, w=0.2 → 超出 [0,1] 應 clip
        x1, y1, x2, y2 = _cxcywh_to_xyxy(1.5, 1.5, 0.2, 0.2)
        assert 0.0 <= x1 <= x2 <= 1.0
        assert 0.0 <= y1 <= y2 <= 1.0

    def test_negative_w_rejected(self):
        # F-05: 負 w/h 應被拒絕,不入 bbox list
        text = "Finding [0.5,0.5,-0.2,0.2]. Cardiomegaly [0.5,0.5,0.2,0.2]."
        clean, bboxes = parse_grg_output(text)
        # 只有第二個合法 bbox
        assert len(bboxes) == 1
        assert bboxes[0].label == "Cardiomegaly"


# ────────────────────── parse_grg_output ──────────────────────


class TestParseGrgOutput:
    def test_empty_string(self):
        clean, bboxes = parse_grg_output("")
        assert clean == ""
        assert bboxes == []

    def test_no_bbox_pure_text(self):
        text = "No acute cardiopulmonary findings."
        clean, bboxes = parse_grg_output(text)
        assert bboxes == []
        assert "No acute" in clean

    def test_single_bbox_with_label(self):
        text = "Cardiomegaly [0.50,0.50,0.20,0.30]."
        clean, bboxes = parse_grg_output(text)
        assert len(bboxes) == 1
        assert bboxes[0].label == "Cardiomegaly"
        # bbox 移除後 clean text 應不含 [...]
        assert "[" not in clean
        assert "0.50" not in clean

    def test_continuous_bbox_same_label(self):
        # 多個 bbox 連續出現,label 應繼承同一個 phrase
        text = "Consolidation [0.3,0.3,0.1,0.1] [0.6,0.6,0.1,0.1]."
        clean, bboxes = parse_grg_output(text)
        assert len(bboxes) == 2
        assert all(b.label == "Consolidation" for b in bboxes)

    def test_multiple_phrases(self):
        text = (
            "Cardiomegaly [0.50,0.50,0.20,0.30]. "
            "Pleural effusion [0.30,0.40,0.15,0.20]."
        )
        clean, bboxes = parse_grg_output(text)
        assert len(bboxes) == 2
        labels = {b.label for b in bboxes}
        assert "Cardiomegaly" in labels
        assert "Pleural effusion" in labels

    def test_label_with_dot_at_end(self):
        # "No acute cardiopulmonary findings." 之後接 "Cardiomegaly [..]"
        # label 應抓到 "Cardiomegaly" 而非帶前段文字
        text = "No acute cardiopulmonary findings. Cardiomegaly [0.5,0.5,0.2,0.2]."
        clean, bboxes = parse_grg_output(text)
        assert len(bboxes) == 1
        # 確認 label 不含 "No acute"
        assert "No acute" not in bboxes[0].label

    def test_bbox_too_small_filtered(self):
        # 寬度 < _MIN_EDGE 應被過濾掉
        text = "Finding [0.5,0.5,0.001,0.001]."
        clean, bboxes = parse_grg_output(text)
        assert bboxes == []

    def test_invalid_token_skipped(self):
        # 缺漏逗號或格式不對 — regex 不 match, 不會 crash
        text = "Finding [invalid,0.5,0.2,0.2]. Cardiomegaly [0.5,0.5,0.2,0.2]."
        clean, bboxes = parse_grg_output(text)
        assert len(bboxes) == 1
        assert bboxes[0].label == "Cardiomegaly"

    def test_nbsp_in_bbox(self):
        #   (NBSP) 是否被 \s* 容許
        text = "Finding [0.5 , 0.5 , 0.2 , 0.2]."
        clean, bboxes = parse_grg_output(text)
        assert len(bboxes) == 1

    def test_global_finding_no_bbox(self):
        # "Pneumonia" 全域性 finding, 純文字無 bbox
        text = "Pneumonia. No acute cardiopulmonary findings."
        clean, bboxes = parse_grg_output(text)
        assert bboxes == []


# ────────────────────── nms_filter ──────────────────────


class TestNmsFilter:
    def _bb(self, x1, y1, x2, y2, label="x"):
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2, label=label)

    def test_empty_list(self):
        assert nms_filter([]) == []

    def test_single_bbox(self):
        bb = self._bb(0.1, 0.1, 0.2, 0.2)
        assert nms_filter([bb]) == [bb]

    def test_same_label_high_iou_suppressed(self):
        # 兩個同 label、IoU > 0.5 → 抑制小的
        # a: (0.1,0.1)-(0.5,0.5) area=0.16
        # b: (0.2,0.2)-(0.5,0.5) area=0.09, 與 a 的 inter=(0.3*0.3)=0.09, union=0.16
        # IoU = 0.09/0.16 ≈ 0.56
        a = self._bb(0.1, 0.1, 0.5, 0.5, "A")
        b = self._bb(0.2, 0.2, 0.5, 0.5, "A")
        iou = _iou(a, b)
        assert iou > 0.5, f"test setup wrong: IoU={iou}"
        kept = nms_filter([a, b], iou_threshold=0.5)
        assert len(kept) == 1
        assert kept[0].area == pytest.approx(0.16)  # 留大的

    def test_different_label_overlap_preserved(self):
        # 兩個重疊,不同 label → 都保留 (臨床: 心臟 + 主動脈可重疊)
        a = self._bb(0.1, 0.1, 0.3, 0.3, "Cardiomegaly")
        b = self._bb(0.15, 0.15, 0.35, 0.35, "Aortic enlargement")
        kept = nms_filter([a, b], iou_threshold=0.5)
        assert len(kept) == 2

    def test_case_insensitive_label(self):
        # F-04 修復: "Cardiomegaly" vs "cardiomegaly" 應視為同 label
        # 必須 IoU > 0.5 才會被抑制
        a = self._bb(0.1, 0.1, 0.5, 0.5, "Cardiomegaly")
        b = self._bb(0.2, 0.2, 0.5, 0.5, "cardiomegaly")
        iou = _iou(a, b)
        assert iou > 0.5, f"test setup wrong: IoU={iou}"
        kept = nms_filter([a, b], iou_threshold=0.5)
        assert len(kept) == 1

    def test_iou_below_threshold_kept(self):
        # IoU < 0.5 不抑制
        a = self._bb(0.0, 0.0, 0.2, 0.2, "A")
        b = self._bb(0.3, 0.3, 0.5, 0.5, "A")
        kept = nms_filter([a, b], iou_threshold=0.5)
        assert len(kept) == 2

    def test_iou_above_threshold_suppressed(self):
        # IoU > 0.5 抑制
        # a: (0.0,0.0)-(0.4,0.4) area=0.16
        # b: (0.1,0.0)-(0.5,0.4) area=0.16
        # inter=(0.3*0.4)=0.12, union=0.16+0.16-0.12=0.20
        # IoU = 0.12/0.20 = 0.6
        a = self._bb(0.0, 0.0, 0.4, 0.4, "A")
        b = self._bb(0.1, 0.0, 0.5, 0.4, "A")
        iou = _iou(a, b)
        assert iou > 0.5, f"test setup wrong: IoU={iou}"
        kept = nms_filter([a, b], iou_threshold=0.5)
        assert len(kept) == 1

    def test_area_descending_kept_descending(self):
        # 3 個低 IoU 互相不重疊 → 全留,按 area 降序
        a = self._bb(0.0, 0.0, 0.1, 0.1, "X")  # area 0.01
        b = self._bb(0.5, 0.5, 0.8, 0.8, "X")  # area 0.09
        c = self._bb(0.2, 0.5, 0.4, 0.7, "X")  # area 0.06
        kept = nms_filter([a, b, c], iou_threshold=0.5)
        assert len(kept) == 3
        # 應按 area 降序
        areas = [k.area for k in kept]
        assert areas == sorted(areas, reverse=True)
        assert areas[0] == pytest.approx(0.09)

    def test_high_iou_suppresses_smaller(self):
        # 全部互相高 IoU → 只留最大的
        # b: (0.0,0.0)-(0.4,0.4) area=0.16
        # c: (0.05,0.05)-(0.35,0.35) area=0.09, IoU with b ≈ 0.09/0.16 = 0.56 > 0.5
        # a: (0.1,0.1)-(0.3,0.3) area=0.04, IoU with b = 0.04/0.16 = 0.25 < 0.5
        # → 留 b (最大) + a (與 b IoU 不到 0.5)
        b = self._bb(0.0, 0.0, 0.4, 0.4, "X")
        c = self._bb(0.05, 0.05, 0.35, 0.35, "X")
        a = self._bb(0.1, 0.1, 0.3, 0.3, "X")
        assert _iou(b, c) > 0.5
        kept = nms_filter([a, b, c], iou_threshold=0.5)
        # b 留,a 留 (與 b IoU 低),c 被 b 抑制
        assert len(kept) == 2


# ────────────────────── _iou ──────────────────────


class TestIou:
    def _bb(self, x1, y1, x2, y2):
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2, label="x")

    def test_identical_iou_one(self):
        bb = self._bb(0.1, 0.1, 0.3, 0.3)
        assert _iou(bb, bb) == pytest.approx(1.0)

    def test_no_overlap_iou_zero(self):
        a = self._bb(0.0, 0.0, 0.2, 0.2)
        b = self._bb(0.3, 0.3, 0.5, 0.5)
        assert _iou(a, b) == 0.0

    def test_half_overlap(self):
        a = self._bb(0.0, 0.0, 0.2, 0.2)  # area 0.04
        b = self._bb(0.1, 0.0, 0.3, 0.2)  # area 0.04, inter 0.02, union 0.06
        assert _iou(a, b) == pytest.approx(0.02 / 0.06)
