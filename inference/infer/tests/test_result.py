"""Tests for cxrxvlm.inference.result — BBox, InferenceResult."""
from __future__ import annotations

import json

import pytest

from cxrxvlm.inference.result import BBox, InferenceResult


class TestBBox:
    def test_frozen_immutable(self):
        bb = BBox(x1=0.1, y1=0.2, x2=0.3, y2=0.4, label="x")
        with pytest.raises((AttributeError, Exception)):
            bb.x1 = 0.5  # type: ignore[misc]

    def test_area(self):
        bb = BBox(x1=0.0, y1=0.0, x2=0.5, y2=0.4, label="x")
        assert bb.area == pytest.approx(0.2)

    def test_area_zero_when_inverted(self):
        # x2 < x1 → max(0, ...) 應為 0
        bb = BBox(x1=0.5, y1=0.5, x2=0.1, y2=0.1, label="x")
        assert bb.area == 0.0

    def test_to_xyxy_pixel(self):
        bb = BBox(x1=0.1, y1=0.2, x2=0.3, y2=0.4, label="x")
        x1, y1, x2, y2 = bb.to_xyxy_pixel(1000, 500)
        assert (x1, y1, x2, y2) == (100, 100, 300, 200)

    def test_to_xyxy_pixel_clips(self):
        bb = BBox(x1=-0.1, y1=-0.1, x2=1.1, y2=1.1, label="x")
        x1, y1, x2, y2 = bb.to_xyxy_pixel(100, 100)
        assert (x1, y1, x2, y2) == (0, 0, 100, 100)


class TestInferenceResult:
    def test_to_dict(self):
        r = InferenceResult(
            report_text="finding",
            bboxes=[BBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2, label="L")],
            is_normal=False,
            meta={"k": 1},
        )
        d = r.to_dict()
        assert d["report_text"] == "finding"
        assert d["is_normal"] is False
        assert d["bboxes"][0]["label"] == "L"
        assert d["meta"]["k"] == 1

    def test_save_json_roundtrip(self, tmp_path):
        r = InferenceResult(report_text="中文測試", is_normal=True)
        out = r.save_json(tmp_path / "result.json")
        assert out.exists()
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded["report_text"] == "中文測試"
        assert loaded["is_normal"] is True
        assert loaded["bboxes"] == []

    def test_default_bboxes_empty_list(self):
        r = InferenceResult(report_text="x")
        assert r.bboxes == []
        assert r.is_normal is False
        assert r.annotated_image_path is None
        assert r.meta == {}
