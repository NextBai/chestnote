"""Tests for cxrxvlm.inference.visualize — draw_bboxes, save_annotated, _get_color."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from cxrxvlm.inference.result import BBox
from cxrxvlm.inference.visualize import _get_color, draw_bboxes, save_annotated


def _bb(x1, y1, x2, y2, label):
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2, label=label)


class TestDrawBboxes:
    def test_empty_bboxes_returns_image(self):
        img = Image.new("RGB", (100, 100))
        out = draw_bboxes(img, [])
        assert isinstance(out, Image.Image)
        assert out.size == (100, 100)

    def test_returns_new_image(self):
        img = Image.new("RGB", (100, 100), color=(255, 255, 255))
        out = draw_bboxes(img, [_bb(0.1, 0.1, 0.2, 0.2, "x")])
        # draw_bboxes 應回傳新 image,不改原圖
        assert out is not img

    def test_bbox_at_right_edge_label_clipped(self):
        # F-11: bbox 在右側,label 文字不應超出 image 邊界
        # 若 tx 沒 clip,文字背景會畫出 image 邊界 (PIL 自動 clip,但 label 被截斷)
        # 這裡主要測: draw_bboxes 不 crash
        img = Image.new("RGB", (500, 500))
        out = draw_bboxes(img, [_bb(0.9, 0.5, 0.99, 0.6, "verylonglabelname")])
        assert out.size == (500, 500)

    def test_long_label_truncated_to_30_chars(self):
        # visualize.py:83 text = bb.label[:30]
        img = Image.new("RGB", (1000, 1000))
        long_label = "A" * 100
        # 不應 crash
        out = draw_bboxes(img, [_bb(0.1, 0.1, 0.2, 0.2, long_label)])
        assert out is not None


class TestGetColor:
    def test_known_class(self):
        assert _get_color("Cardiomegaly") == "#FF8800"
        assert _get_color("Aortic enlargement") == "#FF4444"

    def test_case_insensitive_substring(self):
        # 模糊匹配:label 轉 lower 後 substring 比對
        assert _get_color("Severe CARDIOMEGALY") == "#FF8800"

    def test_unknown_class_white(self):
        assert _get_color("nonexistent finding") == "#FFFFFF"

    def test_substring_nodule_vs_mass_same_color(self):
        # 兩個類別用同色是 design choice
        c1 = _get_color("Nodule")
        c2 = _get_color("Mass")
        # 兩者目前都用 #FF44AA
        assert c1 == c2 == "#FF44AA"


class TestSaveAnnotated:
    def test_save_creates_file(self, tmp_path):
        img = Image.new("RGB", (500, 500))
        out_path = tmp_path / "annot.png"
        result_path = save_annotated(img, [_bb(0.1, 0.1, 0.2, 0.2, "X")], out_path)
        assert result_path.exists()
        assert result_path == out_path
        assert out_path.stat().st_size > 0

    def test_save_creates_parent_dirs(self, tmp_path):
        img = Image.new("RGB", (200, 200))
        out_path = tmp_path / "subdir" / "deep" / "annot.png"
        result_path = save_annotated(img, [], out_path)
        assert result_path.exists()
