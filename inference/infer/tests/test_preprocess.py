"""Tests for cxrxvlm.inference.preprocess — load_image_unicode_safe, cure_preprocess."""
from __future__ import annotations

import io

import pytest
from PIL import Image

from cxrxvlm.inference.preprocess import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    CURE_IMAGE_SIZE,
    cure_preprocess,
    load_image_unicode_safe,
)


# ────────────────────── load_image_unicode_safe ──────────────────────


class TestLoadImageUnicodeSafe:
    def test_pil_loads_jpg(self, tmp_path):
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        path = tmp_path / "test.jpg"
        img.save(path)
        loaded = load_image_unicode_safe(path)
        assert loaded.size == (100, 100)
        assert loaded.mode == "RGB"

    def test_pil_loads_png(self, tmp_path):
        img = Image.new("RGB", (50, 50), color=(255, 0, 0))
        path = tmp_path / "test.png"
        img.save(path)
        loaded = load_image_unicode_safe(path)
        assert loaded.size == (50, 50)

    def test_grayscale_converted_to_rgb(self, tmp_path):
        img = Image.new("L", (100, 100), color=128)
        path = tmp_path / "gray.png"
        img.save(path)
        loaded = load_image_unicode_safe(path)
        assert loaded.mode == "RGB"

    def test_nonexistent_raises(self, tmp_path):
        path = tmp_path / "missing.jpg"
        with pytest.raises((IOError, OSError, FileNotFoundError)):
            load_image_unicode_safe(path)

    def test_corrupted_file_raises(self, tmp_path):
        path = tmp_path / "bad.jpg"
        path.write_bytes(b"\x00\x01\x02not-a-jpeg")
        with pytest.raises((IOError, OSError)):
            load_image_unicode_safe(path)

    def test_path_object_accepted(self, tmp_path):
        img = Image.new("RGB", (10, 10))
        path = tmp_path / "x.png"
        img.save(path)
        loaded = load_image_unicode_safe(path)
        assert loaded is not None

    def test_string_path_accepted(self, tmp_path):
        img = Image.new("RGB", (10, 10))
        path = tmp_path / "x.png"
        img.save(path)
        loaded = load_image_unicode_safe(str(path))
        assert loaded is not None


# ────────────────────── cure_preprocess ──────────────────────


class TestCurePreprocess:
    def test_resize_to_cure_size(self):
        img = Image.new("RGB", (1024, 768), color=(100, 100, 100))
        out = cure_preprocess(img)
        assert out.size == (CURE_IMAGE_SIZE, CURE_IMAGE_SIZE)

    def test_returns_pil_rgb(self):
        img = Image.new("RGB", (500, 500))
        out = cure_preprocess(img)
        assert isinstance(out, Image.Image)
        assert out.mode == "RGB"

    def test_grayscale_input_works(self):
        img = Image.new("L", (200, 200))
        out = cure_preprocess(img)
        assert out.size == (CURE_IMAGE_SIZE, CURE_IMAGE_SIZE)
        assert out.mode == "RGB"

    def test_clahe_constants_defined(self):
        assert CLAHE_CLIP_LIMIT == 2.0
        assert CLAHE_TILE_GRID == (8, 8)
        assert CURE_IMAGE_SIZE == 448
