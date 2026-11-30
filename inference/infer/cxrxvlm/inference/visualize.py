"""Visualize bboxes on original CXR image.

PIL ImageDraw rectangle + class label text. 每類固定色 (14 VinDr classes + fallback)。
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .result import BBox

# VinDr 病灶類別固定色 (對齊 CURE VINDRCXR_CLASS_TO_PHRASE 的完整 phrase)。
# key 為子字串, 對 GRG 輸出的 finding phrase 做模糊匹配。
_CLASS_COLORS: dict[str, str] = {
    "aortic enlargement": "#FF4444",
    "cardiomegaly": "#FF8800",
    "pleural effusion": "#4488FF",
    "pleural thickening": "#44BBFF",
    "lung opacity": "#FFDD44",
    "nodule": "#FF44AA",
    "mass": "#FF44AA",
    "consolidation": "#CC44FF",
    "pulmonary fibrosis": "#8844FF",
    "infiltration": "#44FFAA",
    "atelectasis": "#44FF44",
    "calcification": "#FFCC00",
    "pneumothorax": "#00CCCC",
    "interstitial lung disease": "#FF88CC",
    "clavicle fracture": "#FF6666",
    "rib fracture": "#FF9966",
    "emphysema": "#66FFCC",
    "edema": "#6699FF",
    "enlarged pulmonary artery": "#FF44DD",
    "lung cavity": "#DDDD44",
    "lung cyst": "#AADD44",
    "mediastinal shift": "#DD8844",
    "other lesion": "#AAAAAA",
}
_DEFAULT_COLOR = "#FFFFFF"


def _get_color(label: str) -> str:
    """從 label 取顏色, 模糊匹配 (label 可能含前綴文字)。"""
    low = label.lower()
    for key, color in _CLASS_COLORS.items():
        if key in low:
            return color
    return _DEFAULT_COLOR


def draw_bboxes(
    image: Image.Image,
    bboxes: list[BBox],
    line_width: int | None = None,
    font_size: int = 16,
) -> Image.Image:
    """在原圖上畫 bbox + label, 回傳新 PIL Image (不改原圖)。"""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    if line_width is None:
        line_width = max(2, min(w, h) // 300)

    # 嘗試載入字型 (系統字型, 不存在則用預設)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    for bb in bboxes:
        x1, y1, x2, y2 = bb.to_xyxy_pixel(w, h)
        color = _get_color(bb.label)

        # rectangle: 畫兩層 (外粗內細) 增強可讀性
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # label: bbox 上方 (或下方, 若上方超出圖)
        text = bb.label[:30]  # 截斷過長 label
        bbox_text = font.getbbox(text)
        tw = bbox_text[2] - bbox_text[0]
        th = bbox_text[3] - bbox_text[1]
        ty = max(0, y1 - th - 4)
        # F-11: tx 加邊界 clip, 避免右側 label 文字截斷
        tx = max(0, min(x1, w - tw - 4))

        # 文字背景
        draw.rectangle([tx, ty, tx + tw + 4, ty + th + 2], fill=color)
        draw.text((tx + 2, ty), text, fill="#000000", font=font)

    return img


def save_annotated(
    image: Image.Image,
    bboxes: list[BBox],
    output_path: str | Path,
    line_width: int | None = None,
    font_size: int = 16,
) -> Path:
    """畫 bbox 並存檔, 回傳路徑。"""
    annotated = draw_bboxes(image, bboxes, line_width=line_width, font_size=font_size)
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(p, quality=95)
    return p
