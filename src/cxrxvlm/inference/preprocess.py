"""影像前處理 — 中文路徑安全載入 + CURE CLAHE/resize 對齊。

兩個關鍵事實 (Phase0 實測):
1. CURE 的 cv2.imread 在非 ASCII (中文) Windows 路徑會回傳 None → 崩潰。
   本專案根目錄含「研究資產」中文字, 必須用 np.fromfile + cv2.imdecode 繞過。
2. CURE GRG adapter 訓練時影像經 pil_with_augmentations (is_train=False):
   cv2 載入 → CLAHE(clip=3.0) → resize 448 → PIL。推論須對齊, 否則分佈偏移降品質。

本模組提供:
- load_image_unicode_safe: 中文路徑安全載入 (原圖 PIL, 供視覺化疊框用原始解析度)
- cure_preprocess: 對齊 CURE 的 CLAHE+resize448 PIL (供 MedGemma 輸入)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# CURE 訓練設定 (configs/training multi_task_medgemma-4b-it): 448 + CLAHE
# R29: clipLimit 3.0→2.0 (解 GRG 對多病灶吐 "No significant findings" 問題)
# clip=2.0 讓 GRG 看到原本看不到的病灶 (score 84%→88%, a4ce4aae4 + 910c99ddb 修復)
CURE_IMAGE_SIZE = 448
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def load_image_unicode_safe(image_path: str | Path) -> Image.Image:
    """中文路徑安全載入 → RGB PIL Image (原始解析度)。

    優先 PIL (原生支援 unicode 路徑); PIL 失敗才退 cv2 imdecode。
    """
    p = Path(image_path)
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        # 退路: np.fromfile 讀 bytes → cv2.imdecode (繞過 cv2.imread 中文路徑 bug)
        try:
            import cv2

            buf = np.fromfile(str(p), dtype=np.uint8)
            img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise IOError(f"無法載入影像 (PIL+cv2 皆失敗): {p}")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(img_rgb)
        except ImportError:
            raise IOError(f"無法載入影像 (PIL 失敗且 cv2 未安裝): {p}")


def cure_preprocess(image: Image.Image) -> Image.Image:
    """對齊 CURE pil_with_augmentations(is_train=False): CLAHE → resize 448。

    CLAHE 在 CURE 是 always-apply (test pipeline clahe_p=1.0), 對 CXR 對比增強關鍵。
    輸入/輸出皆 RGB PIL。cv2 不可用時退純 resize (品質略降但不崩)。
    """
    try:
        import cv2

        rgb = np.asarray(image.convert("RGB"))
        # CLAHE 作用於亮度; 逐通道套用 (CURE albumentations A.CLAHE 行為)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        out = Image.fromarray(rgb)
    except ImportError:
        import logging
        logging.getLogger(__name__).warning("cv2 not available, using PIL fallback (CLAHE skipped)")
        out = image.convert("RGB")
    except Exception:
        out = image.convert("RGB")

    return out.resize((CURE_IMAGE_SIZE, CURE_IMAGE_SIZE), Image.BICUBIC)
