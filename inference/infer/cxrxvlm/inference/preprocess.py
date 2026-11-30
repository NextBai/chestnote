"""影像前處理 — 中文路徑安全載入 + CURE CLAHE/resize 對齊。

兩個關鍵事實 (R29 實測):
1. CURE 的 cv2.imread 在非 ASCII (中文) Windows 路徑會回傳 None → 崩潰。
   部署在中文路徑資料夾時必須用 np.fromfile + cv2.imdecode 繞過。
2. CURE GRG adapter 訓練時影像經 pil_with_augmentations (is_train=False):
   cv2 載入 → CLAHE(clip=2.0, R29 修正) → resize 448 → PIL。推論須對齊。

本模組提供:
- load_image_unicode_safe: 中文路徑安全載入 (原圖 PIL, 供視覺化疊框用原始解析度)
- cure_preprocess: 對齊 CURE 的 CLAHE+resize448 PIL (供 MedGemma 輸入)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID, CURE_IMAGE_SIZE

logger = logging.getLogger(__name__)


def load_image_unicode_safe(image_path: str | Path) -> Image.Image:
    """中文路徑安全載入 → RGB PIL Image (原始解析度)。

    優先 PIL (原生支援 unicode 路徑); PIL 失敗才退 cv2 imdecode。
    F-03: 收窄 exception,只 catch 檔案/解碼相關,避免吞掉 KeyboardInterrupt。
    """
    p = Path(image_path)
    try:
        return Image.open(p).convert("RGB")
    except (OSError, FileNotFoundError, ValueError) as e:
        logger.debug("[load_image] PIL failed (%s), trying cv2 fallback", e)
        # 退路: np.fromfile 讀 bytes → cv2.imdecode (繞過 cv2.imread 中文路徑 bug)
        try:
            import cv2
        except ImportError:
            raise IOError(f"無法載入影像 (PIL+cv2 皆失敗, cv2 未安裝): {p}") from e

        buf = np.fromfile(str(p), dtype=np.uint8)
        if buf.size == 0:
            raise IOError(f"無法載入影像 (檔案為空): {p}")
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise IOError(f"無法載入影像 (PIL+cv2 皆失敗,可能格式不支援): {p}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb)


def cure_preprocess(image: Image.Image) -> Image.Image:
    """對齊 CURE pil_with_augmentations(is_train=False): CLAHE → resize 448。

    CLAHE 在 CURE 是 always-apply (test pipeline clahe_p=1.0), 對 CXR 對比增強關鍵。
    輸入/輸出皆 RGB PIL。cv2 不可用時退純 resize (品質略降但不崩)。

    F-03: 收窄 exception,只有 ImportError / cv2.error 才 silent fallback。
    F-08: 降級時標記 preprocess_degraded=True (由 pipeline 從 cure_image 外部 flag 傳入)。
    """
    try:
        import cv2
    except ImportError:
        logger.warning("[cure_preprocess] cv2 未安裝,跳過 CLAHE,僅做 resize")
        return image.convert("RGB").resize((CURE_IMAGE_SIZE, CURE_IMAGE_SIZE), Image.BICUBIC)

    try:
        rgb = np.asarray(image.convert("RGB"))
        # CLAHE 作用於亮度; 逐通道套用 (CURE albumentations A.CLAHE 行為)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        out = Image.fromarray(rgb)
    except (cv2.error, ValueError) as e:
        # cv2 處理失敗 (空影像、格式異常) → 跳過 CLAHE
        logger.warning("[cure_preprocess] CLAHE failed (%s), skip + resize only", e)
        out = image.convert("RGB")

    return out.resize((CURE_IMAGE_SIZE, CURE_IMAGE_SIZE), Image.BICUBIC)
