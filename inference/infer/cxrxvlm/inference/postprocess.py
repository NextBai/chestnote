"""Postprocess CURE GRG 輸出 — bbox 解析 (cxcywh) + 座標轉換 + NMS 過濾。

CURE GRG 輸出格式 (源於 CURE vindrcxr_dataset._format_bboxes / _create_instance):
  "{phrase} [cx,cy,w,h] [cx,cy,w,h]. {phrase2} [cx,cy,w,h]. {global_finding}."

  - bbox: normalized [cx, cy, w, h] ∈ [0,1], 逗號分隔無空格, 2 位小數
  - 每個 finding phrase 後接 0..N 個 bbox (localizable class 才有 bbox)
  - global finding (COPD/Pneumonia...) 與 "No finding" 無 bbox, 純文字
  - phrase 與 bbox 以 ". " 分隔成句

解析策略:
  1. 逐一掃 bbox token, label = 該 token 前最近一段句子文字 (跨 ". " 邊界)
  2. 連續 bbox (同 phrase 多框) 繼承前一 label
  3. cxcywh → xyxy (BBox 內部統一 normalized xyxy)
  4. 負 w/h 視為模型異常, 拒絕該 bbox (F-05: 不 silent fix)

NMS: GRG 無 confidence, 以 bbox area 作 proxy score (大=高置信)。
F-04: label 比較用 case-insensitive ("Cardiomegaly" vs "cardiomegaly" 同病灶)。
"""
from __future__ import annotations

import re

from .config import MIN_BBOX_AREA, MIN_BBOX_EDGE, NMS_IOU_THRESHOLD
from .result import BBox

# CURE bbox token: [cx,cy,w,h] — 4 個 float, 逗號分隔 (容許逗號後空白), ∈ [0,1]
_BBOX_RE = re.compile(
    r"\[\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*,\s*"
    r"([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\]"
)


def _cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    """CURE cxcywh (normalized) → xyxy (normalized), clip 到 [0,1]。

    F-05: 不 silent fix 負 w/h — 呼叫端 (parse_grg_output) 應先用此函式檢查
    並拒絕異常輸入。本函式只負責 clip, 若 w/h 為負, 結果 x1>x2 仍可能發生,
    由 _MIN_EDGE 在 parse 階段過濾。
    """
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    return x1, y1, x2, y2


def parse_grg_output(text: str) -> tuple[str, list[BBox]]:
    """解析 CURE GRG 輸出 → (clean_report, bboxes)。

    clean_report: 去除 [cx,cy,w,h] token 後的純文字報告。
    bboxes: BBox 列表 (normalized xyxy), label 為對應 finding phrase。

    F-05: 拒絕負 w/h (模型異常 → 該 bbox 丟棄,不 silent fix)。
    """
    bboxes: list[BBox] = []
    last_end = 0
    current_label = "finding"

    for m in _BBOX_RE.finditer(text):
        # label = 本 token 前、上一 token 之後的文字尾段 (跨句點取最後一句)
        between = text[last_end:m.start()]
        # split on '.' 分句 (bbox 已被 last_end 排除, between 為純 prose)
        frag = between.split(".")[-1].strip().strip(",")
        if frag:
            current_label = frag
        # else: 連續 bbox 同 phrase, 沿用 current_label
        last_end = m.end()

        cx, cy, w, h = (float(m.group(i)) for i in range(1, 5))
        # F-05: 負寬高是模型異常,直接拒絕此 bbox
        if w < 0 or h < 0:
            continue
        x1, y1, x2, y2 = _cxcywh_to_xyxy(cx, cy, w, h)
        if (x2 - x1) > MIN_BBOX_EDGE and (y2 - y1) > MIN_BBOX_EDGE and (x2 - x1) * (y2 - y1) > MIN_BBOX_AREA:
            bboxes.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2, label=current_label))

    # clean report: 移除所有 bbox token, 收斂多餘空白
    clean = _BBOX_RE.sub("", text)
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    clean = re.sub(r"\s+\.", ".", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    return clean, bboxes


def _iou(a: BBox, b: BBox) -> float:
    """兩 BBox 的 IoU (normalized space)。"""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 1e-8 else 0.0


def nms_filter(bboxes: list[BBox], iou_threshold: float = NMS_IOU_THRESHOLD) -> list[BBox]:
    """NMS 過濾重疊 bbox。

    GRG 無 confidence, 以 area proxy (大=高置信)。
    只抑制「同 label」的重疊框 (不同病灶可正常重疊, 如心臟與主動脈)。
    F-04: label 比較 case-insensitive (CURE 對同病灶可能吐 "Cardiomegaly" / "cardiomegaly")。
    回傳按 area 降序去重的 bbox 列表。
    """
    if not bboxes:
        return []

    sorted_bbs = sorted(bboxes, key=lambda b: b.area, reverse=True)
    keep: list[BBox] = []
    suppressed: set[int] = set()

    for i, bb_i in enumerate(sorted_bbs):
        if i in suppressed:
            continue
        keep.append(bb_i)
        # F-04: case-insensitive label 比對 ("Cardiomegaly" vs "cardiomegaly" 同病灶)
        bb_i_label = bb_i.label.lower()
        for j in range(i + 1, len(sorted_bbs)):
            if j in suppressed:
                continue
            # 只對同類病灶做 NMS (跨類重疊有臨床意義, 不抑制)
            if sorted_bbs[j].label.lower() == bb_i_label and _iou(bb_i, sorted_bbs[j]) > iou_threshold:
                suppressed.add(j)

    return keep
