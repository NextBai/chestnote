"""CXRxVLM v2 inference 集中常數 — 臨床校準與魔術數字統一管理。

R30 production 鎖定值。任何調整需重跑 VinDr-CXR 校準 (見 R34 論文)。
"""
from __future__ import annotations

# ── Gate (Rad-DINO linear probe) ──────────────────────────────
RAD_DINO_ID = "microsoft/rad-dino"
# 預設值,實際從 ckpt["threshold"] 覆寫;若 ckpt 缺此 key 則保留此值
# (F-09: models/threshold.json 是 dead file, 不要讀它; 若需校準值需重訓 gate 並把
#  新 threshold 寫入 ckpt 或用 --gate_threshold CLI arg [TODO])
DEFAULT_GATE_THRESHOLD = 0.5
TARGET_RECALL_ABNORMAL = 0.995  # 校準目標

# ── CURE (MedGemma-4B + LoRA) ─────────────────────────────────
CURE_ADAPTER_ID = "pamessina/medgemma-4b-it-cure"
CURE_BASE_ID = "google/medgemma-4b-it"
GRG_PROMPT = "Generate a grounded report."  # 預設 user prompt(動態切換會覆寫)
PG_LOCATE_PROMPT = "Locate the most likely finding in this chest X-ray."

# CURE 動態 prompt 切換:依 gate p_abnormal 選 system + user prompt
# - 強 ABN (p >= HIGH):ZH-TW system + "be exhaustive" — 經測試 14 bbox/2 強圖,框最豐富
# - 中弱 ABN (LOW <= p < HIGH):EN sensitive system + "be exhaustive" — 經測試 1 中 1 弱,跨等級均勻
# - NORM:不會走到 CURE(前置 gate 已 short-circuit),這條保留以防呼叫
CURE_HIGH_P_THRESHOLD = 0.7
CURE_PROMPTS = {
    "high": (
        # system:ZH-TW 引導完整結構 + 多 finding
        "你是一位資深放射科醫師,正在撰寫一份結構化、附定位框的胸部 X 光報告。"
        "對於每個可見的異常或值得注意的發現,請提供簡潔的短語,並在後面加上 "
        "標準化定位框 [cx, cy, w, h] (數值範圍 [0,1])。"
        "請從肺部、心臟、縱膈腔、骨骼的整體評估開始,"
        "再依臨床重要性順序描述每個局部發現。"
        "若某區域正常,你可以明確指出。"
        "請勿遺漏細微的混濁、鈣化點或骨骼變異。請保持詳盡但精準。",
        "Generate a grounded report. Be exhaustive.",
    ),
    "low": (
        # system:EN sensitive 低門檻
        "You are a senior radiologist with very low threshold for reporting findings. "
        "For every visible or suspected abnormal finding, provide phrase + [cx, cy, w, h] in [0,1].",
        "Generate a grounded report. Be exhaustive.",
    ),
    "norm": (
        # gate 已 short-circuit,留 fallback
        "You are a radiologist. No acute findings expected.",
        "Generate a grounded report.",
    ),
}

# 預設 system prompt(給 CURE_SYSTEM_PROMPT 相容舊呼叫)— 動態切換時由 CURE_PROMPTS 覆蓋
CURE_SYSTEM_PROMPT = CURE_PROMPTS["high"][0]
MAX_NEW_TOKENS = 512

# 4-bit QLoRA NF4
BNB_4BIT_DOUBLE_QUANT = True
BNB_4BIT_QUANT_TYPE = "nf4"
BNB_4BIT_COMPUTE_DTYPE = "bfloat16"
BNB_4BIT_QUANT_STORAGE = "bfloat16"

# ── 影像前處理 (對齊 CURE training pil_with_augmentations) ────
CURE_IMAGE_SIZE = 448
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# ── 影像後處理 (bbox 解析) ────────────────────────────────────
# 最小 bbox 尺寸 (過小無臨床意義 / 多為解析雜訊)
MIN_BBOX_EDGE = 0.005   # 0.5% 圖邊
MIN_BBOX_AREA = 0.0001  # 0.01% 圖面積
# NMS IoU 閾值 — 醫學影像常用 0.3-0.5, 太高會合併相鄰病灶
NMS_IOU_THRESHOLD = 0.5
# Sampling fallback 的 IoU 投票閾值
SAMPLING_IOU_VOTE_THRESHOLD = 0.3

# ── Sampling fallback (R31 opt-in) ────────────────────────────
SAMPLING_N_SAMPLES = 3
SAMPLING_TEMPERATURE = 0.7
SAMPLING_TOP_P = 0.9

# ── 隨機種子 ──────────────────────────────────────────────────
DEFAULT_SEED = 42

# ── Medical disclaimer (F-16: clinical safety) ────────────────
MEDICAL_DISCLAIMER = "AI-generated, requires physician review."
NORMAL_REPORT = f"No acute cardiopulmonary findings. [{MEDICAL_DISCLAIMER}]"
