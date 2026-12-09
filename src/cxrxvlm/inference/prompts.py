"""CXRxVLM prompts — 集中常數 + 動態 prompt 切換。

從 CXRxVLM_Inference/config.py port F-XX fixes:
- 動態 prompt 切換 (依 gate p_abnormal)
- Medical disclaimer
- NORMAL_REPORT 常數
"""
from __future__ import annotations

# ── Gate threshold ────────────────────────────────────────────
RAD_DINO_ID = "microsoft/rad-dino"
DEFAULT_GATE_THRESHOLD = 0.5

# ── CURE / MedGemma ──────────────────────────────────────────
CURE_ADAPTER_ID = "pamessina/medgemma-4b-it-cure"
CURE_BASE_ID = "google/medgemma-4b-it"
GRG_PROMPT = "Generate a grounded report."
PG_LOCATE_PROMPT = "Locate the most likely finding in this chest X-ray."
MAX_NEW_TOKENS = 512

# ── Dynamic prompt switching ──────────────────────────────────
CURE_HIGH_P_THRESHOLD = 0.7
CURE_PROMPTS = {
    "high": (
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
        "You are a senior radiologist with very low threshold for reporting findings. "
        "For every visible or suspected abnormal finding, provide phrase + [cx, cy, w, h] in [0,1].",
        "Generate a grounded report. Be exhaustive.",
    ),
    "norm": (
        "You are a radiologist. No acute findings expected.",
        "Generate a grounded report.",
    ),
}

# 預設 system prompt (供舊呼叫相容)
CURE_SYSTEM_PROMPT = CURE_PROMPTS["high"][0]

# ── Medical disclaimer (F-16: clinical safety) ────────────────
MEDICAL_DISCLAIMER = "AI-generated, requires physician review."
NORMAL_REPORT = f"No acute cardiopulmonary findings. [{MEDICAL_DISCLAIMER}]"

# ── F-02: chat template 偵測用 ────────────────────────────────
_PROMPT_PREFIXES = ("user\n", "Generate a grounded report", "Locate the most likely finding")

# ── F-17: known labels for hallucination detection ────────────
_KNOWN_LABELS = (
    "aortic enlargement", "cardiomegaly", "pleural effusion", "pleural thickening",
    "lung opacity", "nodule", "mass", "consolidation", "pulmonary fibrosis",
    "infiltration", "atelectasis", "calcification", "pneumothorax",
    "interstitial lung disease", "clavicle fracture", "rib fracture", "emphysema",
    "edema", "enlarged pulmonary artery", "lung cavity", "lung cyst",
    "mediastinal shift", "other lesion",
)


def _select_cure_prompts(p_abnormal: float) -> tuple[str, str, str]:
    """依 gate p_abnormal 動態選 CURE prompt。

    - p >= CURE_HIGH_P_THRESHOLD (0.7) → "high" (ZH-TW system + "be exhaustive")
    - threshold <= p < HIGH            → "low" (EN sensitive system + "be exhaustive")
    - p < threshold                    → "norm" fallback

    回傳 (system_prompt, user_prompt, level) 給呼叫端 log 用。
    """
    if p_abnormal >= CURE_HIGH_P_THRESHOLD:
        return CURE_PROMPTS["high"][0], CURE_PROMPTS["high"][1], "high"
    if p_abnormal >= DEFAULT_GATE_THRESHOLD:
        return CURE_PROMPTS["low"][0], CURE_PROMPTS["low"][1], "low"
    return CURE_PROMPTS["norm"][0], CURE_PROMPTS["norm"][1], "norm"
