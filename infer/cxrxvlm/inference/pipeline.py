"""CXR 推論管線 — 雙層 Gate-Before-Generate (ADR-005 / R30 production)。

隨地部署版:
- 模型自動從 HuggingFace 下載 (首次跑需 ~10GB VRAM 用量, 後續跑用快取)
- Gate ckpt 路徑可指定 (預設讀 models/gate_model.pt)
- R31 PG/Sampling 為 opt-in 旗標, 預設關閉 (R30 production 等效)

F-XX port from CXRxVLM_Inference:
  F-02: _split_cure_response (multi-mode chat template parser)
  F-03: 收窄 exception (RuntimeError/ValueError/TypeError)
  F-10: CURE load 失敗 state reset
  F-15: torch.load weights_only=True
  F-17: 幻覺偵測 5 條件
  F-21: VRAM peak reset

用法 (CLI):
    python -m infer.run --image chest_xray.jpg --output results/

用法 (Python):
    from infer.cxrxvlm.inference import CXRInferencePipeline
    pipe = CXRInferencePipeline(gate_ckpt="infer/models/gate_model.pt")
    result = pipe.run("chest_xray.jpg", output_dir="results/")
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import torch

from .result import BBox, InferenceResult
from .preprocess import load_image_unicode_safe, cure_preprocess
from .postprocess import parse_grg_output, nms_filter
from .visualize import save_annotated

logger = logging.getLogger(__name__)

# ── Constants (inline, no prompts.py in infer/) ───────────────
RAD_DINO_ID = "microsoft/rad-dino"
DEFAULT_GATE_THRESHOLD = 0.5
CURE_ADAPTER_ID = "pamessina/medgemma-4b-it-cure"
CURE_BASE_ID = "google/medgemma-4b-it"
GRG_PROMPT = "Generate a grounded report."
PG_LOCATE_PROMPT = "Locate the most likely finding in this chest X-ray."
MAX_NEW_TOKENS = 512
MEDICAL_DISCLAIMER = "AI-generated, requires physician review."
NORMAL_REPORT = f"No acute cardiopulmonary findings. [{MEDICAL_DISCLAIMER}]"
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
CURE_SYSTEM_PROMPT = CURE_PROMPTS["high"][0]
_PROMPT_PREFIXES = ("user\n", "Generate a grounded report", "Locate the most likely finding")
_KNOWN_LABELS = (
    "aortic enlargement", "cardiomegaly", "pleural effusion", "pleural thickening",
    "lung opacity", "nodule", "mass", "consolidation", "pulmonary fibrosis",
    "infiltration", "atelectasis", "calcification", "pneumothorax",
    "interstitial lung disease", "clavicle fracture", "rib fracture", "emphysema",
    "edema", "enlarged pulmonary artery", "lung cavity", "lung cyst",
    "mediastinal shift", "other lesion",
)


def _select_cure_prompts(p_abnormal: float) -> tuple[str, str, str]:
    """依 gate p_abnormal 動態選 CURE prompt。"""
    if p_abnormal >= CURE_HIGH_P_THRESHOLD:
        return CURE_PROMPTS["high"][0], CURE_PROMPTS["high"][1], "high"
    if p_abnormal >= 0.0:
        return CURE_PROMPTS["low"][0], CURE_PROMPTS["low"][1], "low"
    return CURE_PROMPTS["norm"][0], CURE_PROMPTS["norm"][1], "norm"


# ── F-02: chat template parser ────────────────────────────────

def _split_cure_response(decoded: str) -> str:
    """F-02: 多模式 chat template parser。"""
    parts = decoded.split("model\n")
    if len(parts) > 1:
        last = parts[-1].strip()
        if last and not any(last.startswith(p) for p in _PROMPT_PREFIXES):
            return last
    for marker in ("<|model|>", "<start_of_turn>model\n", "<start_of_turn>model"):
        if marker in decoded:
            last = decoded.split(marker)[-1].strip()
            if last and not any(last.startswith(p) for p in _PROMPT_PREFIXES):
                return last
    if any(p in decoded for p in _PROMPT_PREFIXES):
        for p in _PROMPT_PREFIXES:
            if p in decoded:
                tail = decoded.split(p)[-1]
                cleaned = tail.lstrip("\n ").strip()
                if cleaned:
                    return cleaned
        return ""
    return decoded.strip()


def _label_is_known(label: str) -> bool:
    """F-17: 判斷 CURE bbox label 是否在已知 22 個 VinDr 類別中。"""
    low = label.lower()
    return any(known in low for known in _KNOWN_LABELS)


class CXRInferencePipeline:
    """雙層推論管線: gate → CURE GRG → parse → NMS → visualize。"""

    def __init__(
        self,
        gate_ckpt: str | Path,
        cure_adapter_id: str = CURE_ADAPTER_ID,
        cure_base_id: str = CURE_BASE_ID,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        device: str | None = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
        load_cure_in_4bit: bool = True,
        enable_pg_fallback: bool = False,
        enable_sampling_fallback: bool = False,
        seed: int = 42,
    ):
        self.gate_ckpt = str(gate_ckpt)
        self.cure_adapter_id = cure_adapter_id
        self.cure_base_id = cure_base_id
        self.gate_threshold = gate_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.load_cure_in_4bit = load_cure_in_4bit
        self.enable_pg_fallback = enable_pg_fallback
        self.enable_sampling_fallback = enable_sampling_fallback
        self.seed = seed

        from cxrxvlm.utils import set_seed
        set_seed(seed)

        self._gate_encoder = None
        self._gate_linear = None
        self._gate_processor = None
        self._cure_model = None
        self._cure_processor = None

    def _load_gate(self) -> None:
        """F-15: weights_only=True; F-09: threshold warning。"""
        from transformers import AutoImageProcessor, AutoModel

        logger.info("[gate] loading Rad-DINO + linear probe ...")
        self._gate_processor = AutoImageProcessor.from_pretrained(RAD_DINO_ID)
        self._gate_encoder = AutoModel.from_pretrained(RAD_DINO_ID).to(self.device).eval()
        for p in self._gate_encoder.parameters():
            p.requires_grad = False

        ckpt = torch.load(self.gate_ckpt, map_location=self.device, weights_only=True)
        weight, bias = self._extract_linear_params(ckpt)
        self._gate_linear = torch.nn.Linear(
            weight.shape[1], weight.shape[0], bias=bias is not None
        ).to(self.device)
        with torch.no_grad():
            self._gate_linear.weight.copy_(weight)
            if bias is not None:
                self._gate_linear.bias.copy_(bias)
        self._gate_linear.eval()
        if isinstance(ckpt, dict) and "threshold" in ckpt:
            self.gate_threshold = float(ckpt["threshold"])
            logger.info("[gate] threshold from ckpt: %.4f", self.gate_threshold)
        else:
            logger.warning(
                "[gate] ckpt 缺 'threshold' key, 使用 __init__ 預設值 %.4f",
                self.gate_threshold,
            )
        logger.info("[gate] loaded | threshold=%.4f", self.gate_threshold)

    @staticmethod
    def _extract_linear_params(ckpt) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not isinstance(ckpt, dict):
            raise ValueError(f"Unknown gate ckpt type: {type(ckpt)}")
        for wk, bk in (("weight", "bias"), ("linear.weight", "linear.bias"),
                       ("head.weight", "head.bias")):
            if wk in ckpt:
                return ckpt[wk], ckpt.get(bk)
        if "coef" in ckpt:
            w = torch.as_tensor(ckpt["coef"], dtype=torch.float32)
            b = ckpt.get("intercept")
            return w, (torch.as_tensor(b, dtype=torch.float32) if b is not None else None)
        raise ValueError(f"Unknown gate ckpt keys: {list(ckpt.keys())}")

    @torch.no_grad()
    def _gate_predict(self, image) -> tuple[bool, float]:
        """F-XX: masked mean pooling (對齊 ckpt 訓練)。"""
        if self._gate_encoder is None:
            self._load_gate()
        inputs = self._gate_processor(images=image, return_tensors="pt").to(self.device)
        out = self._gate_encoder(**inputs)
        hidden = out.last_hidden_state
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            feat = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            feat = hidden.mean(dim=1)
        logit = self._gate_linear(feat.float())
        p_abnormal = torch.sigmoid(logit).item()
        return p_abnormal >= self.gate_threshold, p_abnormal

    def _load_cure(self) -> None:
        """F-10: load 失敗 reset; F-21: VRAM peak reset。"""
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )
        from peft import PeftModel

        logger.info("[cure] loading %s + %s ...", self.cure_base_id, self.cure_adapter_id)
        t0 = time.time()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        quant_config = None
        if self.load_cure_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_storage=torch.bfloat16,
            )

        try:
            base = AutoModelForImageTextToText.from_pretrained(
                self.cure_base_id,
                quantization_config=quant_config,
                dtype=torch.bfloat16,
                device_map="auto" if self.device == "cuda" else None,
            )
            self._cure_model = PeftModel.from_pretrained(base, self.cure_adapter_id)
            self._cure_model.eval()
            self._cure_processor = AutoProcessor.from_pretrained(self.cure_base_id)
            self._cure_processor.tokenizer.padding_side = "left"
        except Exception as e:
            logger.error("[cure] load failed: %s: %s", type(e).__name__, e)
            self._cure_model = None
            self._cure_processor = None
            raise

        if torch.cuda.is_available():
            vram = torch.cuda.max_memory_allocated() / 1e9
            logger.info("[cure] loaded in %.1fs | VRAM peak %.2fGB", time.time() - t0, vram)
        else:
            logger.info("[cure] loaded in %.1fs (CPU)", time.time() - t0)

    @torch.no_grad()
    def _cure_generate(self, cure_image, prompt: str = GRG_PROMPT) -> str:
        """F-02: _split_cure_response + system prompt。"""
        if self._cure_model is None:
            self._load_cure()

        messages = []
        if CURE_SYSTEM_PROMPT:
            messages.append({"role": "system", "content": CURE_SYSTEM_PROMPT})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": cure_image},
                {"type": "text", "text": prompt},
            ],
        })
        inputs = self._cure_processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        ).to(self._cure_model.device)

        gen = self._cure_model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        decoded = self._cure_processor.decode(gen[0], skip_special_tokens=True)
        return _split_cure_response(decoded)

    def _maybe_pg_fallback(self, cure_image, raw_text, bboxes, is_abnormal, meta):
        if not (self.enable_pg_fallback and len(bboxes) == 0 and is_abnormal):
            return bboxes, meta
        NEG = ["no significant", "no acute", "no relevant", "no other", "no definite"]
        if not any(pat in raw_text.lower() for pat in NEG):
            return bboxes, meta
        meta["hallucination_risk"] = "abnormal_no_bbox"
        meta["pg_fallback_attempted"] = True
        try:
            pg_text = self._cure_generate(cure_image, prompt=PG_LOCATE_PROMPT)
            meta["pg_raw_text"] = pg_text
            pg_report, pg_bboxes_raw = parse_grg_output(pg_text)
            pg_bboxes = nms_filter(pg_bboxes_raw, iou_threshold=0.5)
            meta["pg_n_bboxes"] = len(pg_bboxes)
            if len(pg_bboxes) > 0:
                meta["hallucination_risk"] = "abnormal_no_bbox_rescued_by_pg"
                return pg_bboxes, meta
        except (RuntimeError, ValueError, TypeError) as e:
            logger.exception("[pg_fallback] %s: %s", type(e).__name__, e)
            meta["pg_fallback_error"] = f"{type(e).__name__}: {e}"
        return bboxes, meta

    def _maybe_sampling_fallback(self, cure_image, bboxes, is_abnormal, meta):
        if not (self.enable_sampling_fallback and len(bboxes) == 0 and is_abnormal):
            return bboxes, meta
        from .postprocess import _iou

        meta["sampling_fallback_attempted"] = True
        try:
            all_bboxes = []
            for _ in range(3):
                from cxrxvlm.utils import set_seed
                set_seed(self.seed)
                sampling_messages = []
                if CURE_SYSTEM_PROMPT:
                    sampling_messages.append({"role": "system", "content": CURE_SYSTEM_PROMPT})
                sampling_messages.append({
                    "role": "user",
                    "content": [
                        {"type": "image", "image": cure_image},
                        {"type": "text", "text": GRG_PROMPT},
                    ],
                })
                inputs = self._cure_processor.apply_chat_template(
                    sampling_messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                ).to(self._cure_model.device)
                gen = self._cure_model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens,
                    do_sample=True, temperature=0.7, top_p=0.9,
                )
                decoded = self._cure_processor.decode(gen[0], skip_special_tokens=True)
                _, sample_bboxes = parse_grg_output(_split_cure_response(decoded))
                all_bboxes.extend(nms_filter(sample_bboxes, iou_threshold=0.5))
            kept = [
                b1 for i, b1 in enumerate(all_bboxes)
                if any(i != j and _iou(b1, b2) > 0.3 for j, b2 in enumerate(all_bboxes))
            ]
            kept = nms_filter(kept, iou_threshold=0.5)
            meta["sampling_n_bboxes"] = len(kept)
            if kept:
                meta["hallucination_risk"] = "abnormal_no_bbox_rescued_by_sampling"
                return kept, meta
        except (RuntimeError, ValueError, TypeError) as e:
            logger.exception("[sampling_fallback] %s: %s", type(e).__name__, e)
            meta["sampling_fallback_error"] = f"{type(e).__name__}: {e}"
        return bboxes, meta

    def _assess_hallucination_risk(self, bboxes, raw_text, p_abnormal, is_abnormal, meta):
        """F-17: 擴大 manual_review 觸發條件。"""
        if not is_abnormal:
            return meta
        risks = []
        if len(bboxes) == 0:
            risks.append("abnormal_no_bbox")
        if not raw_text or not raw_text.strip():
            risks.append("empty_cure_output")
        if bboxes and not any(_label_is_known(b.label) for b in bboxes):
            risks.append("unknown_bbox_label")
        if abs(p_abnormal - self.gate_threshold) <= 0.1:
            risks.append("borderline_gate_p")
        if risks:
            meta.setdefault("hallucination_risk", risks[0])
            if len(risks) > 1:
                meta["hallucination_risks_all"] = risks
            meta.setdefault("recommendation", "manual_review")
            meta.setdefault("n_risks", len(risks))
        return meta

    def run(
        self,
        image_path: str | Path,
        output_dir: str | Path | None = None,
    ) -> InferenceResult:
        image_path = Path(image_path)
        orig_image = load_image_unicode_safe(image_path)
        orig_w, orig_h = orig_image.size
        t0 = time.time()

        meta: dict = {
            "image_path": str(image_path),
            "image_size": [orig_w, orig_h],
        }

        is_abnormal, p_abnormal = self._gate_predict(orig_image)
        meta["gate_p_abnormal"] = round(p_abnormal, 4)
        meta["gate_threshold"] = round(self.gate_threshold, 4)
        meta["gate_ms"] = round((time.time() - t0) * 1000, 1)

        if not is_abnormal:
            meta["total_ms"] = meta["gate_ms"]
            return InferenceResult(
                report_text=NORMAL_REPORT,
                bboxes=[],
                annotated_image_path=None,
                is_normal=True,
                meta=meta,
            )

        t1 = time.time()
        cure_image = cure_preprocess(orig_image)
        dynamic_sys, dynamic_user, prompt_level = _select_cure_prompts(p_abnormal)
        logger.info("[cure] prompt level=%s (gate p=%.4f)", prompt_level, p_abnormal)
        meta["cure_prompt_level"] = prompt_level

        import infer.cxrxvlm.inference.pipeline as _self_mod
        _saved_sys = _self_mod.CURE_SYSTEM_PROMPT
        _self_mod.CURE_SYSTEM_PROMPT = dynamic_sys
        raw_text = None
        try:
            try:
                raw_text = self._cure_generate(cure_image, prompt=dynamic_user)
            except (RuntimeError, ValueError, TypeError) as e:
                logger.exception("[cure_generate] failed: %s: %s", type(e).__name__, e)
                meta["cure_generation_error"] = f"{type(e).__name__}: {e}"
                meta["hallucination_risk"] = "cure_generation_failed"
                meta["recommendation"] = "manual_review"
                meta["cure_ms"] = round((time.time() - t1) * 1000, 1)
                meta["total_ms"] = round((time.time() - t0) * 1000, 1)
                return InferenceResult(
                    report_text=NORMAL_REPORT,
                    bboxes=[],
                    annotated_image_path=None,
                    is_normal=False,
                    meta=meta,
                )
        finally:
            _self_mod.CURE_SYSTEM_PROMPT = _saved_sys
        meta["cure_ms"] = round((time.time() - t1) * 1000, 1)
        meta["cure_raw_text"] = raw_text

        report_text, raw_bboxes = parse_grg_output(raw_text)
        bboxes = nms_filter(raw_bboxes, iou_threshold=0.5)
        meta["n_bboxes_raw"] = len(raw_bboxes)
        meta["n_bboxes_filtered"] = len(bboxes)

        if len(bboxes) == 0:
            bboxes, meta = self._maybe_pg_fallback(cure_image, raw_text, bboxes, is_abnormal, meta)
        if len(bboxes) == 0:
            bboxes, meta = self._maybe_sampling_fallback(cure_image, bboxes, is_abnormal, meta)

        meta = self._assess_hallucination_risk(bboxes, raw_text, p_abnormal, is_abnormal, meta)

        annotated_path = None
        if output_dir and bboxes:
            out = Path(output_dir) / f"{image_path.stem}_annotated.png"
            annotated_path = str(save_annotated(orig_image, bboxes, out))
            meta["annotated_path"] = annotated_path

        meta["total_ms"] = round((time.time() - t0) * 1000, 1)

        return InferenceResult(
            report_text=report_text or NORMAL_REPORT,
            bboxes=bboxes,
            annotated_image_path=annotated_path,
            is_normal=False,
            meta=meta,
        )
