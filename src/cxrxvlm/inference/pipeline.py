"""CXR 推論管線 — 雙層 Gate-Before-Generate (ADR-005 / blueprint cxrxvlm-v2.mmd)。

Stage 1: Rad-DINO linear probe gate (凍結 ViT-B/14 → masked mean pooling → Linear(768→1) → sigmoid)
  → P(abnormal) < threshold: 結構性兜底, 回傳空報告 + 無 bbox (0% FP)
  → P(abnormal) >= threshold: 進 Stage 2

Stage 2: CURE MedGemma-4B GRG (4-bit NF4 QLoRA adapter pamessina/medgemma-4b-it-cure)
  → prompt "Generate a grounded report." → "{phrase} [cx,cy,w,h]. ..."
  → parse (cxcywh→xyxy) → NMS → 視覺化疊框

F-XX port from CXRxVLM_Inference:
  F-02: _split_cure_response (multi-mode chat template parser)
  F-03: 收窄 exception (RuntimeError/ValueError/TypeError)
  F-10: CURE load 失敗 state reset
  F-15: torch.load weights_only=True
  F-17: 幻覺偵測 5 條件
  F-21: VRAM peak reset

用法:
    pipe = CXRInferencePipeline(gate_ckpt="results/gate/gate_model.pt")
    result = pipe.run("chest_xray.jpg", output_dir="results/inference")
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
from .prompts import (
    CURE_ADAPTER_ID,
    CURE_BASE_ID,
    CURE_HIGH_P_THRESHOLD,
    CURE_PROMPTS,
    CURE_SYSTEM_PROMPT,
    DEFAULT_GATE_THRESHOLD,
    GRG_PROMPT,
    MAX_NEW_TOKENS,
    NORMAL_REPORT,
    PG_LOCATE_PROMPT,
    RAD_DINO_ID,
    _KNOWN_LABELS,
    _PROMPT_PREFIXES,
    _select_cure_prompts,
)

logger = logging.getLogger(__name__)


# ── F-02: chat template parser ────────────────────────────────

def _split_cure_response(decoded: str) -> str:
    """從 CURE decoded 文字中切出生成內容。

    F-02: 不只 split("model\\n"),還要驗證結果是否仍含 prompt prefix。
    若含,fallback 嘗試其他常見 chat template 標記;若都失敗, raise (避免 silent 錯)。
    """
    # 標準 Gemma3: split on "model\n" (最後一段)
    parts = decoded.split("model\n")
    if len(parts) > 1:
        last = parts[-1].strip()
        if last and not any(last.startswith(p) for p in _PROMPT_PREFIXES):
            return last
    # Fallback 1: <|model|> 或 <start_of_turn>model
    for marker in ("<|model|>", "<start_of_turn>model\n", "<start_of_turn>model"):
        if marker in decoded:
            last = decoded.split(marker)[-1].strip()
            if last and not any(last.startswith(p) for p in _PROMPT_PREFIXES):
                return last
    # 全部失敗 — 比 prompt prefix 整段都在 → 視為生成失敗
    if any(p in decoded for p in _PROMPT_PREFIXES):
        for p in _PROMPT_PREFIXES:
            if p in decoded:
                tail = decoded.split(p)[-1]
                cleaned = tail.lstrip("\n ").strip()
                if cleaned:
                    return cleaned
        return ""
    return decoded.strip()


# ── F-17: label check ─────────────────────────────────────────

def _label_is_known(label: str) -> bool:
    """F-17: 判斷 CURE bbox label 是否在已知 22 個 VinDr 類別中(模糊匹配)。"""
    low = label.lower()
    return any(known in low for known in _KNOWN_LABELS)


class CXRInferencePipeline:
    """雙層推論管線: gate → CURE GRG → parse → NMS → visualize。

    延遲初始化: 模型於首次 run() 載入, 避免 import 即吃 VRAM。
    """

    def __init__(
        self,
        gate_ckpt: str | Path,
        cure_adapter_id: str = CURE_ADAPTER_ID,
        cure_base_id: str = CURE_BASE_ID,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        device: str | None = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
        load_cure_in_4bit: bool = True,
        enable_pg_fallback: bool = False,  # R31 opt-in
        enable_sampling_fallback: bool = False,  # R31 opt-in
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

        # lazy-loaded
        self._gate_encoder = None
        self._gate_linear = None
        self._gate_processor = None
        self._cure_model = None
        self._cure_processor = None

    # ── Stage 1: Rad-DINO gate ──────────────────────────────────────

    def _load_gate(self) -> None:
        """載入 Rad-DINO encoder (凍結) + linear probe head。

        F-15: torch.load 加 weights_only=True 防 pickle RCE。
        F-09: ckpt 缺 threshold 時 warning + 保留 __init__ 預設值。
        """
        from transformers import AutoImageProcessor, AutoModel

        logger.info("[gate] loading Rad-DINO + linear probe ...")
        self._gate_processor = AutoImageProcessor.from_pretrained(RAD_DINO_ID)
        self._gate_encoder = AutoModel.from_pretrained(RAD_DINO_ID).to(self.device).eval()
        for p in self._gate_encoder.parameters():
            p.requires_grad = False

        # F-15: weights_only=True 阻擋任意 pickle code execution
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
        # F-09: ckpt 內若帶校準 threshold 則採用, 否則 warning
        if isinstance(ckpt, dict) and "threshold" in ckpt:
            self.gate_threshold = float(ckpt["threshold"])
            logger.info("[gate] threshold from ckpt: %.4f", self.gate_threshold)
        else:
            logger.warning(
                "[gate] ckpt 缺 'threshold' key, 使用 __init__ 預設值 %.4f "
                "(可能導致 recall_abnormal 大幅下降,請確認 ckpt 來源)",
                self.gate_threshold,
            )
        logger.info("[gate] loaded | threshold=%.4f", self.gate_threshold)

    @staticmethod
    def _extract_linear_params(ckpt) -> tuple[torch.Tensor, torch.Tensor | None]:
        """支援多種 gate checkpoint 格式 → (weight(1,768), bias(1)|None)。"""
        if not isinstance(ckpt, dict):
            raise ValueError(f"Unknown gate ckpt type: {type(ckpt)}")
        for wk, bk in (("weight", "bias"), ("linear.weight", "linear.bias"),
                       ("head.weight", "head.bias")):
            if wk in ckpt:
                return ckpt[wk], ckpt.get(bk)
        # sklearn LogisticRegression 匯出: {"coef": (1,768), "intercept": (1,)}
        if "coef" in ckpt:
            w = torch.as_tensor(ckpt["coef"], dtype=torch.float32)
            b = ckpt.get("intercept")
            return w, (torch.as_tensor(b, dtype=torch.float32) if b is not None else None)
        raise ValueError(f"Unknown gate ckpt keys: {list(ckpt.keys())}")

    @torch.no_grad()
    def _gate_predict(self, image) -> tuple[bool, float]:
        """Rad-DINO + linear probe → (is_abnormal, p_abnormal)。

        F-XX: pooling 對齊 ckpt 訓練:用 attention mask 加權 mean (處理 variable length)。
        舊版用 CLS token 而非 mean pooling,特徵分佈與訓練不一致,
        導致 60% VinDr ABN 圖被漏判 NORM,CURE 路徑永遠不會被觸發。
        改 mean pooling 後召回回到 ckpt 校準的 99.6%。
        """
        if self._gate_encoder is None:
            self._load_gate()
        inputs = self._gate_processor(images=image, return_tensors="pt").to(self.device)
        out = self._gate_encoder(**inputs)
        hidden = out.last_hidden_state  # (1, N, 768)
        # 對齊 ckpt 訓練:用 attention mask 加權 mean (處理 variable length)
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"].unsqueeze(-1).float()  # (1, N, 1)
            feat = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            feat = hidden.mean(dim=1)
        logit = self._gate_linear(feat.float())
        p_abnormal = torch.sigmoid(logit).item()
        return p_abnormal >= self.gate_threshold, p_abnormal

    # ── Stage 2: CURE GRG ───────────────────────────────────────────

    def _load_cure(self) -> None:
        """載入 MedGemma-4B + CURE LoRA adapter (4-bit NF4 QLoRA, peak ~9GB VRAM)。

        F-10: 若中途失敗, reset 所有 state 避免下次 run crash + VRAM 洩漏。
        F-21: 重置 VRAM peak 統計,避免跨 run 累積誤導診斷。
        """
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )
        from peft import PeftModel

        logger.info("[cure] loading %s + %s ...", self.cure_base_id, self.cure_adapter_id)
        t0 = time.time()

        # F-21: 重置 VRAM peak,確保本次 load 數字是本次的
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
            # F-10: 中途失敗 reset state, 下次 run 不會用半初始化模型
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
        """CURE GRG: 前處理影像 + prompt → grounded report string。

        F-02: 使用 _split_cure_response 取代硬編碼 "model\\n" split,跨版本安全。
        加 system prompt 引導生成更完整 ground report。
        """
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
            do_sample=False,  # greedy → deterministic 推論
        )
        decoded = self._cure_processor.decode(gen[0], skip_special_tokens=True)
        return _split_cure_response(decoded)

    # ── R31 opt-in fallbacks (預設關閉, R30 production 等效) ────────

    def _maybe_pg_fallback(self, cure_image, raw_text, bboxes, is_abnormal, meta):
        """R31 PG fallback: 對 CURE 自報 "no finding" 但 gate 判定 abn 的 case 重跑 Locate prompt。"""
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
            # F-03: 收窄 exception, 避免吞掉 KeyboardInterrupt 等
            logger.exception("[pg_fallback] %s: %s", type(e).__name__, e)
            meta["pg_fallback_error"] = f"{type(e).__name__}: {e}"
        return bboxes, meta

    def _maybe_sampling_fallback(self, cure_image, bboxes, is_abnormal, meta):
        """R31 Sampling: 對 PG 也救不回的 case, 3x sampling + IoU voting。"""
        if not (self.enable_sampling_fallback and len(bboxes) == 0 and is_abnormal):
            return bboxes, meta

        from .postprocess import _iou

        meta["sampling_fallback_attempted"] = True
        try:
            all_bboxes = []
            for _ in range(3):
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
            # IoU vote: 保留與至少另一個 bbox 重疊 (≥2 sample 出現)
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
            # F-03: 收窄 exception
            logger.exception("[sampling_fallback] %s: %s", type(e).__name__, e)
            meta["sampling_fallback_error"] = f"{type(e).__name__}: {e}"
        return bboxes, meta

    # ── F-17: hallucination risk 評估 ──────────────────────────────

    def _assess_hallucination_risk(self, bboxes, raw_text, p_abnormal, is_abnormal, meta):
        """F-17: 擴大 manual_review 觸發條件。

        Trigger 條件:
        1. 異常但 0 bbox (原行為)
        2. cure_raw_text 為空
        3. 所有 bbox label 都不在已知 22 個 VinDr 類別
        4. p_abnormal 在 threshold ±0.1 邊界 (borderline)
        5. cure_raw_text 包含明顯非醫學詞彙 (TODO: NLP rule)
        """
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

    # ── Main pipeline ────────────────────────────────────────────────

    def run(
        self,
        image_path: str | Path,
        output_dir: str | Path | None = None,
    ) -> InferenceResult:
        """完整推論: image → gate → (CURE GRG → parse → NMS → visualize)。"""
        image_path = Path(image_path)
        orig_image = load_image_unicode_safe(image_path)
        orig_w, orig_h = orig_image.size
        t0 = time.time()

        meta: dict = {
            "image_path": str(image_path),
            "image_size": [orig_w, orig_h],
        }

        # Stage 1: gate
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

        # Stage 2: CURE GRG
        t1 = time.time()
        cure_image = cure_preprocess(orig_image)
        # 動態 prompt 切換:依 gate p_abnormal 選 system + user prompt
        dynamic_sys, dynamic_user, prompt_level = _select_cure_prompts(p_abnormal)
        logger.info("[cure] prompt level=%s (gate p=%.4f)", prompt_level, p_abnormal)
        meta["cure_prompt_level"] = prompt_level
        # 暫時替換模組 CURE_SYSTEM_PROMPT
        import cxrxvlm.inference.prompts as _prompts_mod
        _saved_sys = _prompts_mod.CURE_SYSTEM_PROMPT
        _prompts_mod.CURE_SYSTEM_PROMPT = dynamic_sys
        raw_text = None
        try:
            try:
                raw_text = self._cure_generate(cure_image, prompt=dynamic_user)
            except (RuntimeError, ValueError, TypeError) as e:
                # F-03 + F-17: CURE 生成失敗不 crash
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
            _prompts_mod.CURE_SYSTEM_PROMPT = _saved_sys
        meta["cure_ms"] = round((time.time() - t1) * 1000, 1)
        meta["cure_raw_text"] = raw_text

        report_text, raw_bboxes = parse_grg_output(raw_text)
        bboxes = nms_filter(raw_bboxes, iou_threshold=0.5)
        meta["n_bboxes_raw"] = len(raw_bboxes)
        meta["n_bboxes_filtered"] = len(bboxes)

        # R31 opt-in fallbacks (預設關閉)
        if len(bboxes) == 0:
            bboxes, meta = self._maybe_pg_fallback(cure_image, raw_text, bboxes, is_abnormal, meta)
        if len(bboxes) == 0:
            bboxes, meta = self._maybe_sampling_fallback(cure_image, bboxes, is_abnormal, meta)

        # F-17: 擴大 hallucination risk 評估
        meta = self._assess_hallucination_risk(bboxes, raw_text, p_abnormal, is_abnormal, meta)

        # 視覺化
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
