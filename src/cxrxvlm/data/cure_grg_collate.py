"""v2 CURE GRG Collate — MedGemma-4B + CURE LoRA 訓練專用。

對齊 Phase2 smoke 已驗證管線 (results/phase2_smoke.json):
  - prompt = "Generate a grounded report." (CURE 官方)
  - chat template: <start_of_turn>user\\n<start_of_image>...<end_of_turn>\\n<start_of_turn>model\\n
  - 報告格式: "{phrase1} [cx,cy,w,h]. {phrase2} [cx,cy,w,h]. ..." (CURE 風格 cxcywh)
  - normal 圖: report = "No finding."
  - bbox: 從 VinDr xywh normalized 0-1 → cxcywh 2-decimal string

輸入: VinDrGroundedDataset 回傳 {"image": PIL, "findings": [(sentence, bbox_xyxy_norm)], "src":"vindr"}
輸出: 對應 MedGemma processor 的 batch dict (pixel_values, input_ids, attention_mask, labels)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


NORMAL_REPORT = "No finding."
GRG_PROMPT = "Generate a grounded report."  # CURE 官方 GRG trigger

# R22 reward shaping: abnormal 樣本 loss 權重 > normal 樣本
# 防止 model collapse (「永遠答 No finding.」是 loss local minimum)
# 1.0 (abnormal) : 0.5 (normal) = 2:1 梯度比例,迫使模型保留 bbox 生成能力
SAMPLE_WEIGHT_ABNORMAL = 1.0
SAMPLE_WEIGHT_NORMAL = 0.5


def xyxy_to_cxcywh_str(x_min: float, y_min: float, x_max: float, y_max: float) -> str:
    """xyxy normalized 0-1 → CURE 風格 '[cx,cy,w,h]' (2 decimal)."""
    w = max(0.0, x_max - x_min)
    h = max(0.0, y_max - y_min)
    cx = x_min + w / 2
    cy = y_min + h / 2
    return f"[{cx:.2f},{cy:.2f},{w:.2f},{h:.2f}]"


def build_grounded_report(findings: list[tuple[str, list[float]]]) -> str:
    """從 [(phrase, bbox_xyxy_norm), ...] 建 CURE 風格報告。"""
    if not findings:
        return NORMAL_REPORT
    seen: set[tuple[str, str]] = set()
    parts: list[str] = []
    for phrase, bbox in findings:
        bb = xyxy_to_cxcywh_str(*bbox)
        key = (phrase, bb)
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{phrase} {bb}")
    return ". ".join(parts) + "."


class CureGRGCollate:
    """v2 專用 collate: 餵入 VinDrGroundedDataset (或 PadChestGroundedDataset) 的 batch。

    Returns: dict with pixel_values, input_ids, attention_mask, labels
    """

    def __init__(self, processor, max_label_tokens: int = 384):
        """
        Args:
            processor: MedGemma AutoProcessor (含 tokenizer + image_processor)
            max_label_tokens: 報告 token 上限 (含 prompt + bbox 文字)
        """
        self.proc = processor
        self.max_label_tokens = max_label_tokens
        # Cache tokenized prompt (eod token after)
        self._prompt_text = self._build_prompt_text()

    def _build_prompt_text(self) -> str:
        """建 user 端 prompt (含 <start_of_image> placeholder)。"""
        # MedGemma chat template: user 包含 image + text
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": GRG_PROMPT},
                ],
            }
        ]
        return self.proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _format_assistant_response(self, report: str) -> str:
        """建 assistant 回應 (含 end_of_turn)。"""
        return f"{report}<end_of_turn>\n"

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        import torch

        imgs = []
        all_texts = []
        sample_weights = []  # R22: abnormal=1.0, normal=0.5
        for b in batch:
            findings = b.get("findings", [])
            report = build_grounded_report(findings) if findings else NORMAL_REPORT
            full_text = self._prompt_text + self._format_assistant_response(report)
            all_texts.append(full_text)
            imgs.append(b["image"])
            # 樣本權重: abnormal 圖 (findings 非空) 高於 normal 圖
            w = SAMPLE_WEIGHT_ABNORMAL if findings else SAMPLE_WEIGHT_NORMAL
            sample_weights.append(w)

        # batched processor call (gemma3 支援 list[text] + list[images])
        # 預期 4x 加速 vs per-sample 循環
        try:
            out = self.proc(text=all_texts, images=imgs, return_tensors="pt", padding=True)
            input_ids = out["input_ids"]
            attention_mask = out["attention_mask"]
            pixel_values = out["pixel_values"]
        except (TypeError, ValueError) as e:
            # fallback: per-sample (舊路徑, 慢但穩)
            per_sample: list[dict] = []
            for text, img in zip(all_texts, imgs):
                per_sample.append(self.proc(text=text, images=img, return_tensors="pt"))
            max_s = max(o["input_ids"].shape[1] for o in per_sample)
            pad_id = self.proc.tokenizer.pad_token_id
            input_ids = torch.full((len(batch), max_s), pad_id, dtype=torch.long)
            attention_mask = torch.zeros(len(batch), max_s, dtype=torch.long)
            for i, o in enumerate(per_sample):
                L = o["input_ids"].shape[1]
                input_ids[i, :L] = o["input_ids"][0]
                attention_mask[i, :L] = o["attention_mask"][0]
            pixel_values = torch.cat([o["pixel_values"] for o in per_sample], dim=0)

        # Build labels: 對 input_ids copy, mask 掉 prompt 區段
        labels = input_ids.clone()
        for i, text in enumerate(all_texts):
            prompt_ids = self.proc.tokenizer(self._prompt_text, add_special_tokens=False)["input_ids"]
            prompt_len = len(prompt_ids)
            labels[i, :prompt_len] = -100
        labels[attention_mask == 0] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "sample_weight": torch.tensor(sample_weights, dtype=torch.float32),  # R22
        }
