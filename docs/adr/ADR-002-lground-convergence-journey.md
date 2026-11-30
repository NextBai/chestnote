# ADR-002 — L_ground 收斂困境與架構決策歷程

- **Date**: 2026-07-18
- **Status**: Superseded by ADR-003（L_ground 7 層死結未解, 改採 token bbox 端到端生成繞過）
- **Task Level**: L3（架構級）
- **Related ADR**: [ADR-001](ADR-001-grounded-cxr-vlm-architecture.md)
- **Related Blueprint**: 原 v1 藍圖 `grounded-cxr-vlm.mmd` 已隨路線移除；現存藍圖見 [docs/blueprints/cxrxvlm-v2.mmd](../blueprints/cxrxvlm-v2.mmd)
- **Superseded By**: [ADR-003](./ADR-003-token-bbox-generation.md)

## Context（背景與動機）

ADR-001 的核心創新點 2「監督式 cross-attention grounding loss L_ground」在實作過程中遭遇連續 6 層收斂困境。本 ADR 記錄從「完全卡死」到「找到地基根因」的完整決策歷程, 作為方法論反思與後續改進依據。

## 決策歷程（6 層根因）

### 第 1 層: causal mask（2026/07/17, 已修復）

**症狀**: L_ground = 1.0000 恆定（dice=0）。
**根因**: LLaMA causal self-attention, 序列 `[cond, vis, text]` 下 cond 位置 < vis, cond 無法 attend vis → cond_attn 全 0。
**決策**: 序列重排 `[vis, cond, text]`。
**結果**: L_ground 1.0000 → 0.9986。

### 第 2 層: self-attention 稀釋（2026/07/17, 已修復）

**症狀**: L_ground 0.9984~0.9988 21 steps 紋絲不動。
**根因**: LLaMA decoder-only 無獨立 cross-attention, cond→vis 被 1392 tokens 稀釋, 32 層 entropy 恆 ln(1369)=7.22 平坦。2D PE + SpatialPrior 無效。
**決策**: 獨立 CrossAttnGrounding 模組（cond 只 attend vis, 分母僅 N_vis）+ LLM 回 sdpa。
**結果**: VRAM 25.64→10.48GB, 8 steps L_ground 0.9987→0.9726。

### 第 3 層: Dice 梯度消失 + 聯合訓練鎖死（2026/07/17-18, 部分修復）

**症狀**: 完整訓練 step 200 L_lang=0.000（過早收斂）, L_ground BCE 上升。
**根因 1**: Dice 在 pred 與 target 完全不重疊（inter→0）時梯度消失。
**根因 2**: L_lang 收斂太快鎖死 cond_tok, ground_head 無法改變。
**決策**: L_ground 改 pos-weighted BCE + Stage A 分階段（凍結 LLM, 純訓 ground_head）。
**結果**: Stage A BCE 從震盪 3.7~15.7 穩定, 但 dice 仍 1.0。

### 第 4 層: 量級不匹配（2026/07/18, 已修復）

**症狀**: Stage A 凍結 LLM 後 BCE 震盪無下降, perfect attention dice 僅 0.02。
**根因**: target Gaussian max=1.0 sum=48, attention softmax 後 sum=1 max=0.02, 量級不匹配。
**決策**: `loss.py` 加 `_target_normalized`（target normalize 到 sum=1, 與 attention 同量級）。
**結果**: perfect BCE 0.18 < random 0.28, Stage A BCE 穩定 ~0.59。

### 第 5 層: warm-start prior 無效（2026/07/18, 失敗）

**症狀**: warm-start bbox_prior residual 後, Stage A 50 steps BCE 0.589 卡死, dice 1.0。
**根因**: warm-start 用偵測預測 sel_boxes 生成 prior, 但偵測預測不準 → prior 中心偏離 GT → 無效。
**決策**: 追查偵測品質（第 6 層）。

### 第 6 層: 偵測地基塌陷（2026/07/18, 修復中）

**症狀**: VinDr-CXR val 偵測 IoU = 0.008（同域也失效）, conf 0.037, pred_box 寬高 0.0001。
**根因**: Phase 2 僅訓 1.76 epoch, DETR 需 60+ epoch。loss 226→47 為假收斂。
**決策**: Phase 2 重訓 30 epoch（bhnel89cf, ~4.8hr）+ 偵測 IoU 評估腳本（`eval_phase2_detection.py`）。
**狀態**: 進行中。

## Decision（決策）

### 當前架構定案

1. **獨立 CrossAttnGrounding**（第 2 層修復）: cond→vis 不經 LLaMA self-attention, 避免稀釋。LLM 純報告生成, grounding 解耦。
2. **pos-weighted BCE + normalize**（第 3-4 層修復）: 替代 Dice, 量級對齊 attention。
3. **warm-start bbox_prior**（第 5 層, 待偵測修復後重驗）: attention = α·cross_attn + (1-α)·bbox_prior(sel_boxes)。
4. **Phase 2 多 epoch 重訓**（第 6 層修復中）: 偵測地基, IoU 達標後 L_ground 才可能收斂。

### 降級路徑（若偵測修復後 L_ground 仍不收斂）

依 ADR-001 降級路徑:
- 創新點 1（detection-conditioned 報告生成）+ 創新點 3（size-aware）仍可發表。
- 創新點 2 退為: bbox 文字 token baseline（MAIRA-2 路線）+ 偵測 bbox 直接輸出（非 attention 監督）。

## Tradeoffs（權衡）

- **得**: 獨立 CrossAttnGrounding 使 VRAM 25.64→10.48GB（省一半）, grounding 與報告生成解耦。
- **失**: ground_head 67M 額外參數; warm-start 依賴偵測品質（偵測不準則 prior 無效）。
- **方法論教訓**: DETR 訓練須以 IoU/mAP 評估, 非 loss（假收斂風險）。

## Consequences（後果）

- **立即**: Phase 2 重訓 30 epoch 進行中, 偵測 IoU 達標後重驗 L_ground。
- **中期**: 若 L_ground 收斂, 三創新點全保留; 若否, 降級為創新點 1+3。
- **長期**: L_ground 6 層根因歷程為 attention-based grounding loss 設計的方法論參考, 解釋 MAIRA-2/RadVLM 選擇文字 token bbox 的工程務實性。

## Open Risks

| # | 風險 | 嚴重度 | 緩解 |
|---|---|---|---|
| R8 | Phase 2 重訓後 IoU 仍不達標 | 🟡 中 | 增 epoch 至 60+, 調 lr schedule, 檢查 head reinit |
| R9 | 偵測修復後 L_ground 仍不收斂 | 🟡 中 | 降級路線（創新點 1+3 + bbox 文字 token） |
| R10 | warm-start 訓練/推理不一致（訓練 GT prior, 推理偵測 prior） | 🟢 低 | 採偵測 prior（訓練推理一致, 待偵測修復） |

## Next Steps

1. Phase 2 重訓完成 → `eval_phase2_detection.py` 驗證 IoU > 0.3。
2. 偵測修復 → 重啟 L_ground Stage A（含 warm-start）。
3. L_ground 收斂 → Stage B 聯合微調 → 完整 Phase 3。
4. XBench size-stratified 評估。
