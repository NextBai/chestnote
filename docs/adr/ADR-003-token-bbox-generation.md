# ADR-003 — Token-Based BBox 生成路線（放棄 L_ground attention 監督）

- **Date**: 2026-07-18
- **Status**: Superseded by [ADR-005](./ADR-005-gate-before-generate.md)（v2 Gate-Before-Generate 推翻 Path A 端到端 token-bbox）
- **Task Level**: L3（架構級轉向）
- **Related ADR**: [ADR-001](ADR-001-grounded-cxr-vlm-architecture.md), [ADR-002](ADR-002-lground-convergence-journey.md)
- **Superseded By**: [ADR-005](./ADR-005-gate-before-generate.md)（2026-07-23 作者裁, 訓練資料排除正常 CXR 100% FP 為推翻根因）

## Context（背景與動機）

### ADR-002 的 L_ground 死結

ADR-002 記錄 L_ground attention 監督路線連續 7 層根因死結（causal mask → self-attn 稀釋 → Dice 梯度消失 → 量級不匹配 → warm-start → 偵測地基塌陷 → GT prior plateau → 聯合訓練 plateau），最終降級為「偵測 bbox 直接輸出 + 報告生成」。偵測微調死結（DEIMv2 head reinit v1/v3/v4 + COCO 不微調）為根本阻塞。

### 2026/07/18 SOTA 研究推翻判斷

tavily 查證 2026/01-07 最新技術,發現:

1. **token-based bbox 生成是 2026 SOTA 主流**, 非 attention grounding:
   - Scalable Spatially Grounded 2D VLM for Radiology (arXiv 2606.20477, 2026): PaliGemma 2 + SigLIP, bbox 透過 512 bins 離散化座標 token 端到端 autoregressive 生成, **無需獨立偵測器**。
   - GIV-CXR (CVPR 2026 Workshop): Qwen-BBox-Output 微調後 **mIoU 68.12**, 比 GPT-4o-mini +74%。
   - VALOR (arXiv 2512.16201, 2025/12): GRPO RL 視覺對齊 grounded RRG。
   - VividMed (NAACL 2025): bbox 作 token + 分割 head 並存。

2. **MAIRA-2/RadVLM 文字 token bbox 非降級, 是 2026 主流**——ADR-002 將其判為「降級」是錯誤。

3. **偵測器方面**: RF-DETR (ICLR 2026, 60+ mAP COCO, Apache 2.0, 小資料 fine-tune 強)、YOLO26 (57.5 mAP) 已超越 DEIMv2-L。

### 根本認知修正

ADR-001/002 的「監督式 cross-attention grounding loss」(L_ground) 路線, 在 2026 SOTA 中**無先例**——所有 2026 SOTA 都用 token bbox 生成, 無人監督 attention map 對齊 bbox。L_ground 死結不是工程失敗, 是**路線選擇錯誤**（強求 attention 監督, 而 SOTA 早證明 token 生成更優）。

## Decision（決策）

採**路徑 A: Token-Based BBox 生成**, 對齊 2026 SOTA 主流。

### 架構變更

1. **bbox 表達**: 座標離散化為 token（512 bins, 每軸 9 bit）。bbox = `[x1_token, y1_token, x2_token, y2_token]` 4 個座標 token, 作為 LLM 詞彙擴展。
2. **端到端生成**: LLM autoregressive 生成報告文字 + bbox 座標 token, 無需獨立偵測器。
3. **廢棄元件**: DEIMv2-L 偵測器、FusionLayer、CrossAttnGrounding、L_ground、L_size（attention 監督部分）。
4. **保留元件**: Rad-DINO 三層視覺 encoder、LLaMA-3.1-8B QLoRA、L_lang 報告生成。
5. **新增**: 座標 token 詞彙擴展 + bbox 解碼/編碼 + IoU 評估。

### 訓練目標

`L = L_lang`（報告 + bbox 座標 token 的 autoregressive CE）。bbox 作為報告的一部分生成（如 "lung opacity at [BBOX x1 y1 x2 y2]"）。

### 創新點重定位

- **創新點 1**（detection-conditioned）→ 改為 **vision-conditioned bbox generation**: Rad-DINO 三層視覺特徵注入 LLM, bbox 作 token 生成。
- **創新點 2**（監督式 cross-attention grounding）→ **放棄**（SOTA 無先例, token 生成更優）。
- **創新點 3**（size-aware）→ 保留為 **size-aware 評估**（XBench size-stratified, 非訓練 loss）。

### 新穎性重定位

原「監督式 attention grounding loss」不再主打。新穎性改為:
1. Rad-DINO 三層特徵（淺/深/全局）注入 LLM 的 CXR 首例。
2. 5090 單卡 QLoRA 端到端 grounded CXR VLM。
3. size-aware 評估框架（小病灶分層 IoU）。

## Tradeoffs（權衡）

- **得**: 對齊 2026 SOTA 主流; 繞過偵測微調死結 + L_ground 死結; 架構大幅簡化（移除偵測器/fusion/ground_head）; 端到端可微; 單卡可行。
- **失**: 放棄「監督式 attention grounding」原創新點 2; bbox 精度受限於 token 離散化（512 bins, ~0.2% 解析度, 醫學可接受）。
- **vs ADR-002 降級**: ADR-002 降級仍依賴偵測器（COCO 不準）; 路徑 A 完全移除偵測器, bbox 由 LLM 直接生成, 更簡潔且對齊 SOTA。

## Consequences（後果）

- **立即**: 廢棄 DEIMv2/fusion/ground_head 相關程式碼; 新增座標 token + bbox 生成訓練管線。★2026/07/19 整理: legacy 實作已全移除 (src models 5 模組 + data 4 模組 + scripts/legacy 12 腳本), ADR-001/002 決策歷史保留供回溯。
- **中期**: 訓練 Phase 3 v2（token bbox 生成, MIMIC/PadChest-GR）→ XBench 評估 mIoU。
- **長期**: 對齊 GIV-CXR mIoU 68 目標; 投 AAAI 2027。

## Open Risks

| # | 風險 | 嚴重度 | 緩解 |
|---|---|---|---|
| R11 | 座標 token 離散化精度 | 🟢 低 | 512 bins ~0.2% 解析度, 醫學可接受; 可升 1024 bins |
| R12 | LLM 學座標 token 生成需調 lr | 🟢 已處理 | HF mean_resizing 新 token init (帶 covariance) + cosine warmup (前 10% step); 實測 L_lang 收斂正常 |
| R13 | 創新點 2 放棄影響新穎性 | 🟡 中 | 見下方 R13 補強論述; 主軸待作者定調 |

### R13 新穎性補強論述（2026/07/18 風險處理）

**誠實承認**: token bbox 生成是 2026 SOTA 主流, 非本專案原創——GIV-CXR (Qwen-BBox-Output 68.12 mIoU)、Scalable Spatially Grounded 2D VLM (PaliGemma2)、MAIRA-2 皆用座標 token autoregressive 生成。原 ADR-001/002 主打的「監督式 attention grounding loss」已放棄 (SOTA 無先例)。

**三支柱重定位 + 可防守度**:

1. **Rad-DINO 三層特徵注入 LLM**（淺/深/全局 + learnable gate + 2D PE）— SOTA grounded CXR VLM 皆用單層視覺 encoder (GIV-CXR Qwen-2.5-VL 單視覺; Scalable Spatially Grounded PaliGemma2 SigLIP 單 encoder; MAIRA-2 單 encoder)。三層融合 + gate + 2D PE 注入 LLaMA, 初步查證未見 CXR 先例。**可防守度: 中**（待深查 Rad-DINO 多層特徵是否有他人用於 VLM）。
2. **size-stratified lesion grounding 評估**（小/中/大病灶分層 IoU）— XBench 原生僅 per-class 平均 IoU 無分層; GIV-CXR 評 anatomical (36 結構) 不評 size 分層。lesion size-stratified 評估框架, 初步查證未見先例。**可防守度: 中**（偏評估方法論貢獻, 非模型創新）。
3. **任務差異化: lesion grounding**（14 病灶, VinDr-CXR）vs GIV-CXR anatomical grounding（36 解剖結構）— lesion 更難（病灶小、多樣、類別不平衡）, 評估協議對齊 GIV-CXR mIoU 但任務不同, 不能直接宣稱對齊 68。**可防守度: 高**（任務本身是貢獻, 但需實證 lesion mIoU）。

**誠實框架（禁止宣稱）**: 「首個 grounded CXR VLM」已被 VividMed/MAIRA-2/GIV-CXR 佔。可宣稱: 「Rad-DINO 三層特徵注入的 size-aware lesion grounding CXR VLM」, 主軸為三層特徵 + size-stratified lesion 評估的組合, 待作者定調單一主軸。

**★ 主軸定案（2026/07/18 作者裁）**: **size-stratified lesion grounding** 為 paper main contribution。
- 主創新: 小/中/大病灶分層 IoU 評估 + 14 病灶 lesion grounding 任務（VinDr-CXR）。
- 三層特徵注入降為方法（非主軸）。
- 防守邏輯: GIV-CXR 評 anatomical（36 結構, 大區域）不評 size 分層; XBench 原生僅 per-class 平均 IoU 無分層; lesion grounding 的 size-stratified IoU 評估初步未見先例。
- 論文敘事: 「lesion grounding 比 anatomical grounding 更難（病灶小、多樣、類別不平衡）, 故提出 size-stratified 評估證明小病灶定位能力」。
- 實證門檻: 需 lesion mIoU + 小病灶層 IoU 顯著優於 baseline 才守得住（大訓練後驗證）。

**待查證（影響能否宣稱首例）**: (a) Rad-DINO 多層特徵注入 VLM 是否有先例; (b) size-stratified lesion grounding eval 是否有先例。若被佔則降級為「組合應用」貢獻。

### R13 深查證結果（2026/07/18 tavily, Phase 1 訓練期間平行查證）

**(a) size-stratified grounding eval — 已有先例但任務不同**:
- **MedSG-Bench (NeurIPS 2025 Datasets Track)**: 已做 small(0-1%)/medium(1-10%)/large(>10%) area ratio 三層 IoU — 但任務是 **medical image sequences** grounding(時序影像跨圖對齊), 非 CXR lesion grounding。分層方式(area ratio 固定切點)異於本專案(全域百分位切分 small<33p/33-66p/>66p)。
- MedGround-R1 (MICCAI 2025): mIoU + Acc@0.5, **無 size 分層**。
- Lung tumor CT thesis: per-size recall(T1s-T4 腫瘤分期), 檢測 recall 非 grounding mIoU 分層。
- **結論**: 不能宣稱「首個 size-stratified grounding eval」(MedSG-Bench 先佔)。可宣稱「**CXR lesion grounding 的 size-stratified 評估**」(CXR + lesion + 百分位分層組合未見先例)。防守度中高→**中**。

**(b) Rad-DINO 多層特徵注入 VLM — 初步未見先例**:
- RadVLM: SigLIP(非 Rad-DINO)+ AnyRes multi-resolution patches, **非多層特徵**(同 encoder 不同解析度)。
- MLRG: 用 Rad-DINO 但單層 encoder 輸出, 非淺/深/全局三層。
- MAIRA-2/GIV-CXR: 單視覺 encoder。
- **結論**: 「Rad-DINO 淺/深/全局三層 + learnable gate + 2D PE 注入 LLM」初步未見先例。可防守度**中**(需更深查特定 CXR VLM 論文是否用多層)。

**R13 主軸防禦修正**: 主軸「size-stratified lesion grounding」防守度中(非中高, MedSG-Bench 先例壓縮首例空間)。論文須明確區隔: (i) 任務不同(CXR lesion vs sequences); (ii) 分層不同(百分位 vs area ratio); (iii) 強調 lesion 場景的小病灶難度(病灶小、類別不平衡)。三層特徵注入作為次要方法貢獻。實證門檻不變: 需 lesion mIoU + 小病灶層 IoU 顯著優 baseline。

## Next Steps

1. 實作座標 token 詞彙擴展（LLaMA tokenizer + 512 bins 座標 token）。
2. 改 Phase3Collate: bbox → 座標 token 序列（報告內嵌 `[BBOX x1 y1 x2 y2]`）。
3. 訓練 Phase 3 v2（token bbox 生成, MIMIC 報告 + PadChest-GR bbox）。
4. XBench 評估 mIoU（對齊 GIV-CXR 68）。
5. 更新 ADR-001 + blueprint + 論文草稿（創新點重定位）。

## 參考來源（2026/07/18 tavily 查證）

- Scalable Spatially Grounded 2D VLM for Radiology: https://arxiv.org/html/2606.20477v2
- GIV-CXR (CVPR 2026 Workshop, mIoU 68.12): https://openaccess.thecvf.com/content/CVPR2026W/Med-Reasoner/html/Bavana_GIV-CXR_Densely_Grounded_Visually_Interpretable_Chest_X-ray_Question_Answering_Dataset_CVPRW_2026_paper.html
- VALOR (arXiv 2512.16201, 2025/12): https://arxiv.org/abs/2512.16201
- VividMed (NAACL 2025): https://aclanthology.org/2025.naacl-long.89.pdf
- RF-DETR (ICLR 2026): https://arxiv.org/abs/2511.09554
