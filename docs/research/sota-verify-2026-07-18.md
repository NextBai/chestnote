# SOTA 查證 2026/07/18 — Grounded CXR VLM 最新進展補查

> 日期: 2026/07/18 | Phase 1 全量訓練期間平行查證 | 來源: Tavily
> 補查 2026 年最新研究對 ADR-003 Path A (size-stratified lesion grounding + Rad-DINO 三層 + token bbox) 的影響

## 關鍵發現 (依對本專案影響排序)

### 1. ⚠️→✅ RAD-DINO 單層 grounding 弱 — 強化三層特徵動機
- **來源**: arXiv 2606.17710 "Vision-language models for chest radiography do not always need the image" (2026)
- **數據**: RAD-DINO 單層 Causal Grounding Rate (CGR) 僅 **6.4% (224px) / 12.4% (512px)**,遠低 MedGemma-1.5-4B (33.5%)、Gemma-4-26B (33.2%)、GPT-5 (24.5%)
- **對本專案影響**: RAD-DINO 單層在 grounding 上明顯弱 → 本專案「三層特徵(淺/深/全局)注入 LLM」動機更強(單層不足,三層補強)
- **採納**: 作為三層特徵方法的動機支撐(非首例宣稱,防守度維持中)
- **注意**: 該論文主論點是「VLM 不一定需要影像(文字先驗偏見)」,RAD-DINO 是被測模型之一,勿過度引申為「RAD-DINO 多層一定強」

### 2. ✅ MDPI 2026 survey 背書 size-stratified 評估 — 強化主軸防守
- **來源**: MDPI Bioengineering 13(5):555 (2026) "Medical Image Segmentation Methods: A Decision-Guided Survey"
- **原文**: "Mean Dice scores alone are insufficient to characterize performance without an explicit task context. Consequently, future benchmarks should adopt **task-stratified evaluation protocols. Reporting performance separately across different lesion sizes** and dimensionality configurations will enable more meaningful clinical comparisons."
- **對本專案影響**: 本專案主軸 size-stratified lesion grounding 評估有**權威 survey 背書**(呼籲分層是趨勢)
- **採納**: 論文 Related Work 引用,強化主軸正當性
- **防守度**: MedSG-Bench (NeurIPS 2025) 先例仍在,但 survey 背書 + 任務差異化(CXR lesion 百分位切分 vs sequences area ratio)支撐防守度「中」不變,正當性提升

### 3. 🆕 MIS-Ground (MICCAI 2026) — 新 benchmark,任務差異化
- **來源**: arXiv 2603.14579 "Medical Image Spatial Grounding with Semantic Sampling" (MICCAI 2026)
- **內容**: MIS-Ground benchmark 測 3D medical image spatial grounding,區分 image modality / slice direction / coordinate system / anatomical-directional-relational terminology。MIS-SemSam (inference-time semantic sampling) 提升 Qwen3-VL-32B 13.06%
- **對本專案影響**: 任務不同 — MIS-Ground 測 **3D anatomical spatial mode**(解剖結構空間模式),本專案測 **2D CXR lesion size 分層**(病灶面積百分位)。不衝突,可區隔
- **放棄**: MIS-SemSam 是 inference-time 優化(非訓練),與本專案訓練路線不同,不採納為方法

### 4. 🆕 MApLe (MIDL 2026) — patch-wise local 對齊,概念呼應
- **來源**: MIDL 2026 Scientific Program
- **內容**: multi-task multi-instance VLM alignment,patch-wise 連結 local image info 到句子,disentangle anatomical region vs diagnostic finding
- **對本專案影響**: 概念呼應三層特徵(local patch vs global),但非多層 encoder。可作 Related Work

### 5. 📋 趨勢觀察 (不採納,僅記錄)
- **MIMIC-CXR-Ext-ILS (PhysioNet 2026/03)**: CXR lesion segmentation masks + instruction pairs。需認證 → 作者已裁純免認證,不採
- **Nature BME'26**: annotation-free pathology localization(免標註病灶定位)。新趨勢,但本專案走監督式 token bbox
- **PAD-RAD / RadGenome-Chest CT (Sci Data 2026)**: grounded VLM dataset for chest CT。3D,非本專案 2D CXR
- **Phrase-grounded APO (CVPR 2026)**: phrase grounding 改善報告生成。方法不同

## 對 R13 新穎性結論的更新

| 支柱 | 先前 (07/17) | 07/18 補查後 |
|---|---|---|
| size-stratified lesion grounding | 防守度中 (MedSG-Bench 先例) | **中,正當性提升** (MDPI survey 背書分層趨勢 + 任務差異化) |
| Rad-DINO 三層特徵注入 | 防守度中 (未見先例) | **中,動機強化** (RAD-DINO 單層 grounding 弱 6.4%,三層有動機) |
| token bbox 生成 | 非原創 (GIV-CXR 68.12) | 不變 (2026 SOTA 主流) |

**結論**: 新穎性定位不變,但兩根支柱的**動機與正當性強化**。論文敘事可引用:
1. RAD-DINO 單層 grounding 弱 → 動機採三層
2. MDPI survey 呼籲 size 分層 → 主軸正當性
3. MIS-Ground / MedSG-Bench 任務差異化 → 區隔

## 來源
- arXiv 2606.17710: https://arxiv.org/abs/2606.17710
- MDPI Bioengineering 13(5):555: https://www.mdpi.com/2306-5354/13/5/555
- arXiv 2603.14579 (MICCAI 2026): https://arxiv.org/abs/2603.14579
- MIDL 2026 Scientific Program: https://2026.midl.io/scientific-program
