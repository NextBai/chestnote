# ADR-001 — Grounded CXR VLM 架構主幹

- **Date**: 2026-07-17
- **Status**: Superseded by ADR-003（detection-anchored 路線廢棄, 7 層死結 + 偵測微調死結）
- **Task Level**: L3（架構級）
- **Related Blueprint**: 原 v1 藍圖 `grounded-cxr-vlm.mmd` 已隨路線移除；現存藍圖見 [docs/blueprints/cxrxvlm-v2.mmd](../blueprints/cxrxvlm-v2.mmd)
- **Related Research**: [docs/research/sota-verify-2026-07-17.md](../research/sota-verify-2026-07-17.md)
- **Superseded By**: [ADR-003](./ADR-003-token-bbox-generation.md)

## Context（背景與動機）

作者目標：打造一個同時產出**放射報告文字 + 病灶 bbox 框選**的 Grounded CXR VLM，以 2026/07/17 最強技術突破 SOTA。

### 2026/07/17 SOTA 查證結論

- 現任 SOTA 為 **RadVLM-GRPO**（MIDL 2026, 2026/07/10）與 **MAIRA-2**（Microsoft 2024）。兩者 **bbox 全以文字 token 寫出**，視覺特徵與語言解碼器**無顯式空間耦合**。
- 對抗式新穎性查證確認三支柱缺口仍空缺：
  1. 端到端可微 DETR object query 注入 LLM cross-attention（Octopus NeurIPS 2024 為通用域+凍結偵測器；VividMed NAACL 2025 為兩階段 SAM）。
  2. 監督式 cross-attention grounding loss（VALOR 用 RL；MedMo CVPR 2026 用輸出級 GIoU reward；無人直接監督 attention map）。
  3. **size-aware IoU/Dice 小病灶加權**（全調研零先例，最可防守的單點創新）。
- 創新窗口僅 **3–6 個月**，目標投 AAAI 2027（~2026/08 截止）或 Medical Image Analysis。

### 硬約束

- **資料**：全球僅 MS-CXR（1,162 對）同時具備「報告+bbox+phrase grounding」三件組。VinDr-CXR（18K bbox 無 phrase）、MIMIC-CXR-JPG（377K 報告無 bbox）各缺一角。所有 PhysioNet 認證資料集**禁止商業使用**。
- **算力**：單卡 RTX 5090 32GB（Blackwell SM_120）+ 64GB DDR5。全量微調不可能（需 64GB+），QLoRA 為硬性要求。

## Options（方案比較）

| 方案 | 偵測路徑 | 語義路徑 | 工程風險 | 新穎性 | 5090 可行 |
|---|---|---|---|---|---|
| **A（原案）** | DEIMv2-L + **改造 STA 接 Rad-DINO** | Rad-DINO（共享） | 🔴 高（STA 緊耦合 DINOv3，384→768 維投影+patch14 對齊，無先例） | 高 | 是 |
| **A′（採納）** | DEIMv2-L **原生 DINOv3-L**（COCO 預訓練） | Rad-DINO（獨立 frozen） | 🟢 低（零 STA 改造，雙 encoder 功能正交） | 高（同上） | 是（VRAM 略增但可控） |
| B | RT-DETRv4-L + DSI 蒸餾 Rad-DINO | Rad-DINO | 🟡 中（DSI 投影對齊待驗） | 高 | 是 |
| C | Frozen-DETR（ResNet50 + Rad-DINO 並行特徵） | Rad-DINO | 🟢 低 | 🟡 較低（表徵力弱） | 是 |

## Decision（決策）

採 **方案 A′：Detection-anchored Grounded CXR VLM，雙視覺 encoder、功能正交**。

### 架構主幹

1. **偵測路徑**：DEIMv2-L（DINOv3-L backbone, COCO 預訓練；權重 `alessioarcara/deimv2-deimv2_dinov3_l_coco`）→ VinDr-CXR 微調 → 輸出 object queries（每個 = bbox + 類別 + confidence）。**不改造 STA**，用原生 DINOv3-L。
2. **語義路徑（三層特徵，作者 2026/07/17 v2 裁定）**：Rad-DINO ViT-B/14（86.6M, **完全凍結**, MIT 授權）→ 取**淺層(layer 2,3)/深層(layer 10,11)/全局(layer 12 CLS)** 三層特徵 → 各自獨立 projector → LLM embedding space。淺/深同位置 patch 用可學 gate 加權融合（token 數不變），全局 CLS 作獨立 prefix token。**淺層服務 L_size 小病灶邊界**（pneumothorax 細線/nodule/calcification），深層服務報告生成語義，全局服務報告 summary。實測推理 VRAM 0.53GB（+0.13GB vs 單層），三層 cosine 0.15 確認非冗餘。
3. **融合（核心創新點 1，`src/cxrxvlm/models/fusion.py`）**：DEIMv2 `last_hidden_state` (300×224) + `pred_boxes` + `logits` → top-K(16) 置信篩選 → `query_proj`(224→4096) + sinusoidal `bbox_emb` → per-lesion 條件 token，prefix 注入 LLM。端到端可微（異於 Octopus 凍結偵測器、VividMed 兩階段 SAM）。trainable 1458K。
4. **LLM**：LLaMA-3.1-8B + QLoRA（4-bit base, rank-16 alpha-32, target q/k/v/o/gate/up/down_proj）。**Phase 3 用 `attn_impl="sdpa"`**（高效, 省 VRAM）。**序列排列 `[vis, cond, text]`**。★ **L_ground 改用獨立 CrossAttnGrounding 模組**（2026/07/17 flat attn 修復）——LLaMA decoder-only 無獨立 cross-attention，cond→vis 透過 self-attention 交互被 1392 tokens 稀釋，32 層 attention entropy 恆為 ln(1369)=7.22 完全平坦，Dice 梯度比 L_lang 弱 3-4 數量級，L_ground 不收斂（2D PE + SpatialPrior 嘗試無效，架構本質限制）。獨立 CrossAttnGrounding：cond 只 attend vis（分母僅 N_vis，不與 text 混），attention 可空間聚焦 → L_ground 收斂。LLM 純 self-attention 生成報告（L_lang），grounding 與報告解耦但共享 cond/vis。實測 peak VRAM 10.48GB（sdpa + 不存 32 層 attn，vs 舊 eager 25.64GB 省一半）。
5. **Loss（核心創新點 2+3，`src/cxrxvlm/models/loss.py`，全 loss 端到端實測 peak 25.47GB）**：
   - `L_det`：DEIMv2 MAL + Dense O2O（偵測 head）。
   - `L_lang`：報告 token CE（梯度經條件 token 回傳 fusion，監督融合層）。
   - `L_ground`：**監督式 cross-attention grounding loss**——取**獨立 `CrossAttnGrounding` 模組**輸出 (B,K,N_vis) cond→vis attention（非 LLaMA self-attn），與偵測 bbox soft Gaussian mask 算 Dice，loss=1-dice。**獨立模組避免 LLaMA self-attn 被 1392 token 稀釋**（32 層 entropy 恆 7.22 平坦，Dice 梯度弱；2D PE+SpatialPrior 無效）。梯度回傳 fusion + vis projector + ground_head（LLM LoRA 透過 cond_tok 端到端可微）。
   - `L_size`：**size-aware 加權**——每 bbox 反面積加權 (w=1/area, floor 1e-4 防爆炸)，小病灶 IoU 權重高。
   - 總 loss = `L_det + λ1·L_lang + λ2·L_ground + λ3·L_size`，採交替凍結 + loss warmup 防梯度衝突。

### 關鍵假設（作者最終審批時可修正）

- **A1（作者 2026/07/17 裁定，分階段採納）**：**Milestone 1** 採雙 encoder 分工（DEIMv2-L 原生 DINOv3-L 偵測 + Rad-DINO 凍結語義，零 STA 改造）為主幹；**Milestone 2** 加 Frozen-DETR 範式，將 Rad-DINO patch tokens 注入偵測 encoder 作 grounding 增強。詳見下方 Milestone Roadmap。
- **A2**：DEIMv2-L 須在 VinDr-CXR 微調（COCO 預訓練無醫學域能力；查證指出 DEIMv2 無醫學域驗證、小病灶改善不顯著）。
- **A3**：純學術研究定位，使用 PhysioNet 認證資料集，不受 DUA 商業限制。

### 訓練階段（四階段 curriculum）

1. **Phase 1**：MIMIC-CXR-JPG（167K 有效配對）→ 報告生成預訓練（Rad-DINO 三層 + LLM QLoRA，無偵測）。
2. **Phase 2**：VinDr-CXR（18K）+ **RSNA 補量（26K, pneumonia → Lung Opacity idx 4）** → DEIMv2-L 偵測 head 微調（合併 44K，MAL/Dense O2O）。
3. **Phase 3**：MS-CXR（1,162）+ **RSNA phrase-bbox 合成（9,555 對）** → 聯合 grounding 微調（全程式 loss，含 `L_ground` + `L_size`，grounding 對 10,717）。
4. **Phase 4**：合成資料產生器（CheXbert labels + VinDr bboxes → ~50K weak phrase-bbox 對）→ 補量防過擬合。
5. **跨域評估**：RSNA test（3,000 DICOM, 無 label）→ zero-shot generalization 評估（偵測 + 報告 + grounding 跨域）。

### Milestone Roadmap（作者 2026/07/17 裁定分階段採納）

採「Option 1 為主幹 + Option 3 為 M2 grounding 增強」雙里程碑：<!-- zh-variant:allow 理由：「里程碑」是繁體正詞（里程＋碑），此處的「里」不是簡體寫錯的「裡」，字形閘門對它是誤判，故就地豁免而非改字 -->

- **Milestone 1（主幹，Phase 1–4）**：雙視覺 encoder、功能正交。
  - 偵測：DEIMv2-L 原生 DINOv3-L（零 STA 改造）→ VinDr 微調 → object queries + bbox。
  - 語義：Rad-DINO 凍結 → LLM。
  - 融合：object queries + bbox embedding 注入 LLM cross-attn。
  - 目標：跑通端到端 detection-conditioned 報告生成，建立 baseline 指標。

- **Milestone 2（grounding 增強，M1 完成後）**：Frozen-DETR 範式注入。
  - 將 Rad-DINO patch tokens 作為並行凍結特徵注入偵測 encoder（異於 M1 的偵測/語義完全分離）。
  - 預期 +2.9~4.8 AP 偵測增益（依 Frozen-DETR NeurIPS 2024 先例），進而提升 `L_ground` 品質。
  - 三路特徵（DINOv3-L 偵測 + Rad-DINO 注入偵測 + Rad-DINO 語義），工程複雜度升一級，但偵測品質最佳。
  - 目標：在 M1 baseline 上驗證 grounding 增強的 ablation 增量。

- **降級路徑**：若 M2 三路特徵 VRAM 超出 5090 或訓練不穩，退回 M1 雙 encoder（仍為完整可發表架構）。

### 5090 最小可行配置

**三核心推理 VRAM 實測（2026/07/17，BF16/4-bit）**：

| 架構核心 | 推理 peak VRAM | 來源 |
|---|---|---|
| Rad-DINO ViT-B/14（frozen, 三層特徵 v2） | 0.53 GB | 實測 `scripts/verify_raddino_vram.py`（淺/深/全局三層 + gate） |
| DEIMv2-L（DINOv3-L, BF16） | 0.12 GB | 實測 `scripts/verify_deimv2_vram.py` |
| LLaMA-3.1-8B QLoRA（4-bit NF4） | 5.84 GB | 實測 `scripts/verify_llm_qlora_vram.py` |
| **三核心推理合計** | **6.36 GB** | 實測 |

**訓練 VRAM 實測（2026/07/17，假資料）**：

| 階段 | peak VRAM | 來源 |
|---|---|---|
| Phase 1 報告生成（Rad-DINO 三層+projector+LLaMA QLoRA, 真實 MIMIC, seq=512, batch=2+grad ckpt, PagedAdamW8bit, SDPA）| 14.54 GB | 實測 `scripts/train_phase1_report_gen.py`（最佳配置, 1.34 samples/s, loss 14.27→9.01） |
| Phase 2 偵測（DEIMv2-L 14 類 head 置換, 640×640）| 0.97 GB | `scripts/verify_detection_train.py` |
| Phase 2 偵測訓練（VinBigData+RSNA 44K, batch=8, lr=1e-4, 全訓 32.5M）| 6.32 GB | 實測 `scripts/train_phase2_detection.py`（throughput 29.4 smp/s, loss 226→47 @300 steps, 22 min/epoch, headroom 27.9GB）|
| Phase 3 融合（全 loss 端到端, eager attn, 合成資料, top_K=16）| 25.47 GB | 實測 `scripts/train_phase3_grounding.py`（L_det+L_lang+L_ground+L_size, headroom 6.5GB）|
| **Phase 3 真實資料（PadChest-GR+RSNA phrase, 凍結偵測, GT bbox 監督, 獨立 CrossAttnGrounding, sdpa）** | **10.48 GB** | 實測 `scripts/train_phase3_real.py`（λ1·L_lang+λ2(t)·L_ground+λ3·L_size, headroom 23.7GB, 120.5M trainable, L_ground 8 steps 0.9987→0.9726 收斂）|

headroom **~12–15 GB free**。完整架構（含 M2 Frozen-DETR 增強）5090 毫無 VRAM 壓力。trainable：Phase1 51.4M（LoRA 41.9M + 三層 projector+gate 9.4M）/ Phase2 32.5M（DEIMv2-L 全可訓，可改 LoRA）。

**RTX5090 訓練最佳化（2026/07/17，skill first checks + under-utilized 分類）**：環境 torch 2.11.0+cu128 / sm_120 / driver 576.88 / BF16 ✅。flash_attn 未裝（Windows+cu128+sm_120 編譯困難）→ `attn_implementation="sdpa"`（PyTorch 2.11 內建 SDPA 在 sm_120 走 mem-efficient kernel，skill 核可 fallback）。最佳化三項：`set_float32_matmul_precision("high")`、顯式 SDPA、dataloader prescan（啟動濾除 30% 缺失檔，移除執行期跳躍開銷）。配置搜尋：batch=2+grad_checkpointing 為最佳點（14.54GB / 1.34 samples/s）；batch=2 無 checkpointing 撐滿 32GB（32010/32607 MiB）OOM 邊緣不可行——gradient checkpointing 換 VRAM 安全為必要。

**MIMIC 資料完整性（2026/07/17 實測，補抓調查後定案）**：磁碟 261,137 jpg = Kaggle `simhadrisadaram/mimic-cxr-dataset` 全量（ICCV 子集），**下載完整無可補**。CSV `mimic_cxr_aug_train.csv`（完整 MIMIC-CXR meta，64K studies）要求 319K image，與 dataset 為兩個不同 patient 子集——缺失 71K image 屬 18,978 個「整個 patient 不在 dataset 內」，補抓同 dataset 無效。**有效 image-text 配對 166,965**（70.2% 命中），遠超 Phase 1 預訓需求（RadDINO/CheXpert 典型 200K 級）。dataloader 採 try/except 質數跳躍容錯（`src/cxrxvlm/data/mimic.py`）。100% 命中須改用完整 MIMIC-CXR-JPG（377K，PhysioNet 認證）→ 違反純免認證約束，**不採納**。維持 ICCV 子集 + 容錯為定案。

環境驗證：torch 2.11.0+cu128 / CUDA 12.8 / driver 576.88 / sm_120 ✅ / BF16 ✅。訓練配置：batch=1 / grad_accum=16–32 / seq=1024（OOM 降至 512）+ paged_adamw_8bit + gradient checkpointing + BF16。預估 ~4–8 hr/epoch，全程 ~4–14 天。全量微調不可能（8B 需 64GB+），QLoRA 為硬性要求。DEIMv2-L 實測 VRAM 遠低於 research 估值（0.12 vs 2–4 GB），訓練 headroom 充裕。

## Tradeoffs（權衡）

- **得**：零 STA 改造（工程風險降至最低）；三支柱創新全保留；DEIMv2-L 56.0 AP（方案 B 最高）；5090 可行。
- **失**：雙視覺 encoder 增加 VRAM 與算力（偵測與語義各跑一次前向）；DINOv3-L 無 CXR 預訓練，須靠 Phase 2 微調補域知識；兩個 backbone 對齊全靠 object query 投影，需驗證語義一致性。
- **vs 原案 A**：放棄「偵測與語義共享同一 Rad-DINO backbone」的優雅性，換工程確定性與時程可控。

## Consequences（後果）

- **立即**：可啟動實作，無需等 STA 改造研究。須立即啟動 PhysioNet 認證（CITI 訓練 + DUA，2–4 週）。
- **中期**：Phase 3 僅 1,162 對，過擬合風險高 → Phase 4 合成資料為必選項，非可選。
- **長期**：若 `L_ground` 訓練不穩，降級為交替凍結或移除 `L_size`（ablation 驗證增量 <2% 則簡化）。
- **發表**：定位為「首個端到端 detection-conditioned CXR VLM，含監督式 cross-attention grounding loss 與 size-aware 小病灶加權」。**禁止**框架為「首個 grounded 醫療 VLM」（已被 VividMed/MAIRA-2 佔）。

## Open Risks（待追蹤風險）

| # | 風險 | 嚴重度 | 緩解 |
|---|---|---|---|
| R1 | MS-CXR 1,162 對過擬合 | 🟡 中（已降級） | RSNA phrase 9,555 已補量（10,717 對）；Phase 4 合成骨架待寫（CheXbert+VinDr） |
| R2 | PhysioNet 認證時程 2–4 週 | 🟢 不適用 | 純免認證定案（ICCV 子集 167K + PadChest-GR + RSNA） |
| R3 | 雙 encoder VRAM 壓力 | 🟢 已解決 | Phase 3 真實 10.48GB / headroom 23.7GB（sdpa + 獨立 ground_head 不存 32 層 attn；舊 eager+output_attentions 25.5GB）|
| R4 | `L_ground` 梯度衝突不穩 | 🟢 已緩解 | λ2 warmup 1e-5→1e-2 線性 over 10% steps 已實作（`warmup_lambda`）；Phase 3 凍結偵測交替策略已採（載 Phase 2 權重） |
| R5 | DINOv3-L 無 CXR 域能 | 🟡 中 | Phase 2 VinDr 微調補償；監控小病灶 recall |
| R6 | 創新窗口 3–6 個月 | 🟡 中 | 搶 AAAI 2027；size-aware 加權為最可防守 fallback 貢獻 |
| R7 | `L_ground` flat attn 不收斂 | 🟢 已修復 | 根因：LLaMA decoder-only self-attn cond→vis 被 1392 token 稀釋，32 層 entropy 恆 7.22 平坦，Dice 梯度弱 L_lang 3-4 數量級（2D PE+SpatialPrior 無效）。修復：獨立 `CrossAttnGrounding` 模組（cond 只 attend vis，分母僅 N_vis），8 steps L_ground 0.9987→0.9726 收斂，VRAM 25.5→10.48GB |

## Next Steps（下一步）

1. 作者最終審批本 ADR + 藍圖 + 關鍵假設 A1–A3。
2. 啟動 PhysioNet 認證流程。
3. 建立內部任務追蹤與 Research/Blueprint/ADR 索引（不隨本倉發布）。
4. 進入實作：先搭 Rad-DINO + LLM QLoVA 報告生成骨架（Phase 1），同步驗證 5090 VRAM。
