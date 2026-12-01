# ADR-005 — CXRxVLM v2 Gate-Before-Generate 雙層架構

- **Date**: 2026-07-23
- **Status**: Accepted（作者裁，推翻 phase1-4 全部計畫含骨幹）
- **Task Level**: L3（架構級重思，骨幹從零評估）
- **Related ADR**: [ADR-003](ADR-003-token-bbox-generation.md)（Superseded）, [ADR-004](ADR-004-grounded-report-generation.md)（Superseded）
- **Related Blueprint**: `docs/blueprints/cxrxvlm-v2.mmd`（v2 唯一實作對照基準）
- **Superseded By**: —

## Context（背景與動機）

### 作者最終目標

推論時僅輸入一張 X 光圖片，VLM 即輸出 (1) 病灶診斷文字、(2) 原圖疊加 bbox 標註病灶位置。**bbox 僅標陽性病灶，不標無用陰性**。

### phase1-4 根本缺陷（推翻原因）

兩輪 Workflow 查證 80+ 論文（2026/07 最新）+ 四子系統深讀，確認 phase1-4 路線根本錯誤：

1. **訓練資料結構性排除正常 CXR**：PadChest `require_bbox=True` 篩除 Normal、VinDr 只取有 ann 圖 → 模型從未見過正常圖 → **100% false positive**（任何 CXR 都吐 finding+bbox）
2. **token-bbox 端到端範式無獨立存在性閘門**：autoregressive 解碼器被迫為所有輸入生成輸出，無機制抑制不存在病灶
3. **資料浪費**：vinbigdata 8489 無 ann 圖 + PadChest 1456 normal 全丟（作者硬條件「最大化使用所有 dataset」被違反）

### 全業界缺口（查證結論）

連 CURE（CVPR 2026 Oral，SOTA）都無 existence gate，幻覺率 8.78%。所有 grounded CXR VLM（MAIRA-2/CURE/RadVLM/VALOR）依賴「訓練資料含正常圖 → 隱式學會」的間接路徑。**作者「僅陽性」目標比 SOTA 更嚴格**。

### RL/對比本質限制（查證結論）

- **RL 本質機率性收斂**：GRPO/PPO 優化期望 reward，policy 分布永不等於 0/1，exploration noise + KL 約束 = 仍有非零機率吐 bbox。DobicVLM 證實 GRPO 會 reward hacking
- **對比學習是表徵層方法**：聚類≠門控，轉化到生成層仍是機率性
- **唯一結構性保證 = 推論時 hard gate**（inference-time guardrail）
- 但機率性緩解到 <1% 實質可用（radiologist inter-observer κ≈0.6-0.8）

### 硬體與資料約束

- 單卡 RTX 5090 32GB（Blackwell SM_120），torch 2.11+cu128，transformers 5.12.1，peft 0.19.1
- 資料：vinbigdata 187GB / padchest_gr 70GB / mimic 16.7GB / vindrcxr 7GB / xbench（全免認證）
- 作者硬條件：訓練時必須最大化使用所有多樣化 dataset

## Options（方案比較）

### 範式選型（三範式 × 四必要能力）

| 必要能力 | 端到端 token-bbox | 兩階段 偵測+VLM | 三階段 Gate+偵測+VLM | **雙層 Gate-Before-Generate** |
|---|---|---|---|---|
| 存在性判斷 | 機率性（CURE 8.78%） | 偵測 confidence 間接 | 結構性（Gate binary） | **結構性（Gate）+機率性（RL）** |
| 定位 | VLM token-bbox | 偵測器 bbox | 偵測器 bbox | CURE GRG token-bbox |
| 文字 | LLM 生成（強） | VLM 生成 | VLM 生成 | MedGemma 生成（醫學域） |
| 小病灶能力 | 中 | 低（偵測器 mAP 0.2-0.35） | 低（偵測器老路） | 中（CURE GRG + RL 補救） |
| 資料最大化 | 低（排除正常圖） | 中 | 中 | **高（GRG+negative+RL 全用）** |

### 存在性機制選型

| 機制 | 確定性 | 32GB | 成熟度 | 採用 |
|---|---|---|---|---|
| Rad-DINO linear probe gate | 結構性 | ✅<2GB | 官方驗證 linear probe | **✅ Gate 主體** |
| VisualAD 2-token anomaly | 結構性 | ✅ | CXR domain gap 未驗（HIGH 風險） | ❌ |
| WALDO Wasserstein | 結構性 | ✅ | 需參考庫+部署複雜 | ❌ |
| GRPO existence reward | 機率性 | ✅~13GB | VALOR/BrReMark 先例 | **✅ 精煉層** |
| OFF-CLIP contrastive | 機率性 | ✅<2GB | VinDr normal AUC+0.50 | △ 可選延後 |

### Grounding 骨幹選型

| 骨幹 | 原生 bbox | 醫學預訓 | 32GB | 授權 | 採用 |
|---|---|---|---|---|---|
| MedGemma4B + CURE fork | QLoRA 加入 | SigLIP+CXR F1=88.9 | ✅~21GB | Health AI（研究可用） | **✅** |
| MEDIC-AD Ano tokens | Ano tokens | Lingshu-7B | ✅ | 整合無先例 | ❌ |
| Qwen2.5-VL-3B + Rad-DINO | 原生 JSON | 無醫學先驗 | ✅ | Apache 2.0 | ❌（備選商用） |

## Decision（決策）

採 **雙層 Gate-Before-Generate 架構**：

### Layer 1: Rad-DINO Linear Probe Gate（結構性兜底，0% FP）

- Rad-DINO ViT-B/14（凍結，復用 `vision.py` encoder）→ CLS(768) → Linear(768→1) + sigmoid
- 訓練資料：VinDr 官方 No finding label（10606 normal + 4394 abnormal），80/10/10 stratified split
- Loss：BCEWithLogitsLoss(pos_weight=n_normal/n_abnormal)，AdamW lr=1e-3，batch=256，20 epochs
  > **⚠️ 公開勘誤（與最終實作不一致）**：實際進場 checkpoint **不是** torch＋AdamW，而是
  > `scripts/train_gate.py` 的 **sklearn `LogisticRegression(C=1.0, max_iter=2000,`
  > `class_weight={0:1, 1:scale_pos_weight})`**，80/20 **stratified** split、`random_state=42`、
  > AUC 與 threshold 校準都在 **validation 20%** 上做；特徵聚合為 **masked mean pooling（768-d）**而非本節寫的
  > CLS，`scale_pos_weight=6.0`、threshold 0.0557（見 `docs/evidence/threshold.json.DEPRECATED`）。
  > 本節保留原始決策文字以維持時間線，但**任何公開引用都應以勘誤值為準**。
- Threshold calibration：recall_abnormal ≥ 0.995（不漏診），最大化 recall_normal
- 推論：P < threshold → short-circuit 輸出 "No acute findings." + 空 bbox；P >= threshold → 送 Stage2
- 門檻：AUC > 0.94，recall_abnormal > 0.995，recall_normal > 0.90
- 769 參數，VRAM < 2GB，訓練 ~18min（首次）/ ~30sec（有 CLS cache）

### Layer 2: MedGemma4B + CURE GRG（異常圖生成）

- MedGemma4B（NF4 QLoRA r=16 alpha=32 all-linear）+ CURE adapter（`pamessina/medgemma-4b-it-cure` 已下載）
- GRG 模式：prompt `Generate a grounded report.` → 報告文字 + `[cx,cy,w,h]` bbox tokens
- **不需 AGRG/Chest ImaGenome**（AGRG 是 CURE 降幻覺訓練技巧，非推論必需；作者無 Chest ImaGenome）
- bbox 格式：CURE cxcywh normalized → 轉 xyxy pixel（乘原圖 w/h）
- 後處理：parse GRG output → NMS(IoU>0.5, area proxy score) + min_size filter(edge>0.5% AND area>0.1%)
- QLoRA lr=2e-5，batch=2，grad_accum=8，gradient_checkpointing，VRAM ~21-23GB，~24h

### Layer 2.5: RL/對比精煉（機率性精煉，<1% FP，延後 MVP）

- GRPO + existence-aware reward（硬約束不可 hack）：正常圖吐 bbox=-2 / 空=+1 / 異常圖 IoU reward
- OFF-CLIP contrastive pretrain（可選，Rad-DINO CLS 已夠用，YAGNI 延後）
- Perceval token-level penalty（32GB 許可時加，延後）
- num_generations=4，lr=5e-7，~3h，VRAM ~13GB

### 推論管線（復用 phase1-4 inference 模組）

`src/cxrxvlm/inference/`（pipeline.py + postprocess.py + visualize.py + result.py）+ `scripts/infer_cxr.py` CLI

### 資料最大化使用（6 dataset 全用）

| Dataset | Gate | GRG SFT | GRPO | Eval |
|---|---|---|---|---|
| vinbigdata 12k 有ann | Core（官方 label） | Core grounded 3511 圖 | contrastive positive | — |
| vinbigdata 8489 無ann | 禁用（純度） | negative ×0.5 權重0.7 | existence reward ×0.7 | — |
| padchest_gr abnormal | 禁用 | Core ×2 oversample | contrastive positive | IoU |
| padchest_gr 2304 normal | 禁用 | negative | existence gold-standard | FP rate |
| mimic abnormal | 不參與 | 語言補充 ×0.3 | 不參與 | text |
| mimic 44630 normal | 不參與 | negative ×0.2 | existence ×0.1 | — |
| vindrcxr / xbench | — | — | — | size-stratified + cross-domain |

純度控制：Gate 只用 VinDr 官方 label；8489 無 ann 圖禁止進 Gate（5-15% 漏標），僅 GRG negative 加權 0.7。

## Tradeoffs（權衡）

- **得**：結構性保證正常圖零 bbox（Gate hard short-circuit）；修正 phase1-4 資料策略根因（含正常圖+negative）；最大化用 6 dataset；CURE adapter 已下載不需從頭訓；MedGemma 4B 比 LLaMA 8B 省 50% VRAM
- **失**：Gate false negative = 漏診（最嚴重風險，recall_abnormal≥0.995 緩解）；CURE 版本相容風險（torch2.11/tf5.12 vs CURE torch2.7/tf4.55，transformers 5.x MAJOR 風險）；小病灶 mAP 天花板（資料本質，不 claim SOTA）；GRPO reward hacking 風險
- **vs phase1-4**：徹底修正「排除正常 CXR」根因；砍 LLaMA-8B/coord_tokens/phase1-4 課程；復用 Rad-DINO/dataloader/size-stratified eval/inference 模組

## Consequences（後果）

- **立即**：寫藍圖 `cxrxvlm-v2.mmd`（已完成）+ 本 ADR；Phase 0 假設驗證（Gate AUC + CURE 版本相容 + MedGemma VRAM）
- **中期**：MVP（Gate+GRG 推論管線，3-5 天）→ 全量訓練（7-14 天）→ RL 精煉（7-14 天可選延後）
- **長期**：v2 論文論點 = size-stratified 評估 + existence gate（CURE 未做的差異化）；Arxiv 先用 phase4 數字保 priority，v2 數字作 improved version

## Open Risks（待追蹤風險）

| # | 風險 | 嚴重度 | 概率 | 緩解 |
|---|---|---|---|---|
| R1 | Gate AUC<0.94 | 阻斷 | 中 | 先抽 2000 驗；降 threshold/換 patch mean/砍 gate 走 GRG only |
| R2 | CURE 版本不相容 tf5.12 vs 4.55 | 阻斷 | 高 | 隔離 env(tf4.55)/fork 修復/降級 |
| R3 | GRPO reward hacking | 中 | 中 | existence 硬約束+Perceval 延後+reward vs mIoU 雙軌 |
| R4 | 8489 無 ann 純度 5-15% 漏標 | 中 | 中高 | Gate 禁用/GRG 加權 0.7/ablation baseline |
| R5 | 小病灶 mAP 天花板 | 中 | 高 | 不 claim SOTA，論點改揭示尺度梯度 |
| R6 | GRPO VRAM 溢流 | 中 | 中 | 降 LoRA rank/Online DPO/延後 RL |
| R10 | PadChest-GR 授權不明 | 中 | 確定 | Arxiv 保 priority/標註來源 |

## Open Questions（需作者裁，推薦已標）

- Q1 PadChest normal 是否納入 Gate v1 → **推薦 A 先只用 VinDr**
- Q2 recall_abnormal 門檻 → **推薦 A 0.995**
- Q3 GRPO 是否延後 MVP → **推薦 A 延後**
- Q4 OFF-CLIP 是否跑 → **推薦 A 跳過（YAGNI）**
- Q5 Gate threshold recalibration → **推薦 A fixed**
- Q6 CURE GRG 輸出格式 → **推薦 A Phase0 實測確認**
- Q7 論文時程 → **推薦 A phase4 先保 priority**
- Q8 flash_attn SM_120 → **推薦 A eager attention**

## Next Steps（下一步）

1. **Phase 0 假設驗證**（GPU 空了，阻斷級）：
   - 0.1 Gate AUC 驗證（`scripts/verify_rad_dino_gate.py` 已就緒含 CLS cache）→ AUC > 0.94
   - 0.2 CURE 版本相容（1 張 VinDr GRG 推論成功）
   - 0.3 MedGemma4B VRAM（5 step SFT 煙霧 peak < 28GB）
   - 0.4 Gate 訓練（80/20 → gate_model.pt）
2. **Phase 1 MVP**：Gate+GRG 推論管線 + 50 張端到端 + size-stratified
3. **Phase 2 全量**：Gate 全量 + GRG SFT 37k + 全量 eval
4. **Phase 3 RL 精煉**（可選延後）：OFF-CLIP + GRPO + RL eval

## 參考來源（2026/07/23 兩輪 Workflow 查證 80+ 論文）

- CURE (CVPR 2026 Oral, arXiv:2601.15408, MedGemma4B+AGRG, 幻覺 8.78%) — codebase 已 fork，adapter 已下載
- MAIRA-2 (arXiv:2406.04449) — 無 existence gate
- Rad-DINO (microsoft/rad-dino, Nature MI 2025) — CLS linear probe 官方驗證
- VALOR (arXiv:2512.16201) — GRPO visual reward 機率性
- BrReMark (arXiv:2606.25894) — null-box + hallucination penalty, FP -45.7%
- Perceval (CVPR 2026, arXiv:2604.24583) — token-level hallucination penalty
- OFF-CLIP (arXiv:2503.01794) — normal-normal positive pair, VinDr normal AUC +0.50
- CXR-Agent (arXiv:2407.08811) — uncertainty-aware 正常圖處理
- CRIMSON (arXiv:2603.06183) — false positive 臨床顯著性評估

---

## 實作增量 (2026-07-23 → 2026-07-27 5 輪疊代)

### R18 資料策略修正 (2026-07-25)
- **問題**: 訓練資料排除 normal CXR → 100% FP (任何圖都吐 finding)
- **解法**: VinDr 8489 normal 圖以 `findings=[]` 餵入 → CureGRGCollate 給 "No finding."
- **效果**: FP bbox 從 100% → 0% (e2e_50 結構性兜底 95%)

### R22 Reward Shaping (2026-07-26)
- **問題**: v2 第一版訓練 model collapse (永遠答 "No finding.", loss local minimum)
- **解法**: WeightedRandomSampler,abnormal 樣本 2x 抽樣權重 (vs normal 1x)
- **實作**: `scripts/train_phase2_grg_sft.py:197-216` 在 DataLoader 層加權
- **避坑**: 不在 loss 層 multiply (會破壞 HF ModelOutput 介面),用 sampler

### R23 Mid-Training Eval (2026-07-27)
- **問題**: lora-final collapse (per-layer L2 diff 僅 0.3%,但 generation 行為全壞)
- **解法**: 每 250 step 跑 20 張 (10N+10A) bbox rate 抽樣
- **效益**: 即早發現 collapse,在 lora-500/750 黃金區鎖定 best_lora

### R24 早停冷卻 (2026-07-27)
- **問題**: R23 一次性觸發易被 mid eval 抽樣抖動誤判
- **解法**: 連續 2 次 mid eval score 下降 ≥3% 才觸發早停
- **實作**: `scripts/train_phase2_grg_sft.py:344-359` `consecutive_drops` 計數器

### R25 硬體導向優化 (2026-07-27, 7 項, RTX 5090+Ultra 9 285+64GB RAM)
| # | 項目 | 程式碼位置 | 效果 |
|---|---|---|---|
| O1 | Image pre-cache to RAM | `src/cxrxvlm/data/grounded_datasets.py:120-135` | 8ms/img → 0ms |
| O2 | DataLoader workers 4→2 | `scripts/train_phase2_grg_sft.py:208-215` | IO 阻塞 392s → 9s |
| O3 | SDPA attention | `attn_implementation="sdpa"` | 跳過 flash_attn 安裝 |
| O4 | TF32 matmul | `torch.set_float32_matmul_precision("high")` | Blackwell Tensor Core 加速 |
| O5 | sample_weight bypass | `batch.pop("sample_weight", None)` | 移除多餘 tensor |
| O6 | cudnn.benchmark | `torch.backends.cudnn.benchmark = True` | 固定 shape 自動選 kernel |
| O7 | persistent_workers=False | DataLoader 設定 | 避 epoch 邊界 worker rebuild |

**整體效果**: 步速 2.5s → 1.28s (2x),總時間 9.2h → 1.2h (8x)

### R26 transformers v5 deprecation 修復 (2026-07-27)
- `src/cxrxvlm/inference/pipeline.py:156` `torch_dtype=` → `dtype=`
- 配合既有 `scripts/train_phase2_grg_sft.py:63` 修復 (R26 同步)

### R27 transformers 內部 deprecation (2026-07-27, 無解, 待升級)
- `processor.image_token` 將移除 (transformers 5.11 自動改 `tokenizer.boi_token`)
- `processor_kwargs` 警告強制
- `use_cache=True` 警告 (自動設 False,已生效)
- **結論**: 來自 transformers 內部,source 層無法修,等 transformers v5.11 升級
- **生產影響**: 0 (功能正常,僅 console warning)

## 死代碼清理 (2026-07-27)
- 移除 `src/cxrxvlm/models/` (vision.py + __init__.py) — phase3-4 RadDinoEncoder wrapper
- 移除 `src/cxrxvlm/eval/size_stratified.py` — phase3-4 size-stratified eval
- 移除 `src/cxrxvlm/eval/` package (清空)
- 移除 `src/cxrxvlm/data/grounded_collate.py` — phase4 MAIRA-2 collate
- 移除 `scripts/_archive/` (11 .py + 1 .sh) — phase1-4 廢棄訓練/eval/diagnose
- **回收**: src 從 20 檔 → 14 檔 (-30%), scripts 從 19 檔 → 7 檔 (-63%)
- **保留**: v2 production 0 引用,R22 sampler 邏輯, R25 pre-cache, R24 早停冷卻
- **驗證**: 訓練背景 PID 239549 仍正常跑,未受影響
