# 結果、消融與失敗分析 / Results, Ablations & Failure Analysis

> **指標來源規則 / provenance rule**
> 本倉為公開發布樹，**不含資料集、權重與 `results/` 執行產物**（見 `.gitignore`）。
> 下表每個數字都標出「產生它的腳本（在倉內）」與「產物檔名（作者本機留存）」。
> 只有在倉庫內就能直接查證的數字，才寫成事實；其餘一律標為**作者記錄（未經獨立複評）**。
>
> This is the public tree: it ships **no datasets, no weights, no `results/` run artifacts**
> (see `.gitignore`). Every number below names the script that produced it (in-repo) and the artifact
> file that stores it (retained locally by the author). Only values verifiable inside the repo are
> stated as facts; the rest are labelled **author-recorded, not independently re-reviewed**.

---

## 1. 任務與評分定義 / Task and scoring definition

**結構分數（structural score）** 是本倉的主指標，定義在 `scripts/verify_e2e_50.py` 與
`scripts/verify_e2e_gate_only.py`：

```
NORM 正確率 = #{normal images with n_bbox == 0} / 250
ABN  正確率 = #{abnormal images with n_bbox >= 1} / 250
structural score = (NORM 正確率 + ABN 正確率) / 2
```

**繁中**：這個指標只問「**有沒有框**」，不問框得準不準（沒有 IoU、沒有 mAP）。它度量的是
gate-before-generate 想解決的那件事——**存在性判斷**：正常圖不該出現任何框，異常圖至少出現一個框。
它**不是**診斷準確率，也**不該**被解讀為臨床正確性。

**EN**: The structural score only asks *whether* boxes exist, not whether they are accurate (no IoU,
no mAP). It measures exactly what gate-before-generate targets — **existence judgement**: normals must
yield zero boxes, abnormals at least one. It is **not** diagnostic accuracy and must not be read as
clinical correctness.

評估切分 / split: VinDr-CXR 清理後訓練池（12,000 張）以 `seed=42` 分層抽 250 normal + 250 abnormal。
**注意：這個池子與 gate 的訓練資料重疊**，因此 gate 相關數字是 in-sample，見第 6 節。
Stratified 250+250 drawn with `seed=42` from the cleaned 12,000-image VinDr training pool. **This pool
overlaps the gate's training data**, so gate figures are in-sample — see section 6.

---

## 2. 主結果（生產管線，n=500）/ Headline result (production pipeline, n=500)

系統：Rad-DINO linear probe gate（`results/gate/gate_model.pt`）+ MedGemma-4B + CURE adapter，
4-bit NF4，`clipLimit=2.0`，greedy decoding。
產生腳本 / produced by: `scripts/verify_e2e_50.py`（`--n_normal 250 --n_abnormal 250`）。
產物 / artifacts: `results/e2e_50_cure_only_500/20260728_161934/per_image.jsonl`、`summary.json`。

| 指標 / metric | 值 / value | Wilson 95% CI | n | 來源 / source |
|---|---|---|---|---|
| NORM `n_bbox == 0` | **92.4%** | [88.4%, 95.1%] | 250 normal | 作者記錄：`per_image.jsonl` 重算 |
| ABN `n_bbox >= 1` | **63.6%** | [57.5%, 69.3%] | 250 abnormal | 作者記錄：`per_image.jsonl` 重算 |
| **Structural score** | **78.0%** | [74.2%, 81.4%] | 500 | 作者記錄：`summary.json` + 重算 |
| Gate 層（只看閘門決策） | NORM 79.2% / ABN 73.2% → 76.2% | [70.6%, 81.1%] | 500 | 作者記錄：`e2e_500_gate_only/20260729_084633/summary.json` |
| 平均延遲 / mean latency | 4,917 ms/張 | — | 500 | 作者記錄：`summary.json` `ms_per_image=4916.8` |
| 延遲中位數 / median latency | 34 ms/張 | — | 500 | 作者記錄：`per_image.jsonl`（265/500 被閘門短路） |
| 品質標記觸發 / flag raised | 57/500 = 11.4% | — | 500 | 作者記錄：`per_image.jsonl` `hallucination_risk` |

**閘門帶進來的增益與損耗（同一批 500 張的分解）/ What the gate buys and costs, decomposed on the
same 500 images** — 逐格從 `per_image.jsonl` 重算 / recomputed cell by cell:

| gt | gate 決策 / gate | CURE 有無 bbox | 張數 / count | 解讀 / reading |
|---|---|---|---|---|
| normal | normal | — | 198 | 閘門正確抑制 / correct short-circuit |
| normal | abnormal | 0 bbox | 33 | **二層救回**：閘門誤放行，CURE 自己沒吐框 |
| normal | abnormal | ≥1 bbox | 19 | 正常圖上的偽陽性框 / FP bbox on a normal image |
| abnormal | normal | — | 67 | **閘門漏診**，CURE 從未被呼叫 |
| abnormal | abnormal | 0 bbox | 24 | CURE 幻覺（有異常卻無框） |
| abnormal | abnormal | ≥1 bbox | 159 | 正常命中 / true positive |

由上表可直接讀出兩件事：NORM 側 198+33 = 231 → 92.4%；ABN 側只有 159 → 63.6%。
**把 CURE 加在閘門後面，讓 NORM 從 79.2% 升到 92.4%（+13.2pp），卻讓 ABN 從 73.2% 掉到 63.6%
（−9.6pp），淨效果只有 +1.8pp。**

---

## 3. 配對統計檢定 / Paired statistical tests

方法論在 `scripts/r34_final_mcnemar.py`：精確二項 McNemar（`scipy.stats.binom`）、Wald 95% CI 差分、
以及對不一致對數的可靠性分級（`n_disc < 10` 不可靠、`< 25` 受限）。下表數字由作者以同一批
`per_image.jsonl` 重算，採**兩系統一致的輸出層判準**（見第 6 節對腳本原有判準的說明）。

| 比較 / comparison | NORM | ABN | structural | discordant b, c | McNemar p | 判定 / verdict |
|---|---|---|---|---|---|---|
| CURE 生產管線 vs **Lingshu-7B `D_fewshot`（seed=42）** | 92.4% vs **98.8%** | **63.6%** vs 49.6% | **78.0%** vs 74.2% | 71, 52（n=500） | **0.104** | 總分差異**未達顯著** |
| └ 僅 NORM 子集合 | 92.4% vs 98.8% | — | — | 2, 18（n=250） | **0.0004** | Lingshu 顯著較佳（−6.4pp，CI [−10.0, −2.8]） |
| └ 僅 ABN 子集合 | — | 63.6% vs 49.6% | — | 69, 34（n=250） | **0.0007** | CURE 顯著較佳（+14.0pp，CI [+5.4, +22.6]） |
| CURE 生產管線 vs R32 gate-only | 92.4% vs 79.2% | 63.6% vs 73.2% | 78.0% vs 76.2% | 33, 24（n=500） | **0.289** | 生成層的淨增益**未達顯著** |

**繁中**：這是本倉最重要的誠實結論。兩個子集合的差異**各自顯著但方向相反**，加總後相互抵銷，
因此在 n=500 下「78.0% 對比 74.2%」**不能宣稱統計顯著**。生成層（CURE）帶來的 +1.8pp 相對純閘門的
優勢，同樣落在 CI 跨零的範圍內。本倉不宣稱 SOTA、不宣稱勝過任何公開模型。

**EN**: This is the repo's most important honest finding. The two subgroup differences are individually
significant but point in opposite directions and cancel out: at n=500 the 78.0% vs 74.2% gap is **not
statistically significant** (p = 0.104). The +1.8pp that the generation layer adds over a gate-only
baseline is likewise not significant (p = 0.289). No SOTA claim, no win claim over any public model.

來源產物 / sources: `results/e2e_50_cure_only_500/20260728_161934/`、
`results/e2e_500_lingshu7b_dfewshot_seed42/20260729_125738/`（`summary.json` 記錄
74.2% [68.44, 79.23]）、`results/e2e_500_gate_only/20260729_084633/summary.json`（76.2%）。

樣本對齊事實 / sample-alignment fact: `e2e_50_cure_only_500`、`e2e_500_gate_only`、
`e2e_500_lingshu7b_dfewshot_seed42` 三次執行的 500 個 image id **完全重疊**（逐一對齊），
而較早的 `e2e_500_lingshu7b_dfewshot/20260729_124450/` 與前兩者的重疊只有 **26/500**——
所以該次執行（73.4%）**不適用配對檢定**，只能當獨立重複觀察。這就是
`scripts/verify_e2e_lingshu7b_dfewshot_seed42.py` 存在的原因。

---

## 4. 收斂性：小樣本是樂觀錨 / Sample-size convergence: small samples were optimistic

| 評估規模 | NORM | ABN | structural | 產生腳本 / script | 產物 / artifact |
|---|---|---|---|---|---|
| 50 張（25+25） | 92.0% | 76.0% | **84.0%** | `scripts/verify_e2e_50.py` | `results/e2e_50/20260728_125010/` |
| 50 張（重跑，存真實座標） | 96.0% | 80.0% | **88.0%** | `scripts/verify_e2e_50.py` | `results/r34_real_bboxes/20260729_181401/` |
| 200 張（過渡） | — | — | 79.5%¹ | `scripts/verify_e2e_50.py` | 已歸檔，產物未隨倉發布 |
| **500 張（生產口徑）** | 92.4% | 63.6% | **78.0%** | `scripts/verify_e2e_50.py` | `results/e2e_50_cure_only_500/20260728_161934/` |

¹ 200 張的 79.5% 只有作者筆記記載，對應目錄未保留，**視為未經文件證據支持數值**，僅用於敘事連貫性。
¹ The 200-image 79.5% survives only in the author's notes; its directory was not retained, so it is
treated as **not artefact-backed** and kept only for narrative continuity.

**繁中**：同一套程式、同一個種子，僅樣本數不同，structural score 從 88% 一路掉到 78%。50 張時
binomial SE 約 6pp，500 張約 1.8pp，落差完全落在抽樣變異之內。**78.0% 是收斂後的估計，88% 是高側
抽樣。** 本倉選擇公開較難看但較可靠的數字。

**EN**: Same code, same seed, only n changes: 88% collapses to 78%. At n=50 the binomial SE is ~6pp,
at n=500 ~1.8pp, so the gap is within sampling noise. **78.0% is the converged estimate; 88% was a
high-side draw.** We publish the worse-looking but more defensible number.

---

## 5. Gate 校準與閾值消融 / Gate calibration and threshold ablation

**可直接在倉內查證 / verifiable inside the repo** — `docs/evidence/threshold.json.DEPRECATED`（與作者本機
`results/gate/threshold.json` 內容一致，檔名 `.DEPRECATED` 是因為 threshold 已寫進 checkpoint，推論端
不再讀該 JSON）：

| 欄位 / field | 值 / value |
|---|---|
| `auc` | 0.98262 |
| `calibration.threshold` | 0.05570 |
| `calibration.recall_abnormal` | 0.99573 |
| `calibration.recall_normal` | 0.60306 |
| `calibration.fp_rate` | 0.39694 |
| `encoder` / `pooling` / `feat_dim` | `microsoft/rad-dino` / `mean` / 768 |
| `target_recall` / `scale_pos_weight` | 0.995 / **6.0** |
| `sweep_total_sec` | 4.4 s |

**實作與可查證細節（`scripts/train_gate.py`）**：classifier 是 sklearn
`LogisticRegression(C=1.0, max_iter=2000, class_weight={0: 1.0, 1: scale_pos_weight})`，
80/20 **stratified** split（`random_state=42`），AUC 與門檻校準都在 **validation 20%** 上計算——
這正是校準宣稱 `recall_abnormal = 99.57%` 與端到端觀察值無法對上的原因之一（見第 7 節「未解矛盾」）。
本倉 **不使用** torch＋AdamW 訓練閘門（`docs/adr/ADR-005` 原文的 AdamW 段落已被勘誤標註）。

較早的 CLS-pooling 邏輯迴歸驗證（`scripts/verify_rad_dino_gate.py` → 作者留存
`results/verify_rad_dino_gate.json`）：n=12,000（train 9,600 / val 2,400）、AUC 0.9758、
accuracy 0.9258、`recall_abnormal` 0.8989、`recall_normal` 0.9370。

網格搜尋消融（`scripts/sweep_gate.py`，3 pooling × 3 pos_weight）在作者記錄中最佳為
mean + pos_weight=4.0 → AUC 0.9824、threshold 0.0425、`recall_normal` 0.5942。**但倉內校準檔顯示實際
部署的是 mean + pos_weight=6.0、threshold 0.0557**（AUC 0.9826），兩者相差 0.0132 的門檻與 0.9pp 的
`recall_normal`。本倉以**校準檔（0.0557）為準**，並把這個漂移列入待確認項。

Ablation summary / 消融重點 / key takeaways:

- **pooling 比架構參數更重要**：用 CLS 取代 masked mean pooling 會讓大量異常圖被推到極低機率，
  生成層永遠不會被觸發。實測證據：生產跑的 67 張閘門漏診中 **40 張的 `p_abnormal` 小數四位為 0.0**，
  而通過閘門的 183 張異常圖 `p` 中位數是 **1.0** —— 分佈是**雙峰饱和**，不是門檻附近的邊界問題。
- **降門檻救不了漏診**：漏診群離 0.0557 極遠（40/67 低於 0.00005），把 threshold 壓到接近 0 也只能
  回收邊界上的少量樣本，同時讓 NORM 側 92.4% 崩掉。這是我們把 78% 視為**結構性天花板**而非調參問題的
  主要原因。
- **pooling matters more than any gate hyper-parameter.** With CLS instead of masked mean pooling, many
  abnormal images collapse to near-zero probability and the generator is never reached. Evidence: of the
  67 gate misses in the production run, **40 have `p_abnormal` rounded to 0.0**, while the 183 passed
  abnormals have median `p = 1.0` — a **bimodal saturated** distribution, not a borderline-threshold issue.
- **Lowering the threshold cannot recover the misses.** The missed group sits far below 0.0557, so pushing
  the threshold toward zero rescues few cases and destroys the 92.4% normal suppression. This is why we
  treat 78% as a **structural ceiling**, not a tuning problem.

---

## 6. 失敗階段（老實記錄）/ Failed stages, stated plainly

### 6.1 CURE LoRA SFT（R24–R25）— 失敗，且方向是「越訓越差」

**繁中**：我們用 `scripts/train_phase2_grg_sft.py` 對 MedGemma-4B + CURE adapter 做 LoRA SFT
（VinDr 病灶短語 + normal 圖 `No finding.` 目標），三種配置都讓結構分數低於 zero-shot：

| 配置 | 訓練集 N:A | 取樣 | NORM `n_bbox=0` | ABN `n_bbox>=1` | structural | bbox label 多樣性 |
|---|---|---|---|---|---|---|
| CURE zero-shot（`clip=2.0`） | — | — | 96% | 80% | **88%**（50 張口徑） | 20+ 臨床詞 |
| v2 collapse（1,000 steps） | 50:50 | uniform | 100% | **0%** | 50% | 0 詞（永遠答 `No finding.`） |
| v4 lora-500 | 23:77 | WeightedRandomSampler abn×2 | 92% | 88% | 90% | 20+ 詞 |
| v5 lora-250 | 23:77 | WeightedRandomSampler abn×2 | **84%** | 88% | 86% | **1 詞：`finding`** |

三條根因（每一條都能在倉內程式碼找到對應防禦）：

1. **資料分佈不對齊**：VinDr 可用 grounded 樣本的 N:A ≈ 23:77，與 CURE 預訓分佈不同，模型被迫重學
   「正常」的先驗，NORM 抑制從 96% 掉到 84%。
2. **平均 loss 的長度偏誤**：normal 目標只有 1–3 token，異常目標 30–80 token。批量平均 loss 下，
   「永遠答 `No finding.`」是省力的局部最佳 → mode collapse。對策寫在
   `src/cxrxvlm/data/cure_grg_collate.py`（`SAMPLE_WEIGHT_ABNORMAL = 1.0` / `SAMPLE_WEIGHT_NORMAL = 0.5`）
   與 `scripts/train_phase2_grg_sft.py` 的 sampler 層加權（刻意**不**在 loss 上乘權重，以免破壞
   HuggingFace `ModelOutput` 介面）。
3. **前處理與訓練不一致**：SFT 訓練影像沒有做 CLAHE，推論卻做，等於自己製造域漂移。同一教訓也體現在
   `src/cxrxvlm/inference/preprocess.py` 的 `R29: clipLimit 3.0 → 2.0` 修正上。

另外觀察到 **lora-final collapse**：逐層權重 L2 差異只有 0.3%，但生成行為全壞。因此加了每 250 step
跑 20 張（10N+10A）的 mid-training bbox-rate 抽檢，以及「連續兩次下滑 ≥3% 才早停」的冷卻計數器。
**決策**：v4 lora-500 雖然 90%，但需 14 小時訓練、14GB checkpoint，且推論延遲 +40%；在 zero-shot 已
經 88%（小樣本）的前提下，我們放棄 SFT 路線，改用 zero-shot CURE + 閘門。這組數字來自作者實驗記錄，
對應的 `results/archive/r24_r25_v4_v5_sft_failed/` 目錄**未隨倉發布**，因此標為未經獨立複評。

**EN**: LoRA SFT on top of MedGemma-4B + CURE made the structural score worse than zero-shot in all three
configurations. Three mechanisms, each now defended in code: (1) VinDr's usable grounded ratio is ~23:77
N:A, mismatching CURE's pre-training prior, so normal suppression fell 96% → 84%; (2) mean-loss length bias
— the normal target is 1–3 tokens while an abnormal target is 30–80, so "always answer `No finding.`" is a
cheap local optimum (mode collapse), countered by `SAMPLE_WEIGHT_*` in `cure_grg_collate.py` plus sampler-level
oversampling (deliberately **not** a loss-layer weight, which would break the HF `ModelOutput` interface);
(3) training images skipped CLAHE while inference applied it — self-inflicted domain shift, the same lesson
behind the `clipLimit 3.0 → 2.0` fix. We also hit **lora-final collapse**: per-layer weight deltas of only
0.3% with completely broken generation, which motivated mid-training bbox-rate probes every 250 steps and a
two-consecutive-drop early-stop cooldown. Decision: v4 (90%) cost 14 h of training, a 14 GB checkpoint and
+40% inference latency, so we abandoned SFT in favour of zero-shot CURE behind the gate. These figures are
author-recorded; the corresponding archive directory is not shipped.

### 6.2 MedGemma 1.5 SigLIP gate（R33）— 失敗

**繁中**：假設是「MedGemma 1.5 的 SigLIP 視覺塔（1152-d，Google 官方 CXR 預訓，Chest ImaGenome
解剖定位是其訓練任務之一）會比 Rad-DINO 768-d 更適合當閘門」。以
`scripts/extract_mg15_features.py` 抽 12K 張特徵、`scripts/train_mg15_gate.py` 訓同樣的線性探針
（`unsloth/medgemma-1.5-4b-it`）。結果：**NORM 精確度趨近 0%**——閘門過度敏感，幾乎把所有正常圖都判成
異常，短路機制失效，等於沒有閘門。Rad-DINO 的雙峰飽和分佈反而更可用。
**決策**：R33 歸檔，gate 主體回到 Rad-DINO；MedGemma 1.5 只保留為「骨幹升級」選項，不再作為存在性判斷器。

**EN**: Hypothesis: MedGemma 1.5's SigLIP vision tower (1152-d, Google's CXR-pre-trained, with Chest
ImaGenome anatomy localization among its tasks) should gate better than Rad-DINO's 768-d features. We
extracted 12K-feature caches (`scripts/extract_mg15_features.py`) and trained the identical linear probe
(`scripts/train_mg15_gate.py`, `unsloth/medgemma-1.5-4b-it`). Result: **NORM precision collapsed toward 0%** —
the gate was oversensitive, routing nearly every normal image to the generator, which makes the short-circuit
worthless. Rad-DINO's saturated bimodal distribution turned out to be the more usable signal. R33 was archived;
MedGemma 1.5 remains only as a backbone-upgrade option, never as the existence gate.

### 6.3 Gate + MG1.5 + CURE fallback hybrid（R30 早期）— 失敗

**繁中**：想讓 MedGemma 1.5 當第二道判斷、CURE 兜底。實測 hybrid 86.7%（50 張口徑）**低於**同期
pure CURE 路徑，且 MG1.5 分支對該批次的 bbox 命中為 0，等於只是增加延遲與複雜度。該腳本已從倉庫移除，
僅在此記錄，不附程式碼、不附數字來源檔（產物未保留）。

**EN**: An early attempt to use MedGemma 1.5 as a second opinion with CURE fallback scored 86.7% on the
50-image probe, **below** the pure CURE path of the same period, with zero bbox hits from the MG1.5 branch —
added latency for no gain. The script was removed from the tree; we record the outcome without attaching code
or an unverifiable artifact.

### 6.4 R31 PG / Sampling fallback — 從預設降級為 opt-in

**繁中**：針對「閘門放行但 CURE 吐 0 框」的 57 張標記案例，R31 實作了 PG 定位重試與 3× sampling + IoU
投票（`inference/infer/cxrxvlm/inference/pipeline.py` 的 `_maybe_pg_fallback` / `_maybe_sampling_fallback`）。
它確實能救回部分案例，但代價是破壞 greedy decoding 的確定性，且需要額外一次或三次生成（每次 ~7s）。
**決策**：兩個開關保留但預設關閉（`--pg_fallback` / `--sampling_fallback`），生產路徑維持 R30 確定性行為。

**EN**: For the 57 flagged "gate passed, zero box" cases, R31 added a PG locate-retry and 3× sampling with IoU
voting. They do rescue some cases, but they break greedy-decoding determinism and cost one to three extra
generations (~7 s each). Both stay implemented but **off by default** (`--pg_fallback`, `--sampling_fallback`);
the production path keeps R30 behaviour.

### 6.5 Lingshu-7B 基線比較（R34）— 沒有贏

**繁中**：Lingshu-7B（Qwen2.5-VL 系的醫療 MLLM）在 zero-shot `A_baseline` 下的正常抑制率就高達 98.8%，
遠優於本系統；但異常側只有 49.6%。四輪 prompt tuning（`scripts/verify_e2e_lingshu7b.py`、
`scripts/verify_e2e_lingshu7b_dfewshot_seed42.py`）把它的 structural 從 73.4% 推到 74.2%，仍低於本系統的
78.0%，且差異不顯著（p = 0.104）。**結論**：在「正常圖不要框」這件事上，一個足夠強的通用醫療 MLLM
不需要我們的閘門就做到 98.8%；本系統的存在性優勢其實是**來自 CURE 的保守輸出**而非閘門獨創。這個結論
對我們不利，但它是資料裡讀出來的。

**EN**: Lingshu-7B (a Qwen2.5-VL-based medical MLLM) already reaches 98.8% normal suppression zero-shot, far
better than our system, while its abnormal side sits at 49.6%. Four rounds of prompt tuning
(`scripts/verify_e2e_lingshu7b.py`, `scripts/verify_e2e_lingshu7b_dfewshot_seed42.py`) lifted its structural
score from 73.4% to 74.2% — still below our 78.0%, and not significantly so (p = 0.104). **Uncomfortable
reading**: a strong general medical MLLM reaches 98.8% normal suppression with no gate at all, so part of our
"existence" advantage is CURE's conservativeness rather than the gate's 獨創性. We report it as the data shows.

### 6.6 phase1–4（LLaMA + 自訂 grounding loss + token bbox）— 整條路線被推翻

**繁中**：詳見 [adr/ADR-001](adr/ADR-001-grounded-cxr-vlm-architecture.md) → [ADR-003](adr/ADR-003-token-bbox-generation.md) → [ADR-005](adr/ADR-005-gate-before-generate.md)。根因是訓練資料以 `require_bbox=True` 篩掉正常圖，
模型從未見過正常 CXR，對任何輸入都吐框（100% FP）。該路線的 `src/cxrxvlm/models/`、`src/cxrxvlm/eval/`
已在今日倉庫中不存在。

**EN**: See [adr/ADR-001](adr/ADR-001-grounded-cxr-vlm-architecture.md) → [ADR-003](adr/ADR-003-token-bbox-generation.md) → [ADR-005](adr/ADR-005-gate-before-generate.md). Root cause: training data filtered normal images out with
`require_bbox=True`, so the model never saw a normal CXR and boxed everything (100% FP). That route's
`src/cxrxvlm/models/` and `src/cxrxvlm/eval/` no longer exist in this tree.

---

## 7. 誤差與可信度界線 / Error analysis and confidence bounds

| 界線 / bound | 說明 / statement |
|---|---|
| 指標涵蓋面 | structural score 不評估框的位置品質；本倉**沒有** IoU、mAP 或 radiologist 評審，不可據此推論定位能力 |
| 樣本重疊 | 500 張評估池取自 gate 訓練用的同一個 12,000 張 VinDr 池（非獨立 test split） |
| 單一資料集 | 全部評估來自 VinDr-CXR（英國/越南設備混合），未做跨域驗證 |
| 單一基線 | 只比了 Lingshu-7B 與 gate-only；CURE 官方論文口徑（幻覺率 8.78%）為作者轉述，未自行複現 |
| 4-bit 隨機性 | NF4 量化 + `do_sample=False` 在實務上穩定，但換卡/換 CUDA 版本不保證逐 bit 一致 |
| 統計口徑差異 | `scripts/r34_final_mcnemar.py` 對 CURE 讀 `gate_correct`（閘門層），對 Lingshu 讀 `correct`（輸出層），兩者不同層；本檔第 3 節改用一致的輸出層判準重算，並保留此差異作為已知腳本缺陷 |
| 未解矛盾 | 校準檔宣稱 `recall_abnormal = 99.57%`，端到端 500 張只觀察到 73.2%。可能原因：校準在 gate 自己的切分上做、評估池的異常定義（image-level「有任一病灶」）涵蓋大量細微病灶、或該次執行使用的 pooling 與 ckpt 不一致。**本倉無法從現有檔案分辨，列為待人工確認** |

**繁中（可信度界線一句話）**：這份結果能支撐的結論只有「在 VinDr 的 500 張平衡子集合上，
gate-before-generate 的存在性判斷達到 78.0%，且與 Lingshu-7B 的差距未達顯著」；它**不能**支撐任何診斷、
定位品質或臨床部署的結論。

**EN (confidence bound in one line)**: These results support only that, on a balanced 500-image VinDr subset,
gate-before-generate reaches 78.0% on existence judgement, with a non-significant gap to Lingshu-7B. They
support **no** claim about diagnosis, localisation quality, or clinical deployment.

---

## 8. 引用檔名索引 / Filename index used above

在倉內 / inside the repo: `docs/evidence/threshold.json.DEPRECATED`, `src/cxrxvlm/inference/preprocess.py`,
`src/cxrxvlm/inference/pipeline.py`, `src/cxrxvlm/inference/prompts.py`, `src/cxrxvlm/inference/postprocess.py`,
`src/cxrxvlm/data/cure_grg_collate.py`, `scripts/train_gate.py`, `scripts/sweep_gate.py`,
`scripts/verify_e2e_50.py`, `scripts/verify_e2e_gate_only.py`, `scripts/verify_e2e_lingshu7b.py`,
`scripts/verify_e2e_lingshu7b_dfewshot_seed42.py`, `scripts/r34_final_mcnemar.py`,
`scripts/train_phase2_grg_sft.py`, `scripts/train_mg15_gate.py`, `scripts/extract_mg15_features.py`,
`scripts/cleanup_vindr_missing_images.py`, `inference/infer/cxrxvlm/inference/config.py`,
`inference/infer/cxrxvlm/inference/pipeline.py`.

作者本機留存、未隨倉發布 / author-retained, not shipped (`results/` is gitignored):
`results/gate/threshold.json`, `results/gate/gate_model.pt`,
`results/e2e_50_cure_only_500/20260728_161934/{per_image.jsonl,summary.json,report.md}`,
`results/e2e_500_gate_only/20260729_084633/{per_image.jsonl,summary.json}`,
`results/e2e_500_lingshu7b_dfewshot_seed42/20260729_125738/{per_image.jsonl,summary.json}`,
`results/e2e_500_lingshu7b_dfewshot/20260729_124450/{per_image.jsonl,summary.json}`,
`results/e2e_50/20260728_125010/{per_image.jsonl,summary.json,report.md}`,
`results/r34_real_bboxes/20260729_181401/{per_image.jsonl,summary.json,report.md}`,
`results/verify_rad_dino_gate.json`.
