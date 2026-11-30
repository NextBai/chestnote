# ADR-004 — Grounded Report Generation (Phase 4, MAIRA-2 路線)

- **Date**: 2026-07-22
- **Status**: Superseded by [ADR-005](./ADR-005-gate-before-generate.md)（v2 Gate-Before-Generate 取代 phase4 warm-start 自 phase3 token-bbox 路線）
- **Task Level**: L3（架構級新路線，偏離 ADR-003 class-conditional 論文 ckpt）
- **Related ADR**: [ADR-003](ADR-003-token-bbox-generation.md)（Path A 基礎，phase4 warm-start 自 phase3_full.pt）
- **Related Blueprint**: `docs/blueprints/grounded-report-gen.mmd`（新增，已刪除: ADR-005 取代）
- **Superseded By**: [ADR-005](./ADR-005-gate-before-generate.md)（2026-07-23 作者裁, MedGemma+CURE 取代自訓 phase4）

## Context（背景與動機）

### 展示目標與 ckpt 能力落差

作者目標：WebApp 上傳一張 CXR → 模型輸出**放射報告文字 + 病灶 bbox 定位**（報告內嵌 bbox），即完整 grounded report generation 展示。

ADR-003 定稿的 `phase3_full.pt` 是 **class-conditional grounder**，非 grounded report generator：

| 作者要的 | phase3_full.pt 能力 | 落差 |
|---|---|---|
| 上傳圖 → 自動生成報告 | 只會 prompt→bbox（"There is {cls}."→bbox），不會 圖→報告 | 根本落差 |
| 報告內嵌 bbox | 訓練序列是 phrase+bbox（短 class phrase 非 report） | 根本落差 |
| 自動找病灶（detection） | 只做 grounding，不判存在性 | 協議本質 |
| 多病灶定位 | 每類 1 bbox（eos=bbox_end 停在第一個） | 需啟 E3 多 bbox |

根因（`PathACollate`）：訓練目標是 `[視覺] + [phrase prompt] + [start,x1,y1,x2,y2,end]`，prompt 是短 class phrase，模型只學「給定 class 名 → 吐 1 bbox」。

### SOTA 資料真相（tavily 查證 MAIRA-2，2026-07-22）

MAIRA-2 grounded reporting 訓練資料（HuggingFace 官方表）：

| Dataset | ungrounded | grounded | 來源 |
|---|---|---|---|
| MIMIC-CXR | 55,218 | 595 | MS-CXR（PhysioNet 認證）|
| PadChest | 52,828 | 3,122 | PadChest-GR（作者已有 9813）|
| USMix | 118,031 | 53,613 | 私有 |

三個顛覆性發現：

1. **PadChest-GR 就是 MAIRA-2 的 grounded reporting 訓練資料**（Microsoft Project MAIRA 官方頁面背書：「PadChest-GR...can be used to train radiological reporting models」）。作者手上 9813 > MAIRA-2 的 3122，**無需認證**。
2. **MAIRA-2 grounded report 本質 = phrase grounding 混入 ungrounded report**。grounded 樣本佔比極低（1%~6%），多數報告句無 bbox。所謂 grounded RRG 並非「每句都有 bbox」，而是「報告中病灶句內嵌 bbox」。
3. **MAIRA-2 MIMIC grounded 僅 595 樣本**（MS-CXR）。作者不申 MS-CXR 只損失 595 樣本，不致命。

### 資料層阻塞的解除

初判「無報告+bbox 配對資料」被查證推翻：PadChest-GR = SOTA 合法 grounded RRG 訓練資料。MAIRA-2 方法 = PadChest-GR（grounded phrase）混 MIMIC（ungrounded report）聯合訓練，**正是作者已有的 Phase 3 聯合訓練架構**。落差不在資料，在 collate 與訓練目標。

## Decision（決策）

採 **Phase 4：Grounded Report Generation（MAIRA-2 路線）**，基於 ADR-003 Path A warm-start。

### 合成策略：B — PadChest 同圖多 finding（語義正確）

不申 MS-CXR 無法造「MIMIC 長報告 + 真實 bbox」（bbox 與報告不同圖 = 錯位教壞模型）。三策略評估：

| 策略 | 方法 | 可行性 |
|---|---|---|
| A 跨圖拼接 | MIMIC 報告骨架 + PadChest bbox 句植入（不同圖） | ✗ 語義錯位 |
| **B PadChest 同圖** | PadChest 一圖多 finding 句，每句內嵌對應 bbox，拼成該圖 grounded 報告 | ✅ 語義正確 |
| C 偽標 MIMIC | CheXbert 抽 MIMIC label + 借 VinDr 同類 bbox | △ 假接地 |

**策略 B 定案**（作者 2026-07-22 裁）：PadChest 同圖所有 finding 句各內嵌 bbox，拼成該圖 grounded 報告。bbox 與句描述同圖同病灶，真實對齊。天然支援多 bbox（同句多 bbox = 同病灶多標註區，3709 組）。

### 資料實證（任務 #1 查證）

- PadChest-GR：2010 張不重複圖，1914 張多 finding（≥2），最多 26 findings/圖
- 同句多 bbox 3709 組 = 同病灶多標註區，天然多 bbox 素材
- 三 split parquet 齊全（train/valid/test）
- VinDr lesion：label 非句（"Lung Opacity"），須包成 "There is {cls}." 句；MIMIC：純報告無 bbox

### Collate 設計：GroundedReportCollate

| 樣本類型 | 訓練序列（目標輸出）|
|---|---|
| PadChest 同圖多 finding | `[vis] + [prompt] + [sent1 <bbox> sent2 <bbox> ...]`（多句多 bbox）|
| VinDr lesion | `[vis] + [prompt] + [There is {cls}. <bbox>]`（包句+ bbox）|
| MIMIC 純報告 | `[vis] + [prompt] + [報告文字]`（ungrounded，學語言底）|

- prompt = "Generate a radiology report."（固定，學「圖→報告」非「class→bbox」）
- 多 bbox：同句多 bbox 連續內嵌 `<start x1 y1 x2 y2 end><start x1 y1 x2 y2 end>`
- eos：**改 `tok.eos`**（非 bbox_end），讓模型生成完整報告後自停（3c 多 bbox 前提）

### 推論改動

- prompt = "Generate a radiology report."
- `eos_token_id = tok.eos`（非 bbox_end）
- `max_new_tokens = 256`（容納長報告+多 bbox）
- 解碼用 `ids_to_bboxes` 取所有 bbox（已支援多 bbox，ADR-003 E3 啟用）

### 接續：warm-start phase3_full.pt

phase3_full.pt 已學會「圖→bbox 座標 token 生成」（validity 100%）。phase4 改 collate 後 warm-start，模型只需學「bbox 內嵌進報告句」而非重新學座標生成。新 ckpt `phase4_grounded_report.pt`，不覆蓋 phase3（論文定稿 ckpt 保留）。

## Tradeoffs（權衡）

- **得**：達成作者展示目標（圖→報告+內嵌 bbox）；對齊 MAIRA-2 SOTA 路線；資料合法（PadChest-GR 官方背書）；天然多 bbox；warm-start 收斂快。
- **失**：報告風格為 PadChest finding 句拼接，非 MIMIC 長報告風格（不申 MS-CXR 的代價）；mIoU 0.232 上限不變（改的是生成非定位精度）；偏離已定稿 class-conditional 論文 ckpt（phase4 為展示用，不取代論文 phase3）。
- **vs 策略 C**：C 造 MIMIC 風格長報告但 bbox 假接地（教壞模型）；B 報告風格非 MIMIC 但 bbox 真實。誠實選 B。

## Consequences（後果）

- **立即**：新增 `GroundedReportCollate` + `train_phase4_grounded_report.py` + `eval_phase4_grounded_report.py`；phase3 ckpt 與論文不動。
- **中期**：phase4 訓練（warm-start，預期 < phase3 49h）→ 驗證圖→報告+bbox → WebApp（後段，本 ADR 範圍外）。
- **長期**：phase4 為展示 ckpt，論文發表仍以 phase3 size-stratified 為主軸。若 reviewer 要求 grounded RRG 比較，phase4 可作為附帶能力展示。

## Open Risks

| # | 風險 | 嚴重度 | 緩解 |
|---|---|---|---|
| R14 | eos 改 tok.eos 後模型不停止（無限生成） | 🟡 中 | max_new=256 硬截斷；煙霧測試觀察停止行為；必要時加 rep penalty |
| R15 | warm-start 後報告生成與 bbox 生成衝突（phase3 bbox 壓過報告）| 🟡 中 | PadChest 同圖多 finding 提供報告+bbox 共存樣本；MIMIC 學純報告；prompt 改 "Generate report" 觸發報告模式 |
| R16 | PadChest 報告風格非臨床長報告 | 🟡 低 | 誠實標註為 phrase-grounding 風格；MAIRA-2 亦 phrase-level 混入 |
| R17 | 多 bbox 評估須匈牙利匹配（當前 seg-map union） | 🟢 低 | seg-map union 即多 bbox IoU，無需匈牙利（eval_phase3 已用）|

## 2026/07/22 資料脈絡理清 + RTX 5090 最佳化實測

### 三隱憂實測處理

**隱憂 1 — max_len 安全性（策略 B 26 findings 圖截斷）**：
實測 PadChest 300 圖抽樣序列長度：mean 76 / p50 62 / p90 141 / p99 220 / max 335。`max_len=256` 容納 **99.0%** 圖（僅 3 張 19+ findings 極端圖截斷尾部 bbox，不致命）。MIMIC 報告 p99 229 < 256 亦安全。**max_len=256 定案**。

**隱憂 2 — 分布偏移（PadChest finding 列表 vs MIMIC 臨床段落）**：
全量配置 MIMIC 44191 佔 82% 樣本，grounded 僅 18%。但 phase1 已用同 44191 MIMIC 學報告生成，phase4 warm-start phase3 已繼承，MIMIC 在 phase4 邊際價值低。**減 MIMIC 至 15000**（作者裁）：總樣本 24541，grounded 佔比 39%，MIMIC 仍保語言底防報告退化。比例：PadChest 6030(25%) + VinDr 3511(14%) + MIMIC 15000(61%)。

**隱憂 3 — eos 行為（tok.eos 不停止）**：
訓練序列末加 `tok.eos`（GroundedReportCollate 已實作），模型學「報告結束→吐 eos」。推論 `eos_token_id=tok.eos` + `max_new=256` 硬截斷保險。Step3 驗證生成自然停止，必要時加 `repetition_penalty=1.2`。

### RTX 5090 最佳化 profile（compute-bound 定論）

| 項 | 實測 | 證據 |
|---|---|---|
| GPU util | 96-97% 滿載 | nvidia-smi dmon 穩態抽樣 |
| 瓶頸 | compute-bound | 97% util，dataloader 非瓶頸 |
| num_workers 0→2 | 無效 | 實測穩態持平 + Windows spawn 開銷（與 phase3 不同：phase3 seq=14 短 dataloader-bound 才有效）|
| FA3 | 不可行 | Windows+cu128+sm_120 編譯失敗，SDPA 已走 flash kernel |
| torch.compile | 無效 | HANDOFF 實測 + phase4 動態 shape recompile |
| batch2 | 崩潰 | HANDOFF：CUDA illegal memory access |
| 關 ckpt | crawl | HANDOFF：phase3 關ckpt 38GB crawl 43×，phase4 seq 更長風險更高 |

**結論**：s/step 7.66 為物理牆壁，軟體最佳化已窮盡。唯一有效交付最佳化 = 減 MIMIC 量（44191→15000，省 15.5h，2ep 28.6h→13.1h）。peak 12.14GB（22GB 餘裕，WDDM 安全）。

### 戰略重定位（不投論文純展示）

2026/07/22 作者裁：**不投 AAAI 2027，專案轉純展示**。SOTA 查證 CURE (CVPR 2026 Oral) 已用同資料集同任務做出更強 grounded RRG（IoU+0.35），本專案 grounded RRG 路追不上。phase4 定位為「自己模型能跑出 圖→報告+bbox」的展示，非超越 SOTA。phase1-3 不重構（保留為 warm-start 地基 + size-stratified 能力備用）。

## Next Steps

1. 新增 `GroundedReportCollate`（PadChest 同圖多 finding 合成 + VinDr 包句 + MIMIC 純報告）。
2. `train_phase4_grounded_report.py`（warm-start phase3 + 新 collate + eos 改 tok.eos）。
3. 煙霧測試 5 step（驗 s/step + peak VRAM，WDDM 約束）。
4. 全量訓練 → `phase4_grounded_report.pt`。
5. `eval_phase4_grounded_report.py`（prompt="Generate report." + eos=tok.eos + max_new=256）驗證。
6. WebApp（後段，獨立任務）。

## 參考來源（2026/07/22 tavily 查證）

- MAIRA-2 訓練資料表（HuggingFace microsoft/maira-2）：https://huggingface.co/microsoft/maira-2
- MAIRA-2 論文（arXiv 2406.04449）：https://arxiv.org/html/2406.04449v1
- Project MAIRA PadChest-GR 背書：https://www.microsoft.com/en-us/research/project/project-maira/tools
