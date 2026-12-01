# 架構與資料流 / Architecture & Data Flow

> 本檔描述**目前倉庫裡真的存在且可執行**的程式碼。歷史上被推翻的路線（token-bbox 端到端、
> 三層特徵注入、自訓偵測器）記錄在 `docs/adr/`（決策紀錄）與
> [results.md 第 5 節](results.md)（失敗階段），其對應模組已從本倉移除，因此不在本文出現。
>
> This file describes only what is present and runnable in this repository. Superseded routes
> (token-bbox end-to-end, three-level feature injection, self-trained detector) are recorded in
> `docs/adr/` and [results.md, section 5](results.md); their modules were deleted from the tree and
> therefore do not appear here.

---

## 1. 一句話架構 / One-line summary

**繁中**：一張胸部 X 光先經過一個只有 769 個參數的 Rad-DINO 線性閘門（gate）判斷「有無異常」；
被判為正常的影像直接結構性短路輸出空 bbox 報告，只有通過閘門的影像才會送入 MedGemma-4B + CURE
adapter 產生「文字報告 + `[cx,cy,w,h]` 定位框」，再經解析與 NMS 輸出。

**EN**: A chest X-ray first passes through a 769-parameter Rad-DINO linear probe gate that decides
abnormal-vs-normal. Images judged normal are structurally short-circuited to an empty-bbox report;
only gate-passing images reach MedGemma-4B + the CURE adapter, which emits a grounded report with
`[cx,cy,w,h]` tokens that are parsed and NMS-filtered into final boxes.

The design claim is **gate-before-generate**: existence is decided by a deterministic, auditable
component *before* a generative model is allowed to produce any box at all.

---

## 2. 資料流 / Data flow

```mermaid
flowchart LR
    A["CXR 影像 / input X-ray (JPG, PNG)"] --> B["載入 / load_image_unicode_safe<br/>PIL 主、cv2 fallback"]
    B --> C["前處理 / cure_preprocess<br/>CLAHE clip=2.0 + resize 448"]
    C --> D["Stage 1 閘門 / gate<br/>Rad-DINO ViT-B/14 frozen<br/>masked mean pooling 768-d<br/>Linear(768,1)+sigmoid"]
    D -->|"p < threshold (0.0557)"| E["結構性短路 / short-circuit<br/>No acute findings + 0 bbox"]
    D -->|"p >= threshold"| F["Stage 2 生成 / generate<br/>google/medgemma-4b-it<br/>+ pamessina/medgemma-4b-it-cure<br/>4-bit NF4, greedy, max 512 tok"]
    F --> G["解析 / parse_grg_output<br/>cxcywh → xyxy, 尺寸過濾"]
    G --> H["NMS / nms_filter<br/>IoU>0.5 同 label 抑制, area proxy"]
    H --> I["視覺化 / save_annotated<br/>疊框 PNG"]
    E --> J["InferenceResult<br/>report + bboxes + meta"]
    I --> J
```

實作對應 / implementation map:

| 步驟 / step | 訓練端（研究側）/ training side | 推論端（部署包）/ inference package |
|---|---|---|
| 載入與前處理 | `src/cxrxvlm/inference/preprocess.py` | `inference/infer/cxrxvlm/inference/preprocess.py` |
| Gate 推論 | `src/cxrxvlm/inference/pipeline.py` `_gate_predict` | `inference/infer/cxrxvlm/inference/pipeline.py` |
| 常數 | `src/cxrxvlm/inference/prompts.py` | `inference/infer/cxrxvlm/inference/config.py` |
| bbox 解析 / NMS | `src/cxrxvlm/inference/postprocess.py` | `inference/infer/cxrxvlm/inference/postprocess.py` |
| 結果結構 | `src/cxrxvlm/inference/result.py` | `inference/infer/cxrxvlm/inference/result.py` |
| 疊框輸出 | `src/cxrxvlm/inference/visualize.py` | `inference/infer/cxrxvlm/inference/visualize.py` |
| CLI 批次評估 | `scripts/verify_e2e_50.py`, `scripts/verify_e2e_gate_only.py` | `inference/infer/run.py` |
| Web UI | — | `inference/infer/demo/app.py`（Flask + SSE） |

---

## 3. Stage 1：Rad-DINO linear probe gate

**繁中**：視覺骨幹 `microsoft/rad-dino`（ViT-B/14，86.6M，凍結）抽出 `last_hidden_state` 後，
以 attention mask 加權做 **mean pooling**（768 維），再接 `Linear(768→1)+sigmoid` 得到
`P(abnormal)`。只有這 769 個參數被訓練，訓練標籤採 VinDr-CXR 官方「No finding」image-level 定義：
一張圖所有標註列都是 `No finding` 才算正常。門檻校準採用「在 `recall_abnormal >= 0.995`
（不漏診）前提下最大化 `recall_normal`」的掃描式搜尋，而非固定 0.5。

**EN**: The frozen `microsoft/rad-dino` ViT-B/14 backbone produces patch/CLS hidden states which are
**attention-masked mean pooled** into a 768-d vector, then scored by `Linear(768→1)+sigmoid`. Only
these 769 parameters are trained. Labels come from VinDr-CXR's official *No finding* class at image
level (an image is normal only if every annotation row is `No finding`). The threshold is calibrated
by scanning candidates that satisfy `recall_abnormal >= 0.995` first, then maximise `recall_normal` —
deliberately not a fixed 0.5.

Key invariants (all asserted by tests):

- `DEFAULT_GATE_THRESHOLD = 0.5` is only a fallback; the real value is read from the checkpoint key
  `threshold` (F-09). A missing key triggers a warning, see `pipeline.py` `_load_gate`.
- Pooling must match training. `scripts/train_gate.py --pooling` defaults to `cls`, while the shipped
  calibration record and the inference pipeline use `mean`. Re-train with `--pooling mean` to stay
  consistent; `inference/infer/tests/test_smoke.py` asserts the pipeline uses the attention mask.
- 訓練腳本 / training: `scripts/train_gate.py`（含 CLS 特徵快取復用）、
  `scripts/sweep_gate.py`（3 pooling × 3 pos_weight 網格）。
- 假設驗證 / assumption check: `scripts/verify_rad_dino_gate.py`（AUC>0.94 門檻）。
- **實際配方 / shipped recipe**：sklearn `LogisticRegression(C=1.0, max_iter=2000,`
  `class_weight={0:1, 1:scale_pos_weight})`，80/20 stratified split、`random_state=42`，
  AUC／門檻皆在 validation 20% 上計算。`docs/adr/ADR-005` 原文提到的 torch＋AdamW 路線**未**用於
  進場 checkpoint，該處已加勘誤說明。

## 4. Stage 2：MedGemma-4B + CURE GRG

**繁中**：`google/medgemma-4b-it`（**gated 模型**，需使用者自行在 Hugging Face 同意條款並取得存取權）
加上 `pamessina/medgemma-4b-it-cure` LoRA adapter，以 4-bit NF4 QLoRA 載入（`double_quant`、
`compute_dtype=bfloat16`），`do_sample=False`、`max_new_tokens=512`。輸出格式為 CURE GRG 風格
`"{phrase} [cx,cy,w,h]. {phrase} [cx,cy,w,h]. ..."`。system / user prompt 依 `p_abnormal` 動態切換
（`p >= 0.7` 走繁中「詳盡」指引，其餘走英文低門檻指引），這是 R34 prompt-tuning 階段的產物。

**EN**: `google/medgemma-4b-it` (**gated** — every user must accept the license on Hugging Face and
obtain access themselves) plus the `pamessina/medgemma-4b-it-cure` LoRA adapter, loaded in 4-bit NF4
QLoRA (`double_quant`, `compute_dtype=bfloat16`), decoded greedily with `max_new_tokens=512`. Output
follows the CURE GRG pattern `"{phrase} [cx,cy,w,h]. ..."`. The system/user prompt switches on
`p_abnormal` (`>= 0.7` → Traditional-Chinese "be exhaustive" guidance, otherwise the English
low-threshold guidance), a result of the R34 prompt-tuning stage.

## 5. 後處理 / Post-processing

**繁中**：正則掃出所有四浮點 token → `cxcywh` 轉 normalized `xyxy` 並 clip 到 [0,1]；label 取該 token
前方最近一段句子（連續框共用同一 label）；邊長 <0.5% 圖邊或面積 <0.01% 圖表面積的框被視為解析雜訊剔除。
NMS 因 GRG 沒有 confidence，改用 **bbox 面積作 proxy score**，且**只抑制同 label 的重疊框**
（不同病灶如心臟與主動脈可以合法重疊），label 比對不分大小寫（F-04）。

**EN**: A regex scans every four-float token, converts `cxcywh` → clipped normalized `xyxy`, and
assigns as label the nearest preceding sentence fragment (consecutive boxes inherit it). Boxes below
0.5% edge or 0.01% area are dropped as parsing noise. Because GRG emits no confidence, NMS uses
**box area as the proxy score** and suppresses **only same-label** overlaps (heart vs. aorta may
legitimately overlap), case-insensitively (F-04).

## 6. 品質標記與安全防護 / Quality flags and safety rails

**繁中**：`pipeline.py` 的 F-17 對「閘門判異常」的影像檢查五種風險：輸出 0 bbox、生成文字為空、
label 全不在 23 個已知 VinDr 類別內、`p_abnormal` 落在門檻 ±0.1、生成失敗。命中即寫入
`meta["hallucination_risk"]`，作為**強制人工複閱**的觸發條件，而不是自動下結論。正常路徑的固定文字
為 `No acute cardiopulmonary findings. [AI-generated, requires physician review.]`（F-16）。
本系統為**僅研究用途，非醫療器材，不得用於臨床診斷**。

**EN**: F-17 checks five risk conditions for gate-passed images: zero boxes, empty text, all labels
outside the 23 known VinDr classes, `p_abnormal` within ±0.1 of the threshold, or generation failure.
A hit writes `meta["hallucination_risk"]` to force **mandatory human review**; it never converts into
an autonomous diagnosis. The normal path returns the fixed string
`No acute cardiopulmonary findings. [AI-generated, requires physician review.]` (F-16).
**Research use only. Not a medical device. Must not be used for clinical diagnosis.**

## 7. 訓練端資料管線 / Training-side data pipeline

| 模組 / module | 角色 / role | 檔案內記載的規模 / scale stated in-file |
|---|---|---|
| `src/cxrxvlm/data/vinbigdata.py` | COCO 偵測載入（eval / DETR-style） | 14 類、29k annotations、12k train images，其中 8489 張無 ann 作 negative |
| `src/cxrxvlm/data/vindr_train.py` | per-annotation 攤平的訓練樣本 | COCO xywh pixel → xyxy normalized |
| `src/cxrxvlm/data/grounded_datasets.py` | 同圖分組的 grounded dataset | `include_normal=True` 把 normal 圖以 `findings=[]` 餵入 |
| `src/cxrxvlm/data/cure_grg_collate.py` | CURE GRG SFT collate | normal 目標為 `"No finding."`；abnormal:normal loss 權重 1.0:0.5 |
| `src/cxrxvlm/data/padchest_gr.py` | PadChest-GR 配對載入 | 標註 parquet 12,694 行；影像 parquet 約 70 GB |
| `src/cxrxvlm/data/mimic.py` | MIMIC-CXR 報告載入（語言補充） | Kaggle ICCV 子集，train csv 235 MB |

`scripts/cleanup_vindr_missing_images.py` 記錄了一個重要的資料事實：標註檔列了 15,000 個 image_id，
但轉檔後只有 12,000 張影像存在，因此 3,000 張（20%）會被剔除並留下 audit report。**本倉所有端到端
數字都是在這 12,000 張的清理後池子上抽樣得到的。**

`scripts/cleanup_vindr_missing_images.py` documents a material data fact: the annotation file lists
15,000 image ids while only 12,000 converted images exist, so 3,000 (20%) are dropped with an audit
report. **All end-to-end numbers in this repo are drawn from the cleaned 12,000-image pool.**

## 8. 兩個 `cxrxvlm` 套件與 CI 為何拆成兩個 job / Two `cxrxvlm` packages and why CI runs two jobs

**繁中**：本倉有兩個以 `cxrxvlm` 為名的套件——訓練端的 `src/cxrxvlm/` 與部署端的
`inference/infer/cxrxvlm/`。兩者刻意不同步：前者隨論文迭代，後者鎖在 R30 production
（自述版本日期 2026-07-30），常數模組、例外處理與測試各自演化。

**這兩個同名套件不能在同一個 pytest 程序裡一起收集**：倉庫根的 `pytest.ini` 用 `testpaths = tests`
把收集範圍限死，`inference/infer/pytest.ini` 則把 `inference/infer` 放進 `sys.path`；若在同一程序收集
兩邊測試，`cxrxvlm` 名稱會先綁到其中一個目錄，實測結果為
`ModuleNotFoundError: No module named 'cxrxvlm.inference.config'`（收集階段直接中斷）。**這就是 CI 拆成
`core` 與 `inference` 兩個 job 的原因**（見 `.github/workflows/ci.yml`）。

**歷史：曾經有第三份。** 2026-12-01 之前，倉庫根另有一棵 `infer/`，是 R30 部署包的較舊複製，經逐檔
比對確認它與 `inference/infer/` 已有 10 個同路徑檔案漂移（下表為判定依據）。較舊那份已整棵刪除，
讀者不必再判斷「該跑哪一個」：

| 證據 / evidence | 已刪除的 `infer/` | 保留的 `inference/infer/` |
|---|---|---|
| 自述版本日期 / self-declared date（`README.md` 末行） | 2026-07-29 | **2026-07-30** |
| 常數集中化管理 / centralised constants | 無 `config.py`，常數內嵌 `pipeline.py` | **有 `cxrxvlm/inference/config.py`** |
| 例外處理 / exception handling | `except Exception`（寬） | F-03 收窄為 `(OSError, ValueError, ...)`，並加 F-08 降級標記 |
| 測試 / tests | 無 `tests/`、無 `pytest.ini` | **8 個測試檔、113 個測試、自有 `pytest.ini`** |
| Web demo | 無 | `demo/`（Flask + SSE + i18n） |
| Gate README 範例片段的 pooling | 用 `last_hidden_state[:, 0]`（CLS） | 明確註明「本倉 ckpt 用 mean pooling 訓練（非 CLS）」 |

舊快照唯一無法取代的檔案是閘門校準快照 `models/threshold.json.DEPRECATED`。部署包在執行期不讀它
（`config.py` 的 F-09 已把同檔標為 dead file，門檻一律以 checkpoint 內的 `threshold` 為準），它留下的
理由只剩一個：讓 README 與 `docs/results.md` 引用的 AUC 0.98262／門檻 0.05570 能在倉內查證。因此它
改放 `docs/evidence/threshold.json.DEPRECATED`。同步工具同理：倉根那份 `scripts/sync_gate_model.py`
指向一個不在此佈局的外部目錄，同樣刪除，只保留 `inference/infer/scripts/sync_gate_model.py`
（用法見 `docs/reproduction.md` 第 3 節）。

**EN**: Two packages carry the name `cxrxvlm` — `src/cxrxvlm/` on the training side and
`inference/infer/cxrxvlm/` in the deployment package (pinned to R30 production). They are deliberately
not kept in sync, and they cannot be collected in one pytest process: the root `pytest.ini` restricts
collection to `tests`, while `inference/infer/pytest.ini` puts `inference/infer` on `sys.path`; a shared
run binds `cxrxvlm` to one directory and aborts with
`ModuleNotFoundError: No module named 'cxrxvlm.inference.config'`. That is why CI runs two jobs. Until
2026-12-01 a third copy sat at the repo root (`infer/`), an older snapshot of the R30 package whose ten
same-path files had already drifted (table above). It has been deleted, so there is exactly one
inference tree to run. Its one irreplaceable file — the gate-calibration snapshot
`models/threshold.json.DEPRECATED`, a dead file at runtime per F-09 — now lives at
`docs/evidence/threshold.json.DEPRECATED`, keeping the published AUC/threshold figures verifiable inside
the repo. The duplicate root `scripts/sync_gate_model.py`, which pointed at a directory that does not
exist in this layout, was removed with it.

## 9. 未實作的設計項目 / Design items not implemented here

**繁中**：ADR 與 blueprint 提到的 GRPO existence reward、OFF-CLIP 對比預訓、Perceval token-level
penalty、size-stratified 評估與 `src/cxrxvlm/models/`、`src/cxrxvlm/eval/` 皆未隨本倉發布（前者屬
MVP 之後的可選精煉層，後者屬被推翻的 phase1-4 代碼，2026-07-27 的死代碼清理已移除）。本倉不對其
效果做任何聲稱。

**EN**: The GRPO existence reward, OFF-CLIP contrastive pre-training, Perceval token-level penalty,
size-stratified evaluation, `src/cxrxvlm/models/` and `src/cxrxvlm/eval/` mentioned in historical
records are not shipped (the first group was deferred beyond MVP; the second belonged to the superseded
phase1-4 route and was removed during the 2026-07-27 dead-code cleanup). No claims are made about them.
