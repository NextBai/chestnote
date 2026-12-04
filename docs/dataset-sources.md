# 資料集與模型來源 / Dataset & Model Provenance

> **繁中**：本倉**不含任何醫學影像、標註檔或權重**。這裡記錄的是「每份資料從哪來、授權是什麼、
> 為什麼不能放進 Git」。所有路徑都是相對倉庫根的目錄契約，腳本直接引用它們。
> **EN**: This repository contains **no medical images, no annotation files and no weights**. This document
> records where each dataset comes from, under what licence, and why it cannot live in Git. The paths below
> are the directory contract that the scripts in `scripts/` and `src/cxrxvlm/data/` actually read.

**臨床聲明 / clinical statement**：以下資料僅供研究與系統展示，本專案**並非醫療器材**，其輸出
**不得用於臨床診斷**。原始資料集的醫療影像即使可公開下載，也不代表本專案取得任何臨床授權。

---

## 1. 為何資料不進 Git / Why nothing ships in Git

| 理由 / reason | 說明 / detail |
|---|---|
| 平台限制 | GitHub Free 的 LFS 只有 10 GiB 儲存＋10 GiB 月流量，單檔上限 100 MB；VinDr COCO 轉檔約 3.8 GB、PadChest-GR 影像 parquet 約 70 GB，**不可能**走 LFS |
| 授權限制 | VinDr-CXR、PadChest、MIMIC-CXR 皆屬研究用途資料，再分發受原條款約束；gated 模型的授權綁定**個人** HF 帳號，無法轉移 |
| 個資風險 | 胸部 X 光＋報告屬健康資料，即便來自公開競賽資料集，重新打包上傳仍是對受試者的二次散布 |
| 設計決定 | 因此本倉採「**程式碼＋文件＋可重現指令**」發布，權重放 Hugging Face（`LawrenceBai/chestnote-gate`），資料一律由使用者自行取得 |

`.gitignore` 已排除 `data/`、`results/`、`*.pt`、`*.pth`、`*.onnx`、`*.png` 產物與 HF cache；這不是防呆，
而是發布前提。

## 2. 主訓練／評估資料：VinDr-CXR（實際被本倉程式碼讀取）

| 項目 | 內容 |
|---|---|
| 來源 | Kaggle `vinbigdata/vinbigdata-chest-xray-abnormalities-detection`（VinDr 官方競賽資料），本倉使用其 COCO 轉檔鏡像 `phamchienunc/vindr-cxr-coco` |
| 授權 | VinDr-CXR 採 **CC BY-NC 4.0 / 研究用途**（非商業）；使用時須依原競賽條款標示來源 |
| 規模（本倉程式碼內記載） | 14 類病灶、約 29k annotations、12k train images，其中 8,489 張無 ann（作為 negative），見 `src/cxrxvlm/data/vinbigdata.py` |
| 目錄契約 | `data/vinbigdata/train.csv`（image-level 標註，`class_id 14 = No finding`）<br>`data/vindrcxr/vinbigdata-cxr-ad-coco/images/train/*.jpg`<br>`data/vindrcxr/vinbigdata-cxr-ad-coco/annotations/instances_train.json` |
| 在本倉的用途 | Gate 訓練與校準（`scripts/train_gate.py`、`scripts/sweep_gate.py`）、假設驗證（`scripts/verify_rad_dino_gate.py`）、500 張端到端評估抽樣池（`scripts/verify_e2e_50.py`） |
| 已知資料缺陷 | 標註檔列了 **15,000** 個 image_id，但轉檔後只有 **12,000** 張影像存在。`scripts/cleanup_vindr_missing_images.py` 會備份 `train.csv.full`、重寫 `train.csv`（剔除 13,447 筆標註列）並輸出 `data/vinbigdata/cleanup_audit.json`。**本倉所有端到端數字都取自清理後的 12,000 張池子**，且該池同時是 gate 的訓練池，因此並非獨立 test split（見 `docs/results.md` 第 7 節） |

取得步驟 / acquisition:

```bash
pip install -U kaggle
kaggle datasets download -d phamchienunc/vindr-cxr-coco -p data/_dl --unzip
# 解壓縮後，把 COCO 目錄放到 data/vindrcxr/vinbigdata-cxr-ad-coco/
# image-level 標註（train.csv）放到 data/vinbigdata/train.csv
python scripts/cleanup_vindr_missing_images.py
```

## 3. 曾規劃／部分實作的資料（未用於發布數字）

`src/cxrxvlm/data/` 保留了完整的 loader 程式碼，但**本倉公布的指標沒有使用它們訓練**；列在這裡是為了
讓架構文件與程式碼對得上，並避免讀者誤以為這些資料也是本展示的實驗基礎。

| 資料集 | 載入模組 | 授權與取得 | 狀態 |
|---|---|---|---|
| PadChest-GR（sentence↔bbox） | `src/cxrxvlm/data/padchest_gr.py`、`grounded_datasets.py` | 原始 PadChest 需簽署研究使用協議；社群鏡像 `YeonJuJean/PadChest-GR`（標註 parquet 12,694 行）、`JasonZZ0601/PadChest-GR-Xray`（含影像 parquet，約 70 GB，標示 Apache-2.0） | 規劃為 GRG SFT 核心；**發布數字以 CURE zero-shot 為主**，SFT 階段失敗（見 `docs/results.md` 第 5 節）。鏡像屬社群上傳、授權鏈不完整，**發表前需重新確認** |
| MIMIC-CXR（報告文本） | `src/cxrxvlm/data/mimic.py` | MIMIC-CXR 官方需 PhysioNet CITI + DUA；本倉 docstring 記錄的是 Kaggle ICCV 子集（train csv 235 MB） | 僅作為語言底規劃（docstring 記 19,956 abnormal / 44,630 normal）；**本倉未以此訓練發布模型** |
| VinDr per-annotation 訓練集 | `src/cxrxvlm/data/vindr_train.py` | 同 VinDr-CXR | 供 GRG SFT 使用（`include_normal=True` 時納入 8,489 張正常圖） |
| RSNA Pneumonia Detection | 無對應模組（僅規劃） | Kaggle 競賽條款（CC BY-NC 4.0 研究用途） | 未實作，`src/cxrxvlm/data/__init__.py` 標記為 YAGNI 延後 |
| XBench（grounding 評估） | 無對應模組（僅規劃） | `github.com/Roypic/Benchmarkingattention`，其 7 個底層資料集免認證 | 未實作；本倉因此**沒有**獨立的跨資料集 grounding 基準數字 |

**誠實界線 / honesty bound**：上表「授權」欄位是**依來源頁面轉述**，作者未逐一取得書面授權證明；
PadChest-GR 與 MIMIC 的社群鏡像尤其如此。若你要把本倉的任一分支用於發表或二次分發，請回到官方頁面
重新核可條款，並移除鏡像依賴。

## 4. 模型與權重來源 / Models and weights

| 模型 ID（程式碼內字串） | 角色 | 授權／存取條件 | 出現在 |
|---|---|---|---|
| `microsoft/rad-dino` | Gate 視覺骨幹（ViT-B/14，凍結） | MIT（HF model card 標示） | `scripts/train_gate.py`、`inference/infer/cxrxvlm/inference/config.py`、`src/cxrxvlm/inference/pipeline.py`、`inference/infer/cxrxvlm/inference/pipeline.py` |
| `google/medgemma-4b-it` | 報告生成骨幹 | **GATED**：需自行在 Hugging Face 同意 Google Health AI Developer Foundations 條款並取得存取權 | `scripts/infer_cxr.py`、`scripts/train_phase2_grg_sft.py`、`inference/infer/cxrxvlm/inference/config.py` |
| `pamessina/medgemma-4b-it-cure` | CURE grounded-report LoRA adapter（第三方上傳） | 掛在 gated 的 MedGemma 之上使用；授權依原上傳者標示，**本倉不重新分發** | 同上 |
| `unsloth/medgemma-1.5-4b-it` | 失敗實驗（MedGemma-1.5 特徵閘門、hybrid 第二道） | 同 MedGemma 系（gated） | `scripts/extract_mg15_features.py`、`scripts/train_mg15_gate.py` |
| `lingshu-medical-mllm/Lingshu-7B` | 對比基線（zero-shot） | 依該模型 HF 頁面條款，同樣需要帳號同意 | `scripts/verify_e2e_lingshu7b.py`、`scripts/verify_e2e_lingshu7b_dfewshot_seed42.py` |
| `LawrenceBai/chestnote-gate` | **本專案產出**：769 參數 gate checkpoint + 校準記錄 | MIT（隨本倉程式碼）；不含任何影像資料 | `docs/reproduction.md` 第 3 節 |

## 5. 第三方智慧財產聲明 / Third-party notice

**繁中**：本倉程式碼引用上述公開模型與資料集的**名稱與識別碼**，僅用於研究再現；不複製、不鏡像、
不重新授權任何第三方權重或影像。若任一權利人認為本倉的文件描述有誤，請開 GitHub Issue 聯絡
`NextBai`，作者會立即修正或下架該段落。

**EN**: This repository only *references* public model identifiers and dataset names for reproducibility. It
does not copy, mirror, or re-license any third-party weights or images. If you are a rights holder and believe
a description here is inaccurate, open a GitHub Issue to `NextBai`; the author will correct or remove it.

## 6. 引用這些資料 / Citing the underlying data

若你在本專案之上產出成果，請同時引用資料集原論文與模型技術報告，而不是只引用本倉：VinDr-CXR
(Ng et al., *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations*, 2022)、
PadChest-GR / MAIRA-2、MIMIC-CXR (Johnson et al., 2019)、MedGemma (Google, 2024/2025)、
CURE (CVPR 2026)、Lingshu (2025)。本倉自身的 BibTeX 在 `README.md` 第 10 節。
