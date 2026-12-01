# cxr-grounded-report — Gate-Before-Generate：先用 769 個參數決定「有沒有異常」，再讓 MedGemma 畫框

![CI](https://github.com/NextBai/cxr-grounded-report/actions/workflows/ci.yml/badge.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/cxrxvlm-gate)

> **僅研究用途・非醫療器材・不得用於臨床診斷／Research use only・Not a medical device・Not for clinical diagnosis.**
> 本倉不含醫學影像、標註檔與模型權重，只發布程式碼、測試與技術文件。

## 1. 一行定位／Positioning

一個「**先判有沒有、再生成寫什麼**」的胸部 X 光結構性報告生成系統：閘門決定存在性，語言模型只負責
已被允許存在的那件事。屬於電機／資訊相關課程專題與論文研究的公開成果。

A "decide-existence-first" grounded chest X-ray reporting system: the gate owns the existence decision, the
language model only describes what the gate allowed to exist. Public output of a coursework／thesis research
project.

## 2. 一句話摘要／Abstract

**繁中**：胸部 X 光報告生成系統最容易犯的錯不是「框不準」，而是「不該框的時候框了」；我們把這個
**存在性判斷**從語言模型裡抽出來，交給一個凍結 `microsoft/rad-dino`＋單層線性探針（僅 **769** 個可訓練
參數）的閘門，正常影像直接結構性短路、物理上不可能出現偽陽性框，只有通過閘門的影像才送入
`google/medgemma-4b-it`＋CURE adapter 產生報告與 `[cx,cy,w,h]` 定位框。在 VinDr-CXR 清理後池子的
500 張平衡樣本（250 normal＋250 abnormal，seed=42）上，**結構分數 78.0%**（Wilson 95% CI 74.2%–81.4%），
正常抑制 **92.4%**、異常至少一框 **63.6%**；但相對純閘門基線只有 **+1.8pp**，McNemar **p = 0.289**，
**未達統計顯著**——這個負面事實是本展示的主要內容之一。

**EN**（same three sentences）：The dominant failure of chest-X-ray report generation is not an inaccurate
box but a box that should not exist. We lift that **existence decision** out of the language model and give it
to a gate of 769 trainable parameters (frozen Rad-DINO backbone＋one linear probe): normals are structurally
short-circuited so a false-positive box becomes physically impossible, and only gate-passing images reach
MedGemma-4B＋CURE. On 500 balanced VinDr-CXR images the structural score is 78.0% (Wilson 95% CI
74.2–81.4%), normal suppression 92.4%, abnormal hit 63.6% — yet the gain over the gate-only baseline is
+1.8pp with McNemar p = 0.289, **not significant**, and that unfavourable finding is part of the showcase.

## 3. 重點成果／Key Results

- **量化了閘門的增益與損耗**：同一批 500 張逐張分解（來源：作者留存的
  `results/e2e_50_cure_only_500/20260728_161934/per_image.jsonl`），CURE 讓 NORM 從 79.2% 升到 **92.4%**
  （+13.2pp），卻讓 ABN 從 73.2% 掉到 **63.6%**（−9.6pp），淨增益僅 +1.8pp。
- **公開較難看但較可靠的數字**：同一套程式、同一個 seed，n=50 測得 88.0%、n=500 收斂到 78.0%
  （`docs/results.md` 第 4 節）；本倉選擇 **78.0%** 作為主指標，並保留 50 張的高估值作為抽樣變異教材。
- **記錄了四次失敗並寫出根因與決策**：CURE LoRA SFT 越訓越差（平均 loss 的長度偏誤→mode collapse、
  標籤崩潰成單一 `finding`）、MedGemma-1.5 閘門 NORM 精確度趨近 0%、hybrid 86.7% 低於同期 pure CURE、
  R31 PG／sampling fallback 因破壞 greedy 確定性而降級為 opt-in（`docs/results.md` 第 6 節）。
- **把不確定性算給你看**：Wilson 95% CI、精確二項 McNemar、Wald 95% CI 差分與不一致對數可靠性分級
  （`scripts/r34_final_mcnemar.py`）；與 Lingshu-7B 的 78.0% vs 74.2% 差距 **p = 0.104，不顯著**。
- **交付可執行的推論與展示**：部署包 `inference/infer/`（CLI＋Flask/SSE Web demo，繁中介面）與
  **132 個通過的測試**（訓練端 19＋推論端 113，見第 7 節）。

## 4. 架構／Architecture

```mermaid
flowchart LR
    A["原始影像／input X-ray"] --> B["載入＋前處理／preprocess<br/>load_image_unicode_safe<br/>CLAHE clip=2.0 → 448×448"]
    B --> C["Stage 1 閘門／gate<br/>Rad-DINO ViT-B/14 frozen<br/>masked mean pooling 768-d<br/>Linear(768→1)+sigmoid"]
    C -->|"p < 0.0557"| D["結構性短路／short-circuit<br/>固定正常報告＋0 bbox"]
    C -->|"p ≥ 0.0557"| E["Stage 2 生成／generate<br/>medgemma-4b-it (gated)<br/>+ CURE LoRA, 4-bit NF4<br/>greedy, max 512 tok"]
    E --> F["解析＋NMS／postprocess<br/>cxcywh→xyxy, 尺寸過濾<br/>同 label 以面積為 proxy"]
    D --> G["輸出／InferenceResult<br/>report + bboxes + meta"]
    F --> G
    G --> H["疊框 PNG＋JSONL／annotated + per_image"]
```

兩層互補的設計意圖與實際失效模式寫在 [`docs/architecture.md`](docs/architecture.md)；被推翻的歷史路線
（三層特徵注入、token-bbox 端到端、自訓 phase1–4）保留在 `docs/adr/`，對應程式碼已從本倉移除。

## 5. 結果表／Results

主指標為**結構分數**（只問有沒有框，不問框得準不準；無 IoU／mAP）。評估切分：VinDr-CXR 清理後訓練池
12,000 張，`seed=42` 分層抽 250 normal＋250 abnormal；**該池與 gate 訓練池重疊，故 gate 數字為 in-sample**。
每個數字的產生腳本、產物檔名與可信度標記見 [`docs/results.md`](docs/results.md)。

| 指標／metric | 值／value | Wilson 95% CI | n／split | 產生腳本（倉內）／source |
|---|---|---|---|---|
| NORM `n_bbox == 0` | **92.4%** | [88.4%, 95.1%] | 250 normal／VinDr | `scripts/verify_e2e_50.py` |
| ABN `n_bbox >= 1` | **63.6%** | [57.5%, 69.3%] | 250 abnormal／VinDr | `scripts/verify_e2e_50.py` |
| **Structural score** | **78.0%** | [74.2%, 81.4%] | 500／平衡抽樣 | `scripts/verify_e2e_50.py` |
| Gate-only（無生成層） | 76.2% | [70.6%, 81.1%] | 500／同一批 | `scripts/verify_e2e_gate_only.py` |
| Lingshu-7B `D_fewshot`（基線） | 74.2% | [68.4%, 79.2%] | 500／image id 逐一對齊 | `scripts/verify_e2e_lingshu7b_dfewshot_seed42.py` |
| Gate val AUC／門檻 | 0.98262／0.05570 | — | validation 20%／VinDr（非獨立 test） | `docs/evidence/threshold.json.DEPRECATED` |
| 校準 recall_abnormal／recall_normal | 0.99573／0.60306 | — | validation 20%／VinDr（同上） | 同上 |
| 平均／中位延遲 | 4,917 ms／34 ms 每張 | — | 500（265 張被短路） | `scripts/verify_e2e_50.py` |
| 品質標記觸發 | 57/500 = 11.4% | — | 500 | `inference/infer/cxrxvlm/inference/pipeline.py` F-17 |

**配對檢定（同一批 500 張、輸出層一致判準）**：CURE vs Lingshu-7B p = **0.104**（不顯著）、
CURE vs gate-only p = **0.289**（不顯著）；分層看 NORM 子集合 Lingshu 顯著較佳（p = 0.0004）、
ABN 子集合本系統顯著較佳（p = 0.0007），**兩個方向相反、加總抵銷**。本倉**不主張 SOTA**，
也不主張勝過任何公開模型。

## 6. 快速開始／Quick Start

```bash
# ① 安裝依賴（訓練端測試只需 pytest）
python -m pip install -r requirements.txt        # 完整訓練／推論依賴
python -m pip install pytest                     # 或只跑訓練端測試

# ② 取得權重（gate checkpoint 放 Hugging Face；MedGemma 屬 gated 模型，需你自行同意條款）
pip install -U "huggingface_hub"
hf auth login                                    # 先在瀏覽器同意 google/medgemma-4b-it 條款
hf download LawrenceBai/cxrxvlm-gate gate_model.pt --local-dir inference/infer/models

# ③ 執行推論或測試
cd inference/infer && python -m run --image path/to/xray.jpg --output results/   # 部署包 CLI
pytest                                            # 訓練端 18 個測試（倉庫根）
cd inference/infer && pytest                      # 推論端 113 個測試（需 CPU torch）
```

Web demo：`cd inference/infer && pip install -r demo/requirements.txt && python -m demo.app`。
完整環境、訓練、評估與已知腳本缺陷見 [`docs/reproduction.md`](docs/reproduction.md)。

## 7. 測試與 CI／Testing

| 套件／suite | 指令／command | 結果／result | 涵蓋範圍／scope |
|---|---|---|---|
| 訓練端（torch-free） | `pytest`（倉庫根） | **19 passed** | bbox 解析、NMS、CURE GRG collate、煙霧測試、發布閘（倉內無 Coding Agent 檔）、倉內 GitHub／Hugging Face 連結只走白名單 |
| 推論端（CPU torch） | `cd inference/infer && pytest` | **113 passed** | config、preprocess、pipeline、postprocess、result、visualize、utils、smoke |
| 語法檢查 | `python -m compileall -q .` | exit 0 | 全部 `.py` |
| 繁體字形閘門 | `python tools/zh_variant_scan.py` | `[OK] 未發現簡體字形` | 全倉文字檔（`.md`／`.py`／`.mmd`／`.yml`／`.gitignore`／`LICENSE`）逐碼位比對簡體專用字形 |

GitHub Actions（`.github/workflows/ci.yml`）拆成 `core` 與 `inference` 兩個 job，原因是倉庫同時存在
`src/cxrxvlm/` 與 `inference/infer/cxrxvlm/` 兩份**同名套件**：同一 pytest 程序收集兩邊測試會因名稱綁定
而直接中斷（`ModuleNotFoundError: No module named 'cxrxvlm.inference.config'`）。繁體字形閘門掛在
`core` job 的測試之後，因為它是純文字檢查、不需要 torch，失敗時能直接指出第幾行的哪個字形。
CI **跳過**所有需要
GPU、gated 權重或資料集的測試；上述數字為實測（Python 3.12.10，公開發布樹，不含資料與權重）。

## 8. 資料授權／Data Licensing

本倉**不隨倉發布任何醫學影像、標註檔或權重**：訓練與評估只用 VinDr-CXR（研究用途、需自行下載），
PadChest-GR／MIMIC-CXR 的載入器雖在倉內，但公布的數字未以它們訓練；`google/medgemma-4b-it`、
`pamessina/medgemma-4b-it-cure`、`lingshu-medical-mllm/Lingshu-7B` 皆需使用者以自己的 HF 帳號同意條款。
細節與取得步驟見 [`docs/dataset-sources.md`](docs/dataset-sources.md)。

## 9. 限制與免責／Limitations & Disclaimer

- **非臨床**：僅研究用途，非醫療器材，不得用於診斷或任何臨床決策；正常路徑的固定文字即帶有
  `[AI-generated, requires physician review.]`，`meta["hallucination_risk"]` 只是**強制人工複閱**的觸發標記，
  不是風險估計值。
- **指標涵蓋面**：結構分數不評估框的位置品質，本倉**沒有** IoU、mAP 或放射科醫師評審；92.4% 不等於
  「判對正常」，63.6% 不等於「找到病灶」。
- **資料偏差與可重現界線**：全部評估來自單一資料集（VinDr-CXR）且與 gate 訓練池重疊，非獨立 test
  split；多數端到端數字為**作者記錄（未經獨立複評）**，評估產物 `results/` 未隨倉發布，逐位數重現需要
  相同 checkpoint、transformers 版本與 seed。
- **架構上限已被自己驗證**：漏診群體離門檻極遠（67 張漏診中 40 張 `p_abnormal` 四捨五入為 0.0），
  因此 78% 是**結構性天花板**而非調參問題；降門檻會同時摧毀 92.4% 的正常抑制。

## 10. 引用與授權／Citation & License

```bibtex
@misc{cxr_ground_report_2026,
  title  = {Gate-Before-Generate: A 769-Parameter Existence Gate for Grounded Chest X-Ray Report Generation},
  author = {Bai, Lawrence and others},
  year   = {2026},
  note   = {Course project / thesis research artefacts, preprint status: not peer reviewed.
            Research use only; not a medical device.},
  url    = {https://github.com/NextBai/cxr-grounded-report}
}
```

**作者角色**：本倉由 `NextBai`（個人學術網站 <https://nextbai.github.io>）單獨維護，涵蓋資料管線、閘門
訓練與校準、推論部署包、評估腳本與文件。前置階段（phase1–4 的 LLaMA grounding 路線）與若干資料處理
工作有課程夥伴參與，其貢獻以 `docs/adr/` 的決策紀錄保留，未逐檔署名；本倉不將他人貢獻表述為個人獨立
成果。聯絡與問題回報請用 **GitHub Issues**（不提供 Email）。

**授權**：程式碼與文件採 [MIT](LICENSE)。本授權**不涵蓋**任何第三方模型權重與醫學資料集，其條款見
[`docs/dataset-sources.md`](docs/dataset-sources.md)；亦**不構成**任何醫療、臨床或商業適用的保證。
