# 重現指南 / Reproduction Guide

**繁中**：本倉是**僅研究用途**的程式碼與文件，不含資料、權重與執行產物。以下每條指令都假設你在倉庫
根目錄，且已備好第 2、3 節的外部資源。
**EN**: This repo ships code and docs only — no datasets, no weights, no run artifacts. Every command below
assumes you are at the repository root and have prepared the external resources in sections 2 and 3.

---

## 1. 環境 / Environment

| 項目 / item | 值 / value |
|---|---|
| Python | 3.12（實測 3.12.10；推論包宣稱 3.10+ 可用） |
| 訓練端測試依賴 | 僅 `pytest`（不需要 torch） |
| 推論端測試依賴 | `pytest`, `numpy`, `pillow`, `requests`, CPU `torch` |
| 完整推論依賴 | `inference/infer/requirements.txt` |
| 完整訓練依賴 | 根目錄 `requirements.txt`（torch/torchvision/transformers/peft/bitsandbytes/timm…） |
| 硬體 / hardware | Gate 單層 < 2 GB VRAM；CURE 4-bit 峰值約 9 GB；訓練端原開發機為單卡 RTX 5090 32 GB（SM_120） |

```bash
# 訓練端測試 / core tests (torch-free, ~0.2s)
python -m pip install pytest
pytest

# 推論端測試 / inference tests (needs CPU torch)
python -m pip install pytest numpy pillow requests
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
cd inference/infer && pytest
```

**必讀 / must read**：兩端測試**必須分開跑在兩個 pytest 程序**。同一程序會因為 `src/cxrxvlm/` 與
`inference/infer/cxrxvlm/` 同名而互相陰影，收集階段直接報
`ModuleNotFoundError: No module named 'cxrxvlm.inference.config'`。細節見
[architecture.md 第 8 節](architecture.md)。

Both suites must run in **separate pytest processes**: `src/cxrxvlm/` and `inference/infer/cxrxvlm/` share a
package name, so a single process shadows one of them and collection aborts. See
[architecture.md, section 8](architecture.md).

```bash
# 全部 Python 檔案語法檢查 / syntax check of every .py file
python -m compileall -q .
```

## 2. Gated 模型授權 / Gated model access

**繁中**：`google/medgemma-4b-it` 是 **gated 模型**。作者**無法**也**不會**替你取得授權：你必須自己用
自己的 Hugging Face 帳號在模型頁閱讀並同意 Google Health AI Developer Foundations 使用條款，取得存取權，
然後登入。`pamessina/medgemma-4b-it-cure` 是掛在它上面的 LoRA adapter。本倉不對任何模型的授權狀態負責，
亦**不重新分發**任何權重。

**EN**: `google/medgemma-4b-it` is a **gated** model. Only you can authorise it for your own account: read and
accept the Google Health AI Developer Foundations terms on the model page, obtain access, then log in.
`pamessina/medgemma-4b-it-cure` is the LoRA adapter on top of it. This repo neither mirrors nor redistributes
any weights.

```bash
pip install "huggingface_hub>=1.0"
hf auth login                     # 或 huggingface-cli login
# 先在瀏覽器同意 google/medgemma-4b-it 的使用條款，再執行下一行驗證
hf auth whoami
```

首次推論會自動下載 `microsoft/rad-dino`（~340 MB）、`google/medgemma-4b-it`（~8 GB）、
`pamessina/medgemma-4b-it-cure`（~30 MB），進入 HF cache 後續跑直接復用。

## 3. Gate checkpoint / 閘門權重取得

閘門 checkpoint 預期位置 / expected location: `inference/infer/models/gate_model.pt`（約 9 KB，
**不入 Git**，`.gitignore` 已排除 `*.pt`）。兩條路：

```bash
# A) 從作者的 HF repo 下載（若該 repo 已公開）
hf download LawrenceBai/chestnote-gate gate_model.pt --local-dir inference/infer/models

# B) 自己重訓（需 VinDr-CXR，見第 4 節）
python scripts/train_gate.py --pooling mean --target_recall 0.995
# 產出 results/gate/gate_model.pt，再複製到 inference/infer/models/gate_model.pt
```

**注意 / caveat**：`scripts/train_gate.py` 的 `--pooling` 預設是 `cls`，而生產 checkpoint 的校準記錄是
`mean`。**一定要帶 `--pooling mean`**，否則推論端的 masked mean pooling 會與你的 ckpt 不一致，閘門會把
大量異常圖判成正常（這是本專案踩過的真實坑，見 `docs/results.md` 第 5 節）。
`inference/infer/scripts/sync_gate_model.py` 是研究側 → 部署側的 SHA256 同步工具（上面 B) 的捷徑）：
以倉庫根為基準把 `results/gate/gate_model.pt` 複製到 `inference/infer/models/` 並驗證 SHA256，
用法 `cd inference/infer && python scripts/sync_gate_model.py`。倉根過去另有一份同名腳本，指向
`../CXRxVLM_Inference/…` 這種不在此佈局的外部目錄，2026-12-01 隨重複的倉根 `infer/` 一併刪除。

## 4. 資料取得 / Dataset acquisition

授權與取得步驟的完整版在 [dataset-sources.md](dataset-sources.md)。訓練與評估只需要 VinDr-CXR：

```bash
# 目錄契約（所有腳本都以倉庫根為基準拼這些相對路徑）
data/vinbigdata/train.csv                                  # VinDr-SSX 15K 標註（image-level 標籤來源）
data/vindrcxr/vinbigdata-cxr-ad-coco/images/train/*.jpg     # COCO 轉檔後的影像（實測 12,000 張）
data/vindrcxr/vinbigdata-cxr-ad-coco/annotations/instances_train.json

# 缺圖清理（標註 15,000 id vs 實際 12,000 張影像）
python scripts/cleanup_vindr_missing_images.py
```

## 5. 端到端評估指令 / End-to-end evaluation

```bash
# 5.1 Gate 假設驗證（AUC > 0.94）
python scripts/verify_rad_dino_gate.py

# 5.2 閘門消融（3 pooling × 3 pos_weight）
python scripts/sweep_gate.py

# 5.3 生產 500 張（250 normal + 250 abnormal, seed=42, 需 GPU）
python scripts/verify_e2e_50.py \
  --gate_ckpt results/gate/gate_model.pt \
  --cure_adapter pamessina/medgemma-4b-it-cure \
  --output_root results/e2e_50_cure_only_500

# 5.4 Gate-only 上限（不需要 CURE，11 秒跑完 500 張）
python scripts/verify_e2e_gate_only.py --gate_ckpt results/gate/gate_model.pt

# 5.5 基線比較：Lingshu-7B（需自行同意該模型條款）
python scripts/verify_e2e_lingshu7b_dfewshot_seed42.py

# 5.6 配對檢定 / paired tests
python scripts/r34_final_mcnemar.py
```

**已知缺陷 / known defects（老實寫，未自行修改腳本邏輯）**：

1. `scripts/r34_final_mcnemar.py` 與 `scripts/verify_e2e_lingshu7b_dfewshot_seed42.py` 的 `REPO` 常數仍是
   本機絕對路徑（已被 `<LOCAL_PATH>` 佔位化，但目錄結構不存在於公開樹），直接執行無效。建議改成
   `REPO = Path(__file__).resolve().parents[1]`（本倉其他腳本皆已如此）。作者刻意**未**代為修改腳本，
   以免在未經複覈的情況下改動評估程式碼。
2. `r34_final_mcnemar.py` 參考了 `results/e2e_500_lingshu7b/20260729_113029/`（`A_baseline` 500 張），
   該產物**未保留**，因此腳本會在該行 `FileNotFoundError`；也因此 `docs/results.md` 第 3 節沒有收錄
   CURE vs A_baseline 的配對結果。
3. 同一腳本對 CURE 用閘門層判準、對 Lingshu 用輸出層判準（不同層），所以它印出的 p 值與
   `docs/results.md` 第 3 節的輸出層重算值不同。兩邊都列出來，是因為這正是腳本本身的老實狀態。
4. `scripts/generate_r34_figures.py`、`generate_quant_figures.py`、`generate_case_studies.py` 需要上述
   `results/` 產物與已刪除的 `docs/r34_figures/` 輸出目錄才能跑，屬於論文用繪圖腳本，非核心流程。
5. `docs/blueprints/cxrxvlm-v2.mmd` 與 `docs/adr/ADR-005` 描述的 `src/cxrxvlm/models/`、
   `src/cxrxvlm/eval/`、GRPO 精煉層與 Phase 1–4 模組**不存在於本倉**，屬於歷史藍圖；可執行的路徑以
   `docs/architecture.md` 為準。

## 6. 推論 / Inference

```bash
# 單圖（研究側 CLI）
python scripts/infer_cxr.py --image <path/to/xray.jpg> \
  --gate_ckpt results/gate/gate_model.pt --output_dir results/inference/

# 部署包 CLI（推薦）：在 inference/infer/ 下執行
cd inference/infer
python -m run --image ../../path/to/xray.jpg --output results/
python -m run --image_dir <dir> --output results/batch_001/ --append
# 旗標 / flags: --no_4bit, --pg_fallback, --sampling_fallback, --device cpu, --seed 42

# Web demo（Flask + SSE，繁中 UI，需 flask）
cd inference/infer && pip install -r demo/requirements.txt
python -m demo.app          # http://localhost:7860
```

輸出 / outputs: `<name>_annotated.png`、`<name>_result.json`、`per_image.jsonl`、`summary.json`，
其中 `meta` 含 `gate_p_abnormal`、`gate_threshold`、`n_bboxes_raw/filtered`、`hallucination_risk`、
`gate_ms/cure_ms/total_ms`、`cure_prompt_level`。

## 7. 重現公開數字的現實期待 / What reproducing the published numbers really requires

**繁中**：`docs/results.md` 的每一格都可以從 `per_image.jsonl` 重算——公式就在該檔第 1 節。但要做到
逐位數一致，你需要：同一份 VinDr 清理後池子、同一個 `gate_model.pt`（SHA256 相同）、相同的 transformers
版本、以及 `seed=42`。本倉**不做**「任何人都能復現相同數字」的保證；公開的是程式碼、定義與失敗歷程。
若你需要逐張對照，請開 Issue 與作者協調產物共享方式（不要把影像或標註貼進 Issue）。

**EN**: Every cell in `docs/results.md` is recomputable from `per_image.jsonl` using the formulas in its
section 1. Bit-exact reproduction additionally requires the same cleaned VinDr pool, the same
`gate_model.pt` (SHA256), the same `transformers` version, and `seed=42`. This repo makes **no** promise that
the numbers are reproducible by a third party out of the box; what is published is code, definitions, and the
failure history. If you need per-image comparison, open a GitHub Issue to arrange artifact sharing — please do
not paste images or annotations into Issues.

## 8. CI 行為 / CI behaviour

`.github/workflows/ci.yml` 有兩個 job：`core`（僅裝 `pytest`，跑 `compileall`、倉庫根 `pytest`，
實測 19 passed，再跑 `tools/zh_variant_scan.py` 繁體字形閘門）與 `inference`（裝 CPU torch 後在
`inference/infer` 跑 `pytest`，實測 113 passed）。
CI **不會**跑任何需要 GPU、gated 權重或資料的腳本；`scripts/verify_*` 與 `scripts/train_*` 只在 CI 中被
`compileall` 覆蓋到語法層級。
