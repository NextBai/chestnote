# CXRxVLM Infer — R30 production 隨地部署包

雙層 Gate-Before-Generate 推論,單一資料夾可移植到任何 RTX 3090+ 工作站。

包含:
- **核心推論套件** `cxrxvlm/` (pipeline / 前後處理 / config)
- **Web demo** `demo/` (Flask + SSE,繁中 UI)
- **CLI 入口** `run.py` (單張 / 批次)

> **R30 production 指標** (VinDr-CXR 500 張, seed=42)
> - Gate recall_abnormal 99.6% / recall_normal 60.3% (threshold 0.0557)
> - CURE ~5s/張, 4-bit NF4 QLoRA, VRAM peak ~9 GB
> - 詳見 `run.py --help` 與 R34 論文

---

## 0. 環境需求

| 元件 | 最低 | 建議 |
|---|---|---|
| VRAM | 10 GB (Gate + CURE 4-bit) | 12 GB+ |
| 磁碟 | ~25 GB (模型首次下載) | 50 GB+ |
| Python | 3.10+ | 3.11 |
| CUDA | 12.x | 12.8 |
| 網路 | 首次需 HF 下載 (gated: 需登入 `google/medgemma-4b-it`) | |

## 1. 安裝 (5 分鐘)

```bash
# 1. 安裝依賴 (lockfile 保證版本一致)
pip install -r requirements.txt

# 2. 登入 HuggingFace (gated model 需授權)
huggingface-cli login
# 接受 google/medgemma-4b-it 授權: https://huggingface.co/google/medgemma-4b-it

# 3. 確認 gate ckpt 在位 (或從研究側同步)
ls models/gate_model.pt   # 9 KB
# 若不在,從研究側同步:
python infer/scripts/sync_gate_model.py
```

**首次跑**會自動下載:
- `microsoft/rad-dino` (~340 MB)
- `google/medgemma-4b-it` (~8 GB)
- `pamessina/medgemma-4b-it-cure` (~30 MB LoRA)

下載後放 HF cache, 後續跑直接讀快取。

## 2. CLI 推論 (`run.py`)

```bash
# 單張
python -m run --image chest_xray.jpg --output results/

# 批次
python -m run --image_dir ./imgs/ --output results/batch_001/
```

**輸出**:
- `results/<name>_annotated.png` — 疊框原圖
- `results/<name>_result.json` — 完整結果
- `results/per_image.jsonl` — 累積所有結果 (1 行/張)
- `results/summary.json` — 統計摘要

**範例輸出**:
```
  verdict       : ABNORMAL
  gate_p_abn    : 0.9234
  n_bbox        : 2
  report        : Cardiomegaly [0.21,0.45,0.18,0.16]. No acute cardiopulmonary findings.
  latency       : gate=87.3ms cure=4521.4ms total=4608.7ms
```

**進階旗標**:

| 旗標 | 效果 | 何時用 |
|---|---|---|
| `--no_4bit` | CURE 用 fp16 (需 ~16GB VRAM) | 想要更穩定生成品質時 |
| `--pg_fallback` | R31 PG opt-in (救 hallucination) | R30 baseline 已穩,通常不需要 |
| `--sampling_fallback` | R31 Sampling IoU vote | 想再榨 1-2pp 但犧牲 deterministic |
| `--device cpu` | 強制 CPU 推論 (慢 50x) | 沒有 GPU 的除錯用 |

## 3. Web demo (`demo/`)

```bash
# 安裝額外依賴
pip install -r demo/requirements.txt

# 啟動 (預設 :7860,可用 PORT=xxxx 覆寫)
python -m demo.app

# 瀏覽器開 http://localhost:7860
```

詳細見 [`demo/README.md`](demo/README.md)。

## 4. Python API

```python
import sys
sys.path.insert(0, ".")  # infer/ 根目錄

from cxrxvlm.inference import CXRInferencePipeline

pipe = CXRInferencePipeline(
    gate_ckpt="models/gate_model.pt",
    load_cure_in_4bit=True,        # 4-bit NF4 QLoRA (建議)
    seed=42,
)

# 單張
result = pipe.run("chest_xray.jpg", output_dir="results/")

print(result.report_text)
print(f"Verdict: {'NORMAL' if result.is_normal else 'ABNORMAL'}")
for bb in result.bboxes:
    print(f"  {bb.label}: ({bb.x1:.2f}, {bb.y1:.2f}) → ({bb.x2:.2f}, {bb.y2:.2f})")

# 只跑 Gate (不載 CURE, 200x 速度, 0.35 GB VRAM)
import torch
from transformers import AutoImageProcessor, AutoModel
from cxrxvlm.inference.preprocess import load_image_unicode_safe

processor = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
encoder = AutoModel.from_pretrained("microsoft/rad-dino").cuda().eval()
ckpt = torch.load("models/gate_model.pt", map_location="cuda", weights_only=True)
linear = torch.nn.Linear(768, 1).cuda()
with torch.no_grad():
    linear.weight.copy_(ckpt["weight"])
    linear.bias.copy_(ckpt["bias"])

img = load_image_unicode_safe("chest_xray.jpg")
inp = processor(images=img, return_tensors="pt").to("cuda")
# 注意:本倉 ckt 用 mean pooling 訓練(非 CLS),見 cxrxvlm/inference/pipeline.py
with torch.no_grad():
    feat = encoder(**inp).last_hidden_state.mean(dim=1)
    p = torch.sigmoid(linear(feat.float())).item()
print(f"P(abnormal) = {p:.4f} | verdict: {'ABN' if p >= ckpt['threshold'] else 'NORM'}")
```

## 5. 部署到新機器 checklist

- [ ] `pip install -r requirements.txt` 成功
- [ ] `huggingface-cli login` 完成 + 接受 `google/medgemma-4b-it` 授權
- [ ] `models/gate_model.pt` 在位 (9 KB) — 可用 `python infer/scripts/sync_gate_model.py` 同步
- [ ] `python -m run --image test.jpg --output /tmp/test_out/` 跑通
- [ ] VRAM 監控 < 12 GB (4-bit 模式)
- [ ] Latency: Gate ~100ms + CURE ~5s = ~5.1s/張 (RTX 5090)

## 6. 輸入圖要求

- **格式**: JPG/PNG (RGB 自動轉灰階處理)
- **解析度**: 建議 ≥512×512, 自動 resize 到 448×448 (CURE 訓練解析度)
- **前處理**: 內建 CLAHE clipLimit=2.0 + ImageNet norm
- **建議**: 原始 DICOM 建議先做 lung window (width 1500, center -600)

## 7. 輸出欄位定義

```python
@dataclass
class InferenceResult:
    report_text: str              # 文字診斷 (1-2 句)
    bboxes: list[BBox]            # 陽性病灶 bbox (normalized xyxy)
    annotated_image_path: str     # 疊框原圖路徑 (None=normal)
    is_normal: bool               # gate 判定
    meta: dict = {
        "gate_p_abnormal": float,    # Rad-DINO 機率
        "gate_threshold": float,     # 0.0557
        "n_bboxes_raw": int,         # 解析出 bbox 數
        "n_bboxes_filtered": int,    # NMS 後
        "hallucination_risk": str,   # "abnormal_no_bbox" 等
        "gate_ms": float,
        "cure_ms": float,
        "total_ms": float,
        "cure_prompt_level": str,    # "high" | "low" (見 demo/README.md)
    }
```

## 8. 已知限制 (R30 production)

| 限制 | 影響 | 解法 |
|---|---|---|
| **ABN 漏報 26.8%** | Rad-DINO 結構性上限 (gate 雙峰重疊區) | 降 threshold → 犧牲 precision |
| **CURE hallucination** | 0 bbox but gate=abn case | `--pg_fallback` (R31 opt-in) |
| **bbox label 詞彙** | CURE 訓練用 14 個 VinDr 類別,自由文字 | 模糊匹配(見 pipeline.py) |
| **VRAM 9 GB** | 4-bit QLoRA | `--no_4bit` 改 fp16 (16GB) |

## 9. 故障排除

| 錯誤 | 原因 | 解法 |
|---|---|---|
| `OSError: gated repo google/medgemma-4b-it` | 未授權 | 接受 HF 授權 + 重新 `huggingface-cli login` |
| `CUDA out of memory` | VRAM < 10GB | 加 `--no_4bit` 改用 CPU,或關其他 GPU 程序 |
| `FileNotFoundError: gate_model.pt` | ckpt 沒放對位置 | 確認 `models/gate_model.pt` |
| Pillow: cannot open image | 中文路徑 | 已用 `load_image_unicode_safe` 處理 |
| Latency > 30s | CPU 推論 | 確認 `torch.cuda.is_available()=True` |
| bbox 全是 0 | 圖特徵不明顯 / 4-bit 隨機 | 試 `--no_4bit` 或重跑一次(seed 已固定) |

## 10. 開發指令速查

```bash
# 跑測試
pytest tests/ -v

# 開 web demo
python -m demo.app
# 瀏覽器: http://localhost:7860

# CLI 單張
python -m run --image <path> --output <dir>

# 看 log (demo 端)
tail -f $(python -c "from pathlib import Path; print(Path('demo/__pycache__').parent)") 2>/dev/null
# 或用 backend console 輸出

# 清 pycache
find . -type d -name __pycache__ -exec rm -rf {} +
```

## 11. 引用

若用於發表，請引用倉庫根 `README.md` 第 10 節的 BibTeX，署名一律使用公開處理名 `NextBai`
（Hugging Face：`LawrenceBai`）。本包的閘門校準、CURE 整合與測試套件由 `NextBai` 維護；
前置 phase1–4 階段的資料管線有課程夥伴參與，其貢獻以 `docs/adr/` 的決策紀錄保留，未逐檔署名。

**HuggingFace 模型**（皆需使用者自行同意各別授權條款）:
- `microsoft/rad-dino`
- `google/medgemma-4b-it`（gated）
- `pamessina/medgemma-4b-it-cure`（CVPR 2026 Oral 工作的第三方 LoRA）

---

**僅研究用途・非醫療器材・不得用於臨床診斷。**

**版本**: R30 production（2026-07-30，本目錄為維護中的部署包）
**維護者**: `NextBai`（GitHub）／`LawrenceBai`（Hugging Face）
**硬體驗證**: RTX 5090 + Ultra 9 285（CUDA 12.8、torch 2.11.0）；CPU 亦可執行（較慢）
