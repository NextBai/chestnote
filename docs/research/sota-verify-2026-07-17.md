# Research — Grounded CXR VLM SOTA 查證（2026-07-17）

- **Date**: 2026-07-17
- **Method**: 6 路平行研究 workflow + synthesizer（709K tokens, 191 tool calls, 13 min）
- **Related ADR**: [ADR-001](../adr/ADR-001-grounded-cxr-vlm-architecture.md)
- **Status**: Verified

## 1. SOTA Grounded CXR VLM（2026/07）

| 模型 | 來源 | 日期 | bbox 機制 | 報告 | 定位 |
|---|---|---|---|---|---|
| **RadVLM-GRPO** | PMLR v315 | 2026-07-10 | 文字 token `[x1,y1,x2,y2]` + RL(IoU reward) | ✅ | **現任 SOTA** |
| **MAIRA-2** | arXiv 2406.04449 | 2024-06 | 離散化 loc token `<box>` | ✅ | 首個 grounded RRG |
| RadVLM | arXiv 2502.03333 | 2025-02 | 文字 token | ✅ | LLaVA-OneVision-7B |
| CheXagent | arXiv 2401.12208 | 2024-01 | 文字 token | ✅ | Stanford 3B |
| ChEX | arXiv 2404.15770 | 2024-04 | **DETR prompt detector** | 部分 | 47.52 mIoU (MS-CXR) |
| VividMed | NAACL 2025 | 2025-04 | **SAM 兩階段** | ✅ | CogVLM + SAM |
| MedMO | CVPR 2026 (2602.06965) | 2025-02 | RL + GIoU reward | ✅ | +40.4 IoU |
| CheXone | arXiv 2604.00493 | 2026-04 | reasoning + 座標 | ✅ | — |
| LiteGPT | arXiv 2407.12064 | 2024-07 | bbox + 分類 | ❌ | 僅偵測+分類 |
| CXR-LLaVA / MedXChat / CXR-IRGen | — | — | ❌ 無 grounding | ✅/部分 | 不適用 |

**關鍵缺口**：所有 SOTA 的 bbox 都是「文字生成副產品」，**無人**把偵測 head 的空間 proposals 顯式耦合進語言解碼器 cross-attention。

## 2. 偵測 head（DETR 家族 2026/07）

| 模型 | AP | 參數 | 來源 | 備註 |
|---|---|---|---|---|
| DEIMv2-X | 57.8 | 50.3M | arXiv 2509.20787 | COCO 最高 |
| **DEIMv2-L** | **56.0** | 32.2M | 同上 | 作者採用 |
| RT-DETRv4-X | 57.0 | — | arXiv 2510.25257 (ECCV 2026) | VFM 蒸餾, 零推理開銷 |
| RT-DETRv4-L | 55.4 | — | 同上 | DSI 支援任意 VFM |
| Le-DETR-X | 55.1 | — | arXiv 2602.21010 (CVPR 2026) | EfficientNAT |
| Co-DETR | ~64.5 | — | Sense-X | 非即時, 不適合部署 |

- **DEIMv2 小病灶改善不顯著**（增益主要來自中大型物件）。
- **DEIMv2 STA 緊耦合 DINOv3 ViT-S**（patch16/384-dim），換 Rad-DINO（ViT-B/14, patch14/768-dim）須改投影+patch embedding+block tap，無先例。
- **無任何 DETR 家族直接驗證於 VinDr-CXR**（醫學域缺口）。
- Frozen-DETR（NeurIPS 2024）：凍結 VFM 特徵注入, +2.9~4.8 AP, 3× 省 VRAM。

## 3. CXR 視覺 Encoder（2026/07）

| Encoder | 架構 | 參數 | 授權 | 備註 |
|---|---|---|---|---|
| **Rad-DINO** | ViT-B/14 | 86.6M | **MIT**（HF）| 最易取得, MAIRA-2 採用; 單尺度 37×37 |
| RayDINO | ViT-L | 307M | 非商用 | Meta, 多 benchmark 超越 Rad-DINO |
| CheXFound | ViT-L/16 | — | MIT | IEEE TMI 2025, CXR-LT-24 +3.9% AUROC |
| BiomedCLIP / MedCLIP / KAD | — | — | — | 通用醫學, CXR 任務已被超越 |

- Rad-DINO 為 plain ViT 單尺度輸出, 偵測須自建 FPN（但本 ADR 採雙 encoder, 偵測用 DINOv3-L, 不需 Rad-DINO 多尺度）。
- 授權陷阱：HF 說 MIT, Azure 說 MSRLA（非商用）→ 研究用採 HF MIT。

## 4. 資料可用性

| 資料集 | 規模 | 報告 | bbox | phrase grounding | 授權 | 取得 |
|---|---|---|---|---|---|---|
| **MS-CXR** | 1,162 對 | ✅ | ✅ | ✅ | PhysioNet 認證 | **唯一三件組** |
| VinDr-CXR | 18K img | ❌(標籤) | ✅ 22-class | ❌ | PhysioNet 認證 | — |
| MIMIC-CXR-JPG | 377K img | ✅ 228K | ❌ | ❌ | PhysioNet 認證 | 報告預訓練 |
| CheXpertPlus | 224K img | ✅ | ❌ | ❌ | Stanford AIMI | — |
| CheXlocalize | — | ❌ | ✅ 14-class | ❌ | Stanford AIMI | 僅定位預訓練 |
| REFLACX | ~3,100 | ✅ | ✅ | 部分 | PhysioNet | 太小 |
| NIH ChestX-ray14 | 112K img | ❌ | ❌ | ❌ | **完全開放** | 無 bbox 無報告 |

- **PhysioNet 認證**：須 CITI 訓練 + DUA, 2–4 週, **禁止商業使用**。
- 無 2025–2026 新的「三件組」grounded CXR 資料集。

## 5. 5090 單卡可行性

- **可行, 僅限嚴格配置**：QLoRA + 凍結 encoder + gradient checkpointing + batch=1 + grad_accum=16–32 + seq≤1024。
- 全量微調不可能（8B 需 64GB+）。
- VRAM：Rad-DINO 凍結 ~330MB + DEIMv2-L LoRA FP16 ~2–4GB + LLaMA QLoRA ~10–18GB（含 paged optimizer + activations）≈ **18–26GB**。
- FP8 on Blackwell：419 TFLOPS（訓練, FP32 accumulate）vs 838 TFLOPS（FP16 accumulate, 推理）→ **FP8 訓練未必快於 BF16**, 預設 BF16。
- 先例：RARL（2025）、LLaMA-XR（2025）、Sparse Spectral LoRA（CVPR 2026）皆單卡 LoRA/QLoRA 訓練醫療 VLM。

## 6. 新穎性對抗查證

**三支柱缺口（2026/07/17 仍空缺）**：

| 支柱 | 作者提案 | 最近 prior art | 殘餘 delta |
|---|---|---|---|
| 1. DETR query 注入 LLM | 端到端可微, 注入 cross-attn | Octopus (NeurIPS 2024) 通用域+凍結偵測器; VividMed 兩階段 SAM | ✅ 醫學+端到端+可微仍空缺 |
| 2. cross-attn grounding loss | 監督 attention map ↔ bbox Dice | VALOR (RL); MedMo (輸出級 GIoU); TAVR-VLM (risk mask) | ✅ 直接監督 attention map 仍空缺 |
| 3. size-aware 小病灶加權 | 反面積 IoU/Dice 加權 | **全調研零先例** | ✅✅ 最可防守 |

- **最強 scoop 風險**：Octopus-v2 延伸醫學、VividMed 加端到端 DETR、RadVLM 系列加偵測 head。
- **創新窗口 3–6 個月**。目標 AAAI 2027（~2026/08 截止）或 Medical Image Analysis。
- **禁止框架**：「首個 grounded 醫療 VLM」（已被占）。**正確框架**：「首個端到端 detection-conditioned CXR VLM, 含監督式 cross-attention grounding loss 與 size-aware 小病灶加權」。

## 來源（關鍵）

- RadVLM-GRPO: https://proceedings.mlr.press/v315/gundersen26a.html
- MAIRA-2: https://arxiv.org/abs/2406.04449
- DEIMv2: https://arxiv.org/abs/2509.20787
- RT-DETRv4: https://arxiv.org/abs/2510.25257
- Rad-DINO: https://arxiv.org/abs/2401.10815 , https://huggingface.co/microsoft/rad-dino
- DEIMv2-L 權重（作者指定）: https://huggingface.co/alessioarcara/deimv2-deimv2_dinov3_l_coco
- MS-CXR: https://physionet.org/content/ms-cxr/1.0.0/
- VinDr-CXR: https://physionet.org/content/vindr-cxr/1.0.0/
- Octopus: https://arxiv.org/abs/2404.01744
- VividMed: https://arxiv.org/abs/2410.12694
- MedMO: https://arxiv.org/abs/2602.06965
- XBench: https://arxiv.org/abs/2510.19599
- GIV-CXR: https://openaccess.thecvf.com/content/CVPR2026W/Med-Reasoner/
