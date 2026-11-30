# CXRxVLM Web Demo (Flask + SSE)

> 隨地部署 demo surface for the CXRxVLM R30 inference pipeline.
> 拖曳胸部 X 光 → 跑雙層 Gate-Before-Generate → 透過 SSE 串流推論進度、回傳 verdict、bbox、接地報告、品質標記。

繁中 UI, 暗色 workstation 風格, IBM Plex 字型。

## Run

```bash
# 1. 主套件依賴就位 (見根目錄 requirements.txt,R30 lockfile)
pip install -r ../requirements.txt

# 2. Demo 額外依賴 (Flask)
pip install -r requirements.txt

# 3. 確認 gate ckpt 在位
ls ../models/gate_model.pt

# 4. 啟動 (預設 :7860,可用 PORT=xxxx 覆寫)
python -m demo.app

# 5. 瀏覽器開 http://localhost:7860
```

首次請求觸發模型載入 (~8s Rad-DINO + ~30s MedGemma)。後續請求直接用記憶體內 pipeline,Gate ~50ms / CURE ~5s。**有 background warmup** 機制: server 啟動時就背景載入,首次請求無 cold-start spike。

## UI 區塊

| 區塊 | 內容 |
|---|---|
| 上傳區 | 拖曳 / 點擊,支援 JPG/PNG, 自動 fit 進 canvas |
| 病歷 / 重置 | 右上角病歷 ID + 重置按鈕(回到上傳畫面) |
| 視窗 | X 光影像 + bbox 疊框 + amber 標籤(點擊 findings 切換顯示) |
| 判讀結果 | 異常 / 正常,大字 + 子標 |
| 閘門機率 | 閾值 gauge,0.00-1.00 視覺化,加 p 值 readout |
| 推論時延 | Gate / CURE / 總計,自動 ms ↔ s 切換 |
| 發現病灶 | bbox 列表,點擊切換對應視窗框顯示 |
| 匯出標註圖 | PNG 下載按鈕(僅推論完成且有 bbox 時顯示) |
| 接地報告 | CURE MedGemma-4B 輸出,繁中翻譯 |
| 品質標記 | hallucination risk flag |
| 推論日誌 | 摺疊式 log strip,顯示 SSE 事件 + 後端 log |

## 視窗特徵

- 影像 aspect ratio 由後端 `image_w/h` 動態設 CSS custom property, bbox 跟圖完美對齊
- bbox 標籤 hover 顯示完整英文(英文進 `title` attribute)
- Findings 列表項目 `●` 圓點隱藏時變灰
- 匯出按鈕用 canvas 合成 X 光 + bbox + 標籤 → `studyId_annotated.png`

## 動態 Prompt 切換 (experimental)

依 gate `p_abnormal` 選不同 prompt:

- `p >= 0.7` → `high` (ZH-TW system + "be exhaustive")
- `threshold <= p < 0.7` → `low` (EN sensitive system + "be exhaustive")

`meta.cure_prompt_level` 出現在每次推論的回應,供 debug 用。

> **注意**: 8 張樣本測試顯示兩種 prompt 在中/弱 ABN 圖上無實質差異,純粹是 noise。保留代碼是 demo 展示用,**不要在 production 決策依賴此差異**。CURE 召回率提升需 fine-tune LoRA,prompt 工程是死路。

## Architecture

- `app.py` — Flask + SSE generator (`text/event-stream`)。Pipeline lazy init + background warmup。每次請求在 request thread 內跑 pipeline,yield SSE event 給前端。
- `templates/index.html` — semantic structure: header / viewport / column / log-strip。data-i18n 標籤交給 JS 翻譯。
- `static/style.css` — design tokens, layout, animation, dark theme + amber accent。無 preprocessor、無 Tailwind。
- `static/app.js` — vanilla JS。SSE via `fetch` + `ReadableStream` reader,跨 chunk parser 處理半包事件。
- `static/i18n.js` — 22 個 VinDr 類別繁中對照 + UI 文字 i18n 字典。

## Design choices

- 暗色 UI 單一 amber accent — 模擬 radiology workstation (Carestream / Vue PACS),非 consumer health。
- IBM Plex Mono for all data, Plex Sans for prose, Plex Serif for verdict beat。
- 閾值 gauge 是 **named** memorable element; 暗 amber 是 substrate,不是 signature。
- 不用 gradient hero / card grids / generic dashboard sidebar — grid 就兩欄:film + read。
- 全 server-rendered template + vanilla JS,無 build step,無 SPA framework,無前端依賴安裝。

## Configuration

`config.py` 在 `cxrxvlm/inference/`:

| 常數 | 預設 | 說明 |
|---|---|---|
| `CURE_HIGH_P_THRESHOLD` | 0.7 | 動態 prompt 切換閾值 |
| `CURE_PROMPTS["high"]` | (ZH-TW, "be exhaustive") | 強 ABN 用的 system + user |
| `CURE_PROMPTS["low"]` | (EN sensitive, "be exhaustive") | 中/弱 ABN 用的 system + user |
| `MAX_NEW_TOKENS` | 512 | CURE 生成上限 |
| `NMS_IOU_THRESHOLD` | 0.5 | bbox NMS 閾值 |
| `MIN_BBOX_AREA` / `MIN_BBOX_EDGE` | 0.0001 / 0.005 | 過濾過小 bbox |

## Notes

- Demo 需 CUDA + ≥ 10 GB VRAM (RTX 3090 / 5090 etc.)。CPU 模式支援但 ~50× 慢。
- 後端用 **Server-Sent Events** (SSE) over plain HTTP,不用 WebSocket — 避免 Flask-SocketIO 跨 thread emit 陷阱。
- Flask 預設 Jinja2 template 啟動時 cache,改 `templates/*.html` 需重啟 server。
- Flask static 檔每次從磁碟讀,改 `static/*` 重整瀏覽器即可。
- 上傳圖存到系統 temp,推論結束後 `unlink` — 不留任何硬碟 trace。
