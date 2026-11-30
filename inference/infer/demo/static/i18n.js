// CXRxVLM Demo — 繁中 i18n
// 翻譯策略:
//   1. 純 UI 文字 (按鈕、標題、標籤) — 在 HTML 標 data-i18n, JS 一次性替換
//   2. CURE bbox label — 後端吐英文,前端用 LABEL_ZH 對照表翻繁中
//   3. CURE 報告全文 — 保留英文 (醫療準確性 + bbox 對應), hover 顯示中文短註
//   4. log 訊息 — 看關鍵字,中英混合
//   5. 預設語言:繁中

// 22 個 VinDr 類別對照 (順序對齊 pipeline._KNOWN_LABELS)
const LABEL_ZH = {
  // 22 VinDr classes
  'aortic enlargement': '主動脈擴大',
  'cardiomegaly': '心臟肥大',
  'pleural effusion': '胸腔積液',
  'pleural thickening': '胸膜增厚',
  'lung opacity': '肺部混濁',
  'nodule': '肺結節',
  'mass': '肺腫塊',
  'consolidation': '肺實質化',
  'pulmonary fibrosis': '肺纖維化',
  'infiltration': '浸潤灶',
  'atelectasis': '肺塌陷',
  'calcification': '鈣化點',
  'pneumothorax': '氣胸',
  'interstitial lung disease': '間質性肺病',
  'clavicle fracture': '鎖骨骨折',
  'rib fracture': '肋骨骨折',
  'emphysema': '肺氣腫',
  'edema': '肺水腫',
  'enlarged pulmonary artery': '肺動脈擴張',
  'lung cavity': '肺空洞',
  'lung cyst': '肺囊腫',
  'mediastinal shift': '縱膈腔偏移',
  'other lesion': '其他病灶',

  // CURE 自由生成中常見的英文 phrase (良性發現 / 修飾語,只列完整短句避免被 partial 切壞報告)
  'no significant findings': '未發現明顯異常',
  'no acute cardiopulmonary findings': '未發現急性心肺異常',
  'no relevant findings': '無相關異常',
  'no finding': '未發現異常',
  'pulmonary parenchyma without relevant findings': '肺實質無相關異常',
  'bone island in the right humeral head': '右側肱骨頭骨島',
  'bone island in the left humeral head': '左側肱骨頭骨島',
  'bone island': '骨島',
  'aortic knob': '主動脈結',
  'cardiac silhouette': '心臟輪廓',
  'cardiac shadow': '心臟陰影',
  'costophrenic angle': '肋膈角',
  'within normal limits': '在正常範圍內',
};

// UI 文字對照 (key 對應 data-i18n attr value)
const I18N = {
  // masthead
  'masthead.mark': 'CXRxVLM',
  'masthead.sub': '先過閘再生成 · R30 production',
  'masthead.id_label': '病歷',
  'masthead.reset': '↻ 重置',
  'masthead.version': '· 版本 R30',

  // viewport-meta
  'viewport.meta.modality': '類別 <b>CR</b>',
  'viewport.meta.w': '寬 <b id="img-w">—</b>',
  'viewport.meta.h': '高 <b id="img-h">—</b>',
  'viewport.meta.study': '病歷 <b id="img-study">—</b>',

  // empty state
  'viewport.empty.icon': 'CR',
  'viewport.empty.title': '開啟胸部 X 光影像',
  'viewport.empty.hint': '拖曳圖片到此處 · 或點擊瀏覽 · 支援 JPG / PNG',

  // overlay
  'overlay.initializing': '初始化中',
  'overlay.gate': '閘門 · 推論中',
  'overlay.cure_loading': 'CURE · 載入模型中',
  'overlay.cure_gen': 'CURE · 生成報告中',

  // verdict
  'section.verdict': '判讀結果',
  'verdict.pending.word': '—',
  'verdict.pending.sub': '等待影像',
  'verdict.normal.word': '正常',
  'verdict.normal.sub': '閘門 p {p} · 閾值 {t}',
  'verdict.abnormal.word': '異常',
  'verdict.abnormal.sub': '閘門 p {p} · 閾值 {t}',

  // gauge
  'section.gauge': '閘門機率',
  'gauge.p_label': 'p(異常)',

  // latency
  'section.latency': '推論時延',
  'latency.gate': '閘門',
  'latency.cure': 'CURE',
  'latency.total': '總計',

  // findings
  'section.findings': '發現病灶',
  'findings.empty': '無待分析病灶',
  'findings.empty.normal': '未發現病灶 — 閘門判定為正常。',
  'findings.export': '⬇ 匯出標註圖 (PNG)',
  'findings.count': '(0)',

  // report
  'section.report': '接地報告',
  'report.empty': '請拖入胸部 X 光以開始推論。',
  'report.inferring': '推論進行中…',
  'export.no_image': '圖片尚未就緒,請稍候再試',

  // risk
  'section.risk': '品質標記',
  'risk.awaiting': '等待第一張影像',
  'risk.inferring': '推論進行中…',
  'risk.clean': '無品質標記 — 推論結果可信',
  'risk.recommendation': '→ 建議人工覆核',
  'risk.tag.abnormal_no_bbox': '閘門判定異常,但 CURE 未給定位框',
  'risk.tag.abnormal_no_bbox_rescued_by_pg': '已由 PG fallback 救回定位框',
  'risk.tag.abnormal_no_bbox_rescued_by_sampling': '已由 sampling fallback 救回定位框',
  'risk.tag.empty_cure_output': 'CURE 輸出為空',
  'risk.tag.unknown_bbox_label': '定位框標籤非 22 個訓練類別 (可能為良性發現)',
  'risk.tag.borderline_gate_p': '閘門機率接近閾值 (borderline)',
  'risk.tag.cure_generation_failed': 'CURE 生成失敗',

  // log
  'log.title': '推論日誌',
  'log.count': '{n} 行',
  'log.count.one': '{n} 行',
  'log.clear': '清除',
  'log.system.ready': '工作站就緒。請拖入胸部 X 光以開始。',
  'log.upload.info': '[上傳] {name} ({size} KB)',
  'log.upload.rejected': '拒絕 {name} — 僅接受 JPG/PNG。',
  'log.stream.closed': '[串流] 已關閉',
  'log.network.error': '網路錯誤: {msg}',
  'log.server.error': '伺服器錯誤: {code}',
  'log.reset.confirm': '確定要清除目前影像,回到上傳畫面?',
  'log.reset.done': '[重置] 已回到上傳畫面',
  'log.line.system': '系統',

  // backend log translation (key 對齊後端的 [tag] msg)
  'backend.run': '[run] {name}',
  'backend.gate.start': '[閘門] 執行 Rad-DINO 線性探測中…',
  'backend.gate.result': '[閘門] p={p} 閾值={t} 判定={v} ({ms}ms)',
  'backend.gate.verdict.abn': '異常',
  'backend.gate.verdict.norm': '正常',
  'backend.cure.load': '[CURE] 載入 MedGemma-4B + CURE LoRA 中…',
  'backend.cure.preprocess': '[CURE] 影像前處理完成 (CLAHE + 縮放至 448)',
  'backend.cure.generated': '[CURE] 已生成 ({ms}ms, {n} 字元)',
  'backend.cure.fail': '[CURE] 生成失敗: {err}',
  'backend.cure.fail.report': '生成失敗。 [AI 產生,需醫師覆核]',
  'backend.done': '[完成] {n} 個定位框 | 總計 {ms}ms',
  'backend.done.norm': '[完成] 閘門判定為正常,共 {ms}ms',
  'backend.cure.loaded': '[CURE] 載入完成 ({sec}秒)',
  'backend.warmup.gate': '[暖機] 觸發閘門載入 + dummy forward 中…',
  'backend.warmup.cure': '[暖機] 觸發 CURE 載入 + dummy forward 中…',
  'backend.warmup.all': '[暖機] 全部就緒 — 共 {sec} 秒',
  'backend.init.pipeline': '[初始化] 載入 CXRInferencePipeline 中…',
  'backend.init.ready': '[初始化] 管線就緒',
};

// 翻譯:先把字串裡的 placeholder 換掉,再回傳
function t(key, vars) {
  let s = I18N[key] || key;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      s = s.replace(new RegExp('\\{' + k + '\\}', 'g'), String(v));
    }
  }
  return s;
}

// 翻譯 CURE bbox label
function tLabel(en) {
  if (!en) return en;
  const low = en.toLowerCase().trim();
  // 完整比對優先
  if (LABEL_ZH[low]) return LABEL_ZH[low];
  // 部分比對:取最長子字串
  let best = null, bestLen = 0;
  for (const [k, v] of Object.entries(LABEL_ZH)) {
    if (low.includes(k) && k.length > bestLen) { best = v; bestLen = k.length; }
  }
  return best || en;
}

// 批量替換 HTML 裡 data-i18n 元素
function applyI18n() {
  document.documentElement.lang = 'zh-Hant';
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    // 跳過含有子元素的節點 — 蓋掉會清掉內部 DOM (例如 <span id="findings-count">)
    // 若需子元素,改用 data-i18n-html
    if (el.children.length > 0) {
      console.warn('[i18n] data-i18n 跳過含子元素的節點,改用 data-i18n-html:', el);
      return;
    }
    el.textContent = t(el.getAttribute('data-i18n'));
  });
  document.querySelectorAll('[data-i18n-html]').forEach((el) => {
    el.innerHTML = t(el.getAttribute('data-i18n-html'));
  });
}
