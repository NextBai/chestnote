// CXRxVLM Demo — frontend orchestration (繁中版)
// SSE via fetch + ReadableStream. No framework, no socket.io dependency.

const $ = (id) => document.getElementById(id);
let logCount = 0;
let currentReader = null;
const state = {
  p: null,
  threshold: 0.5,
  bboxes: [],
  imageLoaded: false,
  currentImage: null,    // HTMLImageElement 給 export 用
  currentImageURL: null, // 給 revokeObjectURL 用
  hiddenBboxIds: new Set(),  // 被隱藏的 bbox id
};

// ── i18n ───────────────────────────────────────────────────
applyI18n();

// ── Log strip ───────────────────────────────────────────────
function appendLog(level, msg) {
  const stream = $('log-stream');
  const line = document.createElement('div');
  line.className = `log-line log-line--${level}`;
  const ts = new Date().toLocaleTimeString('zh-TW', { hour12: false });
  line.innerHTML = `<span class="log-line__ts">${ts}</span><span class="log-line__lvl">${level.toUpperCase()}</span><span class="log-line__msg"></span>`;
  line.querySelector('.log-line__msg').textContent = msg;
  stream.appendChild(line);
  stream.scrollTop = stream.scrollHeight;
  logCount += 1;
  $('log-count').textContent = logCount === 1 ? t('log.count.one', { n: 1 }) : t('log.count', { n: logCount });
}
$('log-clear').addEventListener('click', () => {
  $('log-stream').innerHTML = '';
  logCount = 0;
  $('log-count').textContent = t('log.count.one', { n: 0 });
});

// ── Log strip 摺疊/展開 ─────────────────────────────────────
$('log-toggle').addEventListener('click', () => {
  const strip = $('log-strip');
  const toggle = $('log-toggle');
  const collapsed = strip.classList.toggle('is-collapsed');
  toggle.setAttribute('aria-expanded', String(!collapsed));
});

// ── Verdict ─────────────────────────────────────────────────
function setVerdict(word, sub, mood) {
  const el = $('verdict');
  el.classList.remove('verdict--pending', 'verdict--normal', 'verdict--abnormal');
  el.classList.add(`verdict--${mood}`);
  $('verdict-word').textContent = word;
  $('verdict-sub').textContent = sub;
}

// ── Threshold gauge ─────────────────────────────────────────
function setGauge(p, threshold, mood) {
  const fill = $('gauge-fill');
  fill.classList.remove('is-computing', 'is-below', 'is-above');
  fill.classList.add(`is-${mood}`);
  fill.style.height = `${Math.max(0, Math.min(1, p)) * 100}%`;
  $('gauge-p').textContent = p.toFixed(4);
  $('gauge-threshold').style.bottom = `${threshold * 100}%`;
  state.p = p;
  state.threshold = threshold;
}
function setGaugeComputing() {
  const fill = $('gauge-fill');
  fill.classList.remove('is-below', 'is-above');
  fill.classList.add('is-computing');
  fill.style.height = '40%';
  $('gauge-p').textContent = '…';
}

// ── Stage overlay ──────────────────────────────────────────
function setStage(stage) {
  const stageEl = $('stage');
  const txt = $('overlay-text');
  if (stage === 'gate') {
    stageEl.classList.add('is-running');
    txt.textContent = t('overlay.gate');
  } else if (stage === 'cure_loading') {
    stageEl.classList.add('is-running');
    txt.textContent = t('overlay.cure_loading');
  } else if (stage === 'cure_gen') {
    stageEl.classList.add('is-running');
    txt.textContent = t('overlay.cure_gen');
  } else if (stage === 'done' || stage === 'error') {
    stageEl.classList.remove('is-running');
  }
}

// ── Bboxes ─────────────────────────────────────────────────
function clearBboxes() { $('bbox-layer').innerHTML = ''; }
function drawBboxes(bboxes, imgW, imgH) {
  clearBboxes();
  bboxes.forEach((b, i) => {
    const x = (b.x1 / imgW) * 100;
    const y = (b.y1 / imgH) * 100;
    const w = ((b.x2 - b.x1) / imgW) * 100;
    const h = ((b.y2 - b.y1) / imgH) * 100;
    const div = document.createElement('div');
    div.className = 'viewport-bbox';
    // 用 i 作為 id — bboxes 來自同一次推論,順序穩定
    div.dataset.bboxId = String(i);
    // 若已被使用者隱藏,維持隱藏
    if (state.hiddenBboxIds.has(String(i))) {
      div.classList.add('is-hidden');
    }
    div.style.left = `${x}%`;
    div.style.top = `${y}%`;
    div.style.width = `${w}%`;
    div.style.height = `${h}%`;
    div.style.animationDelay = `${i * 80}ms`;
    const label = document.createElement('div');
    label.className = 'viewport-bbox__label';
    // 只顯示繁中,英文放 title 供 hover — bbox 框寬度有限,中英並陳太擠
    const zh = tLabel(b.label);
    label.textContent = zh;
    label.title = b.label;  // hover 顯示完整英文
    div.appendChild(label);
    $('bbox-layer').appendChild(div);
  });
}

// ── Findings list ──────────────────────────────────────────
function setFindings(bboxes, imgW, imgH) {
  const list = $('findings');
  list.innerHTML = '';
  $('findings-count').textContent = `(${bboxes.length})`;
  if (bboxes.length === 0) {
    const li = document.createElement('li');
    li.className = 'findings__empty';
    li.textContent = t('findings.empty.normal');
    list.appendChild(li);
    return;
  }
  bboxes.forEach((b, i) => {
    const li = document.createElement('li');
    li.dataset.bboxId = String(i);
    // 若已被隱藏,給 li 加 is-hidden 樣式
    if (state.hiddenBboxIds.has(String(i))) {
      li.classList.add('is-hidden');
    }
    // 列表項目可點擊切換 bbox 顯示
    li.addEventListener('click', () => toggleBbox(String(i)));
    const x1p = (b.x1 / imgW * 100).toFixed(0);
    const y1p = (b.y1 / imgH * 100).toFixed(0);
    const x2p = (b.x2 / imgW * 100).toFixed(0);
    const y2p = (b.y2 / imgH * 100).toFixed(0);
    li.innerHTML = `<span class="findings__chip"></span><span class="findings__label"></span><span class="findings__coord"></span><span class="findings__toggle" aria-hidden="true">●</span>`;
    // 列表顯示繁中,英文進 title 供 hover
    const labelEl = li.querySelector('.findings__label');
    labelEl.textContent = tLabel(b.label);
    labelEl.title = b.label;
    li.querySelector('.findings__coord').textContent = `${x1p}%,${y1p}% → ${x2p}%,${y2p}%`;
    list.appendChild(li);
  });
}

// 切換 bbox 顯示/隱藏(雙向:li 跟 div)
function toggleBbox(id) {
  // 切換 hidden set
  if (state.hiddenBboxIds.has(id)) {
    state.hiddenBboxIds.delete(id);
  } else {
    state.hiddenBboxIds.add(id);
  }
  // 同步 li
  const li = $(`findings`).querySelector(`li[data-bbox-id="${id}"]`);
  if (li) li.classList.toggle('is-hidden', state.hiddenBboxIds.has(id));
  // 同步 bbox div
  const div = $('bbox-layer').querySelector(`.viewport-bbox[data-bbox-id="${id}"]`);
  if (div) div.classList.toggle('is-hidden', state.hiddenBboxIds.has(id));
}

// ── Report ─────────────────────────────────────────────────
function setReport(text) {
  $('report').classList.add('is-loaded');
  $('report').textContent = text;
}

// ── Risk flags ─────────────────────────────────────────────
function setRisk(meta) {
  const root = $('risk');
  root.innerHTML = '';
  const risks = [];
  if (meta.hallucination_risk) risks.push(meta.hallucination_risk);
  if (meta.hallucination_risks_all) {
    meta.hallucination_risks_all.forEach((r) => risks.push(r));
  }
  if (meta.cure_generation_error) risks.push('cure_generation_failed');
  if (risks.length === 0) {
    const ok = document.createElement('div');
    ok.className = 'risk__item risk__item--ok';
    ok.textContent = t('risk.clean');
    root.appendChild(ok);
  } else {
    risks.forEach((r) => {
      const div = document.createElement('div');
      div.className = 'risk__item';
      const key = 'risk.tag.' + r;
      div.textContent = I18N[key] || r.replace(/_/g, ' ');
      root.appendChild(div);
    });
  }
  if (meta.recommendation === 'manual_review') {
    const rec = document.createElement('div');
    rec.className = 'risk__recommendation';
    rec.textContent = t('risk.recommendation');
    root.appendChild(rec);
  }
}

// ── Latency ────────────────────────────────────────────────
// 時延單位:ms < 1000 顯示毫秒,>= 1000 顯示秒
function fmtLatency(ms) {
  if (ms == null) return '—<em>ms</em>';
  if (ms < 1000) return `${ms.toFixed(0)}<em>ms</em>`;
  return `${(ms / 1000).toFixed(2)}<em>s</em>`;
}
function setLatency(meta) {
  $('lat-gate').innerHTML = fmtLatency(meta.gate_ms);
  $('lat-cure').innerHTML = fmtLatency(meta.cure_ms);
  $('lat-total').innerHTML = fmtLatency(meta.total_ms);
}

// ── Reset ──────────────────────────────────────────────────
function resetForNewImage() {
  setVerdict('—', t('verdict.pending.sub'), 'pending');
  setGaugeComputing();
  $('lat-gate').innerHTML = '—<em>ms</em>';
  $('lat-cure').innerHTML = '—<em>ms</em>';
  $('lat-total').innerHTML = '—<em>ms</em>';
  setFindings([], 1, 1);
  $('report').classList.remove('is-loaded');
  $('report').textContent = t('report.inferring');
  clearBboxes();
  $('risk').innerHTML = `<div class="risk__item risk__item--info">${t('risk.inferring')}</div>`;
  // 推論中先隱藏匯出按鈕,等 cure_result 到且有 bbox 才顯示
  $('export-btn').hidden = true;
}

// 完整重置:取消上傳/推論、回到 dropzone 畫面
function resetToDropzone() {
  // 取消 in-flight fetch
  if (currentReader) { try { currentReader.cancel(); } catch(e){} }
  currentReader = null;
  // 隱藏 stage / meta / 重置按鈕
  dropzone.hidden = false;
  $('stage').hidden = true;
  $('viewport-meta').hidden = true;
  $('reset-btn').hidden = true;
  $('export-btn').hidden = true;
  // 清狀態
  $('xray').src = '';
  if (state.currentImageURL) URL.revokeObjectURL(state.currentImageURL);
  state.currentImage = null;
  state.currentImageURL = null;
  state.bboxes = [];
  state.hiddenBboxIds.clear();
  // 重置右側所有 section
  setVerdict('—', t('verdict.pending.sub'), 'pending');
  setGaugeComputing();
  $('lat-gate').innerHTML = '—<em>ms</em>';
  $('lat-cure').innerHTML = '—<em>ms</em>';
  $('lat-total').innerHTML = '—<em>ms</em>';
  $('findings-count').textContent = '(0)';
  $('findings').innerHTML = `<li class="findings__empty">${t('findings.empty')}</li>`;
  $('report').classList.remove('is-loaded');
  $('report').textContent = t('report.empty');
  clearBboxes();
  $('risk').innerHTML = `<div class="risk__item risk__item--info">${t('risk.awaiting')}</div>`;
  $('study-id').textContent = '—';
  $('img-w').textContent = '—';
  $('img-h').textContent = '—';
  $('img-study').textContent = '—';
  appendLog('info', t('log.reset.done'));
  appendLog('info', t('log.system.ready'));
}

// 重置按鈕 click handler
$('reset-btn').addEventListener('click', () => {
  if (confirm(t('log.reset.confirm'))) {
    resetToDropzone();
  }
});

// ── SSE parsing ────────────────────────────────────────────
let _pendingEvent = null;

function feedSSEBytes(text) {
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    if (line === '') {
      if (_pendingEvent && _pendingEvent.dataLines.length) {
        out.push({
          event: _pendingEvent.event,
          data: _pendingEvent.dataLines.join('\n'),
        });
      }
      _pendingEvent = null;
    } else if (line.startsWith(':')) {
      // SSE comment, ignore
    } else if (line.startsWith('event:')) {
      _pendingEvent = { event: line.slice(6).trim(), dataLines: [] };
    } else if (line.startsWith('data:')) {
      if (!_pendingEvent) {
        _pendingEvent = { event: 'message', dataLines: [] };
      }
      _pendingEvent.dataLines.push(line.slice(5).trimStart());
    }
  }
  return out;
}

// ── File handling ──────────────────────────────────────────
const dropzone = $('dropzone');
const fileInput = $('file-input');

function uploadFile(file) {
  if (!file) return;
  if (!/image\/(jpeg|png)/.test(file.type)) {
    appendLog('warn', t('log.upload.rejected', { name: file.name }));
    return;
  }
  appendLog('info', t('log.upload.info', { name: file.name, size: (file.size/1024).toFixed(0) }));
  dropzone.hidden = true;
  $('stage').hidden = false;
  $('viewport-meta').hidden = false;
  // 釋放舊 objectURL,避免 leak
  if (state.currentImageURL) URL.revokeObjectURL(state.currentImageURL);
  const url = URL.createObjectURL(file);
  state.currentImageURL = url;
  $('xray').src = url;
  // 預載圖片(給 export canvas 用)
  const img = new Image();
  img.onload = () => { state.currentImage = img; };
  img.src = url;
  const studyId = 'CXR-' + Date.now().toString(36).toUpperCase();
  $('study-id').textContent = studyId;
  $('img-study').textContent = studyId;
  $('reset-btn').hidden = false;  // 顯示重置按鈕
  resetForNewImage();

  const form = new FormData();
  form.append('image', file);

  if (currentReader) { try { currentReader.cancel(); } catch(e){} }

  fetch('/analyze', { method: 'POST', body: form })
    .then((response) => {
      if (!response.ok) {
        appendLog('error', t('log.server.error', { code: response.status }));
        return;
      }
      const reader = response.body.getReader();
      currentReader = reader;
      const decoder = new TextDecoder('utf-8');

      function pump() {
        return reader.read().then(({ done, value }) => {
          if (done) {
            appendLog('info', t('log.stream.closed'));
            const tail = feedSSEBytes('');
            tail.forEach((ev) => handleSSEEvent(ev));
            return;
          }
          const text = decoder.decode(value, { stream: true });
          const evs = feedSSEBytes(text);
          evs.forEach((ev) => handleSSEEvent(ev));
          return pump();
        });
      }
      return pump();
    })
    .catch((err) => {
      appendLog('error', t('log.network.error', { msg: err.message }));
    });
}

function handleSSEEvent(ev) {
  if (!ev.event) return;
  let data = {};
  try { data = ev.data ? JSON.parse(ev.data) : {}; } catch (e) { data = { raw: ev.data }; }
  if (ev.event === 'log') {
    // 把後端的英文 log msg 翻成繁中
    appendLog(data.level || 'info', translateBackendLog(data.msg || ''));
  } else if (ev.event === 'stage') {
    setStage(data.stage);
    if (data.stage === 'cure_loading') setGaugeComputing();
  } else if (ev.event === 'gate_result') {
    const mood = data.is_abnormal ? 'above' : 'below';
    setGauge(data.p_abnormal, data.threshold, mood);
    const verdictWord = data.is_abnormal
      ? t('verdict.abnormal.word')
      : t('verdict.normal.word');
    const subKey = data.is_abnormal ? 'verdict.abnormal.sub' : 'verdict.normal.sub';
    setVerdict(
      verdictWord,
      t(subKey, { p: data.p_abnormal.toFixed(4), t: data.threshold.toFixed(4) }),
      data.is_abnormal ? 'abnormal' : 'normal'
    );
    $('lat-gate').innerHTML = fmtLatency(data.gate_ms);
  } else if (ev.event === 'cure_result') {
    if (data.image_w) $('img-w').textContent = data.image_w;
    if (data.image_h) $('img-h').textContent = data.image_h;
    // 設定 stage 跟圖的 aspect ratio,讓 bbox 跟圖完美對齊
    if (data.image_w && data.image_h) {
      $('stage').style.setProperty('--img-ar', `${data.image_w} / ${data.image_h}`);
    }
    clearBboxes();
    $('findings').innerHTML = '';
    $('findings-count').textContent = '(0)';
    $('bbox-layer').innerHTML = '';
    $('report').classList.remove('is-loaded');
    $('report').textContent = '';
    $('risk').innerHTML = '';

    // CURE 報告:若 meta.cure_raw_text 含有 EN phrase,顯示時不翻 (保持醫療原文)
    // 但如果屬於 "No significant findings" 等通用短句,用繁中覆蓋
    const reportText = translateCureReport(data.report_text || '—');
    setReport(reportText);
    // 存進 state 給 export 用
    state.bboxes = data.bboxes || [];
    setFindings(data.bboxes || [], data.image_w || 1, data.image_h || 1);
    drawBboxes(data.bboxes || [], data.image_w || 1, data.image_h || 1);
    setLatency(data.meta || {});
    setRisk(data.meta || {});
    // 收到 cure_result 後才顯示匯出按鈕(只在有 bbox 時)
    $('export-btn').hidden = !(data.bboxes && data.bboxes.length > 0);
  }
}

// ── Export annotated image ──────────────────────────────────
// 用 canvas 合成 X 光 + 顯示中的 bbox + 標籤,下載 PNG
function exportAnnotated() {
  if (!state.currentImage || !state.currentImage.complete) {
    alert(t('export.no_image'));
    return;
  }
  const img = state.currentImage;
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d');
  // 1. 畫原圖
  ctx.drawImage(img, 0, 0);
  // 2. 畫 bbox(只畫沒被隱藏的)
  const visible = state.bboxes.filter((b, i) => !state.hiddenBboxIds.has(String(i)));
  if (visible.length === 0) {
    // 沒可畫的 bbox 也照存(就是原圖)
  }
  // 視覺樣式:跟 CSS 對齊
  const lineColor = '#FF9D2E';   // amber
  const fillColor = 'rgba(255, 157, 46, 0.05)';
  const labelBg = '#FF9D2E';
  const labelFg = '#0B0E11';
  // 字級隨圖大小縮放(假設 1024px 寬為基準,11px)
  const scale = img.naturalWidth / 1024;
  const lineW = 2 * scale;
  const fontSize = Math.max(11, 14 * scale);
  ctx.lineWidth = lineW;
  ctx.font = `600 ${fontSize}px "IBM Plex Mono", "Menlo", "Consolas", monospace`;
  visible.forEach((b) => {
    const x = b.x1, y = b.y1, w = b.x2 - b.x1, h = b.y2 - b.y1;
    // 填色
    ctx.fillStyle = fillColor;
    ctx.fillRect(x, y, w, h);
    // 框線
    ctx.strokeStyle = lineColor;
    ctx.strokeRect(x, y, w, h);
    // 標籤背景
    const text = tLabel(b.label);
    const textW = ctx.measureText(text).width;
    const padX = 6 * scale, padY = 4 * scale;
    const labelH = fontSize + padY * 2;
    const labelW = textW + padX * 2;
    const labelY = Math.max(0, y - labelH);
    ctx.fillStyle = labelBg;
    ctx.fillRect(x, labelY, labelW, labelH);
    // 標籤文字
    ctx.fillStyle = labelFg;
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + padX, labelY + labelH / 2);
  });
  // 3. 下載
  const studyId = $('study-id').textContent || 'CXR';
  canvas.toBlob((blob) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${studyId}_annotated.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, 'image/png');
}

$('export-btn').addEventListener('click', exportAnnotated);

// 翻譯 CURE 報告全文:有對照表的 phrase 翻繁中,其他保留英文 (醫療準確性)
function translateCureReport(en) {
  if (!en) return en;
  // 把完整匹配的 phrase 替換
  let out = en;
  for (const [k, v] of Object.entries(LABEL_ZH)) {
    const re = new RegExp('\\b' + k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'gi');
    out = out.replace(re, v);
  }
  return out;
}

// 翻譯後端推論 log:用關鍵字 match,翻成繁中
function translateBackendLog(en) {
  if (!en) return en;
  // [run] {name}
  if (en.startsWith('[run] ')) return t('backend.run', { name: en.slice(6) });
  // [gate] running ...
  if (en === '[gate] running Rad-DINO linear probe ...') return t('backend.gate.start');
  // [gate] p=0.8942 thr=0.0557 verdict=ABN (94ms)
  const mGate = en.match(/^\[gate\] p=([\d.]+) thr=([\d.]+) verdict=(\w+) \(([\d.]+)ms\)$/);
  if (mGate) {
    const [, p, thr, v, ms] = mGate;
    const vZh = v === 'ABN' ? t('backend.gate.verdict.abn') : t('backend.gate.verdict.norm');
    return t('backend.gate.result', { p: parseFloat(p), t: parseFloat(thr), v: vZh, ms: parseFloat(ms) });
  }
  // [cure] loading ...
  if (en === '[cure] loading MedGemma-4B + CURE LoRA ...') return t('backend.cure.load');
  // [cure] image preprocessed
  if (en === '[cure] image preprocessed (CLAHE + resize 448)') return t('backend.cure.preprocess');
  // [cure] generated (699ms, 23 chars)
  const mCure = en.match(/^\[cure\] generated \(([\d.]+)ms, (\d+) chars\)$/);
  if (mCure) return t('backend.cure.generated', { ms: parseFloat(mCure[1]), n: parseInt(mCure[2]) });
  // [cure] generation failed: ...
  if (en.startsWith('[cure] generation failed:')) {
    return t('backend.cure.fail', { err: en.slice('[cure] generation failed:'.length).trim() });
  }
  // [done] {n} bboxes | total {ms}ms
  const mDone = en.match(/^\[done\] (\d+) bboxes \| total ([\d.]+)ms$/);
  if (mDone) return t('backend.done', { n: mDone[1], ms: parseFloat(mDone[2]) });
  // [done] total {ms}ms (NORM 情況)
  const mDoneN = en.match(/^\[done\] total ([\d.]+)ms$/);
  if (mDoneN) return t('backend.done.norm', { ms: parseFloat(mDoneN[1]) });
  // 預設:英文原文
  return en;
}

dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
  if (e.target.files[0]) uploadFile(e.target.files[0]);
});

['dragenter', 'dragover'].forEach((ev) =>
  document.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add('is-dragover');
  })
);
['dragleave', 'drop'].forEach((ev) =>
  document.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove('is-dragover');
  })
);
document.addEventListener('drop', (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
});
