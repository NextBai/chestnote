"""CXRxVLM Web Demo — Flask + SSE 隨地部署版 (R30 production)。

執行:
    python -m infer.demo.app

瀏覽器開 http://localhost:7860

設計說明: 改用 Server-Sent Events 而非 WebSocket,原因:
- SSE 走 HTTP streaming,Flask 在每個 request thread 內 yield —
  完全沒有跨 thread emit 的 context 問題。
- 上傳 multipart/form-data,推論 progress 用 `data: {...}\n\n` 推到前端。
- 缺點: 單向(只能 server→client),但 demo 只需要這個方向。

上傳圖: 收到後立刻寫到系統 temp dir,推論結束自動清掉,
不留任何 trace 在硬碟。
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path

# 確保 infer/ 內的 cxrxvlm 套件可 import
_INFER_DIR = Path(__file__).resolve().parent.parent
if str(_INFER_DIR) not in sys.path:
    sys.path.insert(0, str(_INFER_DIR))

from flask import Flask, Response, render_template, request, stream_with_context

# 動態 CURE prompt 切換:依 gate p 選 system + user prompt
from cxrxvlm.inference.pipeline import _select_cure_prompts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("cxrxvlm.demo")


def _configure_logging():
    """把 demo 噪音降下來:套件 logger 設 WARNING,套件 deprecation 警告 suppress。

    這些都是 upstream 套件 (transformers/peft/bitsandbytes) 內部噪音,
    對 R30 production 無害 — 但 demo console 被刷滿讓人懷疑有問題。
    """
    # 1. 套件 logger 降噪 (默認 INFO 太吵)
    for noisy in ("transformers", "peft", "bitsandbytes", "urllib3", "httpx",
                  "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # 2. peft 對 vision_tower missing keys 是 CURE 設計 (只 fine-tune LM),
    #    tie_word_embeddings 警告合併時才有問題,推論路徑不影響。
    warnings.filterwarnings(
        "ignore",
        message=r".*Found missing adapter keys while loading the checkpoint.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*tie_word_embeddings=True.*",
        category=UserWarning,
    )
    # 3. bitsandbytes _check_is_size 在 bitsandbytes<0.50 + torch>2.10 觸發
    warnings.filterwarnings(
        "ignore",
        message=r".*_check_is_size.*",
        category=FutureWarning,
    )
    # 4. transformers 5.12 processor_kwargs deprecation
    warnings.filterwarnings(
        "ignore",
        message=r".*processor_kwargs.*",
    )

    # 5. transformers 用 print() 印 deprecation (不走 warnings module),
    #    攔 stderr 過濾 [transformers] 開頭的噪音行
    #    跟 peft missing adapter keys 的多行清單
    import io
    class _StderrFilter(io.TextIOBase):
        def __init__(self, wrapped):
            self._wrapped = wrapped
            self._buf = ""
            self._drop_until_newline = False  # 多行 drop 模式
        def write(self, s):
            self._buf += s
            while "\n" in self._buf:
                line, _, self._buf = self._buf.partition("\n")
                if self._drop_until_newline:
                    # 仍在 multi-line drop 區塊內,跳過這行
                    if not line.startswith(" "):
                        # 看到新的非縮排行 (e.g. "warnings.warn(msg)"),結束 drop
                        self._drop_until_newline = False
                    else:
                        continue
                if self._should_drop(line):
                    # 偵測到需要 drop 的第一行
                    if self._is_multiline_start(line):
                        self._drop_until_newline = True
                    continue
                self._wrapped.write(line + "\n")
            return len(s)
        @staticmethod
        def _should_drop(line):
            ls = line.strip()
            return (
                ls.startswith("[transformers] Kwargs passed to `processor.__call__`")
                or ls.startswith("[transformers] Deprecated: `processor.image_token")
                or ls.startswith("Loading checkpoint")
                or ls.startswith("Found missing adapter keys")
                or "warnings.warn" in ls  # 警告的結尾行
            )
        @staticmethod
        def _is_multiline_start(line):
            # missing adapter keys 警告第一行後續是長 list 然後 'warnings.warn(msg)'
            return "Found missing adapter keys" in line
        def flush(self):
            if self._buf:
                if not self._should_drop(self._buf) and not self._drop_until_newline:
                    self._wrapped.write(self._buf)
                self._buf = ""
            self._wrapped.flush()

    # 替換 sys.stderr 為 filter,但保留原始 reference 給 logging handler 用
    # (logging 已經設了 handler 寫到它自己的 stream,不會被我們的 filter 干擾)
    if not isinstance(sys.stderr, _StderrFilter):
        sys.stderr = _StderrFilter(sys.stderr)


_configure_logging()

# ── Flask 初始化 ─────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB
app.config["GATE_CKPT"] = str(_INFER_DIR / "models" / "gate_model.pt")

# Lazy-loaded pipeline, thread-safe
_pipeline = None
_pipeline_lock = threading.Lock()

# Warmup status (model 載入狀態,給 /health 跟前端 polling 用)
_warmup_state = {
    "pipeline_init": False,   # CXRInferencePipeline 物件已建好
    "gate_loaded": False,     # Rad-DINO 載完
    "cure_loaded": False,     # MedGemma-4B 載完
    "warmup_done": False,     # dummy image 跑過一輪 (CUDA kernel JIT done)
    "error": None,
}

# In-memory token bucket rate limit (5 req/min/IP)
import collections
_rate_limits: dict[str, collections.deque] = {}
_RATE_LIMIT_MAX = 5
_RATE_LIMIT_WINDOW = 60  # seconds


def _check_rate_limit(ip: str) -> bool:
    """Token bucket: 回傳 True 表示允許,False 表示限流。"""
    import time as _rl_time
    now = _rl_time.time()
    if ip not in _rate_limits:
        _rate_limits[ip] = collections.deque()
    bucket = _rate_limits[ip]
    # 移除過期 token
    while bucket and bucket[0] < now - _RATE_LIMIT_WINDOW:
        bucket.popleft()
    if len(bucket) >= _RATE_LIMIT_MAX:
        return False
    bucket.append(now)
    return True


def _get_pipeline():
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            log.info("[init] loading CXRInferencePipeline ...")
            from cxrxvlm.inference import CXRInferencePipeline

            gate_ckpt = app.config["GATE_CKPT"]
            if not Path(gate_ckpt).exists():
                raise FileNotFoundError(
                    f"gate ckpt not found: {gate_ckpt}\n"
                    "請從 CXRxVLM 主專案複製 models/gate_model.pt 到 infer/models/"
                )

            _pipeline = CXRInferencePipeline(
                gate_ckpt=gate_ckpt,
                load_cure_in_4bit=True,
                enable_pg_fallback=False,
                enable_sampling_fallback=False,
                seed=42,
            )
            _warmup_state["pipeline_init"] = True
            log.info("[init] pipeline ready (CXRInferencePipeline object built)")
    return _pipeline


def _background_warmup():
    """在背景 thread 載入 gate + CURE + 跑一張 dummy 觸發 CUDA kernel JIT。
    Server 啟動 5 秒內就 listen port,使用者開瀏覽器看到 /health 回 "loading",
    等幾秒後 /health 回 "ready"。第一次 demo request 完全沒 cold-start spike。
    """
    try:
        pipe = _get_pipeline()

        # 載 Rad-DINO + 跑一張 dummy 觸發 gate forward + kernel JIT
        from PIL import Image
        dummy = Image.new("RGB", (512, 512), (128, 128, 128))
        log.info("[warmup] triggering gate load + dummy forward ...")
        t0 = time.time()
        is_abn, p = pipe._gate_predict(dummy)
        _warmup_state["gate_loaded"] = True
        log.info("[warmup] gate ready (p=%.4f, %.1fs)", p, time.time() - t0)

        # 載 MedGemma-4B (8GB,最久) + 跑一張 dummy 觸發 CURE forward + kernel JIT
        from cxrxvlm.inference.preprocess import cure_preprocess
        log.info("[warmup] triggering CURE load + dummy forward ...")
        t1 = time.time()
        cure_img = cure_preprocess(dummy)
        # 用 PG prompt 觸發 CURE (比 GRG prompt 短,省 warmup 時間)
        try:
            _ = pipe._cure_generate(cure_img, prompt="Locate the most likely finding in this chest X-ray.")
            _warmup_state["cure_loaded"] = True
            log.info("[warmup] CURE ready (%.1fs)", time.time() - t1)
        except Exception as e:
            # warmup 失敗不致命 — 第一次真實 request 還會重試
            log.warning("[warmup] CURE warmup failed (non-fatal): %s", e)
            _warmup_state["error"] = f"cure_warmup: {e}"

        _warmup_state["warmup_done"] = True
        log.info("[warmup] ALL READY — total %.1fs", time.time() - t0)
    except Exception as e:
        log.exception("[warmup] fatal")
        _warmup_state["error"] = f"{type(e).__name__}: {e}"


# ── SSE 工具 ─────────────────────────────────────────────────
def _sse_event(event: str, data: dict) -> str:
    """SSE 格式: `event: <name>\ndata: <json>\n\n`"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _bboxes_to_pixel(bboxes, width, height):
    out = []
    for b in bboxes:
        x1, y1, x2, y2 = b.to_xyxy_pixel(width, height)
        out.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "label": b.label,
            "area_pct": round(b.area * 100, 2),
        })
    return out


# ── 推論 streaming generator ────────────────────────────────
def _run_inference_stream(image_path: Path):
    """SSE generator — 在 request thread 內 yield 進度 + 結果。
    任何 exception 都會 yield error event 然後結束。
    """
    pipe = None
    try:
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "info",
                                  "msg": f"[run] {image_path.name}"})

        # ── Stage 1: gate ─────────────────────────────────
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "info",
                                  "msg": "[gate] running Rad-DINO linear probe ..."})
        yield _sse_event("stage", {"stage": "gate"})

        from cxrxvlm.inference.preprocess import load_image_unicode_safe

        t0 = time.time()
        orig_image = load_image_unicode_safe(image_path)
        w, h = orig_image.size
        log.info("[gate] image loaded %dx%d", w, h)

        pipe = _get_pipeline()
        is_abnormal, p_abnormal = pipe._gate_predict(orig_image)
        gate_ms = (time.time() - t0) * 1000

        log.info("[gate] p=%.4f thr=%.4f verdict=%s (%.0fms)",
                 p_abnormal, pipe.gate_threshold,
                 "ABN" if is_abnormal else "NORM", gate_ms)

        yield _sse_event("gate_result", {
            "p_abnormal": round(p_abnormal, 4),
            "threshold": round(pipe.gate_threshold, 4),
            "is_abnormal": bool(is_abnormal),
            "gate_ms": round(gate_ms, 1),
        })
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "info",
                                  "msg": f"[gate] p={p_abnormal:.4f} thr={pipe.gate_threshold:.4f} "
                                         f"verdict={'ABN' if is_abnormal else 'NORM'} ({gate_ms:.0f}ms)"})

        if not is_abnormal:
            yield _sse_event("cure_result", {
                "report_text": "No acute cardiopulmonary findings. [AI-generated, requires physician review.]",
                "bboxes": [],
                "image_w": w, "image_h": h,
                "cure_ms": 0.0,
                "total_ms": round(gate_ms, 1),
                "meta": {
                    "gate_p_abnormal": round(p_abnormal, 4),
                    "gate_threshold": round(pipe.gate_threshold, 4),
                    "gate_ms": round(gate_ms, 1),
                    "cure_ms": 0.0,
                    "total_ms": round(gate_ms, 1),
                },
            })
            yield _sse_event("stage", {"stage": "done"})
            yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "ok",
                                      "msg": f"[done] total {gate_ms:.0f}ms"})
            return

        # ── Stage 2: CURE GRG ───────────────────────────
        # 先 yield stage 給前端,即使後面 8GB 下載期間 UI 也不會僵
        yield _sse_event("stage", {"stage": "cure_loading"})
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "info",
                                  "msg": "[cure] loading MedGemma-4B + CURE LoRA ..."})

        from cxrxvlm.inference.preprocess import cure_preprocess

        cure_image = cure_preprocess(orig_image)
        # 動態 prompt 切換:依 gate p_abnormal 選 system + user prompt
        dynamic_sys, dynamic_user, prompt_level = _select_cure_prompts(p_abnormal)
        log.info("[cure] prompt level=%s (gate p=%.4f)", prompt_level, p_abnormal)
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "info",
                                  "msg": f"[CURE] prompt level={prompt_level} (p={p_abnormal:.4f})"})
        # 暫時替換模組 CURE_SYSTEM_PROMPT(_cure_generate 內讀 module level)
        import cxrxvlm.inference.config as _cfg_mod
        _saved_sys = _cfg_mod.CURE_SYSTEM_PROMPT
        _cfg_mod.CURE_SYSTEM_PROMPT = dynamic_sys
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "info",
                                  "msg": "[cure] image preprocessed (CLAHE + resize 448)"})

        t1 = time.time()
        try:
            try:
                raw_text = pipe._cure_generate(cure_image, prompt=dynamic_user)
                cure_ms = (time.time() - t1) * 1000
                yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "info",
                                          "msg": f"[cure] generated ({cure_ms:.0f}ms, {len(raw_text)} chars)"})
            except Exception as e:
                log.exception("[cure_generate] failed")
                yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "error",
                                          "msg": f"[cure] generation failed: {type(e).__name__}: {e}"})
                raw_text = "Generation failed. [AI-generated, requires physician review.]"
                cure_ms = (time.time() - t1) * 1000
                yield _sse_event("cure_result", {
                    "report_text": raw_text,
                    "bboxes": [],
                    "image_w": w, "image_h": h,
                    "cure_ms": round(cure_ms, 1),
                    "total_ms": round((time.time() - t0) * 1000, 1),
                    "meta": {
                        "gate_p_abnormal": round(p_abnormal, 4),
                        "gate_threshold": round(pipe.gate_threshold, 4),
                        "cure_prompt_level": prompt_level,
                        "cure_generation_error": f"{type(e).__name__}: {e}",
                        "hallucination_risk": "cure_generation_failed",
                        "recommendation": "manual_review",
                    },
                })
                return
        finally:
            # 不論成功或失敗,恢復模組 CURE_SYSTEM_PROMPT 避免污染後續呼叫
            _cfg_mod.CURE_SYSTEM_PROMPT = _saved_sys

        from cxrxvlm.inference.postprocess import nms_filter, parse_grg_output

        report_text, raw_bboxes = parse_grg_output(raw_text)
        bboxes = nms_filter(raw_bboxes)

        meta = {
            "gate_p_abnormal": round(p_abnormal, 4),
            "gate_threshold": round(pipe.gate_threshold, 4),
            "cure_prompt_level": prompt_level,
            "n_bboxes_raw": len(raw_bboxes),
            "n_bboxes_filtered": len(bboxes),
            "gate_ms": round(gate_ms, 1),
            "cure_ms": round(cure_ms, 1),
            "total_ms": round((time.time() - t0) * 1000, 1),
            "cure_raw_text": raw_text,
        }
        meta = pipe._assess_hallucination_risk(
            bboxes, raw_text, p_abnormal, is_abnormal, meta
        )

        yield _sse_event("cure_result", {
            "report_text": report_text,
            "bboxes": _bboxes_to_pixel(bboxes, w, h),
            "image_w": w, "image_h": h,
            "cure_ms": round(cure_ms, 1),
            "total_ms": round((time.time() - t0) * 1000, 1),
            "meta": meta,
        })
        yield _sse_event("stage", {"stage": "done"})
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "ok",
                                  "msg": f"[done] {len(bboxes)} bboxes | total {(time.time() - t0) * 1000:.0f}ms"})

    except Exception as e:
        import traceback as _tb
        log.exception("[inference] fatal")
        yield _sse_event("log", {"ts": time.strftime("%H:%M:%S"), "level": "error",
                                  "msg": f"[fatal] {type(e).__name__}: {e}"})
        yield _sse_event("stage", {"stage": "error"})
        log.debug(_tb.format_exc())


# ── Routes ───────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    ready = _warmup_state["warmup_done"]
    resp = {
        "ok": True,
        "pipeline_loaded": _pipeline is not None,
        "gate_loaded": _warmup_state["gate_loaded"],
        "cure_loaded": _warmup_state["cure_loaded"],
        "warmup_done": ready,
        "ready": ready,
        "error": _warmup_state["error"],
    }
    from flask import jsonify
    return jsonify(resp), 200 if ready else 503


@app.route("/analyze", methods=["POST"])
def analyze():
    """上傳 + 推論 (multipart/form-data, image field)。
    圖存到系統 temp,推論完自動刪。不留任何 trace。
    """
    # Rate limit: 5 req/min/IP
    client_ip = request.remote_addr or "unknown"
    if not _check_rate_limit(client_ip):
        return {"error": "rate limit exceeded (5 req/min)"}, 429

    if "image" not in request.files:
        return {"error": "no image"}, 400
    f = request.files["image"]
    # 副檔名:從原始檔名取 (去掉 path 部分,小寫化)
    orig = (f.filename or "upload.png").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    ext = "." + orig.rsplit(".", 1)[-1].lower() if "." in orig else ".jpg"
    if ext not in (".jpg", ".jpeg", ".png"):
        return {"error": f"unsupported format: {ext}"}, 400

    # 寫到 temp,推論完 finally unlink
    tmp = tempfile.NamedTemporaryFile(
        suffix=ext, prefix="cxrxvlm_", delete=False
    )
    f.save(tmp)
    tmp.close()
    save_path = Path(tmp.name)
    log.info("[upload] %s (%d KB)", save_path.name, save_path.stat().st_size // 1024)

    def stream_with_cleanup():
        try:
            yield from _run_inference_stream(save_path)
        finally:
            try:
                save_path.unlink()
                log.info("[cleanup] removed %s", save_path.name)
            except OSError:
                pass

    return Response(
        stream_with_cleanup(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    log.info("[demo] starting on http://localhost:%d", port)
    log.info("[demo] gate ckpt: %s", app.config["GATE_CKPT"])
    # 背景 thread 跑 warmup: server listen 立刻生效,model 載入在背景進行。
    # /health 會回報 warmup 進度,前端可以顯示 "Loading model..." overlay。
    threading.Thread(target=_background_warmup, daemon=True, name="warmup").start()
    # 不用 socketio.run,改用 flask 內建 threaded server
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
