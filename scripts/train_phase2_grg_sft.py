"""Phase2 GRG SFT — 訓練 MedGemma-4B + CURE LoRA 在 VinDr 12000 圖上。

依藍圖 cxrxvlm-v2.mmd §5 + ADR-005 設計, 解 R18 (CURE 結構性兜底 92%):

訓練目標: 學 VinDr 14 病灶的 CURE 風格 "{phrase} [cx,cy,w,h]." 報告
         + normal 圖 "No finding." (救回 2 張 FP bbox)

R25 硬體導向優化 (RTX 5090 sm_120 + Ultra 9 285 + 64GB RAM):
  O1  Image pre-cache to RAM (4564 PIL @ 448x448 ≈ 2.7GB, 消除 8ms/img decode)
  O2  num_workers 4→2 + prefetch_factor 4→2 (解 v4/v5 IO 阻塞)
  O3  transformers attn_implementation=sdpa (flash_attn fallback, sm_120 safe)
  O4  torch.set_float32_matmul_precision("high") (TF32 加速)
  O5  bypass R22 sample_weight tensor (sampler 已加權, 多餘)
  O6  cudnn.benchmark=True (固定 shape 自動選最佳 kernel)
  O7  persistent_workers=False (避免 epoch 邊界 worker rebuild 卡頓)

R28 v6 精準優化 (解 step 520+ 卡頓 100s+ 瓶頸):
  T1  torch.compile(model, mode="reduce-overhead") — 固定 shape kernel fusion
       預期 20-40% 加速,首次編譯 +60s,後續每步 -30s
  T2  num_workers 2→4 — Ultra 9 285 24 cores 跑 2 浪費 22 cores
       配合 pre-cache 已做完 (3GB in RAM),IO 壓力低
  T3  prefetch_factor 2→4 — 給 GPU 雙倍 buffer,降低 batch gap
  T4  gradient_checkpointing 預設 False — 現 peak 16.2GB,離 OOM (32GB) 還 16GB 餘裕
       犧牲 VRAM 換 forward 速度,若 OOM 加回 --grad_checkpoint
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# 提早設 HF 環境 (避 symlink 警告)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# R25 O6: cudnn benchmark 自動選最佳 kernel (固定 batch=2 shape)
import torch
torch.backends.cudnn.benchmark = True
# R25 O4: 啟用 TF32 加速 matmul (RTX 5090 Blackwell Tensor Core 支援)
torch.set_float32_matmul_precision("high")

from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# === 預設值 (沿用 baseline 配方) ===
BASE_MODEL_ID = "google/medgemma-4b-it"
CURE_ADAPTER_ID = "pamessina/medgemma-4b-it-cure"
GRG_PROMPT = "Generate a grounded report."  # CURE 官方 prompt (勿改)
IMAGE_SIZE = 448  # CURE 預處理目標


def build_model(device: str = "cuda", use_compile: bool = False, use_grad_ckpt: bool = False):
    """建 MedGemma-4B + CURE LoRA (QLoRA 配方)。

    R28 v6 精準優化:
      T1 use_compile=True → torch.compile(model, mode="reduce-overhead")
        固定 shape (bs=2, max_label=384) 自動 kernel fusion
        預期 20-40% 加速,首次 +60s 編譯時間
      T4 use_grad_ckpt=True → 強制 gradient_checkpointing (預設 False)
        v5 16.2GB peak 距 OOM (32GB) 還 16GB 餘裕,不需 ckpt
    """
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    from peft import PeftModel

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, CURE_ADAPTER_ID, is_trainable=True)
    if use_grad_ckpt:
        # R25 保留選項:若 VRAM 吃緊可開,但犧牲 30% 速度
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    # 凍結 CURE 的 modules_to_save (lm_head + embed_tokens vocab 擴展保留)
    for n, p in model.named_parameters():
        if any(k in n for k in ["lm_head", "embed_tokens"]):
            p.requires_grad_(False)
    if use_compile:
        # R28 T1: torch.compile reduce-overhead 模式
        # 適合固定 shape 訓練,CUDA graphs + kernel fusion
        logger.info("[phase2] R28 T1: torch.compile(mode='reduce-overhead') ...")
        model = torch.compile(model, mode="reduce-overhead")
    return model


def smoke_main(args) -> None:
    """5 step 煙霧測試 (dummy image)。"""
    logger.info(f"[phase2] smoke: bs={args.batch_size}, accum={args.grad_accum}, lr={args.lr}")
    from transformers import AutoProcessor
    from PIL import Image

    t0 = time.time()
    model = build_model()
    logger.info(f"[phase2] model built: {time.time()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB")

    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[phase2] trainable: {tr/1e6:.1f}M")

    proc = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(128, 128, 128))
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img}, {"type": "text", "text": GRG_PROMPT},
    ]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=text, images=img, return_tensors="pt").to("cuda")
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    labels = inputs["input_ids"].clone()

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, fused=True
    )
    model.train()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for s in range(args.max_steps):
        t = time.time()
        out = model(**inputs, labels=labels)
        out.loss.backward()
        if (s + 1) % args.grad_accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
        times.append(time.time() - t)
        if s == 0 or (s + 1) % max(1, args.max_steps // 5) == 0:
            logger.info(f"  step {s+1}: loss={out.loss.item():.3f}, "
                  f"{times[-1]:.2f}s, peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GB")
    avg = sum(times[1:]) / max(1, len(times) - 1)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    logger.info(f"\n[phase2] smoke done: avg={avg:.2f}s/step, peak={peak:.2f}GB, est 2000step={avg*2000/3600:.1f}h")


def eval_bbox_rate(lora_path: Path, gate_ckpt: Path, n_normal: int = 10, n_abnormal: int = 10) -> dict:
    """v5 mid-training eval: 跑 n_normal+n_abnormal 抽樣,統計 bbox 命中率。

    從 verify_e2e_50.stratified_sample 取固定 seed 樣本 (保證跨 step 可比)。
    回傳 {norm_pass, abn_pass, score},score = (norm_pass + abn_pass) / 2。
    """
    import torch as _torch
    # 清 GPU cache 避免 OOM(訓練 model 仍在 VRAM)
    _torch.cuda.empty_cache()

    # 確保 scripts/ 可被 import (從 REPO 根目錄加 sys.path)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from scripts.verify_e2e_50 import stratified_sample
    from cxrxvlm.inference import CXRInferencePipeline

    samples = stratified_sample(n_normal, n_abnormal)
    pipe = CXRInferencePipeline(
        gate_ckpt=str(gate_ckpt),
        cure_adapter_id=str(lora_path),
        cure_base_id="google/medgemma-4b-it",
        gate_threshold=0.5,
        max_new_tokens=256,  # mid eval 較短,加速
    )
    norm_pass = 0
    abn_pass = 0
    n_err = 0
    for img_path, gt in samples:
        try:
            r = pipe.run(img_path, output_dir=None)
            n_bbox = len(r.bboxes)
            if gt == 0 and n_bbox == 0:
                norm_pass += 1
            elif gt == 1 and n_bbox >= 1:
                abn_pass += 1
        except Exception:
            n_err += 1
    del pipe
    _torch.cuda.empty_cache()
    return {
        "norm_pass": norm_pass / max(1, n_normal),
        "abn_pass": abn_pass / max(1, n_abnormal),
        "score": (norm_pass + abn_pass) / max(1, n_normal + n_abnormal),
        "n_err": n_err,
    }


def full_main(args) -> None:
    """全量 VinDr 訓練管線。"""
    import warnings
    warnings.filterwarnings("ignore")
    from transformers import AutoProcessor
    from peft import PeftModel

    from cxrxvlm.data.grounded_datasets import VinDrGroundedDataset
    from cxrxvlm.data.cure_grg_collate import CureGRGCollate

    # 1) Dataset + Collate
    logger.info(f"[phase2] loading VinDrGroundedDataset split={args.split} "
          f"include_normal={args.include_normal} normal_ratio={args.normal_ratio}...")
    ds = VinDrGroundedDataset(
        split=args.split,
        include_normal=args.include_normal,
        normal_ratio=args.normal_ratio if args.include_normal else None,
    )
    logger.info(f"[phase2] dataset: {len(ds)} images, {len(ds)/args.batch_size:.0f} step/epoch")

    proc = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    collate = CureGRGCollate(proc, max_label_tokens=args.max_label_tokens)

    # R22 reward shaping: WeightedRandomSampler — abnormal 樣本抽樣權重 2x
    # 防止 model collapse (永遠答 No finding. 是 loss local minimum)
    # 等同 loss weighting 但在資料層 (更穩、不破壞 HF ModelOutput)
    if args.include_normal and args.r22_weight:
        # VinDrGroundedDataset.__init__ 後, ds.img_ids 順序為 [abnormal..., normal...]
        # abnormal_ids = ds.samples_by_img.keys()
        ann_ids_set = set(ds.samples_by_img.keys())
        sample_weights = [
            args.r22_abn_weight if iid in ann_ids_set else args.r22_norm_weight
            for iid in ds.img_ids
        ]
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=len(ds), replacement=True
        )
        # R28 v6: num_workers 2→4 + prefetch 2→4
        # 配合 R25 O1 pre-cache 已做完 (3GB in RAM),IO 壓力低
        # Ultra 9 285 24 cores 跑 2 浪費,4 充分利用 P-cores (8P+16E)
        dl = DataLoader(
            ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.num_workers, collate_fn=collate,
            pin_memory=True, persistent_workers=False,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        )
        logger.info(f"[phase2] R22 WeightedRandomSampler: abn={args.r22_abn_weight} norm={args.r22_norm_weight}")
    else:
        # R28 v6: 同上 num_workers 4 + prefetch 4
        dl = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            collate_fn=collate, pin_memory=True, persistent_workers=False,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        )

    # 2) Model
    logger.info(f"[phase2] building model (compile={args.use_compile}, grad_ckpt={args.use_grad_ckpt})...")
    t0 = time.time()
    model = build_model(use_compile=args.use_compile, use_grad_ckpt=args.use_grad_ckpt)
    logger.info(f"[phase2] model built: {time.time()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/1024**3:.2f}GB")

    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[phase2] trainable: {tr/1e6:.1f}M (1.0% of 3871M)")

    # 3) Optimizer + Scheduler
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, fused=True, weight_decay=0.0,
    )
    total_steps = args.max_steps
    warmup_steps = max(1, int(total_steps * 0.05))  # 5% warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: min(1.0, s / warmup_steps) * max(0.1, 1.0 - (s - warmup_steps) / max(1, total_steps - warmup_steps)),
    )

    # 4) Setup output
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train.log"
    log_f = log_path.open("a", encoding="utf-8")
    def log(msg: str) -> None:
        logger.info(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    # v5 mid eval state
    best_score: float | None = None
    best_lora: str | None = None
    # R24 早停冷卻:連續 2 次下降才觸發,防 mid eval 抽樣抖動誤判
    consecutive_drops = 0
    last_score: float | None = None

    log(f"[phase2] start | bs={args.batch_size}, accum={args.grad_accum}, "
        f"eff_bs={args.batch_size*args.grad_accum}, lr={args.lr}, max_steps={args.max_steps}, "
        f"warmup={warmup_steps}, save_every={args.save_every}")
    if args.r22_weight:
        log(f"[phase2] R22 reward shaping: WeightedRandomSampler "
            f"abn={args.r22_abn_weight} norm={args.r22_norm_weight} (abnormal 被多看)")
    log(f"[phase2] R28 v6: workers={args.num_workers}, prefetch={args.prefetch_factor}, "
        f"compile={args.use_compile}, grad_ckpt={args.use_grad_ckpt}")
    if args.mid_eval:
        log(f"[phase2] v5 mid eval: 每 {args.save_every} step 跑 {args.eval_n_normal}N+{args.eval_n_abnormal}A bbox rate "
            f"(gate={args.gate_ckpt.name})")
    if args.early_stop:
        log(f"[phase2] R24 early stop: 連續 2 次 score 下降 (各 >=3%) 觸發, 防 mid eval 抽樣抖動誤判")
    # 修正:est_time 為「1000 step 預估耗時」,先前公式乘 epoch_steps 自相矛盾
    est_h = args.max_steps * 1.32 / 3600
    log(f"[phase2] dataset={len(ds)} images, "
        f"epoch_steps={len(dl)}, est_time={est_h:.1f}h (for {args.max_steps} steps)")

    # 5) Train loop
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    step = 0
    micro_step = 0
    losses = []
    accum_loss = 0.0
    done = False
    while not done:
        for batch in dl:
            batch = {k: v.to("cuda", non_blocking=True) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
            t = time.time()
            # R22: 資料層 WeightedRandomSampler 已 weighting (abnormal 2x),不需 loss multiply
            # R25 O5: 跳過 sample_weight tensor (sampler 已加權, collate 仍會建但 pop 掉)
            batch.pop("sample_weight", None)
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            accum_loss += loss.item()
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                step_t = time.time() - t
                losses.append(accum_loss)
                accum_loss = 0.0

                if step == 1 or step % args.log_every == 0 or step >= total_steps:
                    lr = sched.get_last_lr()[0]
                    elapsed = time.time() - t_start
                    avg_step_t = elapsed / step
                    eta_h = (total_steps - step) * avg_step_t / 3600
                    log(f"  step {step}/{total_steps} | loss={sum(losses[-args.log_every:])/min(args.log_every,len(losses)):.3f} "
                        f"| {step_t:.2f}s | lr={lr:.2e} | peak={torch.cuda.max_memory_allocated()/1024**3:.1f}GB "
                        f"| elapsed={elapsed/60:.1f}m | ETA={eta_h:.1f}h")

                if step % args.save_every == 0:
                    ckpt = args.output_dir / f"checkpoint-{step}.pt"
                    log(f"[phase2] saving -> {ckpt.name}")
                    # 存 LoRA 權重 (PeftModel.save_pretrained)
                    model.save_pretrained(str(args.output_dir / f"lora-{step}"))
                    # v5 mid-training eval: 跑 20 張抽樣,統計 bbox 命中率
                    if args.mid_eval:
                        log(f"[phase2] mid eval at lora-{step}...")
                        t_eval = time.time()
                        score = eval_bbox_rate(
                            args.output_dir / f"lora-{step}",
                            args.gate_ckpt,
                            n_normal=args.eval_n_normal,
                            n_abnormal=args.eval_n_abnormal,
                        )
                        eval_elapsed = time.time() - t_eval
                        log(f"[phase2] mid eval lora-{step}: "
                            f"norm_pass={score['norm_pass']:.1%} abn_pass={score['abn_pass']:.1%} "
                            f"score={score['score']:.1%} (elapsed {eval_elapsed:.0f}s)")
                        # 記錄到 mid_eval.jsonl
                        mid_log = args.output_dir / "mid_eval.jsonl"
                        with mid_log.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"step": step, **score,
                                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                        # R24 早停判斷:連續 2 次 score 下降 (各 ≥ 3%) 才觸發,防 mid eval 抽樣抖動
                        if args.early_stop:
                            cur = score["score"]
                            if best_score is None or cur > best_score:
                                best_score = cur
                                best_lora = f"lora-{step}"
                                consecutive_drops = 0
                                log(f"[phase2] NEW BEST: {best_lora} score={best_score:.1%}")
                            elif last_score is not None and cur < last_score - 0.03:
                                consecutive_drops += 1
                                log(f"[phase2] score drop {consecutive_drops}/2: {cur:.1%} "
                                    f"(prev={last_score:.1%}, best={best_score:.1%})")
                                if consecutive_drops >= 2:
                                    log(f"[phase2] EARLY STOP: 連續 2 次下降 "
                                        f"({last_score:.1%} → {cur:.1%}), best={best_lora}")
                                    done = True
                                    break
                            else:
                                # score 持平或微升,重置冷卻
                                consecutive_drops = 0
                            last_score = cur

                if step >= total_steps:
                    done = True
                    break

    # 6) Final save
    final_lora = args.output_dir / "lora-final"
    model.save_pretrained(str(final_lora))
    peak = torch.cuda.max_memory_allocated() / 1024**3
    # v5: 讀 mid_eval.jsonl 整合進 summary
    mid_eval_results: list[dict] = []
    mid_log = args.output_dir / "mid_eval.jsonl"
    if mid_log.exists():
        for line in mid_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                mid_eval_results.append(json.loads(line))
    summary = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "full",
        "n_images": len(ds),
        "max_steps": step,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "final_loss": sum(losses[-args.log_every:]) / min(args.log_every, len(losses)),
        "peak_VRAM_GB": round(peak, 2),
        "elapsed_h": round((time.time() - t_start) / 3600, 2),
        "trainable_M": round(tr / 1e6, 1),
        "mid_eval": mid_eval_results,
        "best_lora": best_lora,
        "best_score": best_score,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"\n[phase2] DONE | {summary}")
    log_f.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true", help="5 step dummy smoke")
    ap.add_argument("--output_dir", type=Path, default=REPO / "checkpoints" / "phase2_grg_sft")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--max_label_tokens", type=int, default=384)
    ap.add_argument("--num_workers", type=int, default=4,
                    help="R28 v6: DataLoader workers (預設 4, Ultra 9 285 24 cores 充分利用)")
    ap.add_argument("--prefetch_factor", type=int, default=4,
                    help="R28 v6: prefetch (預設 4, 配合 workers=4 給 GPU 雙倍 buffer)")
    ap.add_argument("--use_compile", action="store_true",
                    help="R28 v6 T1: torch.compile(model, mode='reduce-overhead') 預期 20-40% 加速 (首次 +60s)")
    ap.add_argument("--use_grad_ckpt", action="store_true",
                    help="R28 v6 T4: 強制 gradient_checkpointing (預設 False,v5 peak 16.2GB 離 OOM 還 16GB)")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--include_normal", action="store_true",
                    help="R18 解法: 把 VinDr 8489 normal 圖加入 (findings=[] → 'No finding.')")
    ap.add_argument("--normal_ratio", type=float, default=1.0,
                    help="normal 圖數量 = abnormal 數 × 此 ratio (預設 1:1, include_normal=True 時生效)")
    ap.add_argument("--r22_weight", action="store_true",
                    help="R22 reward shaping: 用 WeightedRandomSampler 對 abnormal 圖加權抽樣")
    ap.add_argument("--r22_abn_weight", type=float, default=2.0,
                    help="R22 abnormal 樣本抽樣權重 (預設 2.0, normal=1.0)")
    ap.add_argument("--r22_norm_weight", type=float, default=1.0,
                    help="R22 normal 樣本抽樣權重 (預設 1.0)")
    ap.add_argument("--mid_eval", action="store_true",
                    help="v5: 每 save_every 跑 mid-training bbox eval (預設 10N+10A)")
    ap.add_argument("--early_stop", action="store_true",
                    help="R24: 連續 2 次 mid eval score 下降 (各 >=3%) 才觸發早停 (防 R23 lora-final collapse + 抽樣抖動)")
    ap.add_argument("--gate_ckpt", type=Path,
                    default=REPO / "results" / "gate" / "gate_model.pt",
                    help="Mid eval 用的 gate checkpoint (R21 pw=6.0)")
    ap.add_argument("--eval_n_normal", type=int, default=10,
                    help="Mid eval normal 抽樣數")
    ap.add_argument("--eval_n_abnormal", type=int, default=10,
                    help="Mid eval abnormal 抽樣數")
    args = ap.parse_args()

    if args.dry_run:
        args.max_steps = 5
        smoke_main(args)
    else:
        full_main(args)


if __name__ == "__main__":
    main()
