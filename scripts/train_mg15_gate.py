"""R33 — MedGemma 1.5 SigLIP 1152-d vision features → linear probe gate.

比 R30/R32 (Rad-DINO 768-d) 維度高 50%,且 google 官方 CXR 預訓
(Chest ImaGenome anatomy localization 是 MedGemma 1.5 主要訓練任務)。

預期:
- AUC > 0.9824 (Rad-DINO) (R33 假設)
- recall_abnormal=0.995 + recall_normal > 0.5942 (R32 best)

用法:
  python scripts/train_mg15_gate.py                # 全量 12k VinDr (MedGemma 1.5 features)
  python scripts/train_mg15_gate.py --n_max 200    # 快速 200 張驗證
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForImageTextToText, AutoProcessor
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
IMG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"
CACHE_PATH = REPO / "results" / "medgemma1_5_cls_full.npz"
OUT_DIR = REPO / "results" / "gate_mg15"

MG15_ID = "unsloth/medgemma-1.5-4b-it"


def build_image_labels(csv_path: Path) -> dict[str, int]:
    df = pd.read_csv(csv_path)
    image_labels: dict[str, int] = {}
    for img_id, group in df.groupby("image_id"):
        is_normal = (group["class_name"] == "No finding").all()
        image_labels[str(img_id)] = 0 if is_normal else 1
    return image_labels


def extract_cls_features(processor, model, image_paths: list[Path], batch_size: int = 1) -> tuple[np.ndarray, list[str]]:
    """Extract [CLS] features from MedGemma 1.5 SigLIP vision tower (1152-d)."""
    from cxrxvlm.inference.preprocess import load_image_unicode_safe

    feats = []
    valid_ids = []
    t0 = time.time()
    for i, ip in enumerate(image_paths):
        if not ip.exists():
            for ext in [".png", ".jpeg", ".PNG", ".JPG"]:
                p = ip.with_suffix(ext)
                if p.exists():
                    ip = p
                    break
        try:
            img = load_image_unicode_safe(ip)
            inputs = processor.image_processor(images=img, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                out = model.model.vision_tower(**inputs)
            # last_hidden_state: (1, 4096, 1152) — pool to (1, 1152)
            # Use mean pooling (Rad-DINO 最佳) or CLS (first token)
            cls = out.last_hidden_state[:, 0].float().cpu().numpy()  # (1, 1152) CLS
            # mean = out.last_hidden_state.mean(dim=1).float().cpu().numpy()  # (1, 1152) mean
            feats.append(cls[0])
            valid_ids.append(ip.stem)
        except Exception as e:
            logger.info(f"  err {ip.name}: {e}")
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(image_paths) - i - 1) / rate
            logger.info(f"  {i+1}/{len(image_paths)} | {elapsed:.0f}s | {rate:.1f}/s | ETA {eta:.0f}s")
    return np.stack(feats, axis=0), valid_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_max", type=int, default=None, help="限縮樣本數 (default 全量)")
    ap.add_argument("--force", action="store_true", help="強制重抽特徵")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image_labels = build_image_labels(TRAIN_CSV)
    img_ids = sorted(image_labels.keys())
    if args.n_max is not None:
        img_ids = img_ids[: args.n_max]
    logger.info(f"處理 {len(img_ids)} 張")

    image_paths = [IMG_DIR / f"{i}.jpg" for i in img_ids]

    # 載入 MedGemma 1.5
    logger.info(f"loading {MG15_ID} ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MG15_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MG15_ID, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    model.eval()
    logger.info(f"  loaded {time.time()-t0:.1f}s | VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # Cache or load
    if CACHE_PATH.exists() and not args.force:
        logger.info(f"cache hit: {CACHE_PATH}")
        data = np.load(CACHE_PATH, allow_pickle=True)
        all_feats = data["feats"]
        all_ids = list(data["ids"])
        # Subselect
        mask = [i in all_ids for i in img_ids]
        if not all(mask):
            logger.info(f"  cache only has {sum(mask)}/{len(img_ids)} of requested, extracting rest")
            keep = [i for i, m in enumerate(mask) if m]
            X = all_feats[keep]
            matched_ids = [all_ids[i] for i in keep]
        else:
            X = all_feats
            matched_ids = img_ids
    else:
        X, matched_ids = extract_cls_features(processor, model, image_paths)
        np.savez(CACHE_PATH, feats=X, ids=np.array(matched_ids, dtype=object))
        logger.info(f"  cached to {CACHE_PATH}")

    y = np.array([image_labels[i] for i in matched_ids])
    logger.info(f"X: {X.shape} y: {y.shape} | normal={sum(y==0)} abnormal={sum(y==1)}")

    # 80/20 split
    from sklearn.model_selection import train_test_split
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    split = int(0.8 * len(X))
    tr_idx, va_idx = idx[:split], idx[split:]
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xva, yva = X[va_idx], y[va_idx]
    logger.info(f"train: {len(tr_idx)} | val: {len(va_idx)}")

    # Sweep pos_weight for linear probe (recall_abnormal >= 0.995)
    logger.info("\n=== pos_weight sweep (CLS pool) ===")
    for pw in [1.0, 2.0, 4.0, 6.0, 8.0, 10.0]:
        lr = LogisticRegression(max_iter=1000, class_weight={0: 1, 1: pw}, C=1.0, solver='lbfgs')
        lr.fit(Xtr, ytr)
        p = lr.predict_proba(Xva)[:, 1]
        auc = roc_auc_score(yva, p)
        # threshold @ recall_abnormal=0.995
        for thr in np.linspace(0.001, 0.5, 100):
            rec_ab = (p[yva == 1] >= thr).mean()
            if rec_ab >= 0.995:
                rec_no = (p[yva == 0] >= thr).mean()
                fp = 1 - rec_no
                logger.info(f"  pw={pw} | AUC={auc:.4f} | thr={thr:.4f} | rec_ab={rec_ab:.4f} | rec_no={rec_no:.4f} | FP={fp:.4f}")
                break


if __name__ == "__main__":
    main()
