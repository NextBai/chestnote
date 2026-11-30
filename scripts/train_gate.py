"""Phase1 — Rad-DINO linear probe gate 訓練 + threshold 校準。

雙層 Gate-Before-Generate 的 Layer 1 (結構性兜底)。凍結 Rad-DINO ViT-B/14,
只訓一層 Linear(768→1)。目標: recall_abnormal >= 0.995 (寧誤報不漏診),
在此前提下最大化 recall_normal (抑制 FP)。

最佳化: 優先復用 verify_rad_dino_gate.py 產生的 CLS 快取 (results/rad_dino_cls_full.npz),
命中則全程 CPU 秒級完成 (免 GPU 抽特徵)。快取未命中才載 Rad-DINO 重抽。

產出:
  results/gate/gate_model.pt   — {"weight":(1,768),"bias":(1,),"threshold":float,"meta":{...}}
  results/gate/threshold.json  — 校準明細 (threshold/recall/precision/AUC)

用法:
  python scripts/train_gate.py                       # 復用快取, CPU
  python scripts/train_gate.py --target_recall 0.995 # 指定不漏診門檻
  python scripts/train_gate.py --no_cache            # 強制重抽特徵 (需 GPU)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
IMG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"
CLS_CACHE = REPO / "results" / "rad_dino_cls_full.npz"
OUT_DIR = REPO / "results" / "gate"
RAD_DINO_ID = "microsoft/rad-dino"
NO_FINDING = "No finding"


def build_image_labels(csv_path: Path) -> dict[str, int]:
    """image_id → 0(normal)/1(abnormal)。normal = 全 row 皆 No finding。"""
    import pandas as pd

    df = pd.read_csv(csv_path)
    labels: dict[str, int] = {}
    for img_id, group in df.groupby("image_id"):
        is_normal = (group["class_name"] == NO_FINDING).all()
        labels[str(img_id)] = 0 if is_normal else 1
    return labels


def load_features(no_cache: bool, device: str, batch_size: int, pooling: str = "cls") -> tuple[np.ndarray, np.ndarray]:
    """取 (X, y): 優先快取, 未命中則 Rad-DINO 重抽 (需 GPU)。

    pooling:
      cls       — [CLS] token (768-d)
      mean      — patch tokens mean pool (768-d, 含空間均勻訊息, 對小病灶可能更穩)
      cls_mean  — concat [CLS] + mean (1536-d, 資訊最豐)
    """
    cache_path = REPO / "results" / f"rad_dino_{pooling}_full.npz"
    if cache_path.exists() and not no_cache:
        data = np.load(cache_path, allow_pickle=True)
        X, y = data["X"], data["y"]
        logger.info(f"[train] {pooling} cache hit: X={X.shape} y={y.shape} <- {cache_path.name}")
        return X, y

    logger.info(f"[train] {pooling} cache miss -> 載 Rad-DINO 重抽 (需 GPU)")
    return _extract_features(device, batch_size, pooling, cache_path)


def _extract_features(device: str, batch_size: int, pooling: str, cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Rad-DINO 凍結推理抽特徵 (依 pooling), 存回快取供下次復用。"""
    from PIL import Image
    from tqdm import tqdm
    from transformers import AutoImageProcessor, AutoModel

    labels = build_image_labels(TRAIN_CSV)
    samples = [(i, l) for i, l in labels.items() if (IMG_DIR / f"{i}.jpg").exists()]
    logger.info(f"[train] matched {len(samples)} images "
          f"(normal={sum(1 for _, l in samples if l == 0)}, "
          f"abnormal={sum(1 for _, l in samples if l == 1)})")

    processor = AutoImageProcessor.from_pretrained(RAD_DINO_ID)
    model = AutoModel.from_pretrained(RAD_DINO_ID).to(device).eval()

    embs: list[np.ndarray] = []
    ys: list[int] = []
    for i in tqdm(range(0, len(samples), batch_size), desc=f"embed[{pooling}]"):
        batch = samples[i:i + batch_size]
        imgs = [Image.open(IMG_DIR / f"{s[0]}.jpg").convert("RGB") for s in batch]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        # last_hidden_state: (B, n_tokens, 768) — token 0 為 [CLS]
        h = out.last_hidden_state
        if pooling == "cls":
            feat = h[:, 0, :]
        elif pooling == "mean":
            feat = h[:, 1:, :].mean(dim=1)  # 跳過 [CLS]
        elif pooling == "cls_mean":
            feat = torch.cat([h[:, 0, :], h[:, 1:, :].mean(dim=1)], dim=-1)
        else:
            raise ValueError(f"unknown pooling: {pooling}")
        embs.append(feat.cpu().numpy())
        ys.extend(s[1] for s in batch)
    X = np.concatenate(embs, axis=0)
    y = np.array(ys)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, y=y)
    logger.info(f"[train] cached -> {cache_path.name} | X.shape={X.shape}")
    return X, y


def calibrate_threshold(
    proba: np.ndarray, y_true: np.ndarray, target_recall: float
) -> tuple[float, dict]:
    """找滿足 recall_abnormal >= target 的最大 threshold (最大化 normal 抑制)。

    掃描候選 threshold: 對每個, 算 abnormal recall。取仍滿足 target_recall 的最高
    threshold (threshold 越高 → 越多判 normal → FP 越低, 但漏診風險升)。
    """
    from sklearn.metrics import precision_score, recall_score

    order = np.unique(np.round(proba, 4))
    best_t = 0.0
    best = None
    for t in order:
        pred = (proba >= t).astype(int)
        rec_ab = recall_score(y_true, pred, pos_label=1, zero_division=0)
        if rec_ab >= target_recall:
            rec_no = recall_score(y_true, pred, pos_label=0, zero_division=0)
            prec_ab = precision_score(y_true, pred, pos_label=1, zero_division=0)
            # 追求 recall_abnormal 達標下、recall_normal (FP 抑制) 最高
            score = rec_no
            if best is None or score > best["recall_normal"]:
                best_t = float(t)
                best = {
                    "threshold": float(t),
                    "recall_abnormal": float(rec_ab),
                    "recall_normal": float(rec_no),
                    "precision_abnormal": float(prec_ab),
                    "fp_rate": float(1 - rec_no),
                }
    if best is None:
        # 無 threshold 能達 target → 取 0 (全判 abnormal, recall_ab=1)
        pred = (proba >= 0.0).astype(int)
        best = {
            "threshold": 0.0,
            "recall_abnormal": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
            "recall_normal": 0.0,
            "precision_abnormal": float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
            "fp_rate": 1.0,
            "warning": f"無 threshold 滿足 recall_abnormal>={target_recall}",
        }
        best_t = 0.0
    return best_t, best


def main() -> None:
    ap = argparse.ArgumentParser(description="Rad-DINO gate 訓練 + threshold 校準")
    ap.add_argument("--target_recall", type=float, default=0.995,
                    help="recall_abnormal 下限 (不漏診門檻)")
    ap.add_argument("--test_size", type=float, default=0.2, help="validation 比例")
    ap.add_argument("--C", type=float, default=1.0, help="LogisticRegression 正則強度")
    ap.add_argument("--pooling", choices=["cls", "mean", "cls_mean"], default="cls",
                    help="特徵聚合 (mean/cls_mean 需 GPU 重抽, 命中率 0)")
    ap.add_argument("--scale_pos_weight", type=float, default=None,
                    help="異常類重權重 (e.g. 2.0 = 異常 x2 權). 默認 None=balanced off, 純 LR")
    ap.add_argument("--no_cache", action="store_true", help="強制重抽特徵 (需 GPU)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    X, y = load_features(args.no_cache, args.device, args.batch_size, args.pooling)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )

    class_weight = None
    if args.scale_pos_weight is not None:
        class_weight = {0: 1.0, 1: args.scale_pos_weight}

    clf = LogisticRegression(C=args.C, max_iter=2000, class_weight=class_weight)
    clf.fit(X_tr, y_tr)

    proba_va = clf.predict_proba(X_va)[:, 1]
    auc = float(roc_auc_score(y_va, proba_va))
    threshold, cal = calibrate_threshold(proba_va, y_va, args.target_recall)

    logger.info("\n=== Gate 訓練 + 校準結果 ===")
    logger.info(f"  val AUC:            {auc:.4f}  {'[PASS] >0.94' if auc > 0.94 else '[FAIL] <=0.94'}")
    logger.info(f"  校準 threshold:     {threshold:.4f}")
    logger.info(f"  recall_abnormal:    {cal['recall_abnormal']:.4f}  (target {args.target_recall})")
    logger.info(f"  recall_normal:      {cal['recall_normal']:.4f}  (FP 抑制)")
    logger.info(f"  FP rate:            {cal['fp_rate']:.4f}")
    if "warning" in cal:
        logger.warning(f"  [WARN] {cal['warning']}")
    logger.info("============================")

    # 存 gate_model.pt (weight/bias + 校準 threshold + 特徵設定)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    weight = torch.tensor(clf.coef_, dtype=torch.float32)       # (1, D)
    bias = torch.tensor(clf.intercept_, dtype=torch.float32)    # (1,)
    ckpt = {
        "weight": weight,
        "bias": bias,
        "threshold": threshold,
        "meta": {
            "encoder": RAD_DINO_ID,
            "pooling": args.pooling,
            "feat_dim": int(weight.shape[1]),
            "auc": auc,
            "target_recall": args.target_recall,
            "scale_pos_weight": args.scale_pos_weight,
            "n_train": int(len(X_tr)),
            "n_val": int(len(X_va)),
            "C": args.C,
            "seed": args.seed,
        },
    }
    ckpt_path = OUT_DIR / "gate_model.pt"
    torch.save(ckpt, ckpt_path)

    thr_path = OUT_DIR / "threshold.json"
    thr_path.write_text(
        json.dumps({"auc": auc, "calibration": cal, **ckpt["meta"]},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"[train] saved → {ckpt_path.name} + {thr_path.name}")


if __name__ == "__main__":
    main()
