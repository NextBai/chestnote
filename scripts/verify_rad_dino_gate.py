"""驗證假設1: Rad-DINO linear probe gate 在 VinDr normal/abnormal 的 AUC。

雙層 Gate-Before-Generate 的結構性基石。若 Rad-DINO CLS + linear probe 無法達
AUC>0.94,整個硬門控路線須重思。

資料:
  - VinDr train.csv (image-level class label, 含 No finding class_id=14)
  - COCO instances_train.json (image_id → file_name 映射)
  - 影像 data/vindrcxr/vinbigdata-cxr-ad-coco/images/train/{image_id}.jpg

image-level label 定義:
  - normal  = 該圖所有 row class_name 都是 "No finding"
  - abnormal= 該圖有任一病灶 row

流程: Rad-DINO 凍結推理取 CLS(768-d) → sklearn LogisticRegression linear probe
      → 80/20 stratified split → 算 AUC/accuracy/recall。

用法:
  python scripts/verify_rad_dino_gate.py --max_samples 2000   # 抽樣快速驗
  python scripts/verify_rad_dino_gate.py                       # 全量 12000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
IMG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"
RAD_DINO_ID = "microsoft/rad-dino"

NO_FINDING = "No finding"


def build_image_labels(csv_path: Path) -> dict[str, int]:
    """image_id → 0(normal) / 1(abnormal)。normal = 全 row No finding。"""
    df = pd.read_csv(csv_path)
    labels: dict[str, int] = {}
    for img_id, group in df.groupby("image_id"):
        is_normal = (group["class_name"] == NO_FINDING).all()
        labels[str(img_id)] = 0 if is_normal else 1
    return labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_samples", type=int, default=None,
                    help="抽樣數(平衡 normal/abnormal),None=全量")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    logger.info(f"[verify] device={args.device} max_samples={args.max_samples}")

    labels = build_image_labels(TRAIN_CSV)
    logger.info(f"[verify] image-level labels: {len(labels)} | "
          f"normal={sum(1 for v in labels.values() if v == 0)} | "
          f"abnormal={sum(1 for v in labels.values() if v == 1)}")

    # image_id(雜湊) → {image_id}.jpg 影像路徑(VinDr 檔名即 image_id)
    samples: list[tuple[str, int]] = []
    for img_id, lbl in labels.items():
        fp = IMG_DIR / f"{img_id}.jpg"
        if fp.exists():
            samples.append((img_id, lbl))

    normals = [s for s in samples if s[1] == 0]
    abnormals = [s for s in samples if s[1] == 1]
    logger.info(f"[verify] matched samples: {len(samples)} | normal={len(normals)} | abnormal={len(abnormals)}")

    if args.max_samples:
        rng = np.random.RandomState(42)
        n_each = args.max_samples // 2
        normals_s = rng.choice(len(normals), size=min(n_each, len(normals)), replace=False)
        abnormals_s = rng.choice(len(abnormals), size=min(n_each, len(abnormals)), replace=False)
        samples = [normals[i] for i in normals_s] + [abnormals[i] for i in abnormals_s]
        logger.info(f"[verify] sampled: {len(samples)} (balanced)")

    # 載入 Rad-DINO
    logger.info(f"[verify] loading {RAD_DINO_ID} ...")
    processor = AutoImageProcessor.from_pretrained(RAD_DINO_ID)
    model = AutoModel.from_pretrained(RAD_DINO_ID).to(args.device).eval()
    logger.info(f"[verify] Rad-DINO loaded | params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    # embedding cache: 抽過的 CLS 存 .npz, 重跑(調 LR/threshold/全量)直接載入秒跑
    # cache key 含 sample 規模, 抽樣 vs 全量不互撞
    cache_key = f"rad_dino_cls_{args.max_samples or 'full'}"
    cache_path = REPO / "results" / f"{cache_key}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        X, y = data["X"], data["y"]
        logger.info(f"[verify] embedding cache hit: {X.shape} ← {cache_path.name}")
    else:
        embeddings: list[np.ndarray] = []
        ys: list[int] = []
        for i in tqdm(range(0, len(samples), args.batch_size), desc="embed"):
            batch = samples[i:i + args.batch_size]
            imgs = [Image.open(IMG_DIR / f"{s[0]}.jpg").convert("RGB") for s in batch]
            inputs = processor(images=imgs, return_tensors="pt").to(args.device)
            with torch.no_grad():
                out = model(**inputs)
            cls = out.last_hidden_state[:, 0].cpu().numpy()  # (B, 768)
            embeddings.append(cls)
            ys.extend(s[1] for s in batch)
        X = np.concatenate(embeddings, axis=0)
        y = np.array(ys)
        np.savez(cache_path, X=X, y=y)
        logger.info(f"[verify] embeddings cached → {cache_path.name}")

    logger.info(f"[verify] embeddings: {X.shape} | label dist: normal={np.sum(y==0)} abnormal={np.sum(y==1)}")

    # 80/20 stratified split + linear probe
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    clf.fit(X_tr, y_tr)

    proba = clf.predict_proba(X_va)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_va, proba)
    acc = accuracy_score(y_va, pred)
    # abnormal recall = 不漏診(gate 寧可誤判 abnormal 不漏 abnormal)
    rec_abnormal = recall_score(y_va, pred, pos_label=1)
    # normal recall = FP 抑制(gate 判 normal 的正確率)
    rec_normal = recall_score(y_va, pred, pos_label=0)

    logger.info("\n=== Rad-DINO Linear Probe Gate 驗證結果 ===")
    logger.info(f"  samples: {len(samples)} | train: {len(X_tr)} | val: {len(X_va)}")
    logger.info(f"  AUC:              {auc:.4f}   {'✅ >0.94' if auc > 0.94 else '❌ ≤0.94'}")
    logger.info(f"  Accuracy:         {acc:.4f}")
    logger.info(f"  Recall(abnormal): {rec_abnormal:.4f}  (不漏診,越高越好)")
    logger.info(f"  Recall(normal):   {rec_normal:.4f}    (FP抑制,越高越好)")
    logger.info("==========================================")

    # 儲存結果
    out = REPO / "results" / "verify_rad_dino_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json as _json
    out.write_text(_json.dumps({
        "max_samples": args.max_samples, "n_total": len(samples),
        "n_train": len(X_tr), "n_val": len(X_va),
        "auc": float(auc), "accuracy": float(acc),
        "recall_abnormal": float(rec_abnormal), "recall_normal": float(rec_normal),
        "auc_pass_094": bool(auc > 0.94),
    }, indent=2), encoding="utf-8")
    logger.info(f"[verify] results saved → {out}")


if __name__ == "__main__":
    main()
