"""Phase1 GPU Gate Sweep — 等 GPU 放行時的自動最佳化腳本。

依作者 2026-07-25 裁: 「等 GPU 換特徵重訓, 犧牲 AUC 換 FP」。

策略:
  1. 重抽 3 種 pooling 特徵 (cls / mean / cls_mean), 各自 cache
  2. 每種 pooling 跑 3 種 pos_weight (1.0 / 2.0 / 4.0)
  3. 每組找 target_recall=0.995 下的最佳 threshold
  4. 輸出結果表 → 最優組別的 gate_model.pt 取代現有

執行:
  python scripts/sweep_gate.py                  # 預設: 3 pooling × 3 pos_weight = 9 組
  python scripts/sweep_gate.py --no_cache       # 強制重抽特徵
  python scripts/sweep_gate.py --poolings cls mean  # 限子集

預估耗時: 12000 圖 Rad-DINO 重抽 (3 pooling) ≈ 12-15 min on RTX 5090
        + 9 組 LR 訓練校準 (CPU) ≈ 30 sec
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train_gate import load_features, calibrate_threshold, build_image_labels  # type: ignore
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def train_one(X: np.ndarray, y: np.ndarray, pooling: str, pos_weight: float | None,
              target_recall: float, C: float, seed: int) -> dict:
    """單組 (pooling, pos_weight) 的訓練 + 校準, 回傳結果 dict。"""
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    cw = {0: 1.0, 1: pos_weight} if pos_weight is not None else None
    clf = LogisticRegression(C=C, max_iter=2000, class_weight=cw)
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_va)[:, 1]
    auc = float(roc_auc_score(y_va, proba))
    thr, cal = calibrate_threshold(proba, y_va, target_recall)
    return {
        "pooling": pooling,
        "pos_weight": pos_weight,
        "auc": auc,
        "threshold": thr,
        "recall_abnormal": cal["recall_abnormal"],
        "recall_normal": cal["recall_normal"],
        "fp_rate": cal["fp_rate"],
        "warning": cal.get("warning"),
        # 把 linear probe 參數也帶回 (供最優組存檔)
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poolings", nargs="+", default=["cls", "mean", "cls_mean"])
    ap.add_argument("--pos_weights", nargs="+", type=float, default=[1.0, 2.0, 4.0])
    ap.add_argument("--target_recall", type=float, default=0.995)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--save_best_to", type=Path, default=REPO / "results" / "gate" / "gate_model.pt")
    args = ap.parse_args()

    results: list[dict] = []
    t0 = time.time()
    for pooling in args.poolings:
        logger.info(f"\n=== pooling={pooling} ===")
        X, y = load_features(args.no_cache, args.device, args.batch_size, pooling)
        for pw in args.pos_weights:
            t1 = time.time()
            r = train_one(X, y, pooling, pw, args.target_recall, args.C, args.seed)
            r["elapsed_sec"] = round(time.time() - t1, 1)
            results.append(r)
            logger.info(f"  pos_weight={pw:>4} | AUC={r['auc']:.4f} | thr={r['threshold']:.4f} | "
                  f"rec_ab={r['recall_abnormal']:.4f} | rec_no={r['recall_normal']:.4f} | "
                  f"FP={r['fp_rate']:.4f} | {r['elapsed_sec']}s")

    # 排名: 達標 (recall_abnormal >= target) 前提下, recall_normal 最高者
    qual = [r for r in results if r["recall_abnormal"] >= args.target_recall and "warning" not in r]
    if not qual:
        logger.warning("\n[WARN] 無組別達標, 退回以 recall_abnormal 最高者")
        qual = results
    best = max(qual, key=lambda r: (r["recall_normal"], r["auc"]))

    logger.info("\n=== 排名 (前 5) ===")
    logger.info(f"  {'pooling':<10} {'pw':>5} {'AUC':>7} {'thr':>7} {'rec_ab':>7} {'rec_no':>7} {'FP':>6}")
    for r in sorted(qual, key=lambda x: (x["recall_normal"], x["auc"]), reverse=True)[:5]:
        logger.info(f"  {r['pooling']:<10} {r['pos_weight']:>5} {r['auc']:>7.4f} {r['threshold']:>7.4f} "
              f"{r['recall_abnormal']:>7.4f} {r['recall_normal']:>7.4f} {r['fp_rate']:>6.4f}")

    logger.info(f"\n=== 最優: pooling={best['pooling']} pos_weight={best['pos_weight']} "
          f"AUC={best['auc']:.4f} FP={best['fp_rate']:.4f} ===")

    # 存最優 gate_model.pt
    feat_dim = len(best["coef"][0])
    ckpt = {
        "weight": torch.tensor(best["coef"], dtype=torch.float32),
        "bias": torch.tensor(best["intercept"], dtype=torch.float32),
        "threshold": best["threshold"],
        "meta": {
            "encoder": "microsoft/rad-dino",
            "pooling": best["pooling"],
            "feat_dim": feat_dim,
            "auc": best["auc"],
            "target_recall": args.target_recall,
            "scale_pos_weight": best["pos_weight"],
            "sweep_total_sec": round(time.time() - t0, 1),
        },
    }
    args.save_best_to.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.save_best_to)
    (args.save_best_to.parent / "threshold.json").write_text(
        json.dumps({"auc": best["auc"], "calibration": {
            "threshold": best["threshold"],
            "recall_abnormal": best["recall_abnormal"],
            "recall_normal": best["recall_normal"],
            "fp_rate": best["fp_rate"],
        }, **ckpt["meta"]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"[sweep] best ckpt -> {args.save_best_to}")
    logger.info(f"[sweep] total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
