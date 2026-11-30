"""R33 — Just extract MedGemma 1.5 SigLIP CLS features for 12K VinDr (without sweep).
No OOM, no progress buffer issues — pure feature dump to npz.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TRAIN_CSV = REPO / "data" / "vinbigdata" / "train.csv"
IMG_DIR = REPO / "data" / "vindrcxr" / "vinbigdata-cxr-ad-coco" / "images" / "train"
CACHE_PATH = REPO / "results" / "medgemma1_5_cls_full.npz"
MG15_ID = "unsloth/medgemma-1.5-4b-it"


def main() -> None:
    from cxrxvlm.inference.preprocess import load_image_unicode_safe

    ap = argparse.ArgumentParser()
    ap.add_argument("--n_max", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(TRAIN_CSV)
    image_labels: dict[str, int] = {}
    for img_id, group in df.groupby("image_id"):
        is_normal = (group["class_name"] == "No finding").all()
        image_labels[str(img_id)] = 0 if is_normal else 1
    img_ids = sorted(image_labels.keys())
    if args.n_max:
        img_ids = img_ids[: args.n_max]
    logger.info(f"target: {len(img_ids)} images")

    # Load existing cache
    existing = {"feats": None, "ids": []}
    if CACHE_PATH.exists() and not args.force:
        data = np.load(CACHE_PATH, allow_pickle=True)
        existing["feats"] = data["feats"]
        existing["ids"] = list(data["ids"])
        logger.info(f"existing cache: {len(existing['ids'])} images")

    # Find missing
    done = set(existing["ids"])
    to_do = [i for i in img_ids if i not in done]
    logger.info(f"to extract: {len(to_do)}")
    if not to_do:
        logger.info("all done")
        return

    # Load model
    logger.info(f"loading {MG15_ID} ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MG15_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MG15_ID, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    model.eval()
    logger.info(f"  loaded {time.time()-t0:.1f}s | VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # Extract
    new_feats = []
    new_ids = []
    t0 = time.time()
    for i, img_id in enumerate(to_do):
        img_path = IMG_DIR / f"{img_id}.jpg"
        if not img_path.exists():
            for ext in [".png", ".jpeg", ".PNG", ".JPG"]:
                p = IMG_DIR / f"{img_id}{ext}"
                if p.exists():
                    img_path = p
                    break
        try:
            img = load_image_unicode_safe(img_path)
            inputs = processor.image_processor(images=img, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                out = model.model.vision_tower(**inputs)
            cls = out.last_hidden_state[:, 0].float().cpu().numpy()
            new_feats.append(cls[0])
            new_ids.append(img_id)
        except Exception as e:
            logger.info(f"  err {img_id}: {e}")
        if (i + 1) % 200 == 0:
            logger.info(f"  {i+1}/{len(to_do)} | {time.time()-t0:.0f}s | {(i+1)/(time.time()-t0):.1f}/s")
        # Periodic save every 1000 to avoid losing all work
        if (i + 1) % 1000 == 0:
            all_feats = (np.concatenate([existing["feats"], np.stack(new_feats)]) if existing["feats"] is not None else np.stack(new_feats))
            all_ids = existing["ids"] + new_ids
            np.savez(CACHE_PATH, feats=all_feats, ids=np.array(all_ids, dtype=object))
            existing["feats"] = all_feats
            existing["ids"] = all_ids
            new_feats = []
            new_ids = []
            logger.info(f"  checkpoint saved: {len(all_ids)} total")

    # Final save
    all_feats = (np.concatenate([existing["feats"], np.stack(new_feats)]) if existing["feats"] is not None else np.stack(new_feats))
    all_ids = existing["ids"] + new_ids
    np.savez(CACHE_PATH, feats=all_feats, ids=np.array(all_ids, dtype=object))
    logger.info(f"FINAL: {all_feats.shape} cached to {CACHE_PATH}")


if __name__ == "__main__":
    main()
