"""Generate R34 visual figures from REAL CURE production data with REAL bbox coords.

Loads:
  1. CURE 50 張重跑結果 (含 bboxes_xyxy 真實座標)  for case study bbox
  2. CURE 500 張結果  for label-based case selection
  3. VinDr GT bbox from train.csv  for ground truth overlay
  4. Lingshu-7B 500 張結果  for 3rd-panel comparison
"""
import os, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
import logging

logger = logging.getLogger(__name__)
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from collections import defaultdict

os.makedirs('docs/r34_figures/case_studies', exist_ok=True)

# CJK font support
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. Load CURE 50 張真實 bbox 結果
CURE_REAL_PATH = Path('results/r34_real_bboxes/20260729_181401/per_image.jsonl')
with open(CURE_REAL_PATH, encoding='utf-8') as f:
    cure_real = {r['image']: r for r in (json.loads(l) for l in f)}
print(f'Loaded {len(cure_real)} CURE real (50 張, bboxes_xyxy 欄位)')

# 2. Load CURE 500 張結果 (for case selection by labels)
with open('results/e2e_50_cure_only_500/20260728_161934/per_image.jsonl', encoding='utf-8') as f:
    cure_500 = [json.loads(l) for l in f]
print(f'Loaded {len(cure_500)} CURE 500 張')

# 3. Load VinDr GT bbox
df = pd.read_csv('data/vinbigdata/train.csv')
df = df[df['x_min'].notna()]
gt_bboxes = defaultdict(list)
for _, r in df.iterrows():
    gt_bboxes[r['image_id']].append({
        'class': r['class_name'],
        'x_min': r['x_min'], 'y_min': r['y_min'],
        'x_max': r['x_max'], 'y_max': r['y_max'],
    })
print(f'GT bboxes for {len(gt_bboxes)} images')

# 4. Load Lingshu 500 張
with open('results/e2e_500_lingshu7b_dfewshot_seed42/20260729_125738/per_image.jsonl', encoding='utf-8') as f:
    lingshu = {json.loads(l)['image']: json.loads(l) for l in f}
print(f'Loaded {len(lingshu)} Lingshu results')

IMG_DIR = Path('data/vindrcxr/vinbigdata-cxr-ad-coco/images/train')

CLASS_COLORS = {
    'No finding': '#888888',
    'Cardiomegaly': '#E63946', 'Pleural effusion': '#E63946', 'Pneumothorax': '#E63946',
    'Consolidation': '#F4A261', 'Infiltration': '#F4A261', 'Mass': '#F4A261', 'Nodule': '#F4A261',
    'Atelectasis': '#E9C46A', 'Pneumonia': '#E9C46A', 'Tuberculosis': '#E9C46A',
    'Fibrosis': '#2A9D8F', 'Pleural thickening': '#2A9D8F',
    'Mediastinal widening': '#264653', 'Aortic enlargement': '#264653',
    'ILD': '#8338EC', 'Other lesion': '#8338EC', 'Calcification': '#8338EC',
}

def render_case(study_id, image_id, gt_label, n_bbox, report_excerpt, bbox_labels,
                bboxes_xyxy, ling_is_normal, ling_n_bbox, ling_findings,
                out_path, verdict, verdict_color):
    """Render a 3-panel case study using REAL CURE bbox coords."""
    img_path = IMG_DIR / f'{image_id}.jpg'
    if not img_path.exists():
        for ext in ['.png', '.jpeg', '.PNG']:
            p = img_path.with_suffix(ext)
            if p.exists():
                img_path = p
                break
    if not img_path.exists():
        logger.info(f'  SKIP {image_id}: not found')
        return False

    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    h, w = img.shape

    # Resize 圖到固定顯示寬度 (避免超大原圖)
    target_h, target_w = 600, 600
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h))
    h, w = new_h, new_w  # 更新座標

    fig, axes = plt.subplots(1, 3, figsize=(18, 7),
                              gridspec_kw={'width_ratios': [1.3, 1.5, 1.5]})
    # Panel 1: X-ray + VinDr GT bbox
    ax = axes[0]
    ax.imshow(img_resized, cmap='gray')
    gt_list = gt_bboxes.get(image_id, [])
    for b in gt_list[:6]:
        x1, y1, x2, y2 = b['x_min']*scale, b['y_min']*scale, b['x_max']*scale, b['y_max']*scale
        color = CLASS_COLORS.get(b['class'], '#E63946')
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2.0,
                                  edgecolor=color, facecolor='none', linestyle='--')
        ax.add_patch(rect)
        ax.text(x1, max(10, y1-5), b['class'][:18], fontsize=7, color=color, weight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, edgecolor='none'))
    ax.set_title(f'VinDr GT ({"NORMAL" if gt_label==0 else "ABNORMAL"})\n{len(gt_list)} lesion(s)',
                 fontsize=10, weight='bold', color='black')
    ax.set_xlim(0, w); ax.set_ylim(h, 0)  # 固定範圍
    ax.axis('off')

    # Panel 2: CURE production with REAL bbox
    ax = axes[1]
    ax.imshow(img_resized, cmap='gray')
    for b in bboxes_xyxy[:6]:
        x1, y1, x2, y2 = b['x1']*w, b['y1']*h, b['x2']*w, b['y2']*h
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2.0,
                                  edgecolor='#0173B2', facecolor='none', linestyle='-')
        ax.add_patch(rect)
        ax.text(x1, max(10, y1-5), b.get('label','?')[:15], fontsize=6.5, color='#0173B2', weight='bold',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.85, edgecolor='none'))
    ax.set_title(f'CURE production (R30)\n{n_bbox} bbox | {("NORMAL" if n_bbox==0 else "ABNORMAL")} verdict',
                 fontsize=10, weight='bold', color='#0173B2')
    ax.text(0.5, 0.95, verdict, transform=ax.transAxes, ha='center', va='top',
            fontsize=13, weight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.4', facecolor=verdict_color, alpha=0.95))
    report_short = (report_excerpt[:80] + '...') if len(report_excerpt) > 80 else report_excerpt
    ax.text(0.5, 0.05, f'"{report_short}"', transform=ax.transAxes, ha='center', va='bottom',
            fontsize=6.5, style='italic', wrap=True,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#F0F8FF', alpha=0.9, edgecolor='#0173B2'))
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.axis('off')

    # Panel 3: Lingshu-7B
    ax = axes[2]
    ax.imshow(img_resized, cmap='gray')
    if ling_n_bbox > 0:
        for f in ling_findings[:3]:
            if isinstance(f, dict) and 'box' in f:
                x1, y1, x2, y2 = f['box']
                rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2.0,
                                          edgecolor='#029E73', facecolor='none', linestyle='-')
                ax.add_patch(rect)
                ax.text(x1, max(10, y1-5), f.get('name','?')[:15], fontsize=6.5, color='#029E73', weight='bold',
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.85, edgecolor='none'))
    ling_verdict = 'NORMAL' if ling_is_normal else 'ABNORMAL'
    ax.set_title(f'Lingshu-7B D_fewshot (R34)\n{ling_n_bbox} bbox | {ling_verdict} verdict',
                 fontsize=10, weight='bold', color='#029E73')
    ling_correct = (ling_n_bbox == 0) == (gt_label == 0)
    ax.text(0.5, 0.95, 'TP' if ling_correct else ('FN' if ling_is_normal else 'FP'),
            transform=ax.transAxes, ha='center', va='top', fontsize=13, weight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.4',
                      facecolor='#029E73' if ling_correct else '#D55E00', alpha=0.95))
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.axis('off')

    fig.suptitle(f'Case {study_id}: image_id={image_id[:12]}... | GT={("NORM" if gt_label==0 else "ABN")} | VinDr GT (dashed) vs CURE real bbox vs Lingshu-7B',
                 fontsize=11, weight='bold', y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()
    return True

# === 抽 8 個 case (使用 500 張來選 + 50 張 real bbox 來畫) ===
used_images = set()
def pick_unique(pred, n=1):
    out = []
    for r in cure_500:
        if pred(r):
            img_id = r['image'].replace('.jpg', '').replace('.png', '').replace('.jpeg', '')
            if img_id not in used_images and r['image'] in cure_real:  # 必須在 50 張 real 裡
                out.append((r, img_id))
                used_images.add(img_id)
                if len(out) >= n:
                    break
    return out

case_specs = [
    ('01_NORM_TP',      lambda r: r['gt_label']==0 and r['n_bbox']==0, 'TP', '#0173B2'),
    ('02_NORM_FP',      lambda r: r['gt_label']==0 and r['n_bbox']>=1, 'FP (hallucination)', '#D55E00'),
    ('03_ABN_TP_cardio',lambda r: r['gt_label']==1 and r['n_bbox']>=1 and any('Cardiomegaly' in l for l in r.get('bbox_labels',[])), 'TP', '#0173B2'),
    ('04_ABN_FN',       lambda r: r['gt_label']==1 and r['n_bbox']==0, 'FN (miss)', '#D55E00'),
    ('05_NORM_TP_subtle',lambda r: r['gt_label']==0 and r['n_bbox']==0 and r.get('report_excerpt','').strip() != 'No acute cardiopulmonary findings.', 'TP', '#0173B2'),
    ('06_ABN_TP_lesion', lambda r: r['gt_label']==1 and r['n_bbox']>=1, 'TP', '#0173B2'),  # 放寬
    ('07_ABN_FN2',      lambda r: r['gt_label']==1 and r['n_bbox']==0, 'FN', '#D55E00'),
    ('08_NORM_FP2',     lambda r: r['gt_label']==0 and r['n_bbox']>=1, 'FP', '#D55E00'),
]

results = []
for sid, pred, verdict, color in case_specs:
    matches = pick_unique(pred, n=1)
    if not matches:
        print(f'  {sid}: no match in 50 張 real run')
        continue
    r, img_id = matches[0]
    ling = lingshu.get(r['image'], {})
    # 從 cure_real 拿真實 bbox
    real = cure_real[r['image']]
    bboxes_xyxy = real.get('bboxes_xyxy', [])
    out = f'docs/r34_figures/case_studies/case_{sid}.png'
    ok = render_case(
        study_id=sid, image_id=img_id,
        gt_label=r['gt_label'], n_bbox=r['n_bbox'],
        report_excerpt=r.get('report_excerpt', ''),
        bbox_labels=r.get('bbox_labels', []),
        bboxes_xyxy=bboxes_xyxy,
        ling_is_normal=ling.get('is_normal', True), ling_n_bbox=ling.get('n_bbox', 0),
        ling_findings=ling.get('findings', []),
        out_path=out, verdict=verdict, verdict_color=color,
    )
    if ok:
        results.append((sid, img_id, r['gt_label'], r['n_bbox'], ling.get('n_bbox', 0)))
        print(f'  {sid}: saved (img={img_id[:10]}..., GT={r["gt_label"]}, CURE_n={r["n_bbox"]} [REAL bbox {len(bboxes_xyxy)}], Ling_n={ling.get("n_bbox",0)})')

print(f'\n=== {len(results)} case studies (REAL CURE bboxes) saved ===')

print(f'\n=== {len(results)} case studies saved ===')
for s in results:
    print(f'  docs/r34_figures/case_studies/case_{s}.png')
