"""Generate 6 quantitative analysis figures from real CURE/Lingshu 500 張 data."""
import os, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

os.makedirs('docs/r34_figures', exist_ok=True)

# CJK font support
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

CURE = 'results/e2e_50_cure_only_500/20260728_161934/per_image.jsonl'
LING_D = 'results/e2e_500_lingshu7b_dfewshot_seed42/20260729_125738/per_image.jsonl'
LING_A = 'results/e2e_500_lingshu7b/20260729_113029/per_image.jsonl'

with open(CURE, encoding='utf-8') as f:
    cure = [json.loads(l) for l in f]
with open(LING_D, encoding='utf-8') as f:
    ling_d = [json.loads(l) for l in f]
with open(LING_A, encoding='utf-8') as f:
    ling_a = [json.loads(l) for l in f]

# === fig7: Gate P(abnormal) histogram by ground truth ===
fig, ax = plt.subplots(figsize=(10, 6))
cure_p_norm = [r['gate_p_abnormal'] for r in cure if r.get('gt_label')==0 and 'gate_p_abnormal' in r]
cure_p_abn  = [r['gate_p_abnormal'] for r in cure if r.get('gt_label')==1 and 'gate_p_abnormal' in r]
ax.hist(cure_p_norm, bins=30, alpha=0.65, label=f'GT=normal (n={len(cure_p_norm)})', color='#0173B2', density=True)
ax.hist(cure_p_abn,  bins=30, alpha=0.65, label=f'GT=abnormal (n={len(cure_p_abn)})', color='#DE8F05', density=True)
ax.axvline(0.0557, color='red', linestyle='--', linewidth=2, label='threshold 0.0557')
ax.set_xlabel('P(abnormal) — Rad-DINO linear probe'); ax.set_ylabel('Density')
ax.set_title('fig7: Rad-DINO Linear Probe Gate 機率分佈 (CURE 500 張 seed=42)\n雙峰重疊區決定 26.8% ABN 漏報上限', fontsize=12, weight='bold')
ax.legend(loc='upper center'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/r34_figures/fig7_gate_p_histogram.png', dpi=120, bbox_inches='tight')
plt.close()
print('fig7 saved')

# === fig8: CURE bbox count distribution ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
norm_n = [r.get('n_bbox',-1) for r in cure if r.get('gt_label')==0]
abn_n  = [r.get('n_bbox',-1) for r in cure if r.get('gt_label')==1]
axes[0].hist(norm_n, bins=range(0, 12), alpha=0.7, color='#0173B2', label=f'GT=normal (n={len(norm_n)})', edgecolor='black')
axes[0].hist(abn_n,  bins=range(0, 12), alpha=0.7, color='#DE8F05', label=f'GT=abnormal (n={len(abn_n)})', edgecolor='black')
axes[0].set_xlabel('CURE n_bbox per image'); axes[0].set_ylabel('Count')
axes[0].set_title('fig8a: CURE n_bbox count 分佈\nNORM 集中在 0, ABN 分散 0-10+', weight='bold')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

all_labels = []
for r in cure:
    all_labels.extend(r.get('bbox_labels', []))
counter = Counter(all_labels).most_common(15)
labels = [c[0] for c in counter][::-1]
counts = [c[1] for c in counter][::-1]
axes[1].barh(labels, counts, color='#0173B2', edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('CURE 500 張累計 bbox 數')
axes[1].set_title('fig8b: CURE Top-15 標註類別 (自由文字)\nAortic/Cardio/Pl.effusion 為主', weight='bold')
axes[1].grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('docs/r34_figures/fig8_bbox_distribution.png', dpi=120, bbox_inches='tight')
plt.close()
print('fig8 saved')

# === fig9: Lingshu bbox count distribution ===
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ling_d_norm = [r.get('n_bbox',-1) for r in ling_d if r.get('gt')==0]
ling_d_abn  = [r.get('n_bbox',-1) for r in ling_d if r.get('gt')==1]
axes[0].hist(ling_d_norm, bins=range(0, 6), alpha=0.7, color='#029E73', label=f'GT=normal (n={len(ling_d_norm)})', edgecolor='black')
axes[0].hist(ling_d_abn,  bins=range(0, 6), alpha=0.7, color='#D55E00', label=f'GT=abnormal (n={len(ling_d_abn)})', edgecolor='black')
axes[0].set_xlabel('Lingshu-7B n_bbox per image'); axes[0].set_ylabel('Count')
axes[0].set_title('fig9a: Lingshu-7B D_fewshot n_bbox 分佈\n對 ABN 高度保守 (74% 報 0)', weight='bold')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

all_ling = []
for r in ling_d:
    for f in r.get('findings', []):
        if isinstance(f, dict):
            all_ling.append(f.get('name','?'))
counter = Counter(all_ling).most_common(7)
labels = [c[0] for c in counter][::-1]
counts = [c[1] for c in counter][::-1]
axes[1].barh(labels, counts, color='#029E73', edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('Lingshu 500 張累計 bbox 數')
axes[1].set_title('fig9b: Lingshu-7B Top-7 標註類別\npneumothorax + enlarged cardiac 為主 (高 specificity)', weight='bold')
axes[1].grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('docs/r34_figures/fig9_lingshu_distribution.png', dpi=120, bbox_inches='tight')
plt.close()
print('fig9 saved')

# === fig10: Latency / throughput comparison ===
fig, ax = plt.subplots(figsize=(10, 6))
cure_ms = [r.get('elapsed_ms', 0)/1000 for r in cure if r.get('elapsed_ms', 0) > 0]
ling_ms = [r.get('elapsed_ms', 0)/1000 for r in ling_d if r.get('elapsed_ms', 0) > 0]
ax.hist(cure_ms, bins=30, alpha=0.65, label=f'CURE (n={len(cure_ms)}, mean={np.mean(cure_ms):.1f}s)', color='#0173B2', edgecolor='black', linewidth=0.3)
ax.hist(ling_ms, bins=30, alpha=0.65, label=f'Lingshu-7B (n={len(ling_ms)}, mean={np.mean(ling_ms):.1f}s)', color='#029E73', edgecolor='black', linewidth=0.3)
ax.set_xlabel('Per-image latency (s)'); ax.set_ylabel('Count')
ax.set_title('fig10: Latency 分佈 (CURE 500 張 vs Lingshu-7B 500 張)\nCURE ~5s, Lingshu ~0.8s (CURE 6x 慢)', fontsize=12, weight='bold')
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/r34_figures/fig10_latency.png', dpi=120, bbox_inches='tight')
plt.close()
print('fig10 saved')

# === fig11: VRAM / Throughput comparison (3 systems) ===
fig, ax = plt.subplots(figsize=(10, 6))
systems = ['CURE\nproduction', 'Gate-Only\n(R32)', 'Lingshu-7B\n(R34 D_fewshot)', 'MedGemma 1.5\n(R33, fail)']
vram = [9.28, 0.35, 16.58, 7.5]  # GB
throughput = [0.20, 90.9, 1.22, 0.35]  # img/s
ax2 = ax.twinx()
x = np.arange(len(systems))
w = 0.35
b1 = ax.bar(x - w/2, vram, w, color='#0173B2', label='VRAM (GB)', edgecolor='black', linewidth=0.5)
b2 = ax2.bar(x + w/2, throughput, w, color='#DE8F05', label='Throughput (img/s)', edgecolor='black', linewidth=0.5)
ax.set_xticks(x); ax.set_xticklabels(systems, fontsize=9)
ax.set_ylabel('VRAM (GB)', color='#0173B2'); ax2.set_ylabel('Throughput (img/s)', color='#DE8F00')
ax.set_title('fig11: 部署特性比較 (3 系統 + 1 partial)\nGate-Only 200x 速度, CURE 平衡, Lingshu 高 VRAM', fontsize=12, weight='bold')
for bar, v in zip(b1, vram):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.3, f'{v:.2f}GB', ha='center', fontsize=9, weight='bold')
for bar, t in zip(b2, throughput):
    ax2.text(bar.get_x()+bar.get_width()/2, t+2, f'{t:.2f}/s', ha='center', fontsize=9, weight='bold', color='#DE8F00')
ax.legend(loc='upper left'); ax2.legend(loc='upper right')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('docs/r34_figures/fig11_vram_throughput.png', dpi=120, bbox_inches='tight')
plt.close()
print('fig11 saved')

# === fig12: Confusion matrix 2x2 (CURE & Lingshu) ===
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
cure_tn = sum(1 for r in cure if r.get('gt_label')==0 and r.get('n_bbox',-1)==0)
cure_fp = sum(1 for r in cure if r.get('gt_label')==0 and r.get('n_bbox',-1)>0)
cure_fn = sum(1 for r in cure if r.get('gt_label')==1 and r.get('n_bbox',-1)==0)
cure_tp = sum(1 for r in cure if r.get('gt_label')==1 and r.get('n_bbox',-1)>0)
cure_cm = np.array([[cure_tn, cure_fp], [cure_fn, cure_tp]])
im = axes[0].imshow(cure_cm, cmap='Blues', vmin=0, vmax=250)
axes[0].set_xticks([0,1]); axes[0].set_xticklabels(['pred normal', 'pred abnormal'])
axes[0].set_yticks([0,1]); axes[0].set_yticklabels(['GT normal', 'GT abnormal'])
axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Ground Truth')
axes[0].set_title(f'CURE production\nTN={cure_tn} FP={cure_fp}\nFN={cure_fn} TP={cure_tp}', weight='bold')
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, f'{cure_cm[i,j]}\n({cure_cm[i,j]/2.5:.1f}%)', ha='center', va='center', fontsize=12, weight='bold')
ling_tn = sum(1 for r in ling_d if r.get('gt')==0 and r.get('n_bbox',-1)==0)
ling_fp = sum(1 for r in ling_d if r.get('gt')==0 and r.get('n_bbox',-1)>0)
ling_fn = sum(1 for r in ling_d if r.get('gt')==1 and r.get('n_bbox',-1)==0)
ling_tp = sum(1 for r in ling_d if r.get('gt')==1 and r.get('n_bbox',-1)>0)
ling_cm = np.array([[ling_tn, ling_fp], [ling_fn, ling_tp]])
axes[1].imshow(ling_cm, cmap='Greens', vmin=0, vmax=250)
axes[1].set_xticks([0,1]); axes[1].set_xticklabels(['pred normal', 'pred abnormal'])
axes[1].set_yticks([0,1]); axes[1].set_yticklabels(['GT normal', 'GT abnormal'])
axes[1].set_xlabel('Predicted')
axes[1].set_title(f'Lingshu-7B D_fewshot\nTN={ling_tn} FP={ling_fp}\nFN={ling_fn} TP={ling_tp}', weight='bold')
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, f'{ling_cm[i,j]}\n({ling_cm[i,j]/2.5:.1f}%)', ha='center', va='center', fontsize=12, weight='bold')
fig.suptitle('fig12: 2x2 Confusion Matrix (CURE vs Lingshu-7B 500 張 seed=42)', fontsize=13, weight='bold', y=1.02)
plt.tight_layout()
plt.savefig('docs/r34_figures/fig12_confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.close()
print('fig12 saved')

print()
print('=== Total 12 figures (fig1-12) + 8 case studies = 20 PNGs ===')
import os
for f in sorted(os.listdir('docs/r34_figures')):
    if f.endswith('.png'):
        size = os.path.getsize(f'docs/r34_figures/{f}') / 1024
        print(f'  {f}: {size:.0f}KB')
cs = sorted(os.listdir('docs/r34_figures/case_studies'))
print(f'  case_studies/ ({len(cs)} files):')
for f in cs:
    size = os.path.getsize(f'docs/r34_figures/case_studies/{f}') / 1024
    print(f'    {f}: {size:.0f}KB')
