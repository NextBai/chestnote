"""Generate all R34 experiment plots (Matplotlib)."""
import os
os.makedirs('docs/r34_figures', exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.dpi': 120,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

COLORS = {
    'CURE':              '#0173B2',  # blue
    'Lingshu-7B (A)':   '#DE8F05',  # orange
    'Lingshu-7B (D)':   '#029E73',  # teal
    'MedGemma 1.5':     '#D55E00',  # red
    'Gate-Only (R32)':  '#CC78BC',  # pink
}

# === Fig 1: Sample convergence ===
fig, ax = plt.subplots(figsize=(8, 5))
sizes = [50, 200, 500]
ax.errorbar(sizes, [88, 79.5, 78.0], yerr=[6, 3.5, 3.6], fmt='o-', color=COLORS['CURE'],
            linewidth=2.5, markersize=10, capsize=4, label='CURE STRUCT (R30)')
ax.errorbar(sizes, [96, 95, 92.4], yerr=[3, 2, 1.4], fmt='s--', color=COLORS['CURE'],
            linewidth=1.5, markersize=8, capsize=4, alpha=0.6, label='CURE NORM')
ax.errorbar(sizes, [80, 64, 73.2], yerr=[6, 4, 4.0], fmt='^--', color=COLORS['CURE'],
            linewidth=1.5, markersize=8, capsize=4, alpha=0.6, label='CURE ABN')
ax.axhline(78.0, color=COLORS['CURE'], linestyle=':', alpha=0.4)
ax.text(60, 78.5, '78.0% [74.2-81.4]', fontsize=9, color=COLORS['CURE'])
ax.set_xscale('log'); ax.set_xticks([50, 200, 500]); ax.set_xticklabels(['50', '200', '500'])
ax.set_xlabel('Sample size (log scale)'); ax.set_ylabel('Score (%)')
ax.set_title('CURE Production Convergence (50->200->500 seed=42)\nWilson 95% CI bars', fontsize=12, weight='bold')
ax.legend(loc='lower right'); ax.grid(True, alpha=0.3); ax.set_ylim(50, 100)
plt.savefig('docs/r34_figures/fig1_sample_convergence.png'); plt.close()
print('fig1 saved')

# === Fig 2: 3 systems NORM/ABN/STRUCT ===
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
systems = ['CURE (R30)', 'Gate-Only (R32)', 'Lingshu-7B (A)', 'Lingshu-7B (D)']
norm = [79.2, 79.2, 97.6, 98.8]
norm_err = [2.5, 2.5, 1.0, 0.7]
abn = [73.2, 73.2, 50.0, 49.6]
abn_err = [2.7, 2.7, 3.2, 3.2]
struct = [78.0, 78.0, 73.8, 74.2]
struct_err = [3.6, 3.6, 5.4, 5.4]
colors_list = [COLORS['CURE'], COLORS['Gate-Only (R32)'], COLORS['Lingshu-7B (A)'], COLORS['Lingshu-7B (D)']]
for ax_i, (data, err, title) in enumerate(zip(
    [norm, abn, struct], [norm_err, abn_err, struct_err],
    ['NORM precision (n=250)', 'ABN recall (n=250)', 'STRUCT score (n=500, NS p>0.39)'])):
    ax = axes[ax_i]
    bars = ax.bar(systems, data, yerr=err, capsize=4, color=colors_list, edgecolor='black', linewidth=0.5)
    if ax_i == 0: ax.axhline(79.2, color='gray', linestyle='--', alpha=0.4)
    ax.set_ylabel(f'{["NORM precision", "ABN recall", "STRUCT score"][ax_i]} (%)')
    ax.set_title(title, weight='bold'); ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3, axis='y')
    for bar, v in zip(bars, data):
        ax.text(bar.get_x() + bar.get_width()/2, v+1, f'{v:.1f}%', ha='center', fontsize=9)
    ax.tick_params(axis='x', rotation=20)
plt.suptitle('R34: 3 Systems on VinDr seed=42 500 張 — NORM/ABN/STRUCT', fontsize=13, weight='bold', y=1.02)
plt.tight_layout(); plt.savefig('docs/r34_figures/fig2_3systems_compare.png'); plt.close()
print('fig2 saved')

# === Fig 3: McNemar paired ===
fig, ax = plt.subplots(figsize=(11, 6))
comparisons = ['CURE vs\nLingshu A\n(STRUCT)', 'CURE vs\nLingshu D\n(STRUCT)', 'CURE vs\nLingshu A\n(NORM)', 'CURE vs\nLingshu D\n(NORM)', 'CURE vs\nLingshu A\n(ABN)', 'CURE vs\nLingshu D\n(ABN)']
n_disc = [168, 166, 56, 53, 112, 113]
p_vals = [0.396, 0.485, 0.00001, 0.00001, 0.00001, 0.00001]
diffs = ['+2.4pp', '+2.0pp', '-18.4pp', '-19.6pp', '+23.2pp', '+23.6pp']
colors_sig = ['#999999', '#999999', '#029E73', '#029E73', '#0173B2', '#0173B2']
bars = ax.barh(range(len(comparisons)), n_disc, color=colors_sig, edgecolor='black', linewidth=0.5)
for i, (bar, nd, p, diff) in enumerate(zip(bars, n_disc, p_vals, diffs)):
    ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
            f'n_disc={nd} | McNemar p={p:.4f}' + ('+' if p < 0.0001 else '') + f' | {diff}',
            va='center', fontsize=8.5)
ax.set_yticks(range(len(comparisons))); ax.set_yticklabels(comparisons, fontsize=9)
ax.set_xlabel('Discordant pairs (n_disc) — threshold: n_disc>=25 = VALID')
ax.set_title('R34 McNemar Paired Test (seed=42 500 張)\nSTRUCT: NS (CI crosses 0) | NORM/ABN: SIG p<0.0001', fontsize=12, weight='bold')
ax.set_xlim(0, 200); ax.axvline(25, color='red', linestyle='--', alpha=0.5, label='n_disc=25 reliability threshold')
ax.legend(loc='lower right'); ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout(); plt.savefig('docs/r34_figures/fig3_mcnemar_discordant.png'); plt.close()
print('fig3 saved')

# === Fig 4: Prompt tuning 50 vs 500 ===
fig, ax = plt.subplots(figsize=(10, 6))
variants = ['A_baseline', 'B_clinical', 'C_aggressive', 'D_fewshot']
n_50 = [60, 72, 52, 82]
n_500 = [73.8, 0, 0, 74.2]
colors_var = ['#0173B2', '#029E73', '#D55E00', '#CC78BC']
x = np.arange(len(variants))
ax.bar(x - 0.15, n_50, 0.3, color=colors_var, edgecolor='black', linewidth=0.5, label='50 張 (UNRELIABLE, n_disc<10)')
ax.bar(x + 0.15, n_500, 0.3, color=colors_var, edgecolor='black', linewidth=0.5, alpha=0.5, label='500 張 (VALID, n_disc>=25)')
ax.set_xticks(x); ax.set_xticklabels(variants)
ax.set_ylabel('STRUCT score (%)'); ax.set_title('Lingshu-7B Prompt Tuning: 50 張 vs 500 張真實', fontsize=12, weight='bold')
ax.set_ylim(0, 100); ax.axhline(78.0, color='red', linestyle='--', alpha=0.5)
ax.text(0.1, 78.5, 'CURE production 78.0%', fontsize=9, color='red')
ax.legend(loc='lower right'); ax.grid(True, alpha=0.3, axis='y')
for i, (v50, v500) in enumerate(zip(n_50, n_500)):
    ax.text(i - 0.15, v50 + 1, f'{v50}%', ha='center', fontsize=9)
    if v500 > 0: ax.text(i + 0.15, v500 + 1, f'{v500}%', ha='center', fontsize=9)
    else: ax.text(i + 0.15, 5, 'N/A', ha='center', fontsize=9, color='gray')
plt.tight_layout(); plt.savefig('docs/r34_figures/fig4_prompt_tuning.png'); plt.close()
print('fig4 saved')

# === Fig 5: Architecture diagram ===
fig, ax = plt.subplots(figsize=(14, 6)); ax.axis('off')
boxes = [
    (0.5, 0.5, 'Input X-ray\n448x448 CLAHE\nclip=2.0', '#E0E0E0'),
    (2.3, 0.5, 'Stage 1\nRad-DINO\nLinear Probe\n(AUC 0.9824)', COLORS['CURE']),
    (4.1, 0.5, 'P(abnormal)\n< 0.0557?\n\nNo ->\n"normal"\nYes -> Stage 2', '#FFFFFF'),
    (6.0, 0.5, 'Stage 2\nCURE MedGemma-4B\n+ CURE LoRA\n(zero-shot, 4bit NF4)', COLORS['CURE']),
    (7.9, 0.5, 'Output:\nBboxes + Report\nCLAHE+448 preprocess', '#E0E0E0'),
]
for x, y, txt, c in boxes:
    rect = plt.Rectangle((x-0.55, y-0.4), 1.1, 0.8, facecolor=c, edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y, txt, ha='center', va='center', fontsize=10, weight='bold')
for x1, x2 in [(1.05, 1.75), (2.85, 3.55), (4.65, 5.45), (6.55, 7.35)]:
    ax.annotate('', xy=(x2, 0.5), xytext=(x1, 0.5), arrowprops=dict(arrowstyle='->', linewidth=2, color='black'))
ax.annotate('', xy=(4.1, 0.05), xytext=(4.1, 0.2), arrowprops=dict(arrowstyle='->', color='gray', linestyle='--'))
ax.text(4.1, -0.2, '"No acute findings"\nNORM 100% structural', ha='center', fontsize=8, color='gray')
ax.text(0.5, 1.3, 'CXRxVLM v2 — Gate-Before-Generate (R30 Production, 78.0% STRUCT)', ha='left', fontsize=12, weight='bold')
ax.set_xlim(-0.5, 9); ax.set_ylim(-0.5, 1.6)
plt.savefig('docs/r34_figures/fig5_architecture.png'); plt.close()
print('fig5 saved')

# === Fig 6: R32->R33->R34 evolution ===
fig, ax = plt.subplots(figsize=(12, 5))
stages = ['R30\nCURE\nproduction', 'R32\nGate-Only\n(bypass CURE)', 'R33\nMG1.5\nSigLIP gate', 'R34\nLingshu-7B\n(zero-shot)']
struct_scores = [78.0, 76.2, 54.4, 74.2]
norm_scores = [92.4, 79.2, 8.8, 98.8]
abn_scores = [73.2, 73.2, 100.0, 49.6]
colors_s = [COLORS['CURE'], COLORS['Gate-Only (R32)'], COLORS['MedGemma 1.5'], COLORS['Lingshu-7B (D)']]
x = np.arange(len(stages))
ax.plot(x, struct_scores, 'o-', linewidth=2.5, markersize=14, color='black', label='STRUCT (total)', alpha=0.5)
ax.plot(x, norm_scores, 's-', linewidth=2, markersize=10, color='#0173B2', label='NORM precision')
ax.plot(x, abn_scores, '^-', linewidth=2, markersize=10, color='#D55E00', label='ABN recall')
for i, (s, n, a) in enumerate(zip(struct_scores, norm_scores, abn_scores)):
    ax.text(i, s + 1.5, f'S={s:.0f}', ha='center', fontsize=9, weight='bold')
    ax.text(i, n + 1, f'N={n:.0f}', ha='center', fontsize=8, color='#0173B2')
    ax.text(i, a - 3, f'A={a:.0f}', ha='center', fontsize=8, color='#D55E00')
    ax.axvspan(i-0.3, i+0.3, alpha=0.1, color=colors_s[i])
ax.set_xticks(x); ax.set_xticklabels(stages, fontsize=9)
ax.set_ylabel('Score (%)'); ax.set_ylim(40, 110)
ax.set_title('R32->R33->R34 Evolution (500 張 seed=42)\nCURE production 78% is 4B zero-shot optimal trade-off', fontsize=12, weight='bold')
ax.legend(loc='lower left'); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('docs/r34_figures/fig6_evolution.png'); plt.close()
print('fig6 saved')

print('\nAll 6 figures saved.')
import os
for f in sorted(os.listdir('docs/r34_figures')):
    size = os.path.getsize(f'docs/r34_figures/{f}')
    print(f'  {f}: {size/1024:.1f} KB')
