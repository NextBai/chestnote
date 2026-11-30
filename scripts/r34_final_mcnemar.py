"""R34 最後驗證: D_fewshot vs A_baseline vs CURE — McNemar + diff CI 完整揭露"""
import sys
sys.path.insert(0, 'src')
import json
from pathlib import Path
from scipy import stats
from math import sqrt

REPO = Path('C:<LOCAL_PATH>研究資產/CXRxVLM')

def load(path, gt_field='gt', correct_field='correct', n_bbox_field='n_bbox'):
    records = []
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if 'error' in r: continue
        records.append((r['image'], r[gt_field], r.get(n_bbox_field, 0) > 0, r.get(correct_field)))
    return records

cure = load(REPO / 'results/e2e_50_cure_only_500/20260728_161934/per_image.jsonl', 'gt_label', 'gate_correct', 'n_bbox')
abase = load(REPO / 'results/e2e_500_lingshu7b/20260729_113029/per_image.jsonl')
dfew = load(REPO / 'results/e2e_500_lingshu7b_dfewshot/20260729_124450/per_image.jsonl')

def to_d(records):
    return {r[0]: (r[1], r[3] if r[3] is not None else (r[2] == (r[1] == 1))) for r in records}

cure_d, abase_d, dfew_d = to_d(cure), to_d(abase), to_d(dfew)

# Full disclosure metrics
def metrics(d, common, n_norm=250, n_abn=250):
    norm_correct = sum(1 for i in common if d[i][0] == 0 and d[i][1])
    abn_correct = sum(1 for i in common if d[i][0] == 1 and d[i][1])
    n_pct = 100 * norm_correct / n_norm
    a_pct = 100 * abn_correct / n_abn
    return n_pct, a_pct, (n_pct + a_pct) / 2

common = set(cure_d) & set(abase_d) & set(dfew_d)
print(f'Common 500 張 across CURE/A_baseline/D_fewshot: {len(common)}')
print()
print('=== R34 final 3 systems metrics on 500 張 ===')
for name, d in [('CURE (R30)', cure_d), ('Lingshu-7B A_baseline', abase_d), ('Lingshu-7B D_fewshot', dfew_d)]:
    n, a, s = metrics(d, common)
    print(f'  {name:30}: NORM={n:.1f}%  ABN={a:.1f}%  STRUCT={s:.1f}%')

def mcnemar_disclose(d1, d2, common):
    b, c = 0, 0
    for img in common:
        if d1[img][1] and not d2[img][1]: b += 1
        elif not d1[img][1] and d2[img][1]: c += 1
    if b + c == 0: return None, 0, 0
    p = 2 * min(stats.binom.cdf(min(b,c), b+c, 0.5),
               1 - stats.binom.cdf(max(b,c)-1, b+c, 0.5))
    return p, b, c

print()
print('=== McNemar paired test (full disclosure) ===')
for name1, d1, name2, d2 in [('CURE', cure_d, 'A_baseline', abase_d),
                                ('CURE', cure_d, 'D_fewshot', dfew_d),
                                ('A_baseline', abase_d, 'D_fewshot', dfew_d)]:
    p, b, c = mcnemar_disclose(d1, d2, common)
    n_disc = (b or 0) + (c or 0)
    if n_disc == 0: rel = 'NO INFO'
    elif n_disc < 10: rel = f'UNRELIABLE (n_disc={n_disc}<10)'
    elif n_disc < 25: rel = f'LIMITED (n_disc={n_disc} in [10,25))'
    else: rel = f'VALID (n_disc={n_disc}>=25)'
    sig = '*** SIG ***' if p is not None and p < 0.05 and n_disc >= 10 else 'ns (or insufficient)'
    print(f'  {name1} vs {name2:15}: n_disc={n_disc} (b={b}, c={c}) p={p if p else "N/A":.4f}  {rel}  {sig}')

# Diff CI
def score_diff_ci(d1, d2, common):
    n = len(common)
    p1 = sum(1 for i in common if d1[i][1]) / n
    p2 = sum(1 for i in common if d2[i][1]) / n
    diff = p1 - p2
    se = sqrt((p1*(1-p1) + p2*(1-p2)) / n)
    return diff, diff - 1.96*se, diff + 1.96*se

print()
print('=== Structural score difference (Wald 95% CI, n=500) ===')
for name1, d1, name2, d2 in [('CURE', cure_d, 'A_baseline', abase_d),
                                ('CURE', cure_d, 'D_fewshot', dfew_d),
                                ('A_baseline', abase_d, 'D_fewshot', dfew_d)]:
    diff, lo, hi = score_diff_ci(d1, d2, common)
    sig = 'SIGNIFICANT' if (lo > 0 or hi < 0) else 'NOT significant (CI crosses 0)'
    print(f'  {name1} - {name2:15}: diff={diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  {sig}')

# Final integrated conclusion
print()
print('=== R34 最終修正結論 ===')
print('NORM/ABN trade-off (500 張, production scale):')
for name, d in [('CURE', cure_d), ('Lingshu-7B A_baseline', abase_d), ('Lingshu-7B D_fewshot', dfew_d)]:
    n, a, s = metrics(d, common)
    print(f'  {name:30}: NORM={n:.1f}%  ABN={a:.1f}%  STRUCT={s:.1f}%')
print()
print('Sensitivity (ABN) ranking:')
ranked = sorted([('CURE', cure_d), ('Lingshu-7B A_baseline', abase_d), ('Lingshu-7B D_fewshot', dfew_d)],
                key=lambda x: -metrics(x[1], common)[1])
for name, d in ranked:
    n, a, s = metrics(d, common)
    print(f'  {name:30}: ABN={a:.1f}%')
print()
print('Specificity (NORM) ranking:')
ranked = sorted([('CURE', cure_d), ('Lingshu-7B A_baseline', abase_d), ('Lingshu-7B D_fewshot', dfew_d)],
                key=lambda x: -metrics(x[1], common)[0])
for name, d in ranked:
    n, a, s = metrics(d, common)
    print(f'  {name:30}: NORM={n:.1f}%')
