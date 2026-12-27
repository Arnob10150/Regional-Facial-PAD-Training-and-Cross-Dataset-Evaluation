"""Test look #3 (pre-declared): per subject partition, seed-ensembled PASE vs frozen logistic baselines,
every model under every threshold rule (inductive: youden, medmid; label-free transductive: otsu, gmm, shifted_medmid)."""
import sys, json
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__)); sys.path[:0] = [HERE, __import__('os').path.dirname(HERE)]
import numpy as np, pandas as pd
import fit_full_framework_nuaa as F
from transductive import RULES, apply

D = F.OUT.parent / 'framework_nuaa_seeds'
PARTS = {'A (val 8-9)': ((8, 9), [D / f'plain_{s}.json' for s in (2026, 2027, 2028, 2029, 2030)]),
         'B (val 4-5)': ((4, 5), [D / f'plain_v45_{s}.json' for s in (2026, 2027, 2028)]),
         'C (val 6-7)': ((6, 7), [D / f'plain_v67_{s}.json' for s in (2026, 2027, 2028)])}
rows_all = [dict(r, source_file=r['file'], file=str(F.Path(r['file']).with_suffix('.png'))) for r in F.metadata_rows()]
test = [r for r in rows_all if r['part'] == 'test' and r['subject'] >= 10]
out = []
for pname, (V, files) in PARTS.items():
    runs = [json.load(open(f)) for f in files]
    for r in runs: assert r['test']['files'] == [t['source_file'] for t in test]
    train = [r for r in rows_all if r['part'] == 'train' and r['subject'] not in V]
    val = [r for r in rows_all if r['part'] == 'train' and r['subject'] in V]
    assert runs[0]['val']['files'] == [r['source_file'] for r in val]
    yv, yt = np.array(runs[0]['val']['y']), np.array(runs[0]['test']['y'])
    cands = {f'RegionalPAD ({len(runs)} seeds)': tuple(np.mean([r[p]['PASE-unweighted'] for r in runs], 0) for p in ('val', 'test'))}
    cands.update(F.cached_linear_baselines(train, val, test))
    for name, (sv, st) in cands.items():
        for rule in RULES:
            cut = apply(rule, yv, sv, st); m = F.metrics(yt, st, cut)
            m['ACER'] = 100 * (2 - m['Sensitivity'] - m['Specificity']) / 2
            out.append(dict(partition=pname, model=name, rule=rule.__name__, threshold=cut, **m))
d = pd.DataFrame(out); d.to_csv(D / 'final_comparison_v3.csv', index=False)
pd.set_option('display.width', 250)
cols = ['partition', 'model', 'rule', 'AUC', 'AP', 'BA', 'Accuracy', 'Sensitivity', 'Specificity', 'ACER', 'EER', 'TDR_at_FDR_1%', 'TN', 'FP', 'FN', 'TP']
print(d[cols].round(4).to_string(index=False))
hi = ['AUC', 'AP', 'BA', 'Accuracy', 'Sensitivity', 'Specificity', 'TDR_at_FDR_1%']; lo = ['ACER', 'EER']
for (p, rule), g in d.groupby(['partition', 'rule'], sort=False):  # same rule for ours and baselines
    o, b = g[g.model.str.startswith('Regional')].iloc[0], g[g.model.str.startswith('Frozen')]
    wins = [k for k in hi if o[k] > b[k].max()] + [k for k in lo if o[k] < b[k].min()]
    print(f'{p} {rule:15s} beats all baselines on {len(wins)}/9:', [k for k in hi + lo if k not in wins] or 'ALL')
