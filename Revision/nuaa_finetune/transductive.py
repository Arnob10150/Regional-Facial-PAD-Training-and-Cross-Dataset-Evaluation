"""Unsupervised (label-free) threshold rules that see the unlabelled scores of the evaluation session.
Each rule: (val_labels, val_scores, eval_scores) -> threshold. Eval labels are never used."""
import json, sys, numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture
from analyze_cv import candidates, frozen, metrics, youden, medmid

def otsu(yv, sv, se):
    s = np.sort(se); best, cut = -1, s[0]
    for c in np.quantile(s, np.linspace(.02, .98, 193)):
        a, b = s[s < c], s[s >= c]
        if not len(a) or not len(b): continue
        v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if v > best: best, cut = v, c
    return float(cut)

def gmm(yv, sv, se):
    x = np.asarray(se)[:, None]; g = GaussianMixture(2, random_state=0).fit(x)
    hi = int(np.argmax(g.means_[:, 0])); grid = np.linspace(*np.quantile(x, [.01, .99]), 2000)[:, None]
    p = g.predict_proba(grid)[:, hi]; lo_m, hi_m = sorted(g.means_[:, 0])
    inside = (grid[:, 0] >= lo_m) & (grid[:, 0] <= hi_m)
    k = np.flatnonzero(inside)[np.argmin(abs(p[inside] - .5))] if inside.any() else np.argmin(abs(p - .5))
    return float(grid[k, 0])

def shifted_medmid(yv, sv, se):
    return medmid(yv, sv) + float(np.median(se) - np.median(sv))

RULES = (youden, medmid, otsu, gmm, shifted_medmid)
def apply(rule, yv, sv, se):
    return rule(yv, sv) if rule in (youden, medmid) else rule(yv, sv, se)

if __name__ == '__main__':
    assert otsu(None, None, np.r_[np.zeros(50), np.ones(50) * 10]) > 0 and gmm(None, None, np.r_[np.random.randn(200), 8 + np.random.randn(200)]) > 2
    res = json.load(open('cv_plain.json')); fz = frozen(res); rows = []
    for fold, extra in zip(res, fz):
        c = candidates(fold); c.update(extra)
        for n, s in c.items():
            for r in RULES:
                rows.append(dict(score=n, rule=r.__name__, **metrics(fold['eval']['y'], s['eval'], apply(r, fold['val']['y'], s['val'], s['eval']))))
    d = pd.DataFrame(rows).groupby(['score', 'rule']).mean()
    pd.set_option('display.width', 200); print(d.round(3).to_string())
