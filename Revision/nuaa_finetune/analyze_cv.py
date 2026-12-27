"""Offline comparison of score/threshold rules on CV-proxy folds (IDs 1-9 only)."""
import sys, json, glob, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def youden(y, s):  # paper rule
    f, t, c = roc_curve(y, s); return float(c[np.argmax(t - f)])
def midpoint(y, s):  # centre of the threshold interval that attains max Youden J
    f, t, c = roc_curve(y, s, drop_intermediate=False); j = t - f; b = np.flatnonzero(j == j.max())
    lo = c[b[-1] + 1] if b[-1] + 1 < len(c) else c[b[-1]] - 1.0
    return float((c[b[0]] + lo) / 2)

def medmid(y, s):  # halfway between the class medians on validation
    y = np.asarray(y); s = np.asarray(s); return float((np.median(s[y == 0]) + np.median(s[y == 1])) / 2)

def metrics(y, s, cut):
    y = np.asarray(y); s = np.asarray(s); p = s >= cut
    f, t, _ = roc_curve(y, s)
    sens = p[y == 1].mean(); spec = 1 - p[y == 0].mean()
    return dict(AUC=roc_auc_score(y, s), AP=average_precision_score(y, s), BA=(sens + spec) / 2,
                Sens=sens, Spec=spec, EER=float(f[np.argmin(abs(1 - t - f))]), TDR1=float(t[f <= .01].max()))

def frozen(res):
    fs = sorted(glob.glob(__import__('os').path.join(__import__('os').environ.get('ARRAY_CACHE', __import__('os').path.join(__import__('tempfile').gettempdir(), 'ArrayPAD26')), 'nuaa_features', '*.npz')))
    g, L, files = [], [], []
    for f in fs:
        z = np.load(f); g.append(z['full'].astype(np.float32).mean((2, 3))); L.append(z['local'].astype(np.float32).reshape(len(z['local']), -1))
        files += [json.loads(str(x))['file'] for x in z['meta']]
    g, L = np.concatenate(g), np.concatenate(L); ix = {f: i for i, f in enumerate(files)}
    meta = [json.loads(str(x)) for f in fs for x in np.load(f)['meta']]
    out = []
    for fold in res:
        fit = [i for i, r in enumerate(meta) if r['part'] == 'train' and r['subject'] in fold['fit_ids']]
        y = np.array([meta[i]['label'] for i in fit])
        d = {}
        for name, x in (('Frozen global', g), ('Frozen regional', L), ('Frozen global+regional', np.c_[g, L])):
            sc = StandardScaler().fit(x[fit]); c = LogisticRegression(C=.1, class_weight='balanced', max_iter=400).fit(sc.transform(x[fit]), y)
            d[name] = {p: c.decision_function(sc.transform(x[[ix[f] for f in fold[p]['files']]])) for p in ('val', 'eval')}
        out.append(d)
    return out

def candidates(fold):
    d = {n: {p: np.asarray(fold[p][n]) for p in ('val', 'eval')} for n in ('FASEN', 'PASE-unweighted', 'AGPN')}
    # score-level fusion: each branch scaled by its validation spread, then averaged
    sd = {n: d[n]['val'].std() + 1e-8 for n in ('FASEN', 'PASE-unweighted')}
    d['FASEN+PASE'] = {p: d['FASEN'][p] / sd['FASEN'] + d['PASE-unweighted'][p] / sd['PASE-unweighted'] for p in ('val', 'eval')}
    return d

if __name__ == '__main__':
    for path in sys.argv[1:]:
        res = json.load(open(path)); fz = frozen(res); rows = {}
        for fold, extra in zip(res, fz):
            c = candidates(fold); c.update(extra)
            for n, s in c.items():
                for rule in (youden, midpoint, medmid):
                    rows.setdefault((n, rule.__name__), []).append(metrics(fold['eval']['y'], s['eval'], rule(fold['val']['y'], s['val'])))
        print(path, f'({len(res)} folds)')
        for (n, r), ms in rows.items():
            print(f'{n:24s} {r:9s}', ' '.join(f'{k}={np.mean([m[k] for m in ms]):.3f}' for k in ms[0]))
