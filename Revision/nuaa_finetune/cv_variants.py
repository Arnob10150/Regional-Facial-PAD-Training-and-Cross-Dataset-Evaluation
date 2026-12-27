"""Cross-session, identity-held-out CV proxy on NUAA IDs 1-9 only (test IDs 10-16 never loaded).
Each fold mirrors the paper protocol: 4 IDs fit, 2 IDs pick the threshold (train partition),
3 held-out IDs are scored on their test-partition (new-session) images."""
import sys, json, random, time
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__)); sys.path[:0] = [HERE, __import__('os').path.dirname(HERE)]
import numpy as np, torch
from PIL import Image, ImageFilter
from torchvision import transforms as T
from sklearn.metrics import roc_auc_score
import fit_full_framework_nuaa as F
from inputs import Portraits, sample
from model import Detector
from train import train_model

FOLDS = [((1, 2, 4), (8, 9)), ((3, 5, 6), (1, 2)), ((7, 8, 9), (3, 4))]  # (held-out, threshold IDs)
jitter = T.ColorJitter(.4, .4, .3, .05)

class Aug(Portraits):
    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.root / row['file']) as im:
            im = jitter(im.convert('RGB'))
            if random.random() < .3: im = im.filter(ImageFilter.GaussianBlur(random.uniform(.3, 1.5)))
            return sample(im, row['boxes'], row['label'])

def run(variant, out):
    rows = [r for r in F.metadata_rows() if int(r['subject']) <= 9]
    assert all(int(r['subject']) <= 9 for r in rows)
    for r in rows: r['png'] = str(F.Path(r['file']).with_suffix('.png'))
    rows = [dict(r, source_file=r['file'], file=r['png']) for r in rows]
    dev = torch.device('cuda')
    import os
    res = json.load(open(out)) if os.path.exists(out) else []  # resume after a crash
    for k, (G, V) in enumerate(FOLDS):
        if k < len(res): continue
        fit = [r for r in rows if r['part'] == 'train' and r['subject'] not in G + V]
        val = [r for r in rows if r['part'] == 'train' and r['subject'] in V]
        ev = [r for r in rows if r['part'] == 'test' and r['subject'] in G]
        random.seed(k); np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)
        net = Detector(str(F.WEIGHTS)).to(dev)
        ds = (Aug if 'aug' in variant else Portraits)(F.IMAGE_ROOT, fit)
        t = time.time()
        train_model(net, ds, dev, (30, 20, 10), 10, .5, f'{variant}-{k}', [])
        part = {}
        for name, rr in (('val', val), ('eval', ev)):
            y, s = F.score_detector(net, rr, dev)
            part[name] = dict(y=y.tolist(), files=[r['source_file'] for r in rr], **{n: v.tolist() for n, v in s.items()})
        print(variant, G, 'sec', round(time.time() - t),
              {n: round(roc_auc_score(part['eval']['y'], part['eval'][n]), 4) for n in ('FASEN', 'PASE-unweighted', 'AGPN')}, flush=True)
        res.append(dict(fold=G, val_ids=V, fit_ids=sorted({r['subject'] for r in fit}), **part))
        json.dump(res, open(out, 'w'))
        del net; torch.cuda.empty_cache()

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
