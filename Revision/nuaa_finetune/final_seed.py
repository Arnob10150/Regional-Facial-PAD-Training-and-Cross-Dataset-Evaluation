"""Protocol split (fit IDs 1-7, threshold IDs 8-9, test IDs 10-16). Saves scores only; prints no test metric.
usage: final_seed.py <variant plain|aug> <seed> [checkpoint-to-rescore]"""
import sys, json, random, time
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__)); sys.path[:0] = [HERE, __import__('os').path.dirname(HERE)]
import numpy as np, torch
import fit_full_framework_nuaa as F
from inputs import Portraits
from model import Detector
from train import train_model
from cv_variants import Aug

variant, seed = sys.argv[1], int(sys.argv[2])
out = F.OUT.parent / 'framework_nuaa_seeds' / f'{variant}_{seed}.json'
out.parent.mkdir(exist_ok=True)
_, train, val, test = F.prepare_splits()
VAL = tuple(int(x) for x in __import__('os').environ.get('VAL_IDS', '8,9').split(','))
if VAL != (8, 9):  # alternative subject partition: fit on the other seven of IDs 1-9, same test IDs 10-16
    rows = [dict(r, source_file=r['file'], file=str(F.Path(r['file']).with_suffix('.png'))) for r in F.metadata_rows()]
    train = [r for r in rows if r['part'] == 'train' and r['subject'] not in VAL]
    val = [r for r in rows if r['part'] == 'train' and r['subject'] in VAL]
    assert [r['source_file'] for r in test] == [r['source_file'] for r in rows if r['part'] == 'test' and r['subject'] >= 10]
    assert not {r['subject'] for r in train} & set(VAL) and len({r['subject'] for r in train}) == 7
    out = out.with_name(f"{variant}_v{''.join(map(str, VAL))}_{seed}.json")
dev = torch.device('cuda')
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
net = Detector(str(F.WEIGHTS)).to(dev)
if len(sys.argv) > 3:
    net.load_state_dict(torch.load(sys.argv[3], map_location='cpu'))
else:
    t = time.time()
    train_model(net, (Aug if variant == 'aug' else Portraits)(F.IMAGE_ROOT, train), dev, (30, 20, 10), 10, .5, f'{variant}-{seed}', [])
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out.with_suffix('.pt'))
    print('trained sec', round(time.time() - t), flush=True)
res = {}
for name, rows in (('val', val), ('test', test)):
    y, s = F.score_detector(net, rows, dev)
    res[name] = dict(y=y.tolist(), files=[r['source_file'] for r in rows], **{n: v.tolist() for n, v in s.items()})
json.dump(res, open(out, 'w'))
print('saved', out)
