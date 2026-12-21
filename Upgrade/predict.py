"""Run the fitted visual classifier on an aligned portrait, with an explicit task."""
import argparse,torch
from pathlib import Path
from prepare import load_models,encode
from verify import restore
from network import Face,Local,Fusion,weights
from protocol import out
import pandas as pd,json

@torch.no_grad()
def classify(path,scheme,rule='top50'):
    if scheme not in ('MT','CelebA'):raise ValueError('choose MT or CelebA')
    if rule not in ('top50','equal'):raise ValueError('choose top50 or equal')
    models=load_models()
    x=encode([(Path(path).read_bytes(),{})],models)
    if not json.loads(str(x['meta'][0]))['valid']:raise ValueError('unusable geometry')
    s=torch.tensor([int(scheme=='MT')],device='cuda')
    if rule=='top50':
        a,h,z=restore(Face(),'global','cuda').response(torch.from_numpy(x['full']).cuda(),s)
        w=weights(h,torch.from_numpy(x['boxes']).cuda())[:,1]
    else:
        w=torch.ones((1,7),device='cuda')
    e,_=restore(Local(),'patch','cuda')(torch.from_numpy(x['local']).cuda(),s)
    v=(w[:,:,None]*e).flatten(1)
    score=restore(Fusion(),rule,'cuda')(v,s).sigmoid().item()
    m=pd.read_csv(out/'metrics.csv')
    cut=float(m[(m.model==rule)&(m.dataset==scheme)].iloc[0].cut)
    return dict(scheme=scheme,rule=rule,target='makeup' if scheme=='MT' else 'heavy makeup',score=score,
                threshold=cut,positive=bool(score>=cut),region_weights=w[0].tolist())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    parser.add_argument('task',choices=['MT','CelebA'])
    parser.add_argument('--rule',choices=['top50','equal'],default='top50')
    a=parser.parse_args()
    print(json.dumps(classify(a.image,a.task,a.rule),indent=2))
