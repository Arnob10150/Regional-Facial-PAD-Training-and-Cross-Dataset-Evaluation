"""Joint split over subject links, exact duplicates and perceptual near duplicates."""
from pathlib import Path
import numpy as np,pandas as pd,json,torch,time
from sklearn.model_selection import StratifiedGroupKFold
from fetch import cache
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
out=Path(__file__).resolve().parent/'results'
out.mkdir(exist_ok=True)
def groups(d):
    h=np.array([int(s,16) for s in d.phash],dtype=np.uint64)
    edges=[]
    for key in ('identity','sha'):
        for val,ids in d.groupby(key).indices.items():
            if val!=-1 and len(ids)>1:edges.extend((ids[0],i) for i in ids[1:])
    near=0
    for i in range(0,len(h),128):
        a,b=np.where(np.bitwise_count(h[i:i+128,None]^h[None,:])<=5)
        pairs=[(i+x,y) for x,y in zip(a,b) if i+x<y]
        near+=len(pairs)
        edges+=pairs
    a,b=zip(*edges)
    adj=coo_matrix((np.ones(len(edges)),(a,b)),shape=(len(d),len(d)))
    print('Perceptual links:',near)
    return connected_components(adj,directed=False)[1]
def assign(d):
    d=d.copy()
    d['group']=groups(d)
    y=d.dataset+'_'+d.label.astype(str)
    split=StratifiedGroupKFold(7,shuffle=True,random_state=87)
    for j,(_,idx) in enumerate(split.split(d,y,d.group)):
        d.loc[idx,'split']='test' if j==0 else 'val' if j==1 else 'train'
    assert d.groupby('group').split.nunique().max()==1
    assert d[d.identity>=0].groupby('identity').split.nunique().max()==1
    print(pd.crosstab([d.dataset,d.split],d.label))
    return d
def load_data(device='cuda'):
    fs=sorted((cache/'features').glob('*.npz'))
    fs=[f for f in fs if not f.name.endswith('tmp.npz')]
    meta=[]
    for f in fs:
        with np.load(f,allow_pickle=False) as x:
            meta.extend(json.loads(s) for s in x['meta'])
    d=pd.DataFrame(meta)
    assert len(d[d.dataset=='MT'])>3000 and len(d[d.dataset=='CelebA'])==17134
    assert not d.duplicated(['dataset','ref']).any()
    d.to_csv(cache/'raw.csv',index=False)
    ok=(d.valid==1)&~d.sha.duplicated()
    print('Source census',d.groupby('dataset').size().to_dict(),'invalid',sum(d.valid==0),'repeats',sum(d.sha.duplicated()),flush=True)
    ids=np.where(ok)[0]
    d=d.loc[ok].reset_index(drop=True)
    d=assign(d)
    d.to_csv(out/'partition.csv',index=False)
    full=torch.empty((len(d),1280,8,8),device=device,dtype=torch.float16)
    local=torch.empty((len(d),7,1280),device=device,dtype=torch.float16)
    boxes=torch.empty((len(d),7,4),device=device,dtype=torch.int16)
    pts=torch.empty((len(d),98,2),device=device,dtype=torch.float16)
    pos=offset=0
    for f in fs:
        with np.load(f,allow_pickle=False) as x:
            n=len(x['meta'])
            mask=ok.values[offset:offset+n]
            count=int(mask.sum())
            for k,v in zip(['full','local','boxes','landmarks'],[full,local,boxes,pts]):
                v[pos:pos+count].copy_(torch.from_numpy(x[k][mask]))
            offset+=n
            pos+=count
    assert pos==len(d)
    target=torch.tensor(d.label.values,device=device)
    src=torch.tensor((d.dataset=='MT').astype(int).values,device=device)
    return d,full,local,boxes,pts,target,src
