"""Fold training functions. The notebook contains the same source inline."""
import time,random,copy,gc,json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from model import Detector, standard, region_weights
from inputs import Portraits, metrics

@torch.no_grad()
def refresh(net,loader,device):
    net.eval()
    stats,labels=[],[]
    for x,_,_,y in loader:
        _,m,s=standard(net.face.maps(x.to(device)))
        stats.append(torch.stack([m,s],1))
        labels.append(y.to(device))
    net.styles.refresh(torch.cat(stats),torch.cat(labels))

def train_model(net,trainset,device,epochs,batch,q,fold,history):
    loader=DataLoader(trainset,batch_size=batch,shuffle=True)
    for name,part,n in zip(['Full face','Seven patches','Fusion'],[net.face,net.local,net.fuse],epochs):
        opt=torch.optim.Adam(part.parameters(),lr=.001)
        for epoch in range(n):
            if name=='Full face' and epoch%5==0:
                refresh(net,loader,device)
            net.eval()
            part.train()
            total=0
            for x,p,b,y in loader:
                x,p,y=x.to(device),p.to(device),y.to(device)
                opt.zero_grad(set_to_none=True)
                if name=='Full face':
                    loss=net.face_loss(x,y)
                elif name=='Seven patches':
                    loss=net.patch_loss(p,y)
                else:
                    loss=F.cross_entropy(net(x,p,b,q),y)
                if not torch.isfinite(loss):
                    raise ArithmeticError('nonfinite loss')
                loss.backward()
                opt.step()
                total+=loss.item()*len(y)
            history.append(dict(fold=fold,stage=name,epoch=epoch+1,loss=total/len(trainset)))
        print(f"Fold {fold} | {name:13s} | {n:2d} epochs | final loss {history[-1]['loss']:.4f}",flush=True)
        opt.zero_grad(set_to_none=True)
        del opt

@torch.no_grad()
def predict(net,testset,device,batch,q):
    net.eval()
    result=[]
    for x,p,b,y in DataLoader(testset,batch_size=batch):
        x,p=x.to(device),p.to(device)
        h=net.heat(x)
        w=region_weights(h,b,q)
        z=torch.stack([enc(enc.maps(p[:,j]))[0] for j,enc in enumerate(net.local)],1)
        v=(z*w[:,:,None]).flatten(1)
        s=net.fuse(v).softmax(1)[:,1]
        assert torch.isfinite(s).all()
        for i,label in enumerate(y):
            result.append(dict(score=float(s[i]),label=int(label),weight=w[i].cpu().numpy(),
                               heat=h[i].cpu().numpy(),features=v[i].cpu().numpy()))
    return result

def experiment(rows,root,out,weights,device,epochs=(30,20,10),batch=10,q=.5,save=True):
    out.mkdir(exist_ok=True,parents=True)
    assert len(set(r['file'] for r in rows))==len(rows)
    folds=sorted({r['fold'] for r in rows})
    assert len(folds)>=2
    hist,preds,summary=[],[],[]
    t=time.time()
    for k in folds:
        seed=42+int(k)
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        train=[r for r in rows if r['fold']!=k]
        test=[r for r in rows if r['fold']==k]
        assert not {r['group'] for r in train}&{r['group'] for r in test}
        assert all({r['label'] for r in part}=={0,1} for part in (train,test))
        net=Detector(str(weights)).to(device)
        trainset=Portraits(root,train)
        if len(train)<=100:
            trainset=[trainset[i] for i in range(len(train))]
        train_model(net,trainset,device,epochs,batch,q,k,hist)
        pred=predict(net,Portraits(root,test),device,batch,q)
        for r,v in zip(test,pred):
            v.update(fold=k,file=r['file'])
        preds+=pred
        summary.append(dict(fold=k,**metrics(torch.tensor([r['label'] for r in pred]),torch.tensor([r['score'] for r in pred]),.5)))
        if save:
            state={key:(val.half() if val.is_floating_point() else val) for key,val in net.state_dict().items() if not key.startswith('styles.')}
            torch.save(state,out/f'fold{k}.pt')
            del state
        del net,trainset
        gc.collect()
        torch.cuda.empty_cache()
        pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False)
        pd.DataFrame([{key:v for key,v in row.items() if key not in ('heat','features','weight')} for row in preds]).to_csv(out/'scores.csv',index=False)
        np.savez_compressed(out/'responses.npz',**{key:np.stack([row[key] for row in preds]) for key in ['heat','weight','features']})
    print(f"{len(preds)} held-out scores in {time.time()-t:.1f} seconds")
    return pd.DataFrame(hist),pd.DataFrame(summary),preds
