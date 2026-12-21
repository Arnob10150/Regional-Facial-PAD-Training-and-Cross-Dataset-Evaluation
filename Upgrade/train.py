"""Joint multitask optimization and paired held-out comparisons."""
import copy,json,time,math
from pathlib import Path
import pandas as pd,numpy as np,torch
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,average_precision_score,roc_curve
from protocol import load_data,out
from network import Face,Local,Fusion,weights,F
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(3)

def threshold(y,p):
    fpr,tpr,th=roc_curve(y,p,drop_intermediate=False)
    idx=np.argmax((tpr-fpr)[1:])+1
    return float(th[idx])
def evaluate(df,names):
    rows=[]
    for task,g in df.groupby('dataset'):
        v=g[g.split=='val']
        t=g[g.split=='test']
        for name in names:
            th=threshold(v.label,v[name])
            y=t.label.values
            p=t[name].values
            pred=p>=th
            rows.append(dict(dataset=task,model=name,cut=th,n=len(y),
                 auroc=roc_auc_score(y,p),ap=average_precision_score(y,p),bacc=balanced_accuracy_score(y,pred),
                 sensitivity=pred[y==1].mean(),specificity=(~pred[y==0]).mean(),accuracy=(pred==y).mean()))
    return pd.DataFrame(rows)
def fit(data,folder=out,epochs=(30,20,10),seed=2026):
    start=time.time()
    folder.mkdir(exist_ok=True,parents=True)
    d,x,p,boxes,pts,y,s=data
    device=x.device
    torch.manual_seed(seed)
    train=torch.as_tensor(np.where(d.split=='train')[0],device=device)
    val=torch.as_tensor(np.where(d.split=='val')[0],device=device)
    allids=torch.arange(len(d),device=device)
    hist=[]
    def learn(model,stage,inputs,count,lr,**options):
        model=model.to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
        best=float('inf')
        for epoch in range(1,count+1):
            model.train()
            total=0
            for ids in train[torch.randperm(len(train),device=device)].split(128):
                opt.zero_grad(set_to_none=True)
                loss=model.loss(inputs[ids],y[ids],s[ids],**options)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
                total=total+loss.detach()*len(ids)
            with torch.no_grad():
                model.eval()
                logits=[]
                for ids in val.split(128):
                    v=model(inputs[ids],s[ids])
                    if isinstance(model,Local):v=v[1].mean(1)
                    logits.append(v)
                logits=torch.cat(logits)
                bce=F.binary_cross_entropy_with_logits(logits,y[val].float(),reduction='none')
                l=float(sum(bce[s[val]==i].mean() for i in (0,1))/2)
                assert np.isfinite(l)
            hist.append(dict(model=stage,epoch=epoch,training=float(total)/len(train),validation=l))
            if l<best:
                best=l;state=copy.deepcopy(model.state_dict());ep=epoch
            if epoch==1 or epoch%5==0:
                print(stage,epoch,'val loss',round(l,4),'time',round(time.time()-start),flush=True)
        model.load_state_dict(state)
        torch.save(dict(state=state,epoch=ep),folder/(stage+'.pt'))
        pd.DataFrame(hist).to_csv(folder/'curves.csv',index=False)
        return model.eval()
    face=learn(Face(),'global',x,epochs[0],.0006)
    torch.manual_seed(seed+2)
    local=learn(Local(),'patch',p,epochs[1],.001)
    def all_outputs():
        outputs=[]
        for ids in allids.split(128):
            a,h,z=face.response(x[ids],s[ids])
            w=weights(h,boxes[ids])
            emb,logits=local(p[ids],s[ids])
            outputs.append((a,h[:,0],z,w,emb,logits))
        return [torch.cat(items) for items in zip(*outputs)]
    with torch.no_grad():
        a,h,z,w,emb,logits=all_outputs()
    result=d[['dataset','group','split','label','male']].copy()
    result['global']=a.sigmoid().cpu().numpy()
    result['vote']=logits.sigmoid().mean(1).cpu().numpy()
    names=['global','vote']
    for name,gates in [('equal',torch.ones_like(w[:,1])),('top40',w[:,0]),('top50',w[:,1]),('top60',w[:,2]),('mean',w[:,1].mean(1,keepdim=True)),('rotated',w[:,1].roll(1,1))]:
        torch.manual_seed(seed+1)
        v=(gates.unsqueeze(-1)*emb).flatten(1)
        fusion=learn(Fusion(),name,v,epochs[2],.001)
        with torch.no_grad():
            result[name]=fusion(v,s).sigmoid().cpu().numpy()
        names.append(name)
    result.to_csv(folder/'scores.csv',index=False,float_format='%.17g')
    stats=evaluate(result,names)
    stats.to_csv(folder/'metrics.csv',index=False)
    if folder==out:
        np.savez_compressed(folder/'maps.npz',heat=h.cpu().numpy(),weight=w[:,1].cpu().numpy(),
                        boxes=boxes.cpu().numpy(),landmarks=pts.cpu().numpy(),face=z.half().cpu().numpy(),
                        patch=emb.half().cpu().numpy())
        controls=result[['dataset','group','split','label','global','vote']].copy()
        for name,style,metric in [('bce',False,False),('style',True,False),('metric',False,True)]:
            torch.manual_seed(seed)
            alt=learn(Face(),name,x,epochs[0],.0006,style=style,metric=metric)
            with torch.no_grad():
                controls[name]=torch.cat([alt(x[i],s[i]).sigmoid() for i in allids.split(128)]).cpu().numpy()
        torch.manual_seed(seed+2)
        alt=learn(Local(),'local_bce',p,epochs[1],.001,metric=False)
        with torch.no_grad():
            controls['local_bce']=torch.cat([alt(p[i],s[i])[1].sigmoid().mean(1) for i in allids.split(128)]).cpu().numpy()
        controls.to_csv(folder/'ablation_scores.csv',index=False,float_format='%.17g')
        evaluate(controls,['bce','style','metric','global','local_bce','vote']).to_csv(folder/'ablation.csv',index=False)
    print(stats.round(4).to_string(index=False),flush=True)
    return stats
if __name__=='__main__':fit(load_data())
