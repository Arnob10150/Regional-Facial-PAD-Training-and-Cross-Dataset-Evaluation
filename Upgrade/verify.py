"""Independent checks of stored weights, response maps, scores and group allocation."""
from protocol import out
from network import Face,Local,Fusion,weights
from analysis import names,tasks,regions
import json,numpy as np,pandas as pd,torch
from sklearn.metrics import balanced_accuracy_score

def restore(module,name,device,folder=out):
    pack=torch.load(folder/f'{name}.pt',weights_only=True,map_location=device)
    module.load_state_dict(pack['state'])
    return module.eval().to(device)

def verify(data,folder=out):
    d,x,p,boxes,points,y,s=data
    device=x.device
    face=restore(Face(),'global',device,folder)
    patch=restore(Local(),'patch',device,folder)
    fusers={k:restore(Fusion(),k,device,folder) for k in names if k not in ['global','vote']}
    scores=pd.read_csv(folder/'scores.csv')
    assert list(scores.dataset)==list(d.dataset)
    assert not d.sha.duplicated().any()
    assert d.groupby('group').split.nunique().max()==1
    subset=d[d.identity>=0]
    assert subset.groupby('identity').split.nunique().max()==1
    assert d.groupby(['split','dataset']).label.nunique().min()==2
    tests=np.where(d.split=='test')[0]
    test=torch.tensor(tests,device=device)
    # Compare the analytical score gradient to autograd on both tasks.
    ix=torch.cat([test[s[test]==i][:12] for i in [0,1]])
    z=face.feature(x[ix]).detach().requires_grad_(True)
    a=face.score(z,s[ix])[1]
    grad=torch.autograd.grad(a.abs().sum(),z)[0]
    ref=(grad.mean(2,keepdim=True)*z).sum(1).relu()
    ref=ref-ref.amin(1,keepdim=True)
    ref=ref/ref.amax(1,keepdim=True).clamp_min(1e-10)
    with torch.no_grad():
        _,h,_=face.response(x[ix],s[ix])
        diff=float((ref-h.flatten(1)).abs().max())
        assert diff<.003,diff
        replay=[]
        ablate=[]
        for ids in test.split(128):
            a,h,_=face.response(x[ids],s[ids])
            w=weights(h,boxes[ids])
            e,logit=patch(p[ids],s[ids])
            pred=[a.sigmoid(),logit.sigmoid().mean(1)]
            gates=dict(equal=torch.ones_like(w[:,1]),mean=w[:,1].mean(1,keepdim=True),rotated=w[:,1].roll(1,1),top40=w[:,0],top50=w[:,1],top60=w[:,2])
            for key,model in fusers.items():
                v=(e*gates[key].unsqueeze(2)).flatten(1)
                pred.append(model(v,s[ids]).sigmoid())
            replay.append(torch.stack(pred,1).cpu())
            altered=[]
            for j in range(7):
                v=e*w[:,1,:,None]
                v[:,j]=0
                altered.append(fusers['top50'](v.flatten(1),s[ids]).sigmoid())
            ablate.append(torch.stack(altered,1).cpu())
    restored=torch.cat(replay).numpy()
    original=scores[list(names)].values[tests]
    err=float(abs(original-restored).max())
    assert err<.003,err
    print('Maximum absolute map discrepancy',diff)
    print('Maximum probability discrepancy over all models',err)
    print('Test images replayed',len(test))
    altered=torch.cat(ablate).numpy()
    m=pd.read_csv(folder/'metrics.csv')
    removal=[]
    for task in tasks:
        idx=np.where(d.dataset.values[tests]==task)[0]
        target=d.label.values[tests[idx]]
        row=m[(m.model=='top50')&(m.dataset==task)].iloc[0]
        for j,name in enumerate(regions):
            acc=balanced_accuracy_score(target,altered[idx,j]>=row.cut)
            shift=np.mean(abs(scores.top50.values[tests[idx]]-altered[idx,j]))
            removal.append([task,name,100*(row.bacc-acc),shift])
    pd.DataFrame(removal,columns=['dataset','region','ba_drop','mean_shift']).to_csv(folder/'removal.csv',index=False)
    result=dict(max_map_error=diff,max_replay_error=err,replay_n=len(test),models=len(names))
    if folder==out:
        controls=pd.read_csv(folder/'ablation_scores.csv')
        with torch.no_grad():
            for key in ['bce','style','metric','local_bce']:
                model=restore(Local() if key=='local_bce' else Face(),key,device,folder)
                vals=[]
                for ids in test.split(128):
                    score=model(p[ids],s[ids])[1].sigmoid().mean(1) if key=='local_bce' else model(x[ids],s[ids]).sigmoid()
                    vals.append(score.cpu())
                gap=float(abs(torch.cat(vals).numpy()-controls[key].values[tests]).max())
                assert gap<.003,gap
                result['max_replay_error']=max(result['max_replay_error'],gap)
                result['models']+=1
    (folder/'audit.json').write_text(json.dumps(result,indent=2))
    return result
