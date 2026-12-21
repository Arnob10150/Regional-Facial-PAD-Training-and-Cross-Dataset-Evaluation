from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,roc_curve
from scipy.stats import rankdata
out=Path(__file__).resolve().parent/'results'
names={'global':'Full face','vote':'Mean probability','equal':'Unweighted','mean':'Mean gate','rotated':'Rotated gates','top40':'Top 40%','top50':'Top 50%','top60':'Top 60%'}
tasks=['MT','CelebA']
regions=['Forehead','Left eye','Right eye','Left cheek','Nose','Right cheek','Mouth and chin']
def bootstrap(score,metrics,n=2000):
    # Reuse sampled component counts for all models on the same portraits.
    rng=np.random.default_rng(6002)
    result=[]
    for src in tasks:
        g=score[(score.split=='test')&(score.dataset==src)]
        codes,ids=pd.factorize(g.group)
        cuts=metrics[metrics.dataset==src].set_index('model').cut
        y=g.label.values
        k=len(ids)
        pred=np.array([(g[name].values>=cuts[name]) for name in names])
        def count(mask):
            return np.bincount(codes,weights=mask.astype(float),minlength=k)
        stat=np.stack([count(y==0),count(y==1)]+[count((p==label)&(y==label)) for p in pred for label in (0,1)])
        point=stat.sum(1)
        point=(point[2::2]/point[0]+point[3::2]/point[1])/2
        blocks=[]
        for _ in range(n//100):
            reps=rng.multinomial(k,np.full(k,1/k),size=100)
            counts=stat@reps.T
            with np.errstate(invalid='ignore'):
                blocks.append((counts[2::2]/counts[0]+counts[3::2]/counts[1])/2)
        values=np.concatenate(blocks,axis=1)
        ref=list(names).index('top50')
        for i,model in enumerate(names):
            lo,hi=np.nanpercentile(values[ref]-values[i],[2.5,97.5])
            lb,ub=np.nanpercentile(values[i],[2.5,97.5])
            result.append([src,model,k,point[i],lb,ub,point[ref]-point[i],lo,hi])
    df=pd.DataFrame(result,columns=['dataset','model','groups','bacc','lower','upper','diff','lo','hi'])
    df.to_csv(out/'bootstrap.csv',index=False)
    return df
def run():
    scores=pd.read_csv(out/'scores.csv')
    metrics=pd.read_csv(out/'metrics.csv')
    boot=bootstrap(scores,metrics)
    maps=np.load(out/'maps.npz')
    cut=metrics[metrics.model=='top50'].set_index('dataset').cut
    scores['pred']=(scores.top50>=scores.dataset.map(cut)).astype(int)
    scores['correct']=scores.pred==scores.label
    scores['case']=np.select([(scores.label==y)&(scores.pred==p) for y,p in [(0,0),(0,1),(1,0),(1,1)]],['TN','FP','FN','TP'],default='?')
    for i,r in enumerate(regions):scores[r]=maps['weight'][:,i]
    test=scores[scores.split=='test']
    # Exploratory shortcut diagnostic. Fit the two conditional frequencies on training only.
    c=scores[scores.dataset=='CelebA']
    v=c[c.split=='test']
    freq=c[c.split=='train'].groupby('male').label.mean()
    base=v.male.map(freq).values
    pd.DataFrame([dict(auc=roc_auc_score(v.label,base),ba=balanced_accuracy_score(v.label,base>=.5),
                       p0=freq[0],p1=freq[1])]).to_csv(out/'attribute_control.csv',index=False)
    test.groupby(['dataset','case']).size().unstack(fill_value=0).to_csv(out/'errors.csv')
    test.groupby(['dataset','label'])[regions].mean().to_csv(out/'regional_means.csv')
    scores.groupby(['dataset','split']).agg(images=('group','size'),groups=('group','nunique'),positive=('label','sum')).to_csv(out/'splits.csv')
    groups=[]
    for src in tasks:
        g=test[test.dataset==src]
        for label,part in [('All',g)]+([] if src=='MT' else [(f'Male={i}',g[g.male==i]) for i in (0,1)]):
            y=part.label.values
            p=part.top50.values
            pred=part.pred.values
            groups.append([src,label,len(y),sum(y),roc_auc_score(y,p) if len(set(y))==2 else np.nan,
                           pred[y==1].mean() if sum(y) else np.nan,1-pred[y==0].mean() if sum(1-y) else np.nan,
                           ((p-y)**2).mean(),sum(part.correct)])
    pd.DataFrame(groups,columns=['dataset','subset','n','positive','auroc','tpr','tnr','brier','correct']).to_csv(out/'subgroups.csv',index=False)
    print(boot.round(4).to_string(index=False))
    print(pd.read_csv(out/'subgroups.csv').round(4).to_string(index=False))
    print(pd.read_csv(out/'splits.csv').to_string(index=False))
    return scores,metrics,boot
if __name__=='__main__':run()
