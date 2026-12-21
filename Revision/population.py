"""Full CelebA landmark control. No pixels or attack labels."""
from full_data import base,files,get
import pandas as pd,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix
def population():
    for item in files:get(item)
    def load(n,**kw):return pd.read_csv(base/files[n][2],sep=r'\s+',index_col=0,**kw)
    a=load(0,skiprows=1)
    ids=load(1,header=None)
    geo=load(2,skiprows=1)
    parts=load(3,header=None)
    assert len(a)==202599 and a.index.is_unique and all(a.index.equals(t.index) for t in (ids,geo,parts))
    x=geo.to_numpy(float).reshape(-1,5,2)
    eyes=x[:,1]-x[:,0]
    good=np.linalg.norm(eyes,axis=1)>0
    z=x[good,:,0]+1j*x[good,:,1]
    z=(z[:,2:]-z[:,0:1])/(z[:,1:2]-z[:,0:1])
    y=(a.Heavy_Makeup.to_numpy()[good]>0).astype(int)
    subject=ids.values.ravel()[good]
    tr,va,te=[parts.values.ravel()[good]==k for k in range(3)]
    print('excluded',sum(~good),'split sizes',[int(sum(g)) for g in [tr,va,te]])
    assert sum(len(set(subject[g])) for g in [tr,va,te])==len(set(subject))
    mixed=[ix for ix in pd.Series(subject[te]).groupby(subject[te]).indices.values() if np.ptp(y[te][ix])]
    print('test identities',len(set(subject[te])),'mixed',len(mixed))
    rows=[]
    for desc,b in [('Frame',x[good].reshape(sum(good),10)),('Eye aligned',np.c_[z.real,z.imag])]:
        model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000)).fit(b[tr],y[tr])
        s=model.decision_function(b)
        f,t,h=roc_curve(y[va],s[va])
        threshold=h[np.argmax(t-f)]
        tn,fp,fn,tp=confusion_matrix(y[te],s[te]>=threshold).ravel()
        paired=np.mean([roc_auc_score(y[te][ix],s[te][ix]) for ix in mixed])
        rows.append([desc,threshold,tn,fp,fn,tp,(tp/(tp+fn)+tn/(tn+fp))/2,roc_auc_score(y[te],s[te]),paired])
    out=pd.DataFrame(rows,columns='features threshold TN FP FN TP BA AUC within'.split())
    print(out.to_string(index=False))
    out.to_csv('full_metrics.csv',index=False)
if __name__=='__main__':population()
