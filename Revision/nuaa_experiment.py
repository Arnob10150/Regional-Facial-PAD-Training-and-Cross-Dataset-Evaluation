"""Fresh frozen-feature PAD experiment on licensed NUAA archive. Split by subject IDs."""
from pathlib import Path
import os,tempfile,json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,roc_curve,confusion_matrix,balanced_accuracy_score
root=Path(__file__).resolve().parent
cache=Path(os.getenv('ARRAY_CACHE',Path(tempfile.gettempdir())/'ArrayPAD26'))
files=sorted((cache/'nuaa_features').glob('*.npz'))
assert len(files)==64
z={k:np.concatenate([np.load(f)[k] for f in files]) for k in ['full','local','meta']}
rows=[json.loads(x) for x in z['meta']]
part=np.array([r['part'] for r in rows]); y=np.array([r['label'] for r in rows]); sid=np.array([r['subject'] for r in rows])
assert len(rows)==12611 and len(set(sid[part=='train'])&set(sid[part=='test']))==9
# Preserve NUAA's supplied train/test boundary and reserve training IDs 8,9 for threshold selection.
tr=(part=='train')&(sid<=7)
va=(part=='train')&(sid>=8)
te=(part=='test')&(sid>=10)
assert set(sid[tr]).isdisjoint(sid[va]) and set(sid[tr]).isdisjoint(sid[te]) and set(sid[va]).isdisjoint(sid[te])
full=z['full'].astype('float32').mean((2,3))
local=z['local'].astype('float32').reshape(len(y),-1)
features={'Whole face':full,'Seven local regions':local,'Whole face + seven regions':np.c_[full,local]}
out=[]
for name,x in features.items():
    scaler=StandardScaler().fit(x[tr])
    a,b,c=[scaler.transform(x[m]) for m in (tr,va,te)]
    model=LogisticRegression(C=.1,class_weight='balanced',max_iter=400,solver='lbfgs').fit(a,y[tr])
    sv=model.decision_function(b);st=model.decision_function(c)
    f,t,thresholds=roc_curve(y[va],sv);threshold=thresholds[np.argmax(t-f)]
    tn,fp,fn,tp=confusion_matrix(y[te],st>=threshold).ravel()
    out.append([name,int(tr.sum()),int(va.sum()),int(te.sum()),int(len(set(sid[te]))),threshold,roc_auc_score(y[te],st),balanced_accuracy_score(y[te],st>=threshold),tn,fp,fn,tp])
df=pd.DataFrame(out,columns=['model','train_n','validation_n','test_n','unseen_subjects','threshold','auc','balanced_accuracy','TN','FP','FN','TP'])
df.to_csv(root/'nuaa_metrics.csv',index=False)
print('train subjects',sorted(set(sid[tr])),'validation subjects',sorted(set(sid[va])),'test subjects',sorted(set(sid[te])))
print(df.to_string(index=False))
