"""NUAA print-attack experiment. Use a locally authorized cropped archive."""
from pathlib import Path
import os,sys,zipfile,hashlib,copy,json,tempfile
import numpy as np,pandas as pd,torch
from sklearn.metrics import roc_auc_score,roc_curve,confusion_matrix
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'Upgrade'))
from prepare import encode,load_models,filehash
from network import Face,Local,Fusion,weights
base=Path(os.getenv('ARRAY_CACHE',Path(tempfile.gettempdir())/'ArrayPAD26'))
data=base/'nuaa.zip'
out=base/'nuaa_features'
def extract():
    assert filehash(data)=='14b3427be17582abfb5131c178428d5fe5e9a7617e18967a7fa76abead2b3522'
    out.mkdir(exist_ok=True)
    models=None
    with zipfile.ZipFile(data) as ar:
        names=sorted(ar.namelist())
        for start in range(0,len(names),200):
            path=out/f'{start:05}.npz'
            if path.exists():continue
            if models is None:models=load_models()
            pairs=[]
            for f in names[start:start+200]:
                split,label,name=f.split('/')
                group=int(name.split('_')[0])
                assert label in ['live','spoof']
                pairs.append((ar.read(f),dict(file=f,part=split,label=int(label=='spoof'),subject=group)))
            result=encode(pairs,models)
            assert np.isfinite(result['full']).all() and np.isfinite(result['local']).all()
            temp=out/'writing.tmp'
            with temp.open('wb') as h:np.savez(h,**result)
            temp.replace(path)
            if start%1000==0: print(start,flush=True)
if __name__=='__main__':extract()
