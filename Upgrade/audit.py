"""Independent audit of completed outputs. Recompute all task metrics from saved scores."""
from pathlib import Path
import json, re
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,balanced_accuracy_score,roc_curve
import nbformat,fitz
root=Path(__file__).resolve().parent
out=root/'results'

def check_metrics(scores,table):
    for row in table.itertuples():
        task=scores[scores.dataset==row.dataset]
        v=task[task.split=='val']
        f,t,c=roc_curve(v.label,v[row.model],drop_intermediate=False)
        index=np.argmax((t-f)[1:])+1
        assert abs(c[index]-row.cut)<1e-6,(row.model,'threshold')
        test=task[task.split=='test']
        s=test[row.model]
        y=test.label
        p=(s>=row.cut).astype(int)
        vals=[roc_auc_score(y,s),average_precision_score(y,s),balanced_accuracy_score(y,p),
              (y==p).mean(),p[y==1].mean(),1-p[y==0].mean()]
        saved=[row.auroc,row.ap,row.bacc,row.accuracy,row.sensitivity,row.specificity]
        assert np.allclose(vals,saved,atol=1e-6),(row.model,vals,saved)
    return len(table)

def validate_run():
    n=nbformat.read(root/'MultiDataset.ipynb',as_version=4)
    nbformat.validate(n)
    code=[c for c in n.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in code)
    outputs=[o for c in code for o in c.outputs]
    assert not any(o.output_type=='error' for o in outputs)
    plots=sum('image/png' in o.get('data',{}) for o in outputs)
    files=sorted((root/'figures').glob('*.pdf'))
    assert len(files)==plots==10
    for fn in files:
        with fitz.open(fn) as doc:
            assert len(doc)==1
            if fn.name[:2] not in ['06','07']:assert not doc[0].get_images(),fn
    part=pd.read_csv(out/'partition.csv')
    assert not part.sha.duplicated().any()
    assert part.groupby('group').split.nunique().max()==1
    ca=part[part.dataset=='CelebA']
    assert ca.groupby('identity').split.nunique().max()==1
    results=[]
    total=0
    for folder in [out,out/'2027',out/'2028']:
        scores=pd.read_csv(folder/'scores.csv')
        for key in ['label','group','dataset','split']:
            assert np.array_equal(scores[key],part[key])
        total+=check_metrics(scores,pd.read_csv(folder/'metrics.csv'))
        results.append(json.loads((folder/'audit.json').read_text()))
    total+=check_metrics(pd.read_csv(out/'ablation_scores.csv'),pd.read_csv(out/'ablation.csv'))
    boot=pd.read_csv(out/'bootstrap.csv').set_index(['dataset','model'])
    metrics=pd.read_csv(out/'metrics.csv').set_index(['dataset','model'])
    assert np.allclose(boot.bacc,metrics.loc[boot.index,'bacc'])
    report=dict(partition_images=len(part),partitions=part.groupby(['dataset','split']).size().unstack().to_dict(),
        unique_celeba_ids=ca.identity.nunique(),components=part.group.nunique(),
        cross_dataset_components=int((part.groupby('group').dataset.nunique()>1).sum()),
        component_overlap=0,source_rows_compared=any('Image digests and annotations matched' in o.get('text','') for o in outputs),exact_duplicates_retained=0,
        tested_metric_rows=total,checkpoint_replay=results,executed_code_cells=len(code),
        notebook_figures=plots)
    (root/'checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':validate_run()
