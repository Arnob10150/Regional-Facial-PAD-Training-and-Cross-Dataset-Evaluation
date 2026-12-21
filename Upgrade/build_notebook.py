from pathlib import Path
import os,sys,nbformat as nb
from nbclient import NotebookClient
os.chdir(Path(__file__).resolve().parent)
file=Path('MultiDataset.ipynb')
n=nb.v4.new_notebook(metadata={'kernelspec':dict(name='python313',display_name='Python 3.13',language='python')})
def md(s):n.cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):n.cells.append(nb.v4.new_code_cell(s.strip()))
def source(name):
    s=Path(name+'.py').read_text(encoding='utf8').split("if __name__==")[0].strip().replace("Path(__file__).resolve().parent","Path.cwd()")
    return '\n'.join(line for line in s.splitlines() if not line.startswith(('from network import','from protocol import')))
md("""# Regional makeup recognition · MT and CelebA
### An experiment with two annotation schemes

This notebook fits a full-face classifier, seven region-specific projections and six fusion heads. Every visual is drawn locally from the code and measured outputs. No existing publication figure, face tile or prior-run prediction enters the data pipeline.

**Targets** · MT marks cosmetic presence. CelebA marks the Heavy_Makeup attribute. Neither label establishes an attack or identity fraud. Results are evaluated separately.

**Inputs** · The full labelled MT archive distributed with the BeautyGAN dataset and two specified CelebA training shards, internally repartitioned. See README for data access and the local cache. When features have already been computed, the preprocessing cell verifies the cache and skips completed blocks. The MobileNetV2 trunk and SPIGA are frozen. All task-specific modules are refit when the training cell runs.""")
code("""import os,sys,json,hashlib,time
from pathlib import Path
import torch,numpy as np,pandas as pd,fitz
from IPython.display import display,Image,Markdown
from fetch import cache
from protocol import out
print('GPU',torch.cuda.get_device_name(0))
print('PyTorch',torch.__version__)
print('Data cache',cache)
print('Results',out)
assert torch.cuda.is_available()
""")
md("""## 1 · Data provenance and fixed feature extraction
Each archive is verified before use. The two CelebA shards contain aligned portraits, identity codes and binary annotations. Only the images in the two MT label directories are used. The seven regions are sampled in memory using landmark-derived coordinates. No face collage is used or saved.""")
code("""from datasets_local import validate
manifest=validate()
display(pd.DataFrame(manifest))""")
code(source('prepare'))
code("""process(['0','1','MT'])
from provenance import compare_inputs
compare_inputs()
print('Feature blocks',len(list(parts.glob('*.npz'))))""")
md("""## 2 · Split components before model fitting
Exact file duplicates are dropped. Images linked by a supplied identity or a perceptual hash distance of at most five are assigned together. The first two of seven group partitions serve as test and validation. The other five form the training set. MT lacks a verified identity field.""")
code(source('protocol'))
code("""data=load_data()
d=data[0]
display(pd.crosstab([d.dataset,d.split],d.label))
print('Components crossing partitions',int((d.groupby('group').split.nunique()>1).sum()))
print('Retained input count',len(d))""")
md("""## 3 · Global network, region-specific projections and fusion
The global projection learns 160 response channels. A class-conditioned view is assembled from training statistics. The covariance penalty and hard-negative triplet term supplement the two classification losses. The same gradient coefficients used by Grad-CAM are computed directly from the linear head. Independent region projections feed the 112-dimensional fusion classifier.""")
code(source('network'))
md("""## 4 · GPU training and validation
The global head trains for 30 epochs, local projections for 20, and each fusion head for ten. Validation loss chooses the checkpoint. Each fusion control starts from matched parameters and batch order. The top-half versus unweighted comparison is primary. The other controls probe sensitivity. Thresholds are chosen only on validation scores.""")
code(source('train'))
code("""metrics=fit(data,epochs=(30,20,10),seed=2026)
display(metrics.round(4))
assert len(metrics)==16
""")
md("""## 5 · Checkpoint replay and analytical gradient check
Every saved classifier is reloaded. Replayed predictions are compared with stored test values. The map is checked against automatic differentiation. The knockout analysis recomputes the prediction with each weighted feature block set to zero. This measures dependence of the fitted fusion head on that block.""")
code(source('verify'))
code("""audit=verify(data)
display(pd.read_csv(out/'removal.csv').round(4))
""")
md("""## 6 · Sensitivity to training randomness
Keep the partition and the pretrained features fixed. Repeat the complete training schedule twice, with new initialization, mini-batch order and style draws. The first run remains the primary analysis irrespective of these outcomes.""")
code("""runs=[metrics.assign(seed=2026)]
for seed in [2027,2028]:
    directory=out/str(seed)
    secondary=fit(data,folder=directory,epochs=(30,20,10),seed=seed)
    verify(data,folder=directory)
    runs.append(secondary.assign(seed=seed))
repeats=pd.concat(runs,ignore_index=True)
repeats.to_csv(out/'seeds.csv',index=False)
display(repeats.pivot(index=['dataset','model'],columns='seed',values='bacc').round(4))
del data
import gc
gc.collect()
torch.cuda.empty_cache()""")
md("""## 7 · Uncertainty and generated figures
Use 2,000 paired cluster resamples at fixed validation thresholds. Class response fields are averaged over held-out samples. White lines in map panels are averages of the new landmark coordinates. The t-SNE panels are separate fits with a fixed random seed and a common ordering of examples within task. Every line, marker, heatmap and architecture component is generated by the code.""")
code("""import analysis,architecture,visuals,inspect
for module in [analysis,architecture,visuals]:
    display(Markdown('#### '+module.__name__))
    display(Markdown('~~~python\\n'+inspect.getsource(module)+'\\n~~~'))
visuals.make()""")
code("""for name in ['splits','metrics','ablation','bootstrap','errors','subgroups','attribute_control','regional_means']:
    display(Markdown('#### '+name.replace('_',' ').title()))
    display(pd.read_csv(out/(name+'.csv')).round(4))""")
code("""figures=sorted(Path('figures').glob('*.pdf'))
assert len(figures)==10
for file in figures:
    display(Markdown('### Figure '+str(int(file.stem[:2]))+' · '+file.stem[3:].replace('_',' ').title()))
    with fitz.open(file) as doc:
        p=doc[0]
        pix=p.get_pixmap(matrix=fitz.Matrix(1600/p.rect.width,1600/p.rect.width))
        display(Image(data=pix.tobytes('png'),width=1050))""")
md("""## Interpretation
Read the two task rows separately. The connected-component split reduces reuse of known identities and visually similar images. It cannot verify identity independence for MT. All trainable projections are learned from frozen ImageNet features. The study does not test unseen attacks, new sensors or liveness. A negative difference in the paired comparison indicates that the comparator performed better than the primary rule.""")
def execute(book,path,indices=None):
    if sys.platform=='win32':
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    client=NotebookClient(book,kernel_name=os.getenv('ARRAY_KERNEL','python313'),timeout=7200)
    with client.setup_kernel():
        for i,c in enumerate(book.cells):
            if indices is not None and i not in indices:continue
            print('cell',i,flush=True)
            try:client.execute_cell(c,i)
            finally:nb.write(book,path)
if __name__=='__main__':
    if 'resume' in sys.argv:
        start=int(sys.argv[-1])
        n=nb.read(file,4)
        execute(n,file,[1]+list(range(start,len(n.cells))))
    else:
        nb.write(n,file)
        if 'run' in sys.argv:execute(n,file)
