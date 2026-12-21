from pathlib import Path
import os,nbformat as nb
from nbclient import NotebookClient
os.chdir(Path(__file__).resolve().parent)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='3'
book=nb.v4.new_notebook(metadata={'kernelspec':dict(name='python313',language='python',display_name='Python 3.13')})
def md(txt):book.cells.append(nb.v4.new_markdown_cell(txt))
def code(txt):book.cells.append(nb.v4.new_code_cell(txt))
def src(name):return Path(name+'.py').read_text(encoding='utf8').split("if __name__")[0].replace("Path(__file__).resolve().parent","Path.cwd()")
md("""# Disguise makeup presentation attack detection
### Original benchmark analysis and a separate dataset control

The PAD results are aggregate measurements from the supplied Access study. The original 1,572 source images and SiW-Mv2 protocol files are absent. No PDF photograph enters the pipeline. MT and CelebA serve as appearance controls only. Run the sibling Upgrade notebook first to rebuild the auxiliary scores, representations and metadata on a new computer.""")
code("""from pathlib import Path
import os,torch,json,fitz,runpy
import pandas as pd
from IPython.display import Image as InlineImage,display,Markdown
from PIL import Image
def panel(path):
    with fitz.open(path) as doc:
        page=doc[0]
        display(InlineImage(data=page.get_pixmap(matrix=fitz.Matrix(1650/page.rect.width,1650/page.rect.width)).tobytes('png'),width=980))
print(torch.cuda.get_device_name(0))""")
md("## 1. Recalculate the original fold summaries and draw the PAD figures")
code(src('figures'))
md("## 2. Train six geometry classifiers on the auxiliary training split\nThe outcome is dataset membership. Inputs are rectangle geometry alone. The test set stays fixed.")
code(src('diagnostics'))
md("### Five landmarks and the Heavy_Makeup attribute across the full CelebA partition")
code(src('population')+'\npopulation()')
md("## 3. Draw the architecture and regenerate the photo panels from verified records")
code(src('diagram')+'\nbuild()')
code("""import shutil
exe=shutil.which('drawio') or os.path.expandvars(r'%LOCALAPPDATA%\\Programs\\draw.io\\draw.io.exe')
if os.getenv('REEXPORT_DRAWIO')=='1' and Path(exe).is_file():
    opts={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
    subprocess.run([exe,'--export','--format','pdf','--crop','--border','3','--output','figures/architecture.pdf','Architecture.drawio'],check=True,timeout=240,**opts)
else:
    print('Using supplied draw.io export. Export Architecture.drawio after edits.')
assert Path('figures/architecture.pdf').is_file()""")
code(src('plates')+'\ndraw()')
code(src('tradeoff'))
md("## 4. Article and supplementary figures")
code("""for name,title in [('01_pairs','1 · Within-identity annotation changes'),('architecture','2 · Regional detection architecture'),('risk','3 · Decision costs and fold variability'),('rank','4 · Material-specific rankings'),('05_embedding','5 · Auxiliary embeddings'),('06_groups','6 · Groups and examples'),('07_outcomes','7 · Classification outcomes'),('alignment','8 · Source information after normalization'),('03_grid','S1 · MT makeup'),('04_grid','S2 · MT non-makeup'),('06_maps','S3 · Appearance responses'),('07_errors','S4 · Auxiliary misclassifications')]:
    display(Markdown('### '+title))
    panel('figures/'+name+'.pdf')""")
md("## 5. Fresh NUAA print-attack evaluation")
code("""from fetch_nuaa import fetch
from print_pad import extract
fetch()
extract()
runpy.run_path('nuaa_experiment.py',run_name='__main__')""")
md("""## 6. Reconstructed PAD training
The next cells define the full-face and seven independent MobileNetV2 encoders, style bank, whitening, triplet losses, spatial weights and fusion. The forward check uses two unlabelled MT inputs to verify tensor dimensions. It cannot measure PAD. The training call uses a dedicated attack-labelled manifest only.""")
for name in ['model','inputs','train']:code(src(name))
code("""weights=Path('../work/mobilenet_v2-7ebf99e0.pth')
check=Detector(str(weights)).cuda().eval()
batch=[]
for i in mt.index[:2]:
    im=read(i,'shape check').resize((256,256))
    batch.append(sample(im,boxes[i].tolist(),0)[:3])
x,p,b=[torch.stack(t) for t in zip(*batch)]
with torch.no_grad():
    shape=check(x.cuda(),p.cuda(),b).shape
assert shape==(2,2)
print('PAD model forward check',shape,'parameters',sum(v.numel() for v in check.parameters()))
del check
torch.cuda.empty_cache()""")
code("""manifest=Path(os.environ.get('PAD_MANIFEST','data/portraits.json'))
if manifest.exists():
    rows=json.loads(manifest.read_text(encoding='utf8'))
    assert len(rows)==1572 and sum(r['label'] for r in rows)==853
    assert len(set(r['fold'] for r in rows))==5
    assert all(str(r['group']).strip() and len(r['boxes'])==7 for r in rows)
    root_data=manifest.resolve().parent
    hashes=[hashlib.sha256((root_data/r['file']).read_bytes()).hexdigest() for r in rows]
    assert len(set(hashes))==len(rows)
    history,metrics_table,predictions=experiment(rows,root_data,Path('new_pad_results'),weights,'cuda',epochs=(30,20,10),batch=10)
    display(metrics_table)
else:
    print('Original PAD training unavailable. No authorized 1,572-image manifest was found. No substitute labels were used.')""")
file=Path('RegionalPAD.ipynb')
nb.write(book,file)
client=NotebookClient(book,kernel_name=os.environ.get('ARRAY_KERNEL','python313'),timeout=86400)
with client.setup_kernel():
    for i,c in enumerate(book.cells):
        print(i,flush=True)
        try:client.execute_cell(c,i)
        finally:nb.write(book,file)
