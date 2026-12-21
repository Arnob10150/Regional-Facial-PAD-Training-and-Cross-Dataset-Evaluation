"""Read the complete source records and plot data using their original row keys."""
import os,io,hashlib,tempfile
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

root=Path.cwd()
dst=root/'figures'
dst.mkdir(exist_ok=True)
cache=Path(os.environ.get('ARRAY_CACHE',Path(tempfile.gettempdir())/'ArrayPAD26'))
prior=root.parent/'Upgrade'/'results'
d=pd.read_csv(prior/'partition.csv')
scores=pd.read_csv(prior/'scores.csv')
assert (d[['label','group','split','dataset']]==scores[['label','group','split','dataset']]).all().all()
d['score']=scores.top50
m=pd.read_csv(prior/'metrics.csv')
cut=m[m.model=='top50'].set_index('dataset').cut
d['pred']=(d.score>=d.dataset.map(cut)).astype(int)
test=d[d.split=='test']
mt=test[test.dataset=='MT']
ca=test[test.dataset=='CelebA']
with np.load(prior/'maps.npz') as f:
    heat=f['heat'];boxes=f['boxes'];pts=f['landmarks'];patch=f['patch'];face=f['face'];w=f['weight']
assert len(heat)==len(d)
boxes=boxes.astype('int64')
pts=pts.astype('float64')
assert np.isfinite(pts).all()
navy='#183a59';orange='#bd5029';green='#137568'
mpl.rcParams.update({'text.color':navy,'axes.labelcolor':navy,'axes.titlecolor':navy,'pdf.fonttype':42,'font.size':11})
records=[]
def read(i,figure):
    row=d.loc[i]
    if row.dataset=='MT':
        blob=(cache/'MTinput'/'all'/'images'/row.ref).read_bytes()
    else:
        shard,group,k=map(int,row.ref.split('/'))
        pf=pq.ParquetFile(cache/f'full{shard}.parquet')
        blob=pf.read_row_group(group,columns=['image'])['image'][k].as_py()['bytes']
    assert hashlib.sha256(blob).hexdigest()==row.sha
    records.append([figure,i,row.dataset,row.ref,row.sha,row.label,row.pred,row.score])
    return Image.open(io.BytesIO(blob)).convert('RGB')
def clean(a):
    a.set(xticks=[],yticks=[])
    for s in a.spines.values():s.set_visible(False)
def save(fig,key):
    fig.savefig(dst/(key+'.pdf'),bbox_inches='tight',pad_inches=.04,dpi=310)
    plt.close(fig)
def draw():
    rng=np.random.default_rng(408)
    pairs=ca.groupby('identity').label.nunique()
    ids=rng.choice(pairs[pairs==2].index,5,replace=False)
    f,axs=plt.subplots(2,5,figsize=(9,4.65),layout='constrained')
    for j,k in enumerate(ids):
        for y in (0,1):
            a=axs[y,j];i=ca[(ca.identity==k)&(ca.label==y)].index[0]
            a.imshow(read(i,1));clean(a)
            if j==0:a.set_ylabel(['Absent','Present'][y],weight='bold')
            if not y:a.set_title('Pair '+str(j+1),weight='bold')
    f.suptitle('CelebA    /    Heavy makeup annotation',weight='bold')
    save(f,'01_pairs')
    selected={}
    for label,name,idx in [(1,'Makeup',3),(0,'No makeup',4)]:
        group=mt[mt.label==label].drop_duplicates('group')
        group=group[group.width==group.height]
        if len(group)<25:group=mt[mt.label==label].drop_duplicates('group')
        pick=rng.choice(group.index,25,replace=False);selected[label]=pick
        f,axs=plt.subplots(5,5,figsize=(8,8.4))
        f.subplots_adjust(wspace=.025,hspace=.025,left=.01,right=.99,bottom=.01,top=.943)
        for a,i in zip(axs.flat,pick):
            a.imshow(read(i,'S'+str(idx-2)));clean(a)
        f.text(.015,.965,'MT    /    '+name,fontsize=17,weight='bold')
        f.text(.985,.965,'25 HELD-OUT PORTRAITS',ha='right',color=green,fontsize=10)
        save(f,f'0{idx}_grid')
    read(selected[1][0],2)
    f,axs=plt.subplots(2,3,figsize=(11,5.5),layout='constrained')
    for r,sub in enumerate([mt,ca]):
        ix=sub.sample(frac=1,random_state=721).index.to_numpy()[:1200]
        z=patch[ix].astype('float32')
        for j,v in enumerate([face[ix].astype('float32'),z.reshape(len(ix),-1),(z*w[ix,:,None]).reshape(len(ix),-1)]):
            emb=TSNE(random_state=12,perplexity=30,init='pca',learning_rate='auto',max_iter=750,n_jobs=2).fit_transform(PCA(n_components=32,random_state=12).fit_transform(normalize(v)))
            a=axs[r,j];a.scatter(*emb.T,s=7,c=np.array([navy,orange])[d.label.iloc[ix]],alpha=.66,linewidths=0);clean(a)
            if not r:a.set_title(['Global','Seven regions','Weighted regions'][j],weight='bold')
            if j==0:a.set_ylabel(['MT','CelebA'][r],weight='bold')
    from matplotlib.lines import Line2D
    f.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label='Label '+str(k)) for k,c in enumerate([navy,orange])],loc='outside lower center',ncols=2,frameon=False)
    save(f,'05_embedding')
    used=set()
    for num,name in [(6,'06_groups'),(7,'07_outcomes')]:
        f=plt.figure(figsize=(14,7.6))
        grid=f.add_gridspec(2,4,wspace=.10,hspace=.29,left=.047,right=.995,bottom=.11,top=.94)
        for r,sub in enumerate([mt,ca]):
            if num==6:
                groups=[(f'{t} {y}',sub[sub[c]==y]) for c,t in [('label','Label'),('pred','Predicted')] for y in (0,1)]
            else:
                groups=[(t,sub[(sub.label==j//2)&(sub.pred==j%2)]) for j,t in enumerate(['True negative','False positive','False negative','True positive'])]
            for j,(title,g) in enumerate(groups):
                avg=heat[g.index].mean(0)
                ix=g.index[~g.index.isin(used)]
                i=ix[np.argmin(((heat[ix]-avg)**2).mean((1,2)))]
                used.add(i)
                im=read(i,num)
                inner=grid[r,j].subgridspec(1,2,wspace=.025)
                a,b=[f.add_subplot(inner[0,k]) for k in range(2)]
                clean(a);clean(b)
                pic=a.imshow(avg,cmap='inferno',vmin=0,vmax=1,extent=(0,256,256,0),interpolation='bilinear')
                points=pts[g.index].mean(0)
                for l,h in [(0,33),(33,42),(42,51),(51,55),(55,60),(60,68),(68,76),(76,88),(88,96)]:
                    v=points[l:h]
                    if l in (60,68,76,88):v=np.vstack([v,v[:1]])
                    a.plot(*v.T,c='white',lw=.8,alpha=.87)
                a.set(xlim=(0,256),ylim=(256,0))
                b.imshow(im,extent=(0,im.width,im.height,0))
                b.imshow(heat[i],extent=(0,im.width,im.height,0),vmin=0,vmax=1,cmap='inferno',alpha=.46,interpolation='bilinear')
                if j==0:a.set_ylabel(['MT','CelebA'][r],weight='bold',fontsize=15)
                pos=grid[r,j].get_position(f)
                f.text((pos.x0+pos.x1)/2,pos.y1-.012,title+'  ·  '+str(len(g)),ha='center',weight='bold',fontsize=14)
                for k,t in enumerate(['Group mean','Example']):
                    f.text(pos.x0+pos.width*(.25+.5*k),pos.y0+.003,t,ha='center',fontsize=12,color=green)
        f.colorbar(pic,cax=f.add_axes([.29,.062,.46,.024]),orientation='horizontal',label='Normalized full-face response')
        save(f,name)
    f,axs=plt.subplots(2,8,figsize=(14,4.6),layout='constrained',gridspec_kw={'width_ratios':[1,1,1,.84,1,1,1,.84]})
    for r,sub in enumerate([mt,ca]):
        for label in [0,1]:
            i=rng.choice(sub[(sub.label==label)&(sub.pred==label)].index)
            im=read(i,'S3')
            for j in range(4):
                a=axs[r,4*label+j];clean(a)
                if j<3:a.imshow(im)
                if j==1:
                    a.scatter(pts[i,:,0]*im.width/256,pts[i,:,1]*im.height/256,s=3,c='#39ffda',linewidths=.15,edgecolors='k')
                    for l,t,b,h in boxes[i]:
                        a.add_patch(Rectangle((l*im.width/256,t*im.height/256),(b-l)*im.width/256,(h-t)*im.height/256,fc='none',ec='#ffe15a',lw=1))
                if j==2:a.imshow(heat[i],cmap='turbo',alpha=.54,extent=(0,im.width,im.height,0),vmin=0,vmax=1,interpolation='bilinear')
                if j==3:
                    a.barh(range(7),w[i],color=green,height=.72)
                    a.set(xlim=(0,1),ylim=(6.6,-.6))
                    for t,v in enumerate(w[i]):a.text(.02,t,f'{t+1}   {v:.2f}',va='center',fontsize=9,color=navy,bbox=dict(fc='white',ec='none',alpha=.78,pad=.2))
                if not r:a.set_title([f'Label {label}','Geometry','Response','Weights'][j],weight='bold',fontsize=12)
                if j==0 and not label:a.set_ylabel(['MT','CelebA'][r],weight='bold')
    save(f,'06_maps')
    f,axs=plt.subplots(2,6,figsize=(11,4.9),layout='constrained')
    for r,sub in enumerate([mt,ca]):
        for y in [0,1]:
            for j,i in enumerate(rng.choice(sub[(sub.label==y)&(sub.pred!=y)].index,3,replace=False)):
                a=axs[r,j+3*y];clean(a);a.imshow(read(i,'S4'));a.set_xlabel(f'Score  {d.score[i]:.3f}')
                if not r:a.set_title(['False positive','False negative'][y],color=[orange,navy][y],weight='bold',fontsize=11)
                if not j+y:a.set_ylabel(['MT','CelebA'][r],weight='bold')
    save(f,'07_errors')
    log=pd.DataFrame(records,columns=['figure','index','source','record','sha256','label','prediction','score'])
    log.to_csv('image_audit.csv',index=False)
    print(log.groupby('figure').size(),log.sha256.nunique(),'distinct verified files')
if __name__=='__main__':draw()
