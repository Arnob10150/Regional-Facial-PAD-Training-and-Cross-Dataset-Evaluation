"""Ten manuscript figures, all drawn from code and experiment arrays."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve,precision_recall_curve
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from analysis import out,tasks,regions,names,run
from architecture import render,FOLDER
teal='#08756b';navy='#183a59';amber='#c95b30';plum='#84518a'
palette=[navy,amber,teal,plum]
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'text.color':navy,
    'axes.labelcolor':navy,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':9,
    'axes.edgecolor':'#94a4ae','axes.labelsize':10,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.titlesize':11})
def save(name):
    plt.savefig(FOLDER/(name+'.pdf'),pad_inches=.09,bbox_inches='tight')
    plt.close()
def grid(a,axis='y'):
    a.set_axisbelow(True)
    a.grid(axis=axis,lw=.55,alpha=.35)
def make():
    render()
    df,m,b=run()
    maps=np.load(out/'maps.npz')
    test=df[df.split=='test']
    fig,ax=plt.subplots(1,2,figsize=(10.4,2.8),layout='constrained')
    for i,(a,src) in enumerate(zip(ax,tasks)):
        d=df[df.dataset==src]
        for j,part in enumerate(['train','val','test']):
            g=d[d.split==part]
            frac=100*g.label.mean()
            a.barh(j,100-frac,color=navy,height=.65)
            a.barh(j,frac,left=100-frac,color=teal,height=.65)
            for x,n in [((100-frac)/2,sum(g.label==0)),(100-frac/2,sum(g.label==1))]:
                a.text(x,j,f'{n:,}',color='white',weight='bold',va='center',ha='center')
        a.set(yticks=range(3),yticklabels=['Training','Validation','Test'],xlim=(0,100),xlabel='Share of split (%)',title=src+['   /   Makeup presence','   /   Heavy makeup'][i])
        a.invert_yaxis()
    save('01_data')
    hist=pd.read_csv(out/'curves.csv')
    fig,axs=plt.subplots(1,3,figsize=(10.5,2.8),layout='constrained')
    for i,(a,cols) in enumerate(zip(axs,[['global'],['patch'],['equal','top50','mean','rotated']])):
        for j,k in enumerate(cols):
            g=hist[hist.model==k]
            a.plot(g.epoch,g.validation,lw=1.9,label=names.get(k,k),c=palette[j])
            low=g.loc[g.validation.idxmin()]
            a.scatter(low.epoch,low.validation,s=22,color=palette[j],zorder=3)
        a.set(xlabel='Epoch',title=['A   Full face','B   Seven regions','C   Fusion rules'][i])
        if i==0:a.set_ylabel('Validation cross-entropy')
        if i==2:a.legend(frameon=False,fontsize=8,loc='best')
        grid(a)
    save('03_optimization')
    fig,axs=plt.subplots(2,2,figsize=(9.6,6.9),layout='constrained')
    for j,src in enumerate(tasks):
        g=test[test.dataset==src]
        for i,k in enumerate(['global','equal','rotated','top50']):
            f,t,_=roc_curve(g.label,g[k])
            pr,rc,_=precision_recall_curve(g.label,g[k])
            axs[0,j].plot(f,t,c=palette[i],lw=1.7,label=names[k])
            axs[1,j].plot(rc,pr,c=palette[i],lw=1.5)
        axs[0,j].plot([0,1],[0,1],ls=':',color='grey')
        axs[0,j].set(xlabel='False positive rate',ylabel='True positive rate',title=src+'    /    ROC')
        axs[0,j].legend(frameon=False,fontsize=8,loc='lower right')
        axs[1,j].axhline(g.label.mean(),ls=':',color='grey')
        axs[1,j].set(xlabel='Recall',ylabel='Precision',title=src+'    /    Precision and recall')
        for a in axs[:,j]:a.set(xlim=(-.01,1.01),ylim=(-.01,1.03));grid(a)
    save('04_curves')
    fig,axs=plt.subplots(2,3,figsize=(10.4,5.3),layout='constrained')
    for i,src in enumerate(tasks):
        ids=test[test.dataset==src].sample(frac=1,random_state=721).index.to_numpy()[:1200]
        patch=maps['patch'][ids].astype('float32')
        for j,x in enumerate([maps['face'][ids].astype('float32'),patch.reshape(len(ids),-1),
                              (patch*maps['weight'][ids,:,None]).reshape(len(ids),-1)]):
            reduced=PCA(n_components=32,random_state=12).fit_transform(normalize(x))
            emb=TSNE(random_state=12,perplexity=30,init='pca',learning_rate='auto',max_iter=750,n_jobs=2).fit_transform(reduced)
            y=df.label.iloc[ids].values
            a=axs[i,j]
            a.scatter(*emb.T,s=7,c=np.array([navy,amber])[y],alpha=.58,linewidths=0)
            a.set(xticks=[],yticks=[])
            for sp in a.spines.values():sp.set_visible(False)
            if not i:a.set_title(['A   Global embedding','B   Regional features','C   Weighted features'][j])
            if not j:a.set_ylabel(f'{src}   /   n = {len(y)}',weight='bold')
    save('05_embeddings')
    cmap=LinearSegmentedColormap.from_list('response',['#112b49','#376a90','#4db5ad','#fae387','#ed772d','#8e1a32'])
    for mode in ['labels','errors']:
        fig,axs=plt.subplots(2,4,figsize=(10.5,5.3),layout='constrained')
        for i,src in enumerate(tasks):
            subset=test[test.dataset==src]
            if mode=='labels':
                groups=[subset[subset.label==v] for v in [0,1]]
                groups+=[subset[subset.pred==v] for v in [0,1]]
                heads=['Label 0','Label 1','Predicted 0','Predicted 1']
            else:
                groups=[subset[subset.case==v] for v in ['TN','FP','FN','TP']]
                heads=['True negative','False positive','False negative','True positive']
            for j,g in enumerate(groups):
                a=axs[i,j]
                if not g.empty:
                    h=maps['heat'][g.index].mean(0)
                    pic=a.imshow(h,cmap=cmap,vmin=0,vmax=1,extent=[0,256,256,0],interpolation='bilinear')
                    pts=maps['landmarks'][g.index].astype(float).mean(0)
                    for lo,hi in [(0,33),(33,42),(42,51),(51,55),(55,60),(60,68),(68,76),(76,88),(88,96)]:
                        p=pts[lo:hi]
                        if lo in [60,68,76,88]:p=np.vstack((p,p[:1]))
                        a.plot(*p.T,c='white',lw=.8,alpha=.85)
                    a.set(xlim=(0,256),ylim=(256,0))
                a.set(xticks=[],yticks=[],title=heads[j]+'  ·  '+str(len(g)))
                if not j:a.set_ylabel(src,weight='bold')
        fig.colorbar(pic,ax=axs,shrink=.8,label='Mean normalized class response')
        save('06_attention' if mode=='labels' else '07_errors')
    fig,axs=plt.subplots(1,2,figsize=(10.2,3.8),layout='constrained')
    for a,src in zip(axs,tasks):
        g=b[(b.dataset==src)&(b.model!='top50')].reset_index(drop=True)
        a.axvline(0,ls='--',lw=1,c=navy)
        for j,row in g.iterrows():
            col=teal if row.lo>0 else (amber if row.hi<0 else navy)
            a.plot([100*row.lo,100*row.hi],[j,j],c=col,lw=2)
            a.scatter(100*row['diff'],j,s=41,c=col,zorder=3)
        a.set(yticks=range(len(g)),yticklabels=[names[k] for k in g.model],title=src,xlabel='Top 50% minus comparator (points)')
        a.invert_yaxis();grid(a,'x')
    save('08_contrasts')
    fig,axs=plt.subplots(1,2,figsize=(10.6,3.8),layout='constrained')
    for a,src in zip(axs,tasks):
        g=test[test.dataset==src]
        z=g.groupby('label')[regions].mean().values
        a.hlines(range(7),z[0],z[1],color='#9babb3',lw=2)
        for j in [0,1]:
            a.scatter(z[j],range(7),s=44,marker=['o','s'][j],label=f'Label {j}',color=[navy,amber][j],zorder=3)
        a.set(yticks=range(7),yticklabels=regions,title=src,xlabel='Mean regional multiplier')
        a.set_ylim(7.55,-.6)
        a.legend(frameon=False,ncol=2,loc='lower center',fontsize=8)
        grid(a,'x')
    save('09_regions')
    repeats=pd.read_csv(out/'seeds.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.35),layout='constrained')
    for a,src in zip(axes,tasks):
        for j,seed in enumerate([2026,2027,2028]):
            values=repeats[(repeats.dataset==src)&(repeats.seed==seed)].set_index('model')
            x=100*values.loc[list(names),'bacc'].to_numpy()
            a.scatter(x,np.arange(8)+(j-1)*.21,c=[navy,teal,amber][j],
                      s=34,label=str(seed),marker=['o','s','^'][j],zorder=3)
        a.set(yticks=np.arange(8),yticklabels=list(names.values()),title=src,
              xlabel='Test balanced accuracy (%)',ylim=(8.65,-.65))
        a.axhspan(5.55,6.45,color='#e2f2ef',zorder=0)
        a.legend(loc='lower center',frameon=False,ncol=3,fontsize=9)
        grid(a,'x')
    save('10_seeds')
if __name__=='__main__':make()
