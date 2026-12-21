from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams.update({'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
base=Path('../Upgrade/results')
d=pd.read_csv(base/'partition.csv')
with np.load(base/'maps.npz') as f:b=f['boxes'].astype(float)
x=(b[:,:,:2]+b[:,:,2:])/512
sizes=(b[:,:,2:]-b[:,:,:2])/256
delta=x[:,2]-x[:,1]
span=np.linalg.norm(delta,axis=1)
assert span.min()>0
center=x[:,1:3].mean(1)
a=x-center[:,None]
v=delta/span[:,None]
rot=np.stack([v,np.stack([-v[:,1],v[:,0]],1)],2)
canon=a@rot/span[:,None,None]
assert np.allclose(canon[:,1:3],np.array([[-.5,0],[.5,0]]))
data={'Centres':x,'Sizes':sizes,'Both':np.concatenate([x,sizes],2),'Translation':a,'Translation + scale':a/span[:,None,None],'Similarity':canon[:,[0,3,4,5,6]]}
tr=(d.split=='train').values
te=(d.split=='test').values
y=(d.dataset=='MT').astype(int).to_numpy()
idx,groups=pd.factorize(d.group[te])
rng=np.random.default_rng(562)
reps=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=2000)
rows=[];boot={}
for name,x0 in data.items():
    z=x0.reshape(len(d),-1)
    clf=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000))
    clf.fit(z[tr],y[tr])
    s=clf.predict_proba(z[te])[:,1]
    y0=y[te];hit=(s>=.5)==y0
    def cnt(mask):return reps@np.bincount(idx,weights=mask.astype(float),minlength=len(groups))
    ba=sum(cnt((y0==j)&hit)/cnt(y0==j) for j in [0,1])*50
    boot[name]=ba
    rows.append([name,z.shape[1],roc_auc_score(y0,s),100*balanced_accuracy_score(y0,s>=.5),*np.percentile(ba,[2.5,97.5])])
df=pd.DataFrame(rows,columns=['feature','k','auc','ba','low','high'])
df.to_csv('alignment.csv',index=False)
print(df.round(5).to_string(index=False))
print('Paired 95% interval for raw minus similarity',np.percentile(boot['Centres']-boot['Similarity'],[2.5,97.5]))
fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.35]})
for ax,arr,title in zip(axes,[x,canon],['A    Image coordinates','B    Eye alignment']):
    for j,col,name in [(0,'#155779','CelebA'),(1,'#c75126','MT')]:
        z=arr[te&(y==j)]
        ax.scatter(*z.reshape(-1,2).T,color=col,s=1,alpha=.12,rasterized=True)
        ax.scatter(*np.median(z,axis=0).T,color=col,s=22,label=name,marker=['o','^'][j],edgecolor='white',lw=.35)
    ax.invert_yaxis();ax.set_aspect('equal',adjustable='datalim')
    ax.set_title(title,loc='left',weight='bold',fontsize=10)
    ax.tick_params(labelsize=8)
    if ax==axes[0]:ax.legend(loc='upper right',fontsize=7,frameon=True)
ax=axes[2]
for i,row in df.iterrows():
    if i in [1,2]:continue
    k=[0,3,4,5].index(i)
    ax.plot([row.low,row.high],[k,k],color='#166078',lw=2)
    ax.scatter(row.ba,k,s=30,c='#b94324',zorder=3)
ax.set(yticks=range(4),yticklabels=['Raw','Centred','Scaled','Aligned'],xlabel='Balanced accuracy (%)',ylim=(3.55,-.55))
ax.set_title('C    Dataset identification',loc='left',weight='bold',fontsize=10)
ax.grid(axis='x',alpha=.25)
fig.savefig('figures/alignment.pdf',dpi=340,bbox_inches='tight')
plt.close(fig)
