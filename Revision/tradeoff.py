"""Quantities derived from original selection and five-fold aggregates."""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
c=['#126080','#b44920','#178062','#93508e']
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#173147'})
rates=np.array([[8.21,9.13],[10.27,5.37],[11.64,5.91]])
t=np.linspace(0,1,501)
loss=rates[:,1,None]*(1-t)+rates[:,0,None]*t
switch=(9.13-5.37)/(9.13-5.37+10.27-8.21)
folds=pd.read_csv('folds.csv')
assert np.isclose(folds.ACER.mean(),8.97)
fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
a,b=axes
for i,r in enumerate([40,50,60]):
    a.plot(t,loss[i],label=str(r)+'%',lw=2.2,color=c[i],ls=['-','--','-.'][i])
a.axvline(switch,ls=':',color='#68798d')
a.text(switch-.02,11.2,'0.646',ha='right')
a.legend(ncol=3,frameon=False,loc='lower right')
a.set(xlabel='Weight on bona fide errors',ylabel='Weighted error (%)',xlim=(0,1))
a.set_title('A   Cost of regional pooling',weight='bold',loc='left')
for i,r in enumerate(folds.itertuples()):
    b.plot([r.APCER,r.BPCER],[i,i],color='#b4bdc8',lw=2)
for j,name in enumerate(['APCER','BPCER','ACER']):
    b.scatter(folds[name],range(5),s=48,c=c[j],edgecolors='white',linewidths=.6,marker=['s','o','D'][j],label=name,zorder=3+j)
b.set(yticks=range(5),yticklabels=['Fold '+str(i) for i in range(1,6)],xlabel='Classification error (%)',ylim=(5.3,-.6),xlim=(3.5,13.5))
b.legend(loc='lower center',ncol=3,frameon=False,fontsize=9)
b.set_title('B   Variation across held-out folds',loc='left',weight='bold')
for ax in axes:ax.grid(axis='x',alpha=.2)
fig.savefig('figures/risk.pdf',bbox_inches='tight');plt.close(fig)
# Expected relative frequencies under a single pooled decision threshold.
rows=[]
for name,acc,bp,ap in [('Unweighted',90.36,13.01,6.98),('40%',91.26,8.21,9.13),('50%',92.46,10.27,5.37),('60%',91.56,11.64,5.91)]:
    p=(100-acc-ap)/(bp-ap)
    e=.01/abs(bp-ap)
    rows.append([name,p,p-e,p+e])
print(pd.DataFrame(rows,columns=['rule','implied_bona_fide','low','high']))
pd.DataFrame(rows,columns=['rule','implied_bona_fide','low','high']).to_csv('consistency.csv',index=False)
print('selection crossover',switch)
fig,axs=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
for ax,material,A,T in zip(axs,['A   Silicone','B   Transparent covering'],[[2.69,5.4,10.52,7.79],[5.38,0,4.6,7.39]],[[25,34.3,79.73,62.5],[42.85,100,35.64,51.43]]):
    ra=np.argsort(np.argsort(A))+1
    rt=np.argsort(np.argsort(-np.array(T)))+1
    for j,model in enumerate(['Regional','SRENet','DeepPixBiS','AIM']):
        ax.plot([0,1],[ra[j],rt[j]],'-o',lw=2.5 if j==0 else 1.7,c=c[j],ms=6)
        ax.text(-.05,ra[j],f'{model}   {A[j]:.2f}',va='center',ha='right',color=c[j],weight='bold' if j==0 else 'normal')
        ax.text(1.05,rt[j],f'{T[j]:.2f}   {model}',va='center',color=c[j],weight='bold' if j==0 else 'normal')
    ax.text(0,.42,'ACER (%)',ha='center',weight='bold')
    ax.text(1,.42,'TDR (%)',ha='center',weight='bold')
    ax.set(xlim=(-.9,1.9),ylim=(4.45,.12))
    ax.axis('off')
    ax.set_title(material,loc='left',weight='bold')
fig.savefig('figures/rank.pdf',bbox_inches='tight');plt.close(fig)
