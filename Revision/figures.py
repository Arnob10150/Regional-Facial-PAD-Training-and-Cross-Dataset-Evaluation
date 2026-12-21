"""Source values from Access Tables 3, 4, 6, 8, 9, 10 and 12. Run in this directory."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
from matplotlib.patches import FancyBboxPatch,Ellipse,Rectangle
import numpy as n
p.rcParams.update({'pdf.fonttype':42,'font.size':11,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#183449','axes.labelcolor':'#183449'})
blue,teal,red='#255888','#00796b','#bb482b'
def save(name):
    p.savefig(name+'.pdf',bbox_inches='tight',pad_inches=.09)
    p.close()
fold=n.array([[90.06,12.36,6.84,9.6,11.2],[92.35,10.95,4.51,7.73,8.9],[89.06,10.95,10.90,10.93,10.9],[91.48,11.64,6.01,8.82,9.5],[92.35,9.58,5.95,7.77,8.3]])
n.savetxt('folds.csv',fold,delimiter=',',header='accuracy,BPCER,APCER,ACER,EER',comments='',fmt='%.2f')
print('mean, population SD, sample SD',fold.mean(0),fold.std(0),fold.std(0,ddof=1))
print('leave one fold out', (fold[:,3].sum()-fold[:,3])/4)
print('accuracy excess over upper bound',fold[:,0]-100+fold[:,1:3].min(1))
def chart(names,series,name,label='Error (%)'):
    f,a=p.subplots(figsize=(9,1.4+.39*len(names)))
    y=n.arange(len(names))
    for i,(t,v) in enumerate(series.items()):
        a.scatter(v,y+(i-(len(series)-1)/2)*.19,label=t,color=[blue,red,teal][i],marker=['o','s','^'][i],s=55)
    a.set_yticks(y,names)
    a.invert_yaxis()
    a.grid(axis='x',alpha=.25)
    a.set_xlabel(label)
    a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
    save(name)
chart(['Fold '+str(i) for i in range(1,6)],dict(zip(['BPCER','APCER','ACER'],fold.T[1:4])),'fold')
chart(['CE','CE + style','CE + triplets','All three'],{'BPCER':[16.43,15.75,13.69,12.32],'APCER':[9.3,8.52,10.07,8.52]},'whole')
chart(['Unweighted','Top 40%','Top 50%','Top 60%'],{'BPCER':[13.01,8.21,10.27,11.64],'APCER':[6.98,9.13,5.37,5.91],'ACER':[10,8.67,7.82,8.77]},'pool')
names=['Obfuscation','Impersonation','Cosmetics','Funny eye','Eye mask','Mouth mask','Paper glasses','Half mask','Silicone','Transparent','Paper mask','Mannequin','Replay','Print']
chart(names,{'Regional model':[0,0,1.34,.19,.19,0,0,0,2.69,5.38,0,0,2.05,.76],'SRENet':[0,3.6,2.7,1.1,1.1,.2,1.1,0,5.4,0,.6,0,1.9,1.5]},'known','ACER (%)')
chart(['Cosmetics','Silicone','Transparent','Replay','Print'],{'Regional model':[91.66,25,42.85,97.43,98.18],'SRENet':[87.5,34.3,100,97.4,98.2],'DeepPixBiS':[87.87,79.73,35.64,91.21,80]},'operating','TDR at 1% FDR (%)')
q=n.linspace(0,1,101)
p.figure(figsize=(8,3))
for v,t,c in [((8.21,9.13),'40%',blue),((10.27,5.37),'50%',teal),((11.64,5.91),'60%',red)]:
    p.plot(q,q*v[0]+(1-q)*v[1],label=t,color=c,lw=2)
p.axvline(3.76/5.82,ls=':',color='grey')
p.xlabel('Weight assigned to bona fide errors')
p.ylabel('Weighted error (%)')
p.legend(ncol=3,frameon=False)
save('cost')
