"""Native mxGraph objects with embedded, verified input and computed tensors."""
from pathlib import Path
import os,io,base64,tempfile,hashlib,subprocess,xml.etree.ElementTree as ET
from PIL import Image
from matplotlib import colormaps
import numpy as np,pandas as pd,torch
from inputs import sample
from model import Detector,cov,standard,region_weights
import requests
here=Path.cwd()
assets=here.parent/'work'/'icons'
def icon(k):
    p=assets/(str(k)+'.png')
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        r=requests.get(f'https://cdn-icons-png.flaticon.com/512/{k//1000}/{k}.png',timeout=45)
        r.raise_for_status()
        p.write_bytes(r.content)
    return Image.open(p)
def field(x,cm='inferno'):
    x=np.array(x,dtype=float)
    return Image.fromarray((colormaps[cm]((x-x.min())/(np.ptp(x)+1e-9))*255).astype('uint8'))
def tensors():
    base=here.parent/'Upgrade'/'results'
    df=pd.read_csv(base/'partition.csv')
    cache=Path(os.getenv('ARRAY_CACHE',Path(tempfile.gettempdir())/'ArrayPAD26'))
    with np.load(base/'maps.npz') as z:
        boxes=z['boxes'].astype(int)
        lm=z['landmarks'][19620].astype(float)
    def raw(i):
        blob=(cache/'MTinput/all/images'/df.ref[i]).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==df.sha[i]
        return Image.open(io.BytesIO(blob)).convert('RGB').resize((256,256))
    im=raw(19620)
    rect=boxes[19620]
    crops=[im.crop(tuple(b)) for b in rect]
    torch.manual_seed(341)
    torch.set_num_threads(3)
    net=Detector(str(here.parent/'work/mobilenet_v2-7ebf99e0.pth')).eval()
    ids=[19620]+df[(df.dataset=='MT')&(df.split=='train')&(df.label==1)].index[:16].tolist()
    samples=[sample(raw(i),boxes[i].tolist(),1) for i in ids]
    x=torch.stack([b[0] for b in samples])
    with torch.no_grad():
        fo=net.face.maps(x)
        u,m,s=standard(fo)
        fa=torch.relu(u[:1]*s[1:].mean(0)+m[1:].mean(0))
        h=net.heat(x[:1])[0]
        vecs=[net.local[j](net.local[j].maps(samples[0][1][j:j+1]))[0].numpy()[0] for j in range(7)]
        global_vecs=[net.face(t)[0][0].numpy() for t in (fo[:1],fa)]
        co=cov(fo[:1])[0];ca=cov(fa)[0]
        idx=(co-ca).abs().sum(0).topk(32).indices
        corr=[field(mat[idx][:,idx].numpy(),'PRGn') for mat in [co,ca,abs(co-ca)]]
        feature=[field(t[0,:16].permute(0,2,1).reshape(4,4,8,8).permute(0,3,1,2).reshape(32,32).numpy(),'cividis') for t in [fo,fa]]
        q=region_weights(h[None],torch.tensor(rect)[None],.5)[0].numpy()
    return im,rect,crops,lm,feature,field(h.numpy()),corr,vecs,q,global_vecs
def build():
    im,boxes,crops,pts,feat,heat,corr,vecs,q,global_vecs=tensors()
    mx=ET.Element('mxfile',host='app.diagrams.net',compressed='false')
    page=ET.SubElement(mx,'diagram',name='Regional PAD',id='paper')
    root=ET.SubElement(ET.SubElement(page,'mxGraphModel',page='0',grid='0',pageWidth='2000',pageHeight='1240',background='#fffffe'),'root')
    ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
    ink='#202939';ochre='#824608';teal='#005f60';violet='#513d8a';slate='#25496b'
    def obj(x,y,w,h,val='',style=''):
        cell=ET.SubElement(root,'mxCell',id=str(len(root)),parent='1',vertex='1',value=val,style=style)
        ET.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
    def rect(x,y,w,h,fc,sc='none',extra=''):
        obj(x,y,w,h,style=f'rounded=1;arcSize=6;strokeWidth=1.4;fillColor={fc};strokeColor={sc};'+extra)
    def label(x,y,w,h,t,sz=19,c=ink,b=1):
        obj(x,y,w,h,t,f'text;html=0;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontFamily=Helvetica;fontSize={sz};fontColor={c};fontStyle={b};spacing=0;')
    def node(x,y,w,h,t,fc='#fffffe',sc='#79899a',size=18,extra=''):
        rect(x,y,w,h,fc,sc,extra);label(x,y,w,h,t,size)
    def image(img,x,y,w,h):
        buf=io.BytesIO();img.save(buf,'PNG')
        obj(x,y,w,h,style='shape=image;aspect=fixed;imageAspect=0;image=data:image/png,'+base64.b64encode(buf.getvalue()).decode()+';')
    def line(*ps,color=ink,arrow=True,style=''):
        cell=ET.SubElement(root,'mxCell',id=str(len(root)),parent='1',edge='1',style='edgeStyle=none;endArrow='+('block' if arrow else 'none')+f';strokeColor={color};strokeWidth=1.65;endSize=7;'+style)
        geo=ET.SubElement(cell,'mxGeometry',relative='1',**{'as':'geometry'})
        for (x,y),a in [(ps[0],'sourcePoint'),(ps[-1],'targetPoint')]:
            ET.SubElement(geo,'mxPoint',x=str(x),y=str(y),**{'as':a})
        if len(ps)>2:
            arr=ET.SubElement(geo,'Array',**{'as':'points'})
            for x,y in ps[1:-1]:ET.SubElement(arr,'mxPoint',x=str(x),y=str(y))
    def panel(x,y,w,h,t,fc,tc,c):
        rect(x,y,w,h,fc,tc);rect(x,y,w,47,tc,tc,'gradientColor=#fffffe;gradientDirection=south;')
        label(x,y,w,45,t,23,c)
    def dot(x,y,r,fill,edge='none'):
        obj(x-r,y-r,r*2,r*2,style=f'ellipse;fillColor={fill};strokeColor={edge};strokeWidth=1.4;')
    def stack(x,y):
        for j,(w,h) in enumerate([(19,94),(17,79),(15,64),(13,49)]):
            rect(x+j*24,y+47-h/2,w,h,['#4a387e','#6651a6','#9477c5','#c5b0e8'][j],violet,'shape=parallelogram;direction=north;size=0.15;')
    def strip(x,y,vals,h=78):
        for j,c in enumerate(colormaps['BrBG']((vals-vals.min())/(np.ptp(vals)+1e-8))):
            rect(x,y+j*h/len(vals),19,h/len(vals)+.3,'#'+''.join('%02x'%int(k*255) for k in c[:3]))
    def arrow(x,u,y):line((x,y),(u,y))
    panel(2,2,316,779,'0   Face preparation','#fff8eb','#edbd72',ochre)
    panel(330,2,776,779,'1   Full-face attention score extraction   ·   FASEN','#edfaf8','#7ccbc0',teal)
    panel(1118,2,655,779,'2   Attention-guided patch network   ·   AGPN','#f6f3ff','#b6a3e1',violet)
    panel(1785,2,212,779,'3   Decision','#eff5fa','#97bad2',slate)
    for y,t in [(64,'Detection and alignment'),(290,'SPIGA   ·   98 landmarks'),(510,'Anatomical sampling')]:
        rect(14,y,292,205 if y<510 else 252,'#fffffe','#d09a48','dashed=1;');label(16,y+4,288,34,t,20,ochre)
    image(im,24,114,108,108);image(icon(18052512),183,120,96,96);arrow(138,177,168)
    label(16,225,288,34,'MTCNN  /  YOLOv8 fallback',17,ink,0)
    image(im,81,332,153,153)
    for x,y in pts:dot(81+x*153/256,332+y*153/256,1.9,'#fff27c',ochre)
    image(im,26,570,150,150)
    for j,(l,t,r,b) in enumerate(boxes):
        rect(26+l*150/256,570+t*150/256,(r-l)*150/256,(b-t)*150/256,'none','#5fffe5','strokeWidth=1.7;')
        image(crops[j],187+(j%2)*55,560+(j//2)*42,51,37)
    label(15,725,290,29,'7 RGB regions  ·  64 × 64',18,ochre)
    image(im,347,112,106,106);label(342,69,117,38,'256 × 256')
    arrow(453,478,165);stack(482,118);arrow(568,595,165)
    label(459,80,137,31,'MobileNetV2',17,ochre)
    node(598,134,90,62,'Conv\n3 × 3','#b2e8e1',teal);arrow(688,716,165)
    for y,t,k in [(70,'Original branch   Fᵒ',0),(293,'Style branch   Fᵃ',1)]:
        rect(704,y,385,202,'#fffffe','#54a79d','dashed=1;')
        label(705,y+3,380,32,t,20,teal)
        image(feat[k],719,y+58,75,75)
        arrow(795,816,y+95);label(817,y+63,65,65,'Avg\npool',17);arrow(882,902,y+95)
        label(903,y+63,51,65,'FC',18,violet)
        arrow(954,975,y+95);strip(976,y+54,global_vecs[k])
        arrow(995,1014,y+95);node(1015,y+62,60,66,'2\nlogits','#e5dcfa',violet,17)
        line((985,y+133),(985,y+144),(873,y+144),(873,y+155))
        node(743,y+155,204,36,'Triplet focal loss','#ffdacf','#c4775d',17)
        line((1045,y+128),(1045,y+155));node(992,y+155,82,36,'CE','#ffdacf','#c4775d')
    label(347,226,332,33,'640 channels   ·   8 × 8 grid',19,teal)
    line((695,165),(695,294),(532,294),(532,314),color=teal)
    image(feat[0],366,320,56,56);label(423,316,188,64,'Style assembly\nCSA  ·  A',18,teal);image(feat[1],612,320,56,56)
    line((668,347),(690,347),(690,389),(717,389),color=teal)
    image(corr[0],366,429,56,56);label(423,425,188,64,'Whitening\nAIAW  ·  B',18,ochre);image(corr[1],612,429,56,56)
    line((695,165),(695,270),(349,270),(349,457),(363,457),color=ochre)
    line((719,409),(680,409),(680,460),(668,460),color=ochre)
    rect(347,515,742,247,'#fffffe','#449a94','dashed=1;')
    image(icon(12178141),454,522,38,38)
    label(365,520,733,40,'Patch attention score extraction   ·   PASE',21,teal)
    for x,img,t in [(366,feat[0],'Final map'),(545,heat,'Grad-CAM'),(739,im,'Landmark grid')]:
        image(img,x,589,103,103);label(x-32,703,166,38,t,18)
    for l,t,r,b in boxes:rect(739+l*103/256,589+t*103/256,(r-l)*103/256,(b-t)*103/256,'none','#5bfde7')
    arrow(469,545,640);arrow(648,739,640);arrow(842,882,640)
    label(892,570,186,28,'Upper 50% mean',18,teal)
    for j in range(7):
        label(881,603+20*j,40,19,'w'+str(j+1),15)
        rect(927,605+20*j,max(.5,q[j]*135),14,'#148682')
    line((695,165),(695,258),(337,258),(337,578),(417,578),(417,589),color=teal)
    line((1080,654),(1112,654),(1112,64),(1414,64),(1414,85),color=teal)
    for x,w,t in [(1128,102,'Region'),(1240,104,'Encoder'),(1360,102,'Weight'),(1461,91,'Vector')]:label(x,81,w,30,t,18,violet)
    for j,t in enumerate(['Forehead','Left eye','Right eye','Left cheek','Nose','Right cheek','Mouth / chin']):
        y=157+j*89
        image(crops[j],1141,y-31,78,57);label(1126,y+26,110,26,t,16)
        arrow(1220,1246,y);label(1247,y+21,91,26,'PEN '+str(j+1),16,violet)
        for k,h in enumerate([54,45,36,27]):
            rect(1253+21*k,y-6-h/2,14,h,['#4a387e','#6651a6','#9477c5','#c5b0e8'][k],violet,'shape=parallelogram;direction=north;size=0.15;')
        arrow(1338,1400,y)
        label(1385,y-41,58,24,'w'+str(j+1),18,ochre)

        dot(1414,y+2,14,'#fffffe',violet);label(1400,y-13,28,28,'×',22)
        arrow(1428,1487,y);strip(1489,y-33,vecs[j]*q[j],66)
        xx=1532+abs(3-j)*9
        line((1510,y),(xx,y),(xx,424),(1580,424),color=violet,arrow=False)
    dot(1594,424,18,'#d5c4f6',violet);label(1575,405,38,38,'C')
    label(1542,451,110,32,'112-D',18,violet)
    arrow(1612,1636,424)
    for k,n in enumerate([7,5,2]):
        x=1644+49*k
        if k:
            prev=7 if k==1 else 5
            for m in range(prev):
                for r in range(n):line((x-49,424+(m-(prev-1)/2)*33),(x,424+(r-(n-1)/2)*33),color='#a597bb',arrow=False,style='strokeWidth=1;')
    for k,n in enumerate([7,5,2]):
        for r in range(n):dot(1644+49*k,424+(r-(n-1)/2)*33,8,['#68549e','#138884','#d97857'][k],'#fffffe')
    label(1591,258,176,48,'Fusion MLP',19,violet)
    label(1595,548,171,35,'112 → 64 → 2',18,violet)
    node(1586,113,163,55,'Cross-entropy','#ffdacf','#c4775d',18)
    line((1757,424),(1757,190),(1667,190),(1667,168),color=violet,style='dashed=1;')
    label(1130,743,620,29,'7 independent encoders   ·   16 features per region',18,violet)
    image(icon(16849039),1846,96,90,90)
    node(1801,214,180,55,'Softmax','#d5e8f6','#5581a1',21)
    line((1750,424),(1791,424),(1791,241),(1801,241))
    line((1891,269),(1891,314))
    label(1794,315,194,57,'Attack score\np = P(y = 1 | I)',20)
    line((1891,372),(1891,410))
    obj(1823,411,136,94,'p ≥ τ ?',style='rhombus;fillColor=#fce5ac;strokeColor=#a57825;fontColor=#202939;fontSize=21;fontStyle=1;')
    line((1823,458),(1803,458),(1803,588),(1818,588))
    line((1959,458),(1981,458),(1981,695),(1962,695))
    label(1806,504,62,34,'No',18,teal);label(1923,616,60,34,'Yes',18,'#963f2e')
    rect(1819,558,143,60,'#bcece6',teal)
    image(icon(16416127),1825,571,34,34);label(1861,558,99,60,'Bona fide',19)
    rect(1819,665,143,60,'#ffc7b5','#b74835')
    image(icon(1832),1827,679,32,32);label(1860,665,97,60,'Attack',20)
    panel(2,798,662,355,'A   Class-conditional style assembly','#f1f9f1','#9dceab','#22583e')
    panel(679,798,655,355,'B   Asymmetric instance adaptive whitening','#fff4ef','#e8aa93','#823e2c')
    panel(1349,798,648,355,'C   Patch embedding network','#f3f3fb','#a7afd9','#363e76')
    image(feat[0],20,881,80,80);arrow(101,139,921)
    node(140,891,134,60,'Normalize','#fbe3b9',ochre)
    arrow(274,388,921);node(390,891,139,60,'Rescale','#bce7dd',teal);arrow(529,560,921)
    image(feat[1],562,881,80,80)
    rng=np.random.default_rng(100)
    for j in range(23):
        dot(30+rng.random()*95,1023+rng.random()*74,4,'#725ca8' if j%3 else '#c7694e')
    arrow(134,171,1060);node(173,1025,136,70,'Farthest\npoints','#dcd1f4','#8d70b4')
    arrow(310,358,1060);node(359,1025,201,70,'Mix means and\nstandard deviations','#d4efdf',teal)
    line((459,1025),(459,951));label(35,966,194,36,'Training class',18,teal)
    label(165,1104,379,33,'Up to 64 basis styles per class',18)
    for j,t in enumerate(['Original','Mixed']):
        y=884+133*j
        image(feat[j],704,y,77,77);label(686,y+78,116,28,t,17)
        arrow(781,810,y+39);image(corr[j],812,y,77,77)
        line((889,y+38),(916,y+38),(916,989),(945,989))
    label(790,853,126,25,'Covariance',17,ochre)
    image(corr[2],946,944,92,92);label(927,1044,131,28,'Variation',17)
    arrow(1039,1070,989);node(1071,945,107,86,'Class\nmask','#fbe0ce',ochre)
    arrow(1179,1211,989);node(1212,951,102,74,'Masked\nL1 loss','#ffdacf','#c07158')
    label(909,1090,410,45,'Bona fide 0.09%   /   Attack 0.06%',18,ochre)
    image(crops[1],1373,929,96,72);label(1361,1008,121,33,'64 × 64',18)
    arrow(1469,1500,964);stack(1501,918);label(1469,876,148,32,'MobileNetV2',18,slate)
    arrow(1590,1618,964);node(1619,932,77,64,'Avg\npool','#d9e8f4')
    arrow(1696,1723,964);node(1724,932,59,64,'FC','#e5dcfa',violet)
    arrow(1783,1810,964);strip(1812,920,vecs[1],88)
    label(1779,876,91,33,'16-D',18,slate)
    arrow(1831,1863,964);node(1865,931,112,66,'2 logits','#e5dcfa',violet)
    line((1821,1009),(1821,1032),(1695,1032),(1695,1065));node(1584,1066,222,52,'Triplet focal loss','#ffdacf','#c07158')
    line((1921,997),(1921,1065));node(1863,1066,114,52,'CE','#ffdacf','#c07158')
    label(4,1161,1990,45,'FC   Fully connected      •      CE   Cross-entropy      •      ×   Scalar multiplication      •      C   Concatenation      •      Vector colours scaled within each strip',20,ink,0)
    ET.ElementTree(mx).write('Architecture.drawio',encoding='utf-8',xml_declaration=True)
    print(len(root)-2,'editable elements')
if __name__=='__main__':build()
