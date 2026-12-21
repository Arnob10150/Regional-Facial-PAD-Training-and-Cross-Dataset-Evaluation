"""Build inputs only from the original dataset image files. Never read any manuscript or figure."""
from pathlib import Path
from fetch import cache
import io,os,sys,subprocess,hashlib,json,sys,time,warnings
import cv2,numpy as np,pyarrow.parquet as pq,torch
from torchvision.models import mobilenet_v2
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
work=root.parent/'work'
sys.path.insert(0,str(work/'vendor'))
torch.set_num_threads(3)
cv2.setNumThreads(1)
parts=cache/'features'
parts.mkdir(exist_ok=True)
def filehash(path):
    with open(path,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def load_models():
    from spiga.inference.config import ModelConfig
    from spiga.inference.framework import SPIGAFramework
    cfg=ModelConfig('wflw',load_model_url=False)
    cfg.model_weights_path=str(work)
    assert filehash(work/'spiga_wflw.pt')=='e9eee56e132c269c350225059a3ccc31b278b0bf7e3d475bbd38aebba2cac5b1'
    sp=SPIGAFramework(cfg)
    net=mobilenet_v2()
    weights=work/'mobilenet_v2-7ebf99e0.pth'
    assert filehash(weights).startswith('7ebf99e0')
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    return sp,net.features.eval().cuda().to(memory_format=torch.channels_last)
def data_folder():
    d=cache/'MTinput'
    if not (d/'ready').exists():
        d.mkdir(exist_ok=True)
        exe=os.getenv('ARRAY_7Z',r'C:\Program Files\7-Zip\7z.exe')
        archive=cache/'MT.zip'
        subprocess.run([exe,'x','-tRar5',str(archive),'all/images/*','-r','-o'+str(d),'-y'],check=True)
        (d/'ready').touch()
    return d/'all'/'images'
def mt_images():
    groups={'makeup':1,'non-makeup':0}
    files=sorted([f for f in data_folder().rglob('*') if f.suffix.lower() in ('.jpg','.jpeg','.png')])
    assert len(files)>3000,{p.parent.name for p in files}
    for f in files:
        yield f.read_bytes(),dict(dataset='MT',ref=f.parent.name+'/'+f.name,identity=-1,male=-1,label=groups[f.parent.name])
def celeb(i,j,stream=False):
    fn=cache/f'full{i}.parquet'
    if not fn.exists():fn=cache/f'celeba{i}.parquet'
    metadata=pq.read_metadata(cache/f'tail{i}.bin') if stream else None
    pf=pq.ParquetFile(fn,metadata=metadata)
    table=pf.read_row_group(j,columns=['image','celeb_id','Heavy_Makeup','Male'])
    for k,row in enumerate(table.to_pylist()):
        yield row['image']['bytes'],dict(dataset='CelebA',ref=f'{i}/{j}/{k}',identity=row['celeb_id'],male=int(row['Male']),label=int(row['Heavy_Makeup']))
def decode(pair):
    data,r=pair
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    h,w=im.shape[:2]
    im=cv2.resize(im,(256,256),interpolation=cv2.INTER_LINEAR)
    g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA)
    dct=cv2.dct(g.astype('float32'))[:8,:8].ravel()
    r.update(height=h,width=w,sha=hashlib.sha256(data).hexdigest(),phash=np.packbits(dct>np.median(dct)).tobytes().hex())
    return im,r

def boxes98(pts,w,h):
    p=np.asarray(pts)
    assert p.shape==(98,2) and np.isfinite(p).all()
    l,r=sorted([p[60:68].mean(0),p[68:76].mean(0)],key=lambda xy:xy[0])
    m=(l+r)/2
    d=np.clip(np.linalg.norm(l-r),w*.23,w*.60)
    nose=p[54:60].mean(0)
    mouth=p[76:88].mean(0)
    def box(center,a,b):
        x,y=center
        x1,x2=np.clip([x-a*d/2,x+a*d/2],0,w)
        y1,y2=np.clip([y-b*d/2,y+b*d/2],0,h)
        if min(x2-x1,y2-y1)<4:raise ValueError('invalid geometry')
        return [int(x1),int(y1),int(np.ceil(x2)),int(np.ceil(y2))]
    brow=p[33:51].mean(0)
    return [box([m[0],max(.15*d,brow[1]-.26*d)],1.26,.45),box(l,.81,.54),box(r,.81,.54),
            box(l*.77+mouth*.23+[0,.31*d],.63,.58),box(.25*m+.75*nose,.60,.73),
            box(r*.77+mouth*.23+[0,.31*d],.63,.58),box(mouth+[0,.16*d],1.05,.72)]
@torch.no_grad()
def encode(items,models):
    sp,net=models
    def transform(x):
        return sp.transforms({'image':x[0],'bbox':[0,0,256,256]})
    items=list(items)
    batches=[]
    with ThreadPoolExecutor(4) as pool:
        pairs=list(pool.map(decode,items))
        tforms=list(pool.map(transform,pairs))
    for a in range(0,len(pairs),25):
        batch=pairs[a:a+25]
        tf=tforms[a:a+25]
        b=len(batch)
        imgs=torch.from_numpy(np.stack([u['image'] for u in tf]).astype('float32')).cuda()
        spinput=[imgs,sp.model3d[None].repeat(b,1,1),sp.cam_matrix[None].repeat(b,1,1)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            output=sp.net_forward(spinput)
        points=sp.postreatment(output,[u['bbox'] for u in tf],[[0,0,256,256]]*b)['landmarks']
        boxes=[]
        for (im,r),points98 in zip(batch,points):
            try:
                box=boxes98(points98,256,256)
                r['valid']=1
            except (ValueError,AssertionError):
                box=[[0,0,256,256]]*7
                r['valid']=0
            boxes.append(box)
        x=torch.from_numpy(np.stack([im[:,:,::-1] for im,r in batch])).cuda().float()/255.
        x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2)
        # Bilinear regional sampling without storing separate face crops.
        box=torch.as_tensor(boxes,device=x.device).float()
        axis=(torch.arange(64,device=x.device)+.5)/64
        grid=torch.stack(torch.meshgrid(axis,axis,indexing='xy'),-1)
        grid=(box[:,:,None,None,:2]+grid*(box[:,:,None,None,2:]-box[:,:,None,None,:2]))/128.-1
        patches=F.grid_sample(x,grid.reshape(b,448,64,2),align_corners=False,padding_mode='border')
        patches=patches.view(b,3,7,64,64).transpose(1,2).reshape(-1,3,64,64)
        with torch.autocast('cuda'):
            full=net(x)
            local=net(patches.contiguous(memory_format=torch.channels_last)).float().mean((2,3)).view(b,7,1280)
        batches.append(dict(full=full.half().cpu().numpy(),local=local.half().cpu().numpy(),
                            boxes=np.array(boxes,dtype='int16'),landmarks=np.array(points,dtype='float16'),
                            meta=np.array([json.dumps(r) for im,r in batch])))
    return {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
def save_part(f,inputs,models):
    t=time.time()
    result=encode(inputs,models)
    assert np.isfinite(result['full']).all() and np.isfinite(result['local']).all()
    np.savez(f.with_suffix('.tmp.npz'),**result)
    f.with_suffix('.tmp.npz').replace(f)
    print(f.name,len(result['meta']),round(time.time()-t,1),flush=True)
def process(which):
    models=load_models()
    pending=set(which)
    while pending:
        progress=False
        for dataset in sorted(pending):
            if dataset=='MT':
                # Only read a complete archive.
                if not (cache/'MTverified').exists():continue
                data=list(mt_images())
                for j in range(0,len(data),100):
                    f=parts/f'mt{j//100:03}.npz'
                    if not f.exists():save_part(f,data[j:j+100],models)
                pending.remove(dataset); progress=True
            else:
                i=int(dataset)
                fn=cache/f'full{i}.parquet'
                live=cache/f'celeba{i}.parquet'
                if not fn.exists() and not live.exists():continue
                stream=not fn.exists() and live.open('rb').seek(0,2)<[500402070,498251284][i]
                info=pq.read_metadata(cache/f'tail{i}.bin' if stream else fn if fn.exists() else live)
                for j in range(info.num_row_groups):
                    f=parts/f'ca{i}_{j:03}.npz'
                    if f.exists():continue
                    if stream:
                        if not (cache/f'tail{i}.bin').exists():break
                        g=info.row_group(j)
                        need=max((c.dictionary_page_offset or c.data_page_offset)+c.total_compressed_size for c in [g.column(k) for k in range(g.num_columns)])
                        if live.open('rb').seek(0,2)<need:break
                    save_part(f,celeb(i,j,stream),models)
                    progress=True
                else:pending.remove(dataset)
        if not progress and pending:time.sleep(5)
if __name__=='__main__':process(sys.argv[1:])
