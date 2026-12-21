"""Independent reconstruction. No historical weights or original source required."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2

def triplet(z,y,sigma,margin):
    live=z[y==0]
    spoof=z[y==1]
    if len(live)<2 or not len(spoof):
        return z.sum()*0
    a=F.normalize(live,dim=1)
    b=F.normalize(spoof,dim=1)
    i,j=torch.where(~torch.eye(len(a),dtype=torch.bool,device=z.device))
    pos=((a[i]-a[j]).square().sum(1)/sigma).exp()
    neg=(torch.cdist(a,b).square()/sigma).exp()
    h=pos[:,None]-neg[i]+margin
    ok=h>0
    idx=torch.rand_like(h).masked_fill(~ok,-1).argmax(1)
    return h.gather(1,idx[:,None]).relu().sum()/ok.any(1).sum().clamp_min(1)

def standard(f):
    v,m=torch.var_mean(f,dim=(2,3),correction=0,keepdim=True)
    s=(v+1e-5).sqrt()
    return (f-m)/s,m,s

def cov(f):
    u=standard(f)[0].flatten(2)
    return u@u.transpose(1,2)/u.size(2)

def whitening(x,aug,y):
    a,b=cov(x),cov(aug)
    row,col=torch.triu_indices(a.size(1),a.size(1),1,device=x.device)
    loss=x.new_zeros(())
    for label,fraction in enumerate((.0009,.0006)):
        mask=y==label
        if not mask.any():
            continue
        diff=(a[mask]-b[mask]).detach().square().mean(0)/4
        ids=diff[row,col].topk(math.ceil(fraction*len(row))).indices
        for matrix in (a,b):
            loss=loss+matrix[mask][:,row[ids],col[ids]].abs().sum()/(len(y)*len(ids))
    return loss

class StyleBank(nn.Module):
    """Choose at most 64 basis pairs per class by farthest point sampling."""
    def __init__(self):
        super().__init__()
        self.register_buffer('bank',torch.zeros(2,64,2,640,1,1))
        self.register_buffer('count',torch.zeros(2,dtype=torch.long))

    @torch.no_grad()
    def refresh(self,stats,labels):
        for c in (0,1):
            rows=stats[labels==c]
            k=min(64,len(rows))
            if k==0:
                raise ValueError("Missing class in training fold")
            x=rows.flatten(1)
            dst=(x-x.mean(0)).square().sum(1)
            chosen=[]
            for i in range(k):
                idx=dst.argmax()
                chosen.append(idx)
                d=(x-x[idx]).square().sum(1)
                dst=d if i==0 else torch.minimum(dst,d)
                dst[idx]=-1
            self.bank[c,:k]=rows[torch.stack(chosen)]
            self.count[c]=k

    def forward(self,f,y):
        u,m,s=standard(f)
        output=torch.empty_like(f)
        for label in (0,1):
            mask=y==label
            if not mask.any():
                continue
            pool=self.bank[label,:int(self.count[label])]
            mix=torch.rand(len(m[mask]),len(pool),device=f.device)
            style=(F.normalize(mix,p=1,dim=1)@pool.flatten(1)).reshape(-1,2,640,1,1)
            output[mask]=F.relu(u[mask]*style[:,1]+style[:,0])
        return output

class Encoder(nn.Module):
    def __init__(self,global_path=False,pretrained=False):
        super().__init__()
        base=mobilenet_v2(weights=None)
        if pretrained:
            base.load_state_dict(torch.load(pretrained, map_location='cpu',weights_only=True))
        self.net=base.features
        self.project=nn.Conv2d(1280,640,3,padding=1) if global_path else nn.Identity()
        self.embed=nn.Linear(640,64) if global_path else nn.Linear(1280,16)
        self.head=nn.Linear(self.embed.out_features,2)
    def maps(self,x):
        return self.project(self.net(x))
    def forward(self,maps):
        z=self.embed(maps.mean((2,3)))
        return z,self.head(z)

def region_weights(heat,boxes,q):
    if not 0<q<=1:
        raise ValueError('q must be in (0,1]')
    result=[]
    for h,regions in zip(heat,boxes):
        values=[]
        for x,y,r,b in regions.tolist():
            v=h[y:b,x:r].flatten()
            if not v.numel():
                raise ValueError('empty region')
            values.append(v.topk(math.ceil(q*v.numel())).values.mean())
        result.append(torch.stack(values))
    return torch.stack(result)

class Detector(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        self.face=Encoder(True,pretrained)
        self.styles=StyleBank()
        self.local=nn.ModuleList(Encoder(pretrained=pretrained) for _ in range(7))
        self.fuse=nn.Sequential(nn.Linear(112,64),nn.ReLU(),nn.Linear(64,2))

    def face_loss(self,x,y):
        f=self.face.maps(x)
        alt=self.styles(f,y)
        loss=whitening(f,alt,y)
        for view in (f,alt):
            z,s=self.face(view)
            loss=loss+F.cross_entropy(s,y)+.1*triplet(z,y,2,.6)
        return loss

    def patch_loss(self,patches,y):
        losses=[]
        for j,enc in enumerate(self.local):
            z,s=enc(enc.maps(patches[:,j]))
            losses.append(F.cross_entropy(s,y)+.1*triplet(z,y,1.5,1))
        return torch.stack(losses).sum()

    @torch.enable_grad()
    def heat(self,x):
        self.face.eval()
        maps=self.face.maps(x).detach().requires_grad_(True)
        _,s=self.face(maps)
        g=torch.autograd.grad(s.max(1).values.sum(),maps)[0]
        h=(g.mean((2,3),keepdim=True)*maps.detach()).sum(1,keepdim=True).relu()
        h=h-h.amin((2,3),keepdim=True)
        h=h/(h.amax((2,3),keepdim=True)+1e-8)
        return F.interpolate(h,(256,256),mode='bilinear',align_corners=False)[:,0]

    def forward(self,x,patches,boxes,q=.5):
        self.local.eval()
        with torch.no_grad():
            w=region_weights(self.heat(x),boxes,q)
            z=torch.stack([enc(enc.maps(patches[:,j]))[0] for j,enc in enumerate(self.local)],1)
        return self.fuse((z*w[:,:,None]).flatten(1))
