"""Trainable modules for two distinct makeup annotation tasks."""
import math,torch
from torch import nn
import torch.nn.functional as F
def triplet(z,y,s,margin,scale):
    # One exponential margin per ordered positive pair. Mine within the same task.
    unit=F.normalize(z,dim=-1)
    d=(2-2*(unit@unit.transpose(-1,-2))).clamp(0,4)
    eligible=s[:,None]==s[None]
    same=(y[:,None]==y[None])&eligible
    same.fill_diagonal_(False)
    neg=d.masked_fill((~eligible)|(y[:,None]==y[None]),torch.inf).amin(-1,keepdim=True)
    loss=F.relu((d/scale).exp()-(neg.clamp(max=5)/scale).exp()+margin)
    return (loss*same).sum()/same.sum().clamp_min(1)/(z.numel()//(len(y)*z.size(-1)))
def whiten(f,g,y):
    def cov(h):
        t=(h-h.mean(2,keepdim=True))
        u=F.normalize(t,dim=2,eps=1e-5)
        return torch.bmm(u,u.transpose(1,2))
    a,b=cov(f),cov(g)
    r,c=torch.triu_indices(a.size(1),a.size(1),1,device=a.device)
    delta=((a-b)**2).detach()
    total=0
    for label,rate in enumerate([.0009,.0006]):
        mask=(y==label).float()
        diff=torch.einsum('bij,b->ij',delta,mask)
        idx=diff[r,c].topk(math.ceil(len(r)*rate)).indices
        total=total+sum((mat[:,r[idx],c[idx]].abs().mean(1)*mask).mean() for mat in (a,b))
    return total

def select(logits,s):
    return logits.gather(-1,s[:,None]).squeeze(-1)
class Face(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(1280,160,1)
        self.embed=nn.Linear(160,64)
        self.head=nn.Linear(64,2)
    def feature(self,x):
        return F.relu(self.conv(x.float())).flatten(2)
    def score(self,f,s):
        z=self.embed(f.mean(-1))
        return z,select(self.head(z),s)
    def loss(self,x,y,s,style=True,metric=True):
        f=self.feature(x)
        if not style:
            z,a=self.score(f,s)
            bce=F.binary_cross_entropy_with_logits(a,y.float())
            return bce+.1*triplet(z,y,s,.6,2.) if metric else bce
        mu=f.mean(2,keepdim=True)
        std=f.var(2,correction=0,keepdim=True).add(1e-5).sqrt()
        same=(s[:,None]==s[None])&(y[:,None]==y[None])
        mix=F.normalize(torch.rand_like(same,dtype=torch.float)*same,p=1,dim=1)
        def combine(t):return (mix@t.squeeze(-1).detach()).unsqueeze(-1)
        g=F.relu((f-mu)/std*combine(std)+combine(mu))
        loss=whiten(f,g,y)
        for h in [f,g]:
            z,a=self.score(h,s)
            loss=loss+F.binary_cross_entropy_with_logits(a,y.float())
            if metric:loss=loss+.1*triplet(z,y,s,.6,2.)
        return loss
    def forward(self,x,s):
        return self.score(self.feature(x),s)[1]
    def response(self,x,s):
        f=self.feature(x)
        z,a=self.score(f,s)
        # Signed class logit. The derivative is constant over the 64 sites.
        row=(self.head.weight@self.embed.weight)[s]
        sign=torch.where(a>=0,1.,-1.)
        h=F.relu(torch.einsum('bi,bij->bj',row,f)*sign[:,None])
        h=h-h.amin(1,keepdim=True)
        return a,(h/h.amax(1,keepdim=True).clamp_min(1e-8)).view(-1,1,8,8),z
class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList(nn.Linear(1280,16) for j in range(7))
        self.head=nn.ModuleList(nn.Linear(16,2) for j in range(7))
    def forward(self,p,s):
        z=torch.stack([layer(p[:,j].float()) for j,layer in enumerate(self.enc)],1)
        a=torch.stack([select(layer(z[:,j]),s) for j,layer in enumerate(self.head)],1)
        return z,a
    def loss(self,p,y,s,metric=True):
        z,a=self(p,s)
        bce=F.binary_cross_entropy_with_logits(a,y.float()[:,None].expand_as(a))
        return bce+.1*triplet(z.transpose(0,1),y,s,1,1.5) if metric else bce
class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(112,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,2))
    def forward(self,v,s):return select(self.layers(v),s)
    def loss(self,v,y,s):return F.binary_cross_entropy_with_logits(self(v,s),y.float())
def weights(heat,boxes):
    # Fixed 16 x 16 grid in each box. No dependence on area or ground-truth label.
    axis=(torch.arange(16,device=heat.device)+.5)/16
    grid=torch.stack(torch.meshgrid(axis,axis,indexing='xy'),-1)
    lo=boxes[:,:,None,None,:2].float()
    hi=boxes[:,:,None,None,2:].float()
    grid=(lo+(hi-lo)*grid)/128-1
    vals=F.grid_sample(heat,grid.flatten(1,2),align_corners=False,padding_mode='border').view(-1,7,256)
    ranked=vals.sort(descending=True).values
    return torch.stack([ranked[:,:,:math.ceil(q*256)].mean(2) for q in [.4,.5,.6]],1)
