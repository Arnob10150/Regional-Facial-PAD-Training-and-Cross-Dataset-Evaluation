import argparse,json,random
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_tensor,normalize


def resize(img,size):
    return normalize(to_tensor(img.resize((size,size),Image.Resampling.BILINEAR)),
                     [.485,.456,.406],[.229,.224,.225])

def sample(img,rects,label):
    w,h=img.size
    crops,boxes=[],[]
    if len(rects)!=7 or label not in (0,1):
        raise ValueError('expected seven rectangles and a binary label')
    for x,y,r,b in rects:
        x,y,r,b=max(0,x),max(0,y),min(w,r),min(h,b)
        if x>=r or y>=b:
            raise ValueError('invalid rectangle')
        crops.append(resize(img.crop((x,y,r,b)),64))
        boxes.append([256*x//w,256*y//h,(256*r+w-1)//w,(256*b+h-1)//h])
    return resize(img,256),torch.stack(crops),torch.tensor(boxes),label

class Portraits:
    def __init__(self,root,rows):
        self.root,self.rows=root,rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(self.root/row['file']) as im:
            return sample(im.convert('RGB'),row['boxes'],row['label'])

def metrics(y,s,t):
    a=s[y==1]
    b=s[y==0]
    if not len(a) or not len(b):
        raise ValueError('both classes required')
    def rates(t):
        return (a<t).float().mean().item()*100,(b>=t).float().mean().item()*100
    ap,bp=rates(t)
    curve=[rates(u) for u in sorted(set(s.tolist()+[float('inf')]))]
    for (l,r),(u,v) in zip(curve,curve[1:]):
        if l<=r and u>=v:
            eer=l+(u-l)*(r-l)/(u-v+r-l)
            break
    return dict(APCER=ap,BPCER=bp,ACER=(ap+bp)/2,EER=eer,
                accuracy=100*(s.ge(t)==y.bool()).float().mean().item(),
                TDR_at_FDR_le_1=max(100-i for i,j in curve if j<=1))

