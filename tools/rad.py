"""RAD-DINO with small trainable adapters (LoRA) that scores patches of the lung crop for TB."""
import json,math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from transformers import Dinov2Model
R,DEV,DT,SIDE=16,'mps',torch.bfloat16,336
class Lora(nn.Module):
    def __init__(s,base): super().__init__(); s.base=base; s.a=nn.Parameter(torch.randn(R,base.in_features)/math.sqrt(base.in_features)); s.b=nn.Parameter(torch.zeros(base.out_features,R))
    def forward(s,x): return s.base(x)+F.linear(F.linear(F.dropout(x,.05,s.training),s.a.to(x.dtype)),s.b.to(x.dtype))
TOP=20
class Cells(nn.Module):
    """Scores each of 12 x 12 patches; the picture's score is the mean of its 20 most suspicious patches."""
    def __init__(s,first=6,start=None):
        super().__init__(); s.rad=Rad(first=first); s.first=first; s.head=nn.Linear(768,1); s.bias=nn.Parameter(torch.zeros(1)); s.scale=nn.Parameter(torch.ones(1))
        for p in [*s.rad.norm.parameters(),*s.rad.head.parameters()]: p.requires_grad=False
        if start is not None:
            with torch.no_grad(): s.head.weight.copy_(torch.from_numpy(start[0])[None]); s.head.bias.fill_(float(start[1]))
    def forward(s,x):
        h=s.rad.tokens(x)[:,1:].float(); n=int(h.shape[1]**.5); c=F.avg_pool2d(s.head(h)[...,0].reshape(-1,1,n,n),2)[:,0]; return c.flatten(1).topk(TOP,1)[0].mean(1)*s.scale+s.bias,c
    def small(s): return {k:v.detach().cpu() for k,v in s.state_dict().items() if k.endswith(('.a','.b')) or k.startswith(('head','bias','scale'))}
class Rad(nn.Module):
    def __init__(s,lora=True,first=0):
        super().__init__(); s.net=Dinov2Model.from_pretrained('raddino',attn_implementation='sdpa',torch_dtype=DT); s.first=first
        # this Mac's GPU garbles the position table when it is resized in half precision, so resize it once on the CPU in full precision
        e=s.net.embeddings; full=Dinov2Model.from_pretrained('raddino').embeddings
        with torch.no_grad(): e.position_embeddings=nn.Parameter(full.interpolate_pos_encoding(torch.zeros(1,(SIDE//14)**2+1,768),SIDE,SIDE).to(DT))
        for p in s.net.parameters(): p.requires_grad=False
        if lora:
            for i,l in enumerate(s.net.encoder.layer):
                if i<first: continue
                for m in list(l.modules()):
                    for n,c in list(m.named_children()):
                        if isinstance(c,nn.Linear): setattr(m,n,Lora(c))
        s.norm=nn.LayerNorm(768); s.head=nn.Linear(768,1)
    def tokens(s,x): return s.net(((x/255-.5307)/.2583).to(DT)).last_hidden_state   # x: 0..255, N x 3 x H x W
    def forward(s,x): return s.head(F.dropout(s.norm(s.tokens(x)[:,0].float()),.2,s.training))[:,0]
    def small(s): return {k:v.detach().cpu() for k,v in s.state_dict().items() if k.endswith(('.a','.b')) or k.startswith(('norm','head'))}
def aug(x,extra=None):   # x: N x 1 x H x W, 0..255; extra (boxes, lungs) gets the same turn and shift, nothing else
    n,_,H,W=x.shape; r=lambda a,b:torch.empty(n,1,1,1,device=x.device).uniform_(a,b); pick=lambda p:torch.rand(n,1,1,1,device=x.device)<p
    t=r(-.122,.122)[:,0,0,0]; z=r(.93,1.07)[:,0,0,0]; f=torch.where(pick(.5),-1.,1.)[:,0,0,0]; sh=r(-.1,.1)[:,0,0,0],r(-.1,.1)[:,0,0,0]
    x=x/255; grid=F.affine_grid(torch.stack([torch.stack([t.cos()*z*f,-t.sin()*z,sh[0]],1),torch.stack([t.sin()*z*f,t.cos()*z,sh[1]],1)],1),x.shape,align_corners=False); x=F.grid_sample(x,grid,align_corners=False)
    if extra is not None: extra=F.grid_sample(extra,grid,align_corners=False)
    q=pick(.5); x=torch.where(q,((x*r(.8,1.2)).clamp(0,1)-.5)*r(.8,1.2)+.5,x); x=torch.where(pick(.4),x.clamp(1e-4,1)**torch.exp(r(-.4,.4)),x)
    k=int(H*np.random.uniform(.3,.8)); x=torch.where(pick(.35),F.interpolate(F.interpolate(x,(k,k),mode='bilinear',align_corners=False,antialias=False),(H,W),mode='bilinear',align_corners=False),x)
    g=torch.exp(-torch.arange(-3,4,device=x.device)**2/2/np.random.uniform(.4,1.6)**2); g=g/g.sum(); x=torch.where(pick(.3),F.conv2d(F.conv2d(x,g.view(1,1,1,7),padding=(0,3)),g.view(1,1,7,1),padding=(3,0)),x)
    s=torch.fft.rfft2(x); x=torch.where(pick(.3),torch.fft.irfft2(s*(1+.3*(torch.rand(s.shape,device=x.device)*2-1)),s=(H,W)),x)
    x=x.repeat(1,3,1,1); k=int(np.random.choice((1,3,5,7))); w=torch.randn(3*n,3,k,k,device=x.device)/math.sqrt(3*k*k); y=F.conv2d(((x-.53)/.26).reshape(1,3*n,H,W),w,padding=k//2,groups=n).reshape(n,3,H,W)*.26+.53
    a=r(0,1); x=torch.where(pick(.3),a*y+(1-a)*x,x); x=x*255+torch.randn_like(x)*r(0,4); return x if extra is None else (x,extra)
if __name__=='__main__':   # check: the GPU in half precision must agree with the CPU in full precision
    import os; from pool import *; x=torch.from_numpy(np.ascontiguousarray(Shard('TBXval').crop[[0,300,900,1500]])).float()[:,None].repeat(1,3,1,1)
    ref=Dinov2Model.from_pretrained('raddino').eval(); m=Rad(lora=False).to(DEV).eval()
    with torch.no_grad(): a=ref((x/255-.5307)/.2583).last_hidden_state; b=m.tokens(x.to(DEV)).float().cpu()
    c=F.cosine_similarity(a,b,dim=-1); print('CPU and GPU agree: CLS',c[:,0].min().item(),'patches',c[:,1:].min().item()); assert c.min()>.98
