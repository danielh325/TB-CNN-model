"""Teach the findings model to also say where the lungs are, so the page can crop to them. Only a small new output is trained; the 18 findings do not change. Writes box.pt"""
import json,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F; from pool import *
class Box(nn.Module):   # on the findings model's last 7 x 7 x 1024 layer -> top, left, bottom, right, as shares of the picture
    def __init__(s): super().__init__(); s.a=nn.Conv2d(1024,64,1); s.b=nn.Linear(64*49,256); s.c=nn.Linear(256,4)
    def forward(s,a): return s.c(F.relu(s.b(F.relu(s.a(a)).flatten(1)))).sigmoid()
def overlap(p,q): t=torch.minimum(p[:,2:],q[:,2:])-torch.maximum(p[:,:2],q[:,:2]); i=t.clamp(min=0).prod(1); z=lambda b:(b[:,2:]-b[:,:2]).clamp(min=0).prod(1); return i/(z(p)+z(q)-i)
if __name__=='__main__':
    torch.manual_seed(0); rng=np.random.default_rng(0); dev='mps'; net=torch.load('weights/txrv-all.pt',map_location='cpu',weights_only=False).features.eval().to(dev); f=lambda x:F.relu(net((x/255*2-1)*1024)); box=lambda n:np.array(json.load(open(f'shards/{n}.json'))['box'],'f4')
    D={n:(Shard(n),box(n)) for n in(*TRAIN,*VAL,*OUT)}; found=lambda n:np.where((D[n][1][:,2]-D[n][1][:,0])*(D[n][1][:,3]-D[n][1][:,1])<.999)[0]; I=[(n,int(i)) for n in TRAIN for i in found(n)]; m=Box().to(dev); STEPS=1500; B=32; opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS); t0=time.time(); L=[]
    @torch.no_grad()
    def test(n,k=300):
        m.eval(); i=np.sort(np.random.default_rng(1).permutation(found(n))[:k]); s,b=D[n]; p=torch.cat([m(f(torch.from_numpy(s.full[i[j:j+50]]).to(dev).float()[:,None])) for j in range(0,len(i),50)]).cpu(); return overlap(p,torch.from_numpy(b[i])).numpy()
    for k in range(STEPS):
        m.train(); j=[I[q] for q in rng.integers(0,len(I),B)]; x=torch.from_numpy(np.stack([D[n][0].full[i] for n,i in j])).to(dev).float()[:,None]; b=torch.from_numpy(np.stack([D[n][1][i] for n,i in j])).to(dev); r=lambda a,c:torch.empty(B,device=dev).uniform_(a,c)
        zy=torch.exp(r(-.3,.25)); zx=zy*torch.exp(r(-.12,.12)); ty,tx=r(-.2,.2),r(-.2,.2); fl=torch.where(r(0,1)<.5,-1.,1.); o=torch.zeros(B,device=dev); x=F.grid_sample(x,F.affine_grid(torch.stack([torch.stack([zx*fl,o,tx],1),torch.stack([o,zy,ty],1)],1),x.shape,align_corners=False),align_corners=False)
        c=b*2-1; y0,y1=(c[:,0]-ty)/zy,(c[:,2]-ty)/zy; xa,xb=(c[:,1]-tx)/(zx*fl),(c[:,3]-tx)/(zx*fl); t=((torch.stack([y0,torch.minimum(xa,xb),y1,torch.maximum(xa,xb)],1)+1)/2).clamp(0,1)
        x=(255*(x/255).clamp(0,1)**torch.exp(r(-.5,.5)).view(-1,1,1,1)*r(.7,1.1).view(-1,1,1,1)+r(-10,25).view(-1,1,1,1)).clamp(0,255)
        with torch.no_grad(): a=f(x)
        p=m(a); l=F.smooth_l1_loss(p,t,beta=.02)*10+(1-overlap(p,t)).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step(); L.append(l.item())
        if (k+1)%300==0: v=test('TBXval'); print(k+1,f'loss {np.mean(L[-100:]):.3f}  overlap with the lung outliner on validation: average {v.mean():.3f}, worst 1 in 100 {np.percentile(v,1):.3f}  {time.time()-t0:.0f}s',flush=True)
    torch.save({k:v.cpu() for k,v in m.state_dict().items()},'box.pt')
    for n in OUT: v=test(n); print(f'{n:11} average {v.mean():.3f}, worst 1 in 100 {np.percentile(v,1):.3f}')
