"""Which explanation can be trusted for this TB model? Compares maps on TB X-rays from Pakistan the model never trained on.
drop     cover the 5 most important of 49 cells (10% of the picture): how far does the score fall? Higher is more faithful.
lungs    share of the map that lies on the lungs.
steady   agreement of the map after a tiny shift and brightness change. Higher is better.
random   agreement of the map with one from a network whose last layers were scrambled. Lower is better: the map should depend on what was learned."""
import sys,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,copy
name=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 48; sys.argv=['train.py','chest']; g={}; exec(open('train.py').read().split('def swap')[0],g)
X,y,s,M=g['X'],g['y'],g['s'],g['M']; net=g['Net']('chest'); net.load_state_dict(torch.load(f'tb-{name}.pt',map_location='cpu')); net=net.eval().to('mps')
for p in net.parameters(): p.requires_grad=False
ok=M['m'].mean((1,2))>.2; I,K=M['i'][ok],torch.from_numpy(M['m'][ok]).float()[:,None]; q=(s[I]=='Pakistan')&(y[I]==1)
i=I[q]; x=X[i].float()[:,None]; k=K[torch.from_numpy(q)]
def logit(v,m=net):
    with torch.no_grad(): return torch.cat([m(v[a:a+64].to('mps')) for a in range(0,len(v),64)]).cpu()
o=logit(x); j=torch.argsort(-o)[:int(len(o)*.8)]; j=j[torch.randperm(len(j),generator=torch.Generator().manual_seed(0))[:N]]; x,k,o=x[j],k[j],o[j]
r=torch.arange(-40,41).float(); w=torch.exp(-r**2/2/16**2); w/=w.sum()
def blur(v): v=F.conv2d(F.pad(v,(40,40,0,0),mode='reflect'),w[None,None,None]); return F.conv2d(F.pad(v,(0,0,40,40),mode='reflect'),w[None,None,:,None])
covers={'blur':blur,'grey':lambda v:v.mean((2,3),keepdim=True).expand_as(v)}
cell=lambda m:F.adaptive_avg_pool2d(m[:,None],7)[:,0]
up=lambda c:F.interpolate(c[:,None].float(),(224,224),mode='nearest')
def grads(v,m,layer=None):
    out=[]
    for a in range(0,len(v),16):
        z=v[a:a+16].to('mps'); keep={}
        h=[l.register_forward_hook(lambda _,__,t,n=n:(t.requires_grad_() if not t.requires_grad else None,t.retain_grad(),keep.__setitem__(n,t))[-1]) for n,l in m.f.named_children() if n in ('denseblock1','denseblock3','norm5')]
        z.requires_grad_(); m(z).sum().backward(); [e.remove() for e in h]
        out.append({**{n:(t.detach().cpu(),t.grad.cpu()) for n,t in keep.items()},'x':(z.detach().cpu(),z.grad.cpu())})
    return {n:tuple(torch.cat([d[n][c] for d in out]) for c in (0,1)) for n in out[0]}
def gradcam(v,m): a,d=grads(v,m)['norm5']; a=F.relu(a); return F.relu((d.mean((2,3),keepdim=True)*a).sum(1))
def gradcampp(v,m):
    a,d=grads(v,m)['norm5']; a=F.relu(a); al=d**2/(2*d**2+(a*d**3).sum((2,3),keepdim=True)+1e-9); return F.relu(((al*F.relu(d)).sum((2,3),keepdim=True)*a).sum(1))
def hires(v,m): a,d=grads(v,m)['norm5']; return F.relu((d*F.relu(a)).sum(1))
def layer3(v,m): a,d=grads(v,m)['denseblock3']; return F.relu((F.relu(d)*a).sum(1))
def ig(v,m,n=8):
    b=blur(v); t=0
    for c in range(n): t=t+grads(b+(v-b)*(c+.5)/n,m)['x'][1]
    return F.avg_pool2d(((v-b)*t/n).clamp(min=0),15,1,7)[:,0]
def occlusion(v,m,size=48,cover=blur):
    b=cover(v); base=logit(v,m); out=torch.zeros(len(v),7,7)
    for r_ in range(7):
        for c in range(7):
            y0,x0=r_*32+16-size//2,c*32+16-size//2; z=v.clone(); s_=(slice(None),slice(None),slice(max(0,y0),y0+size),slice(max(0,x0),x0+size)); z[s_]=b[s_]; out[:,r_,c]=base-logit(z,m)
    return out.clamp(min=0)
def rise(v,m,n=100):
    G=torch.Generator().manual_seed(1); b=blur(v); t=torch.zeros(len(v),224,224); c=torch.zeros(224,224)
    for _ in range(n):
        q_=F.interpolate((torch.rand(1,1,8,8,generator=G)<.5).float(),(256,256),mode='bilinear'); a,e=torch.randint(0,32,(2,),generator=G); q_=q_[:,:,a:a+224,e:e+224]; t+=torch.sigmoid(logit(b+(v-b)*q_,m))[:,None,None]*q_[0]; c+=q_[0,0]
    t=t/c; return (t-t.amin((1,2),keepdim=True))

wrong=copy.deepcopy(net); torch.manual_seed(5)
for n_,p in wrong.named_parameters():
    if n_.startswith(('f.denseblock4','l1','l2')) and p.ndim>1: p.data=p.data.flatten()[torch.randperm(p.numel(),device='cpu').to(p.device)].view_as(p)
def rank(a): return a.flatten(1).argsort(1).argsort(1).float()
def agree(a,b): a,b=rank(cell(a)),rank(cell(b)); a-=a.mean(1,keepdim=True); b-=b.mean(1,keepdim=True); return ((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+1e-9)).mean().item()
def drop(c,n=5):
    top=torch.zeros(len(c),49).scatter_(1,c.flatten(1).argsort(1,descending=True)[:,:n],1.).view(-1,7,7); m=up(top); return [(o-logit(x*(1-m)+f(x)*m)).mean().item() for f in covers.values()]
moved=(torch.roll(x,(3,-3),(2,3))*1.04).clamp(0,255); n7=F.avg_pool2d(k,32)[:,0]
G=torch.Generator().manual_seed(2); rnd=[drop(torch.rand(len(x),7,7,generator=G)) for _ in range(3)]; print(f'{len(x)} X-rays, average raw score {o.mean():.2f}'); print(f"{'random cells':22} drop blur {np.mean([a for a,_ in rnd]):.2f} grey {np.mean([b for _,b in rnd]):.2f}  lungs {n7.mean():.0%}"); a=drop(n7+torch.rand_like(n7)*.01); print(f"{'random lung cells':22} drop blur {a[0]:.2f} grey {a[1]:.2f}")

S=slice(0,12); speed=time.time(); logit(x); print(f'{len(x)/(time.time()-speed):.0f} pictures a second',flush=True)
for n_,f in {'Grad-CAM':gradcam,'Grad-CAM++':gradcampp,'HiResCAM (exact)':hires,'LayerCAM, finer layer':layer3,'Integrated gradients':ig,'Covering (occlusion)':occlusion,'RISE':rise}.items():
    t=time.time(); m=f(x,net); c=cell(m); a=drop(c); u=m if m.shape[-1]==224 else F.interpolate(m[:,None],(224,224),mode='bilinear')[:,0]; l=((u*k[:,0]).sum((1,2))/u.sum((1,2)).clamp(min=1e-9)).mean().item(); e1,e2=agree(m[S],f(moved[S],net)),agree(m[S],f(x[S],wrong)); t=time.time()-t
    print(f'{n_:22} drop blur {a[0]:.2f} grey {a[1]:.2f}  lungs {l:.0%}  steady {e1:.2f}  random {e2:.2f}  ({t:.0f}s)',flush=True); np.savez(f'map-{n_.split()[0]}.npz',c=c.numpy())
