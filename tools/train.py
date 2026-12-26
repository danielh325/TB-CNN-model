"""Train the TB model. usage: train.py <paper|balanced|chest> [epochs_head epochs_full]
paper    = the notebook's recipe: ImageNet start, MixStyle on the last feature map, natural sampling
balanced = same network, but MixStyle also after the first two blocks, scanner-style augmentation, and sampling that
           shows both labels from NLM (the only source that has both) as often as the single-label sources
chest    = balanced, starting from TorchXRayVision chest X-ray weights instead of ImageNet"""
import sys,time,json,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,torchvision
from sklearn.metrics import roc_auc_score
kind=sys.argv[1]; EH,EF=(int(a) for a in (sys.argv[2:4] or (2,7)))
torch.manual_seed(2); np.random.seed(2); dev='mps'
d=np.load('cache.npz',allow_pickle=False); X=torch.from_numpy(d['X']); y=d['y'].astype('f4'); s=d['s']
rng=np.random.default_rng(2); part=np.full(len(y),'ext  ')
for src in ('NLM','RSNA','Belarus'):
    for l in (0,1):
        i=rng.permutation(np.where((s==src)&(y==l))[0]); n=len(i); part[i[:int(.8*n)]]='train'; part[i[int(.8*n):int(.9*n)]]='val  '; part[i[int(.9*n):]]='test '
part=np.char.strip(part)
# exact copies must not sit on both sides of the split
T=d['X'][:,::7,::7].reshape(len(y),-1).astype('f4'); T-=T.mean(1,keepdims=True); T/=np.linalg.norm(T,axis=1,keepdims=True)
M=np.load('masks.npz'); ok=M['m'].mean((1,2))>.2; at=np.full(len(y),-1); at[M['i'][ok]]=np.where(ok)[0]; mask=torch.from_numpy(M['m'])
part[(part=='train')&(at<0)]='unused'  # train only on pictures whose lungs were outlined
tr=np.where(part=='train')[0]; ho=np.where((part=='val')|(part=='test'))[0]; part[ho[(T[ho]@T[tr].T).max(1)>.98]]='drop'
class Mix(nn.Module):
    def __init__(s,p=.5,a=.3): super().__init__(); s.p=p; s.a=a
    def forward(s,x):
        if not s.training or torch.rand(1).item()>s.p: return x
        m=x.mean((2,3),keepdim=True); v=(x.var((2,3),keepdim=True)+1e-5).sqrt(); j=torch.randperm(len(x),device=x.device)
        l=torch.distributions.Beta(s.a,s.a).sample((len(x),1,1,1)).to(x.device)
        return (x-m)/v*(l*v+(1-l)*v[j])+l*m+(1-l)*m[j]
class Net(nn.Module):
    def __init__(s,kind):
        super().__init__(); s.kind=kind
        if kind=='chest':
            import torchxrayvision as xrv; s.f=torch.load('weights/txrv-all.pt',map_location='cpu',weights_only=False).features
        else:
            m=torchvision.models.densenet121(); sd=torch.load('weights/densenet121-a639ec97.pth',map_location='cpu',weights_only=True)
            import re; pat=re.compile(r'^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$')
            m.load_state_dict({(pat.match(k).group(1)+pat.match(k).group(2) if pat.match(k) else k):v for k,v in sd.items()}); s.f=m.features
        s.early=Mix() if kind!='paper' else nn.Identity(); s.late=Mix() if kind=='paper' else nn.Identity()
        s.b0=nn.BatchNorm1d(2048); s.l1=nn.Linear(2048,256); s.b1=nn.BatchNorm1d(256); s.l2=nn.Linear(256,1)
    def inp(s,x):  # x is 0..255 grey, Nx1xHxW
        if s.kind=='chest': return (x/255*2-1)*1024
        x=x/255; return torch.cat([(x-m)/t for m,t in ((.485,.229),(.456,.224),(.406,.225))],1)
    def feat(s,x):
        x=s.inp(x)
        for n,l in s.f.named_children():
            x=l(x)
            if n in('transition1','transition2'): x=s.early(x)
        return s.late(F.relu(x))
    def where(s,a):
        # for one picture the head is a straight line, so every one of the 7x7 cells has an exact share in the score
        top=a.amax((2,3)); n=lambda b,v:F.batch_norm(v,b.running_mean,b.running_var,b.weight,b.bias); on=(s.l1(n(s.b0,torch.cat([a.mean((2,3)),top],1)))>0).float()
        w=((s.l2.weight*s.b1.weight/torch.sqrt(s.b1.running_var+s.b1.eps))*on)@(s.l1.weight*s.b0.weight/torch.sqrt(s.b0.running_var+s.b0.eps))
        peak=(a>=top[:,:,None,None]).float(); peak=peak/peak.sum((2,3),keepdim=True); return (w[:,:1024,None,None]*a/49+w[:,1024:,None,None]*a*peak).sum(1)
    def forward(s,x,maps=False):
        a=s.feat(x); m=s.where(a) if maps else None; h=torch.cat([a.mean((2,3)),a.amax((2,3))],1); h=F.dropout(s.b0(h),.4,s.training)
        o=s.l2(F.dropout(s.b1(F.relu(s.l1(h))),.4,s.training))[:,0]; return (o,m) if maps else o
def swap(x,m):
    # keep the lungs, take everything around them from another picture; then stick white labels anywhere, on sick and healthy alike
    n=len(x); v=lambda q:q.view(-1,1,1,1); soft=F.avg_pool2d(m.float()[:,None],9,1,4); do=v((torch.rand(n,device=x.device)<.8).float())
    x=x*(1-do*(1-soft))+x[torch.randperm(n,device=x.device)]*do*(1-soft)
    yy,xx=torch.meshgrid(torch.arange(224,device=x.device),torch.arange(224,device=x.device),indexing='ij')
    for _ in range(2):
        u=torch.rand(6,n,device=x.device); w,h=8+u[0]*70,6+u[1]*28; cx,cy=u[2]*224,torch.where(u[5]<.7,torch.where(u[3]<.5,u[3]*60,224-(u[3]-.5)*60),u[3]*224)
        box=((xx-v(cx)[:,0]).abs()<v(w)[:,0]/2)&((yy-v(cy)[:,0]).abs()<v(h)[:,0]/2)&(v(u[4])[:,0]<.35); x=torch.where(box[:,None],torch.full_like(x,235.),x)
    # uneven light, like a photo of a film
    g=torch.rand(3,n,device=x.device)-.5; return x+70*(v(g[0])*(xx/224-.5)+v(g[1])*(yy/224-.5))*v((g[2]>0).float())
def aug(x,mask):
    n=len(x); r=lambda a,b:torch.empty(n,device=x.device).uniform_(a,b); strong=kind!='paper'
    t=r(-.31,.31)*(.6 if strong else 1); z=r(.88 if strong else .9,1.12 if strong else 1.1); fl=torch.where(r(0,1)<.5,-1.,1.); sh=.06 if strong else 0
    th=torch.stack([torch.stack([t.cos()*z*fl,-t.sin()*z,r(-sh,sh)],1),torch.stack([t.sin()*z*fl,t.cos()*z,r(-sh,sh)],1)],1)
    x,mask=F.grid_sample(torch.cat([x,mask.float()[:,None]],1),F.affine_grid(th,(n,2,224,224),align_corners=False),align_corners=False,padding_mode='zeros').split(1,1); v=lambda q:q.view(-1,1,1,1)
    m=x.mean((1,2,3),keepdim=True); x=(x-m)*v(r(.9,1.1))+m+255*v(r(-.08,.08))
    if strong:   # different machines: gamma, contrast, sharpness, noise
        x=(x.clamp(0,255)/255)**v(torch.exp(r(-.45,.45))); k=int(np.random.choice([1,1,2,3])); 
        if k>1: x=F.interpolate(F.avg_pool2d(x,k),x.shape[2:],mode='bilinear',align_corners=False)
        x=(x-.5)*v(r(.75,1.25))+.5+torch.randn_like(x)*.02*v(r(0,1)); x=x*255
    return x.clamp(0,255),mask
@torch.no_grad()
def pred(m,i):
    m.eval(); return torch.cat([m(X[i[k:k+96]].to(dev).float()[:,None]) for k in range(0,len(i),96)]).sigmoid().cpu().numpy()
def auc(m,sel): i=np.where(sel)[0]; p=pred(m,i); return round(float(roc_auc_score(y[i],p)),4),i,p
net=Net(kind).to(dev); best=(-1,None); w=np.ones(len(tr))
if kind!='paper':
    for (src,l),q in {('NLM',0):.3,('NLM',1):.3,('RSNA',0):.2,('Belarus',1):.2}.items(): k=(s[tr]==src)&(y[tr]==l); w[k]=q/k.sum()
w/=w.sum(); pw=float((y[tr]==0).sum()/(y[tr]==1).sum()) if kind=='paper' else 1.; loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw).to(dev))
NLMv=(s=='NLM')&(part=='val'); B=32; steps=len(tr)//B
for ep in range(EH+EF):
    full=ep>=EH
    if ep in (0,EH):
        for n,q in net.f.named_parameters(): q.requires_grad=full and n.startswith(('denseblock3','transition3','denseblock4','norm5'))
        opt=torch.optim.AdamW([{'params':[q for n,q in net.named_parameters() if not n.startswith('f.')],'lr':1e-3 if not full else 3e-4}]+([{'params':[q for q in net.f.parameters() if q.requires_grad],'lr':1e-4}] if full else []),weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,(EF if full else EH)*steps)
    t0=time.time(); net.train(); 
    net.f.eval()  # keep the pretrained batch statistics
    tot=0.; seen=.4
    order=rng.permutation(tr) if kind=='paper' else rng.choice(tr,size=len(tr),p=w)
    for k in range(steps):
        i=order[k*B:k*B+B]; m=mask[at[i]].to(dev); x=swap(X[i].to(dev).float()[:,None],m); t=torch.from_numpy(y[i]*.96+.02).to(dev)
        gone=torch.rand(len(i),device=dev)<.12; f=m.float()[:,None]; x=torch.where(gone[:,None,None,None],x*(1-f)+f*((x*(1-f)).sum((2,3),keepdim=True)/(1-f).sum((2,3),keepdim=True).clamp(min=1)),x); t=torch.where(gone,torch.full_like(t,.5),t)  # no lungs, no opinion
        x,m=aug(x,m); o,ev=net(x,True); ev=F.relu(ev); out=((ev*(1-F.avg_pool2d(m,32)[:,0]).clamp(0,1)).sum((1,2))/(ev.sum((1,2))+1e-3))[~gone].mean(); l=loss(o,t)+(1. if full else 0.)*out; seen=.95*seen+.05*out.item(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if k%10==0: tot+=l.item()
        if k==20: print(kind,ep,f'{20*B/(time.time()-t0):.0f} images/s',flush=True)
    a=auc(net,NLMv)[0]; v=auc(net,part=='val')[0]; print(kind,ep,'full' if full else 'head',f'loss {tot/(steps/10):.3f} evidence outside lungs {seen:.2f} val {v} val-NLM {a} {time.time()-t0:.0f}s',flush=True)
    best=(a+.2*v,{k:q.detach().cpu().clone() for k,q in net.state_dict().items()})
net.load_state_dict(best[1]); torch.save(best[1],f'tb-{kind}.pt')
P=pred(net,np.arange(len(y))); np.savez(f'pred-{kind}.npz',P=P,part=part)
print('RESULT',kind,{n:auc(net,q)[0] for n,q in {'test (all sources)':part=='test','test NLM only':(s=='NLM')&(part=='test'),'val+test NLM':(s=='NLM')&((part=='test')|(part=='val')),'Pakistan (outside)':s=='Pakistan'}.items()})
