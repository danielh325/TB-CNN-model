"""Fine-tune RAD-DINO to mark TB patches. Trains on TBX11K only; checked on TBX11K validation and on three sources it never trains on. usage: train_big.py <steps> <first layer> <tag>"""
import sys,time,numpy as np,torch; from rad import *; from pool import *; from cells import *
from sklearn.metrics import roc_auc_score as auc
torch.manual_seed(5); rng=np.random.default_rng(5); STEPS,FIRST,tag=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; B=8
T=Shard('TBXtrain'); bx,lg=boxes('TBXtrain',48),lungs('TBXtrain',48); G=[np.where((T.y==1)&(bx.max((1,2))>.5))[0],np.where((T.y==0)&~T.sick)[0],np.where(T.sick)[0]]; share=np.cumsum([.42,.24,.34])
def batch():
    i=[int(rng.choice(G[g])) for g in np.searchsorted(share,rng.random(B)*.9999)]; t=lambda a:torch.from_numpy(np.stack(a)).to(DEV).float()
    e=F.interpolate(torch.stack([t([bx[k] for k in i]),t([lg[k] for k in i])],1),(336,336),mode='bilinear',align_corners=False); x,e=aug(t([T.crop[k] for k in i])[:,None],e); e=F.avg_pool2d(e,28); return x,e[:,0],e[:,1],t(T.y[i])
m=Cells(FIRST,[np.load('probe.npz')['boxes_+_other_pictures'+k] for k in('-W','-b')]).to(DEV); H=[m.head.weight,m.head.bias,m.bias,m.scale]
opt=torch.optim.AdamW([{'params':[p for n,p in m.rad.named_parameters() if p.requires_grad],'lr':1e-4},{'params':H,'lr':3e-4}],weight_decay=.01); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min(1,(k+1)/60)*(.02+.98*.5*(1+math.cos(math.pi*min(1,k/STEPS)))))
r=np.random.default_rng(1); some=lambda n,f,k:(n,np.sort(r.permutation(np.where(f(Shard(n)))[0])[:k])); D=[some('TBXval',lambda s:s.y==1,100),some('TBXval',lambda s:(s.y==0)&~s.sick,100),some('TBXval',lambda s:s.sick,100),some('NLM',lambda s:s.y==1,100),some('NLM',lambda s:s.y==0,100),some('Belarus',lambda s:s.y==1,100),some('RSNA',lambda s:s.y==0,100)]
@torch.no_grad()
def check():
    m.eval(); P=[]
    for n,i in D: a=Shard(n).crop; P.append(torch.cat([m(torch.from_numpy(np.stack([a[j] for j in i[k:k+20]])).to(DEV).float()[:,None].repeat(1,3,1,1))[0] for k in range(0,len(i),20)]).cpu().numpy())
    g=lambda a,b:round(float(auc(np.r_[np.ones(len(P[a])),np.zeros(len(P[b]))],np.r_[P[a],P[b]])),4); return f'validation: healthy {g(0,1)} other illness {g(0,2)} | never trained on: NLM {g(3,4)} Belarus/RSNA {g(5,6)}'
t0=time.time(); print('start',check(),f'{time.time()-t0:.0f}s',flush=True); t0=time.time(); L=[]
for k in range(STEPS):
    m.train(); x,b,l,y=batch(); s,c=m(x); inb,free=(b>.5).float(),((b<.02)&(l>.3)).float(); ce=lambda t:F.binary_cross_entropy_with_logits(c,torch.full_like(c,t),reduction='none'); per=lambda e,w:(e*w).sum((1,2))/w.sum((1,2)).clamp(min=1)
    cell=(per(ce(.975),inb)*y+per(ce(.025),free)).mean(); pic=F.binary_cross_entropy_with_logits(s,y*.95+.025); opt.zero_grad(set_to_none=True); (cell+pic).backward(); nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.); opt.step(); sch.step()
    if k%10==0: L.append((cell.item(),pic.item()))
    if k in(20,) or (k+1)%100==0: print(k+1,'patch loss %.3f picture loss %.3f'%tuple(np.mean(L[-20:],0)),f'{(k+1)*B/(time.time()-t0):.1f} pictures/s {time.time()-t0:.0f}s',flush=True)
    if (k+1)%300==0 or k+1==STEPS: print('  ',check(),flush=True); torch.save({'first':FIRST,'w':m.small(),'cells':True},f'cells-{tag}-{k+1}.pt')
