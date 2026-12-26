"""Compare recipes on frozen RAD-DINO features. Train: TBX11K train only. Pick on: the public database (three sources never trained on here) + TBX11K validation. Outside hospitals are printed only with --final."""
import sys,os,numpy as np,torch; from pool import *; from cells import *; from sklearn.metrics import roc_auc_score as auc
rng=np.random.default_rng(0); torch.manual_seed(0); torch.set_num_threads(4)
def fit(X,y,w,l2=1e-3,it=60):
    mu,sd=X.mean(0),X.std(0)+1e-6; X=torch.from_numpy((X-mu)/sd); y=torch.from_numpy(y.astype('f4')); w=torch.from_numpy((w/w.sum()).astype('f4')); W=torch.zeros(X.shape[1],requires_grad=True); b=torch.zeros(1,requires_grad=True)
    o=torch.optim.LBFGS([W,b],max_iter=it,line_search_fn='strong_wolfe')
    def c(): o.zero_grad(); l=(w*torch.nn.functional.binary_cross_entropy_with_logits(X@W+b,y,reduction='none')).sum()+l2*(W*W).sum(); l.backward(); return l
    o.step(c); W=W.detach().numpy()/sd; return W,b.item()-(W*mu).sum()
T=Shard('TBXtrain'); y=T.y; cls=np.load('feats/TBXtrain-cls.npy'); g=np.load('feats/TBXtrain-grid.npy',mmap_mode='r'); bx,lg=boxes('TBXtrain').reshape(len(T),-1),lungs('TBXtrain').reshape(len(T),-1)
print('cells in boxes',(bx>.5).sum(),'per TB picture',(bx>.5).sum(1)[y==1].mean().round(1))
w=np.where(y==1,.5/(y==1).sum(),np.where(T.sick,.25/T.sick.sum(),.25/((y==0)&~T.sick).sum())); M={'CLS':('cls',fit(cls,y,w))}
def cells(same_only):
    X,Y,W=[],[],[]
    for k in range(len(T)):
        if y[k]==1:
            p=np.where(bx[k]>.5)[0]; q=np.where((bx[k]==0)&(lg[k]>.3))[0]
            if len(p)==0 or len(q)==0: continue
            i=np.r_[p,q]; X.append(np.asarray(g[k])[i]); Y+=[1]*len(p)+[0]*len(q); W+=[.5/len(p)]*len(p)+[(.5 if same_only else .2)/len(q)]*len(q)
        elif not same_only:
            q=np.where(lg[k]>.3)[0]
            if len(q)==0: continue
            q=rng.choice(q,min(8,len(q)),replace=False); X.append(np.asarray(g[k])[q]); W+=[(.15*600/1800 if T.sick[k] else .15*600/1200)/len(q)]*len(q); Y+=[0]*len(q)
    return np.concatenate(X).astype('f4'),np.array(Y),np.array(W)
M['boxes, same picture only']=('grid',fit(*cells(True))); M['boxes + other pictures']=('grid',fit(*cells(False)))
def score(n):
    c=np.load(f'feats/{n}-cls.npy'); g=np.load(f'feats/{n}-grid.npy',mmap_mode='r'); l=lungs(n).reshape(len(c),-1); o={}
    for k,(v,(W,b)) in M.items():
        if v=='cls': o[k]=c@W+b; continue
        s=np.concatenate([np.asarray(g[i:i+200]).astype('f4')@W+b for i in range(0,len(g),200)]); s=np.where(l>.3,s,-99.); z=np.sort(s,1)[:,::-1]
        for t in(3,8,20): o[f'{k}, top {t}']=z[:,:t].clip(-20).mean(1)
        q=np.array([np.median(r[r>-50]) if (r>-50).any() else 0 for r in s]); o[f'{k}, top 8 minus middle']=z[:,:8].clip(-20).mean(1)-q
    return o
S={n:score(n) for n in('TBXval','NLM','Belarus','RSNA')}; V=Shard('TBXval'); N=Shard('NLM')
out=[n for n in OUT if '--final' in sys.argv and os.path.exists(f'feats/{n}-cls.npy')]; S.update({n:score(n) for n in out})
print(f'{"":42}TBXval  healthy other | unseen database: NLM   Belarus/RSNA | '+' '.join(out))
for k in S['TBXval']:
    v=S['TBXval'][k]; a=lambda n:auc(Shard(n).y,S[n][k])
    print(f'{k:42}{auc(V.y,v):.3f}  {auc(V.y[~V.sick],v[~V.sick]):.3f}  {auc(V.y[(V.y==1)|V.sick],v[(V.y==1)|V.sick]):.3f} |  {a("NLM"):.3f}  {auc(np.r_[np.ones(len(S["Belarus"][k])),np.zeros(len(S["RSNA"][k]))],np.r_[S["Belarus"][k],S["RSNA"][k]]):.3f} | '+' '.join(f'{a(n):.3f}' for n in out))
np.savez('probe.npz',**{k.replace(' ','_')+x:v for k,(t,wb) in M.items() for x,v in zip(('-W','-b'),wb)})
