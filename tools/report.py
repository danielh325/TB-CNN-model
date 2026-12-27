"""Table per outside hospital, with 95% ranges from resampling (by patient where patients are known). usage: report.py <tag> [cut-off as a raw score]"""
import sys,numpy as np; from pool import *; from sklearn.metrics import roc_auc_score
def auc(y,p): return roc_auc_score(y,p)
def row(y,p,cut,pat=None,n=600,seed=0):
    r=np.random.default_rng(seed); ids=np.array(pat) if pat is not None and any(pat) else np.arange(len(y)).astype(str); u,inv=np.unique(ids,return_inverse=True); by=[np.where(inv==i)[0] for i in range(len(u))] if len(u)<len(y) else None; B=[]
    for _ in range(n):
        i=np.concatenate([by[j] for j in r.integers(0,len(u),len(u))]) if by else r.integers(0,len(y),len(y))
        if 0<y[i].sum()<len(i): B.append(auc(y[i],p[i]))
    s=np.sort(p[y==1])[int(np.floor(.1*(y==1).sum()))]; tp=((p>=cut)&(y==1)).sum(); fp=((p>=cut)&(y==0)).sum(); fn=(y==1).sum()-tp
    return dict(n=len(y),tb=int(y.sum()),auc=auc(y,p),lo=np.percentile(B,2.5),hi=np.percentile(B,97.5),sens=tp/(y==1).sum(),spec=1-fp/(y==0).sum(),spec90=(p[y==0]<s).mean(),acc=1-(fp+fn)/len(y),prec=tp/max(tp+fp,1),f1=2*tp/(2*tp+fp+fn))
if __name__=='__main__':
    tag=sys.argv[1]; o=np.load(f'out-{tag}.npz'); cut=float(sys.argv[2]) if len(sys.argv)>2 else 0.
    print(f'{tag}  cut {cut:.2f}'); print(f'{"":13}{"n":>5}{"TB":>6}   AUC (95% range)         finds TB  clears healthy  clears at 90% found   accuracy  precision  F1')
    for n in [*VAL,*OUT]:
        if n not in o.files: continue
        s=Shard(n); v=row(s.y,o[n],cut,s.p); print(f'{n:13}{v["n"]:5}{v["tb"]:6}   {v["auc"]:.3f} ({v["lo"]:.3f}-{v["hi"]:.3f})   {v["sens"]:.3f}     {v["spec"]:.3f}          {v["spec90"]:.3f}               {v["acc"]:.3f}     {v["prec"]:.3f}      {v["f1"]:.3f}')
        if n=='TBXval':
            for nm,k in (('  vs healthy',~s.sick),('  vs other ill',s.sick|(s.y==1))): v=row(s.y[k],o[n][k],cut); print(f'{nm:13}{v["n"]:5}{v["tb"]:6}   {v["auc"]:.3f} ({v["lo"]:.3f}-{v["hi"]:.3f})   {v["sens"]:.3f}     {v["spec"]:.3f}          {v["spec90"]:.3f}               {v["acc"]:.3f}     {v["prec"]:.3f}      {v["f1"]:.3f}')
