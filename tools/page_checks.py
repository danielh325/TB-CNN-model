"""Checks on the marks, with the very file the page downloads (tb.onnx).
1: do they land in the doctors' boxes (TBX11K validation, not used in training)? 2: does the score fall when the marked area is hidden (Shenzhen, an outside hospital)?
usage: page_checks.py <part> <parts>, then page_checks.py report"""
import sys,json,numpy as np,cv2,onnxruntime as ort,marks; from pool import *
N=72; WHOLE=(0,0,1,1)
def smooth(m,b):   # docs/reading.js: smooth(suspicion(map), 72, box)
    m=1/(1+np.exp(1-m.reshape(12,12))) if m.size==144 else np.maximum(0,m.reshape(5,5)); g=len(m); c=(np.arange(N)+.5)/N; W=[]
    for lo,hi in((b[0],b[2]),(b[1],b[3])): u=(c-lo)/(hi-lo)*g; w=np.exp(-((u[:,None]-np.arange(g)-.5)**2)/(2*.55**2)); w/=w.sum(1,keepdims=True); w[(u<0)|(u>g)]=0; W.append(w)
    f=W[0]@m@W[1].T; return f/max(f.max(),1e-9)
def to_crop(q,b): i=lambda lo,hi:np.minimum(len(q)-1,((lo+(np.arange(336)+.5)/336*(hi-lo))*len(q)).astype(int)); return q[i(b[0],b[2])][:,i(b[1],b[3])]   # docs/reading.js: paint()
def spots():   # docs/reading.js: square(), on the crop itself
    u=np.abs((np.arange(336)+.5)/336*5-np.arange(5)[:,None]-.5)<.75; return [u[r][:,None]&u[c][None] for r in range(5) for c in range(5)]
V=marks.V; t=marks.t; T=np.sort(np.random.default_rng(0).permutation(len(t))[:60]); S=Shard('Shenzhen'); I=np.where(S.y==1)[0]; Q=np.where((S.y==0))[0][:60]
if sys.argv[1]!='report':
    part,parts=int(sys.argv[1]),int(sys.argv[2]); o=ort.SessionOptions(); o.intra_op_num_threads=2; s=ort.InferenceSession('tb.onnx',o,providers=['CPUExecutionProvider']); go=lambda x:s.run(None,{'image':x[None,None].astype('f4')}); hide=lambda x,q:np.where(q,x.mean(),x); out={}
    X,b=np.load('shards/Shenzhen-web.npy',mmap_mode='r'),np.load('shards/Shenzhen-webbox.npy')
    for i in np.concatenate([I,Q])[part::parts]:
        x=X[i].astype('f4'); a,m=go(x); f=smooth(m[0],b[i])>.55; g=f[:,::-1]; out[f'S{i}']=np.array([a[0],go(hide(x,to_crop(f,b[i])))[0][0],go(hide(x,to_crop(g,b[i])))[0][0],(f&g).sum()/f.sum(),f.mean()])
    print('hide done',flush=True); X=np.load('shards/TBXval-web.npy',mmap_mode='r')
    for i in t[T][part::parts]: x=X[i].astype('f4'); a=go(x)[0][0]; out[f'V{i}']=np.array([a-go(hide(x,q))[0][0] for q in spots()])
    np.savez(f'web/checks-{part}.npz',**out); print('covers done',flush=True)
else:
    import glob; Z={k:v for f in glob.glob('web/checks-*.npz') for k,v in np.load(f).items()}; r=json.load(open('results.json'))['page']; score=lambda o:np.round(100/(1+np.exp(-(o-r['mid'])/r['spread']))); R={}
    B=marks.B=marks.whole('TBXval'); b=np.load('shards/TBXval-webbox.npy'); m=np.load('out-web.npz')['TBXval-map'].astype('f4'); E=[smooth(m[i],b[i]) for i in t]; R['evidence']=marks.row('Evidence',E); full=marks.t
    marks.t=full[T]; R['evidence60']=marks.row('Evidence, on the same 60',[E[k] for k in T]); R['cover60']=marks.row('Cover test, 60',[smooth(Z[f'V{i}'],b[i]) for i in marks.t]); O=[(B[i],f>.55) for i,f in zip(t,E)]; R['boxes_covered']=float(np.mean([(a&o).sum()/a.sum() for a,o in O]))
    for n,k in(('hide',I),('hide_healthy',Q)):
        z=np.stack([Z[f'S{i}'] for i in k]); z=z[score(z[:,0])>=50] if n=='hide' else z; a,c,d=[score(z[:,j]) for j in range(3)]; far=z[:,3]<.2; R[n]=dict(n=len(z),base=float(a.mean()),covers=float(z[:,4].mean()),fall=float((a-c).mean()),far=int(far.sum()),marked=float((a-c)[far].mean()),other=float((a-d)[far].mean()),below=float((c<50).mean()))
    print(json.dumps(R,indent=1)); json.dump(R,open('page-checks.json','w'))
