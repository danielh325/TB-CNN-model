"""Score with the very file the page downloads. usage: page_scores.py <part> <parts> <names>, once per part, then page_scores.py join -> out-web.npz
Pictures without a page crop use the training crop."""
import sys,os,glob,re,numpy as np; from pool import *
os.makedirs('web',exist_ok=True)
if sys.argv[1]!='join':
    import onnxruntime as ort; part,parts=int(sys.argv[1]),int(sys.argv[2]); o=ort.SessionOptions(); o.intra_op_num_threads=2; s=ort.InferenceSession('tb.onnx',o,providers=['CPUExecutionProvider'])
    for n in sys.argv[3].split(','):
        f=f'shards/{n}-web.npy'; X=np.load(f if os.path.exists(f) else f'shards/{n}-crop.npy',mmap_mode='r'); i=np.arange(part,len(X),parts); g=[s.run(None,{'image':X[k][None,None].astype('f4')}) for k in i]; np.savez(f'web/{n}-{part}.npz',i=i,s=np.concatenate([q[0] for q in g]),m=np.concatenate([q[1] for q in g])); print(n,len(i),flush=True)
else:
    o={}
    for n in dict.fromkeys(re.match(r'web/(\w+)-\d+\.npz',f)[1] for f in glob.glob('web/[!c]*-*.npz')):
        P=[np.load(f) for f in glob.glob(f'web/{n}-*.npz')]; i=np.concatenate([p['i'] for p in P]); k=np.argsort(i); assert (i[k]==np.arange(len(Shard(n)))).all(),n; o[n]=np.concatenate([p['s'] for p in P])[k]; o[f'{n}-map']=np.concatenate([p['m'] for p in P])[k]
    np.savez('out-web.npz',**o); print({n:len(v) for n,v in o.items() if '-' not in n})
