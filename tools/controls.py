"""Does the score survive a different machine, and does it need the lungs? The same X-rays every time, up to 120 with TB and 120 without per place, scored with the file the page downloads.
usage: controls.py <part> <parts> <names>, once per part, then controls.py join -> controls.json. Run after page_crops.py and results.py."""
import sys,os,glob,json,math,numpy as np,torch,torch.nn.functional as F; from pool import *
def turn(x,deg): t=math.radians(deg); return F.grid_sample(x,F.affine_grid(torch.tensor([[[math.cos(t),-math.sin(t),0],[math.sin(t),math.cos(t),0]]],dtype=x.dtype),x.shape,align_corners=False),align_corners=False)
def small(x,k): L=x.shape[-1]; return F.interpolate(F.interpolate(x,(k,k),mode='area'),(L,L),mode='bilinear',align_corners=False)
CHANGE={'as it is':lambda x:x,'blurred to 112 pixels':lambda x:small(x,112),'darker':lambda x:255*(x/255)**1.5,'brighter':lambda x:255*(x/255)**.67,'low contrast':lambda x:(x-128)*.6+128,'noise':lambda x:(x+torch.randn_like(x)*12).clamp(0,255),'turned 10 degrees':lambda x:turn(x,10)}; NAMES=(*CHANGE,'lungs hidden')
def hide(x,mask,b):   # the lung outline, moved into the crop, filled with the average of the rest
    y0,x0,y1,x1=map(float,b); q=F.grid_sample(mask,F.affine_grid(torch.tensor([[[x1-x0,0,x1+x0-1],[0,y1-y0,y1+y0-1]]]),x.shape,align_corners=False),align_corners=False); q=(F.max_pool2d(q,9,1,4)>.5).float(); return x*(1-q)+q*(x*(1-q)).sum()/(1-q).sum().clamp(min=1)
if sys.argv[1]!='join':
    import onnxruntime as ort; part,parts=int(sys.argv[1]),int(sys.argv[2]); torch.set_num_threads(2); torch.manual_seed(part); o=ort.SessionOptions(); o.intra_op_num_threads=2; f=ort.InferenceSession('tb.onnx',o,providers=['CPUExecutionProvider']); os.makedirs('stress',exist_ok=True)
    for n in sys.argv[3].split(','):
        s=Shard(n); X=np.load(f'shards/{n}-web.npy',mmap_mode='r'); box=np.load(f'shards/{n}-webbox.npy'); has=np.where(np.asarray(s.mask).mean((1,2))>.2)[0]; r=np.random.default_rng(0); i=np.sort(np.concatenate([r.permutation(has[s.y[has]==l])[:120] for l in(0,1)]))[part::parts]; P=[]
        for k in i:
            x=torch.from_numpy(X[k].astype('f4'))[None,None]; V=[g(x) for g in CHANGE.values()]+[hide(x,torch.from_numpy(s.mask[k].astype('f4'))[None,None],box[k])]; P.append([float(f.run(None,{'image':v.numpy()})[0][0]) for v in V])
        np.savez(f'stress/{n}-{part}.npz',i=i,p=np.array(P)); print(n,len(i),flush=True)
else:
    from report import row; cut=json.load(open('results.json'))['page']['mid']; D={}
    for n in OUT:
        G=[np.load(f) for f in glob.glob(f'stress/{n}-*.npz')]
        if G: D[n]=(Shard(n).y[np.concatenate([g['i'] for g in G])],np.concatenate([g['p'] for g in G]))
    D['all']=tuple(np.concatenate(v) for v in zip(*D.values())); R={c:{n:{a:(b if isinstance(b,int) else round(float(b),4)) for a,b in row(y,p[:,j],cut,n=200).items()} for n,(y,p) in D.items()} for j,c in enumerate(NAMES)}
    for c in NAMES: v=R[c]['all']; print(f'{c:24}',' '.join(f'{n} {R[c][n]["auc"]:.2f}' for n in D),f'  together: accuracy {v["acc"]:.2f} precision {v["prec"]:.2f} recall {v["sens"]:.2f} F1 {v["f1"]:.2f} clears {v["spec"]:.2f}')
    json.dump(R,open('controls.json','w'))
