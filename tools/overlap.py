"""Is any outside X-ray also in the training data? Compares every outside picture with the TBX11K pictures used for training and validation, as they are and mirrored.
The ten most alike by a rough 32 x 32 look are lined up with it and compared again on fine detail, so a cropped or relit copy is found too. The first line shows how many made-up copies it finds.
Writes overlap-pairs.json (best match for each), overlap.json (the copies) and overlap.png (the closest pairs). Run after prepare.py. If it finds copies, run index_outside.py again, which leaves them out, and prepare those places again. usage: overlap.py <names>"""
import json,os,sys,numpy as np,cv2; from concurrent.futures import ThreadPoolExecutor; from pool import Shard
COPY=.8; S=128; even=lambda a:cv2.equalizeHist(cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA)); fine=lambda a:a-cv2.GaussianBlur(a,(0,0),4)
def small(a): v=np.stack([cv2.resize(q,(32,32),interpolation=cv2.INTER_AREA) for q in a]).reshape(len(a),-1).astype('f4'); v-=v.mean(1,keepdims=True); return v/(np.linalg.norm(v,axis=1,keepdims=True)+1e-6)
def close(a,b):   # 1 for the same picture, whatever its crop or brightness
    a,b=a.astype('f4'),b.astype('f4')
    try: _,w=cv2.findTransformECC(a,b,np.eye(2,3,dtype='f4'),cv2.MOTION_AFFINE,(3,40,1e-4),None,5)
    except cv2.error: return -1.
    if abs(w[:,:2]-np.eye(2)).max()>.3: return -1.
    c=cv2.warpAffine(b,w,(S,S),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); m=cv2.warpAffine(np.ones_like(b),w,(S,S),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)[8:-8,8:-8]>0; return float(np.corrcoef(fine(a)[8:-8,8:-8][m],fine(c)[8:-8,8:-8][m])[0,1])
def match(B,A,R):   # -> best score and which one, for each picture in B
    def one(b):
        best=(-1.,0)
        for q in(b,b[:,::-1]):
            for k in np.argsort(-(R@small(q[None])[0]))[:10]: best=max(best,(close(q,A[k]),int(k)))
        return best
    with ThreadPoolExecutor(4) as ex: return list(ex.map(one,B))
def edit(x,r): h,w=x.shape; t,l,b,q=(r.random(4)*.05*h).astype(int); return even((x[t:h-b,l:w-q].astype('f4')*r.uniform(.8,1.2)+r.uniform(-15,15)).clip(0,255).astype('u1'))
if __name__=='__main__':
    cv2.setNumThreads(1); f='overlap-train.npz'
    if not os.path.exists(f):
        import prepare; T=[t for n in('TBXtrain','TBXval') for t in prepare.sources(n)]
        with ThreadPoolExecutor(4) as ex: np.savez(f,A=np.stack(list(ex.map(lambda t:cv2.resize(prepare.grey(prepare.picture(t[3]())),(224,224),interpolation=cv2.INTER_AREA),T))),id=[t[0] for t in T])
    d=np.load(f); F,I=d['A'],d['id']; A=np.stack([even(a) for a in F]); R=small(A); r=np.random.default_rng(0); k=r.permutation(len(A))[:150]; g=match([edit(F[i],r) for i in k],A,R); print(f'{len(A)} training and validation pictures. Made-up copies, cropped by up to 5% a side and relit: {sum(s>COPY and i==j for (s,i),j in zip(g,k))} of 150 found, scores from {min(s for s,_ in g):.2f}, middle {np.median([s for s,_ in g]):.2f}',flush=True); P=[]
    for n in sys.argv[1].split(','):
        s=Shard(n); B=[even(a) for a in s.full]; g=match(B,A,R); v=np.array([q for q,_ in g]); P+=[(q,p,str(I[i]),b,A[i]) for (q,i),p,b in zip(g,s.id,B)]; print(f'{n:11}{len(v):5}  best score: middle {np.median(v):.2f}, top 1% {np.percentile(v,99):.2f}, highest {v.max():.2f}; copies (above {COPY}): {(v>COPY).sum()}',flush=True)
    P.sort(key=lambda p:-p[0]); json.dump([(p,t,round(q,4)) for q,p,t,_,_ in P],open('overlap-pairs.json','w')); json.dump([p for q,p,*_ in P if q>COPY],open('overlap.json','w')); print([(round(q,2),os.path.basename(p),os.path.basename(t)) for q,p,t,*_ in P[:8]]); cv2.imwrite('overlap.png',np.vstack([np.hstack([np.vstack([b,a]) for *_,b,a in P[i:i+8]]) for i in(0,8)]))
