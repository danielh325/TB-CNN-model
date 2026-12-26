"""Do the marks land where the doctors drew their boxes? 200 TB X-rays from TBX11K validation, none used in training. usage: marks.py <out-*.npz> ..."""
import sys,json,numpy as np,cv2; from pool import *; from cells import boxes
N=72; V=Shard('TBXval'); t=np.where((V.y==1))[0]; D=json.load(open('boxes/TBX11K_trainval_only_tb.json')); im={i['id']:i['file_name'] for i in D['images']}
def whole(n):   # doctors' boxes on an N x N grid over the whole picture
    s=Shard(n); at={i.split('imgs/')[-1]:k for k,i in enumerate(s.id)}; o=np.zeros((len(s),N,N),bool)
    for a in D['annotations']:
        k=at.get(im[a['image_id']])
        if k is not None: x,y,w,h=np.array(a['bbox'])/512*N; o[k,int(y):int(np.ceil(y+h)),int(x):int(np.ceil(x+w))]=True
    return o
def smooth(m):   # the same smoothing as docs/reading.js
    g=m.shape[-1]; w=np.exp(-(((np.arange(N)+.5)[:,None]/N*g-np.arange(g)-.5)**2)/(2*.55**2)); w/=w.sum(1,keepdims=True); f=w@np.maximum(0,m)@w.T; return f/max(f.max(),1e-9)
def place(m,b):   # patch scores of a lung crop -> whole picture
    o=np.zeros((N,N)); y0,x0,y1,x1=(b*N).round().astype(int); o[y0:y1,x0:x1]=cv2.resize(m.astype('f4'),(x1-x0,y1-y0),interpolation=cv2.INTER_CUBIC); return o
def row(name,F):
    hit=np.mean([B[i].flat[f.argmax()] for i,f in zip(t,F)]); inside=np.mean([(B[i]&(f>.55)).sum()/max(1,(f>.55).sum()) for i,f in zip(t,F)]); e=1.96*(hit*(1-hit)/len(t))**.5; print(f'{name:34} strongest point inside a box {hit:.3f} (±{e:.3f})   share of outline inside a box {inside:.3f}'); return dict(hit=float(hit),inside=float(inside))
if __name__=='__main__':
    B=whole('TBXval'); size=B[t].mean((1,2)); lung=np.stack([cv2.resize(np.asarray(V.mask[i]),(N,N),interpolation=cv2.INTER_NEAREST)>0 for i in t]); R={}
    print(f'boxes cover {size.mean():.3f} of the picture; a random point in the lungs lands in a box {np.mean([(B[i]&l).sum()/l.sum() for i,l in zip(t,lung)]):.3f}')
    TB=whole('TBXtrain'); y=Shard('TBXtrain').y; prior=cv2.GaussianBlur(TB[y==1].mean(0).astype('f4'),(9,9),2); R['usual place']=row('always the usual place',[prior/prior.max()]*len(t))
    bx=np.array(json.load(open('shards/TBXval.json'))['box'])
    for p in sys.argv[1:]:
        m=np.load(p)['TBXval-map'].astype('f4'); R[p]=row(p,[smooth(m[i]) if m.shape[-1]==7 else place(m[i],bx[i]) for i in t])
    json.dump(R,open('marks.json','w'))
