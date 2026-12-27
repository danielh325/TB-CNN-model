"""Prepare one source: usage prep2.py <name>. Saves, per X-ray, the lung crop (336x336, contrast evened out), the whole picture (224x224) and the lung outline."""
import sys,glob,io,re,json,zipfile,tarfile,numpy as np,cv2,torch,torch.nn.functional as F,time
from concurrent.futures import ThreadPoolExecutor
import torchxrayvision as xrv
Z='tbx/TBX11K.zip'; dec=lambda b:grey(picture(b))
def picture(b):   # PNG, JPEG or DICOM
    if b[128:132]!=b'DICM': return cv2.imdecode(np.frombuffer(b,'u1'),cv2.IMREAD_UNCHANGED)
    import pydicom; d=pydicom.dcmread(io.BytesIO(b)); a=d.pixel_array.astype('f4'); return a.max()-a if d.PhotometricInterpretation=='MONOCHROME1' else a-a.min()
USUAL=np.array(list('0126621055456455663563565536735535478553366887522789986227999862'),int); USUAL=USUAL-USUAL.mean()   # light and dark in the average TBX11K X-ray, 8 x 8
def negative(a):   # bright lungs, dark bones. docs/reading.js does the same
    v=cv2.resize(a.astype('f4'),(8,8),interpolation=cv2.INTER_AREA).ravel(); v-=v.mean(); return float(v@USUAL)<-.25*np.sqrt(float(v@v)*float(USUAL@USUAL))
def grey(a):
    if a is None: raise ValueError('unreadable picture')
    if a.ndim==3: a=a[...,:3].mean(2) if a.shape[2]>=3 else a[...,0]
    a=a.astype('f4'); hi=65535. if a.max()>255 else 255.
    if hi>255: lo,h=np.percentile(a,(.5,99.5)); a=np.clip((a-lo)/max(h-lo,1),0,1)*255
    if negative(a): a=255-a
    k=1280/max(a.shape); return (cv2.resize(a,None,fx=k,fy=k,interpolation=cv2.INTER_AREA) if k<1 else a).clip(0,255).astype('u1')
def sources(name):   # -> list of (id, label, patient, loader)
    if name in('RSNA','Belarus','Pakistan','NLM'):
        d=np.load('cache.npz'); k=np.where(d['s']==name)[0]; return [(str(d['f'][i]),int(d['y'][i]),'',lambda p=str(d['f'][i]):open(p,'rb').read()) for i in k]
    if name in('Shenzhen','Montgomery','Delhi','India'):
        t=json.load(open('outside.json'))[name]; return [(p,y,'',lambda p=p:open(p,'rb').read()) for p,y in t]
    if name=='Brazil':
        t=json.load(open('ticr/index.json')); return [(n,y,p,lambda n=n:open('ticr/x/'+n,'rb').read()) for n,y,p in t]
    z=zipfile.ZipFile(Z); import threading; lock=threading.Lock()
    def rd(n):
        with lock: return z.read(n)
    t=json.load(open('tbx/index.json'))[name]; return [(n,y,'',lambda n=n:rd(n)) for n,y in t]
if __name__=='__main__':
    name=sys.argv[1]; L=sources(name); n=len(L); m=xrv.baseline_models.chestx_det.PSPNet(); ch=[m.targets.index(t) for t in ('Left Lung','Right Lung')]; net=m.model.eval().to('mps',torch.float16)
    mu,sd=(torch.tensor(v).view(1,3,1,1).to('mps',torch.float16) for v in ([.485,.456,.406],[.229,.224,.225])); S=320; cl=lambda:cv2.createCLAHE(1.0,(8,8))
    C,W,M=(np.lib.format.open_memmap(f'shards/{name}-{a}.npy','w+','u1',(n,h,h)) for a,h in (('crop',336),('full',224),('mask',224))); box=np.zeros((n,4),'f4'); t0=time.time()
    def crop(a,q):
        k,lab,st,_=cv2.connectedComponentsWithStats(q.astype('u1')); keep=[i for i in range(1,k) if st[i,4]>.01*q.size]
        if not keep: return a,(0,0,1,1)
        ys,xs=np.where(np.isin(lab,keep)); h,w=a.shape; y0,y1,x0,x1=ys.min()/S,(ys.max()+1)/S,xs.min()/S,(xs.max()+1)/S; my,mx=(y1-y0)*.05,(x1-x0)*.05
        y0,y1,x0,x1=max(0,y0-my),min(1,y1+my),max(0,x0-mx),min(1,x1+mx); return a[int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))],(y0,x0,y1,x1)
    def prep(a):
        lo,hi=np.percentile(a,(1,99)); u=(np.clip((a-lo)/max(hi-lo,1),0,1)*255).astype('u1'); return cv2.resize(cl().apply(u),(336,336),interpolation=cv2.INTER_AREA)
    with ThreadPoolExecutor(4) as ex,torch.no_grad():
        for k in range(0,n,16):
            A=list(ex.map(lambda t:dec(t[3]()),L[k:k+16])); x=torch.from_numpy(np.stack([cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA) for a in A])).to('mps',torch.float16)[:,None]/255
            o=net((x.repeat(1,3,1,1)-mu)/sd); o=o[0] if isinstance(o,(tuple,list)) else o; q=o[:,ch].float().sigmoid(); q=F.interpolate(q,(S,S),mode='bilinear',align_corners=False).amax(1)>.5
            lo=q.float().cumsum(2)>0; hi=q.float().flip(2).cumsum(2).flip(2)>0; g=F.max_pool2d(F.interpolate((lo&hi).float()[:,None],(224,224)),13,1,6)[:,0].cpu().numpy(); q=q.cpu().numpy()
            for j,a in enumerate(A): c,b=crop(a,q[j]); C[k+j]=prep(c); box[k+j]=b; W[k+j]=cv2.resize(a,(224,224),interpolation=cv2.INTER_AREA); M[k+j]=g[j]>.5
            if k%800==0: print(name,k,n,f'{(k+16)/(time.time()-t0):.0f}/s',flush=True)
    for b in (C,W,M): b.flush()
    json.dump({'id':[t[0] for t in L],'y':[t[1] for t in L],'p':[t[2] for t in L],'box':box.tolist()},open(f'shards/{name}.json','w'))
    ar=(box[:,2]-box[:,0])*(box[:,3]-box[:,1]); print(name,n,'TB',sum(t[1] for t in L),'crop share of picture',np.percentile(ar,[1,50,99]).round(2),'no lungs found',int((ar>=.999).sum()),f'{time.time()-t0:.0f}s')
