"""Outline the lungs (and the space between them) for the training pictures."""
import numpy as np,torch,torch.nn.functional as F,time,os
import torchxrayvision as xrv
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
d=np.load('cache.npz'); s,y,f=d['s'],d['y'],d['f']; r=np.random.default_rng(3)
i=np.r_[np.where((s=='NLM')|(s=='Belarus'))[0],r.permutation(np.where(s=='RSNA')[0])[:1300],r.permutation(np.where((s=='Pakistan')&(y==1))[0])[:250],r.permutation(np.where((s=='Pakistan')&(y==0))[0])[:250]]
m=xrv.baseline_models.chestx_det.PSPNet(); L=[m.targets.index(t) for t in ('Left Lung','Right Lung')]; net=m.model.eval().to('mps')
mu,sd=(torch.tensor(v).view(1,3,1,1).to('mps') for v in ([.485,.456,.406],[.229,.224,.225])); S=320
def load(p): return np.asarray(Image.open(str(p)).convert('L').resize((S,S),Image.BILINEAR))
out=np.zeros((len(i),224,224),'u1'); t=time.time()
with ThreadPoolExecutor(3) as ex,torch.no_grad():
    for k in range(0,len(i),16):
        x=torch.from_numpy(np.stack(list(ex.map(load,f[i[k:k+16]])))).to('mps').float()[:,None]/255
        o=net((x.repeat(1,3,1,1)-mu)/sd); o=o[0] if isinstance(o,(tuple,list)) else o
        q=F.interpolate(o[:,L].sigmoid(),(224,224),mode='bilinear').amax(1)>.5
        # fill between the lungs, then allow a margin
        lo=q.float().cumsum(2)>0; hi=q.float().flip(2).cumsum(2).flip(2)>0; q=F.max_pool2d((lo&hi).float()[:,None],13,1,6)[:,0]
        out[k:k+16]=q.cpu().numpy().astype('u1')
        if k==320: print(f'{k/(time.time()-t):.0f} images/s',flush=True)
np.savez('masks.npz',i=i,m=out); a=out.mean((1,2)); print('covered share of picture',np.percentile(a,[0,1,5,50,95,99,100]).round(2),'too small:',(a<.2).sum(),round(time.time()-t),'s')
X=d['X']; o=Image.new('L',(10*170,4*170))
for j,(n,q) in enumerate({'nlm1':(s[i]=='NLM')&(y[i]==1),'bel':s[i]=='Belarus','nlm0':(s[i]=='NLM')&(y[i]==0),'pk':(s[i]=='Pakistan')}.items()):
    for c,k in enumerate(r.permutation(np.where(q)[0])[:10]): o.paste(Image.fromarray((X[i[k]]*(.25+.75*out[k])).astype('u1')).resize((168,168)),(c*170,j*170))
o.save('masks.png')
