"""Does the score survive a different machine, and does it need the lungs? Same X-rays every time, up to 120 with TB and 120 without per hospital.
usage: controls.py <file.pt> [names]"""
import sys,os; os.environ['USE_TF']='0'
import json,math,numpy as np,torch,torch.nn.functional as F; from pool import *; from outside import model; from sklearn.metrics import roc_auc_score
def turn(x,deg): t=math.radians(deg); return F.grid_sample(x,F.affine_grid(torch.tensor([[[math.cos(t),-math.sin(t),0],[math.sin(t),math.cos(t),0]]],device=x.device,dtype=x.dtype).repeat(len(x),1,1),x.shape,align_corners=False),align_corners=False)
def small(x,k): L=x.shape[-1]; return F.interpolate(F.interpolate(x,(k,k),mode='area'),(L,L),mode='bilinear',align_corners=False)
CHANGE={'as it is':lambda x:x,'blurred to 112 pixels':lambda x:small(x,112),'darker':lambda x:255*(x/255)**1.5,'brighter':lambda x:255*(x/255)**.67,'low contrast':lambda x:(x-128)*.6+128,'noise':lambda x:(x+torch.randn_like(x)*12).clamp(0,255),'turned 10 degrees':lambda x:turn(x,10)}
if __name__=='__main__':
    path,B=sys.argv[1],16; tag=os.path.basename(path)[:-3]; names=sys.argv[2].split(',') if len(sys.argv)>2 else [*OUT]; f=model(path); P={}; torch.manual_seed(0)
    for n in names:
        s=Shard(n); a=s.crop; box=np.array(json.load(open(f'shards/{n}.json'))['box']); has=np.where(np.asarray(s.mask).mean((1,2))>.2)[0]; r=np.random.default_rng(0); i=np.sort(np.concatenate([r.permutation(has[s.y[has]==l])[:120] for l in(0,1)])); R={k:[] for k in(*CHANGE,'lungs hidden')}
        for k in range(0,len(i),B):
            j=i[k:k+B]; x=torch.from_numpy(a[j]).to('mps').float()[:,None]; q=torch.from_numpy(s.mask[j]).to('mps').float()[:,None]
            b=torch.tensor(box[j],device='mps',dtype=torch.float32); th=torch.zeros(len(j),2,3,device='mps'); th[:,0,0]=b[:,3]-b[:,1]; th[:,1,1]=b[:,2]-b[:,0]; th[:,0,2]=b[:,3]+b[:,1]-1; th[:,1,2]=b[:,2]+b[:,0]-1; q=F.grid_sample(q,F.affine_grid(th,x.shape,align_corners=False),align_corners=False)
            q=(F.max_pool2d(q,9,1,4)>.5).float(); out=(x*(1-q)).sum((2,3),keepdim=True)/(1-q).sum((2,3),keepdim=True).clamp(min=1)
            with torch.no_grad():
                for c,g in CHANGE.items(): R[c].append(f(g(x))[0].float().cpu())
                R['lungs hidden'].append(f(x*(1-q)+q*out)[0].float().cpu())
        P[n]=dict(n=len(i),**{c:round(float(roc_auc_score(s.y[i],torch.cat(v).numpy())),3) for c,v in R.items()}); print(n,P[n],flush=True)
    json.dump(P,open(f'controls-{tag}.json','w'))
