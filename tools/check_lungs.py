"""Does the TB model read the lungs? Hides the lungs, hides everything else, blurs the picture, and checks where its marks fall. usage: check_lungs.py <name> ..."""
import sys,numpy as np,torch,torch.nn.functional as F
from sklearn.metrics import roc_auc_score
names=sys.argv[1:]; sys.argv=['train.py','chest']; g={}; exec(open('train.py').read().split('def swap')[0],g)
X,y,s,M,part=g['X'],g['y'],g['s'],g['M'],g['part']; ok=M['m'].mean((1,2))>.2; I,K=M['i'][ok],torch.from_numpy(M['m'][ok]).float()[:,None]
held=np.array([s[i]=='Pakistan' or part[i] in ('test','val') for i in I])
src=open('export.py').read(); tb=src[src.index('class Tb'):src.index('net=(Findings()')]
import torch.nn as nn
def go(m,x):
    with torch.no_grad(): o=[m(x[k:k+48].to('mps')) for k in range(0,len(x),48)]
    return torch.cat([a for a,_ in o]).cpu().numpy()[:,0],torch.cat([b for _,b in o]).cpu()[:,0]
for name in names:
    ns={'nn':nn,'F':F,'torch':torch,'sys':sys,'np':np}; exec(tb.replace("f'tb-{kind}.pt'",f"'tb-{name}.pt'"),ns); m=ns['Tb']('chest').eval().to('mps'); print('==',name)
    for place in ('Pakistan','NLM'):
        q=held&(s[I]==place); i=I[q]; k=K[torch.from_numpy(q)]; x=X[i].float()[:,None]; t=y[i]; mean=(x*k).sum((2,3),keepdim=True)/k.sum((2,3),keepdim=True); out=(x*(1-k)).sum((2,3),keepdim=True)/(1-k).sum((2,3),keepdim=True).clamp(min=1)
        r={'as it is':x,'lungs hidden':x*(1-k)+out*k,'only lungs':x*k+mean*(1-k),'very blurred':F.interpolate(F.avg_pool2d(x,28),(224,224),mode='bilinear')}; a={n:go(m,v) for n,v in r.items()}
        p,f=a['as it is']; pos=f.clamp(min=0)[torch.from_numpy(t==1)]; c=F.avg_pool2d(k,32)[:,0][torch.from_numpy(t==1)]; peak=pos.flatten(1).argmax(1)
        print(f'  {place:9} n={len(i)} '+'  '.join(f'{n} {roc_auc_score(t,v[0]):.3f}' for n,v in a.items())+f'  | marks: strongest point on the lungs in {(c.flatten(1).gather(1,peak[:,None])>.4).float().mean():.0%} of TB pictures, share of mark on lungs {((pos*c).sum((1,2))/pos.sum((1,2)).clamp(min=1e-6)).mean():.0%} (lungs cover {c.mean():.0%})')
