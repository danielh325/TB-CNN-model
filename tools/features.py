"""Frozen RAD-DINO numbers for every prepared picture (lung crop): CLS and a 12x12 grid, so recipes can be compared in seconds. usage: feats.py <name,...>"""
import os,sys; os.environ['USE_TF']='0'
import numpy as np,torch,time,torch.nn.functional as F; from pool import *; from rad import Rad
m=Rad(lora=False).to('mps').eval()
for n in sys.argv[1].split(','):
    if os.path.exists(f'feats/{n}-cls.npy'): continue
    a=Shard(n).crop; t=time.time(); c=[]; g=np.lib.format.open_memmap(f'feats/{n}-grid.npy','w+','f2',(len(a),144,768))
    with torch.no_grad():
        for k in range(0,len(a),16):
            h=m.tokens(torch.from_numpy(np.ascontiguousarray(a[k:k+16])).to('mps').float()[:,None].repeat(1,3,1,1)).float(); c.append(h[:,0].cpu().numpy())
            g[k:k+16]=F.avg_pool2d(h[:,1:].transpose(1,2).reshape(-1,768,24,24),2).flatten(2).transpose(1,2).half().cpu().numpy()
    g.flush(); np.save(f'feats/{n}-cls.npy',np.concatenate(c)); print(n,len(a),f'{len(a)/(time.time()-t):.0f}/s',flush=True)
