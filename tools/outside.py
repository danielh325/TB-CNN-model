"""Score pictures with a model. usage: outside.py <file.pt> [names]. Writes out-<tag>.npz, one raw score per picture (and <name>-map, one score per spot)."""
import sys,os; os.environ['USE_TF']='0'
import numpy as np,torch; from pool import *
def model(path,dev='mps'):   # -> function: lung crop, N x 1 x 336 x 336 in 0..255 -> score, 12 x 12 map
    from rad import Cells; w=torch.load(path,map_location='cpu',weights_only=True); m=Cells(w['first']); r=m.load_state_dict(w['w'],strict=False); assert not r.unexpected_keys; m=m.to(dev).eval(); return lambda x:m(x.repeat(1,3,1,1))
if __name__=='__main__':
    path,B=sys.argv[1],16; tag=os.path.basename(path)[:-3]; only=sys.argv[2].split(',') if len(sys.argv)>2 else ['TBXval','NLM','Belarus','RSNA',*OUT]; f=model(path)
    old=dict(np.load(f'out-{tag}.npz')) if os.path.exists(f'out-{tag}.npz') else {}
    for n in only:
        a=Shard(n).crop; S,M=[],[]
        with torch.no_grad():
            for k in range(0,len(a),B): s,m=f(torch.from_numpy(np.ascontiguousarray(a[k:k+B])).to('mps').float()[:,None]); S.append(s.float().cpu()); M.append(m.float().cpu())
        old[n]=torch.cat(S).numpy(); old[n+'-map']=torch.cat(M).numpy().astype('f2'); print(n,len(a),flush=True); np.savez(f'out-{tag}.npz',**old)
