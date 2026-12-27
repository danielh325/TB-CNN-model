"""List the pictures and labels in the TBX11K archive: the training and validation parts. The archive also holds copies of some outside X-rays. Those are not used, index_outside.py lists the full sets."""
import zipfile,json,numpy as np
z=zipfile.ZipFile('tbx/TBX11K.zip'); base='TBX11K/imgs/'
lists={k:z.read(next(n for n in z.namelist() if n.endswith(f'TBX11K_{k}.txt'))).decode().split() for k in('train','val')}
out={'TBX'+k:[(base+l,int(l.startswith('tb/'))) for l in v] for k,v in lists.items()}
# all TB pictures, and enough of the others to fit in this Mac's memory
r=np.random.default_rng(7); g=lambda k:[t for t in out['TBXtrain'] if f'/{k}/' in t[0]]; pick=lambda a,m:[a[i] for i in sorted(r.permutation(len(a))[:m])]; out['TBXtrain']=g('tb')+pick(g('health'),1200)+pick(g('sick'),1800)
json.dump(out,open('tbx/index.json','w'))
for k,v in out.items(): print(k,len(v),'TB',sum(y for _,y in v))
