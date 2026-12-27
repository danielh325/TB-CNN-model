"""List the outside X-rays and their labels: the full Shenzhen, Montgomery and Delhi sets, and a random part of India's national TB survey. Writes outside.json
Expects nlm/*.png, delhi/**/{da,db}/* and india/**/*.jpg. The India set also holds healthy X-rays with other names (Normal_Training_...). Nobody says where those come from, so they are left out."""
import glob,hashlib,json,os,re,numpy as np
name=os.path.basename; md5=lambda p:hashlib.md5(open(p,'rb').read()).hexdigest(); EACH=1500; N=sorted(glob.glob('nlm/*.png')); out={}
out['Shenzhen']=[(p,int(p[-5])) for p in N if 'CHNCXR' in p]; out['Montgomery']=[(p,int(p[-5])) for p in N if 'MCUCXR' in p]
out['Delhi']=[(p,int(re.search(r'_([np])[a-z]?\d',name(p))[1]=='p')) for p in sorted(glob.glob('delhi/**/d[ab]/*.*',recursive=True))]
seen,I={}, [p for p in sorted(glob.glob('india/**/*.jpg',recursive=True)) if re.fullmatch(r'[0-9a-f]{32}_(Normal|Abnormal)\.jpg',name(p))]
for p in I: seen.setdefault(name(p),p)   # the same X-ray can sit in both of its folders
I=sorted(seen.values()); y=np.array([p.endswith('_Abnormal.jpg') for p in I]); r=np.random.default_rng(0); print('India: files with survey names',len(I),'abnormal',y.sum())
out['India']=[(I[i],int(y[i])) for i in np.sort(np.concatenate([r.permutation(np.where(y==l)[0])[:EACH] for l in(False,True)]))]
for n,L in out.items():   # exact copies inside a set are counted once
    h={}; [h.setdefault(md5(p),(p,l)) for p,l in L]; assert len({l for _,l in L})==2,n; print(n,len(L),'different files',len(h),'with TB',sum(l for _,l in h.values())); out[n]=list(h.values())
drop=set(json.load(open('overlap.json'))) if os.path.exists('overlap.json') else set(); out={n:[t for t in L if t[0] not in drop] for n,L in out.items()}; print('left out because they match a training X-ray:',len(drop)); json.dump(out,open('outside.json','w'))
