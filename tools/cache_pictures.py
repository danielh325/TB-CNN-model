"""Cache every X-ray as 224x224 grey, with its label and source, then look for the same picture in two datasets."""
import glob,re,numpy as np,pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
r='kaggle_tb/TB_Chest_Radiography_Database/'; p='kaggle_pk/Dataset of Tuberculosis Chest X-rays Images/'
rows=[]
for k,y in (('Normal',0),('Tuberculosis',1)):
    for _,d in pd.read_excel(glob.glob(r+k+'*.xlsx')[0]).iterrows():
        src='NLM' if 'PMC4256233' in d['URL'] else 'RSNA' if 'rsna' in d['URL'] else 'Belarus'
        rows.append((f"{r}{k}/{d['FILE NAME']}.png",y,src))
rows+=[(f,0,'Pakistan') for f in sorted(glob.glob(p+'Normal*/*'))]+[(f,1,'Pakistan') for f in sorted(glob.glob(p+'TB*/*'))]
def load(t): return np.asarray(Image.open(t[0]).convert('L').resize((224,224),Image.BILINEAR))
with ThreadPoolExecutor(4) as ex: X=np.stack(list(ex.map(load,rows)))
y=np.array([t[1] for t in rows]); s=np.array([t[2] for t in rows]); f=np.array([t[0] for t in rows])
np.savez('cache.npz',X=X,y=y,s=s,f=f)
print(pd.crosstab(s,y))
T=X[:,::7,::7].reshape(len(X),-1).astype('f4'); T-=T.mean(1,keepdims=True); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-6
def dup(a,b,name,same=False):
    c=T[a]@T[b].T
    if same: np.fill_diagonal(c,0)
    m=c.max(1); i=np.argsort(-m)[:3]; print(name,'closest match >0.995:',(m>.995).sum(),' >0.98:',(m>.98).sum(),'of',len(m),'median',m.median() if hasattr(m,'median') else round(float(np.median(m)),3))
    return [(f[np.where(a)[0][k]].split('/')[-1],f[np.where(b)[0][c[k].argmax()]].split('/')[-1],round(float(m[k]),4)) for k in i]
K=s!='Pakistan'
print(dup(~K,K,'Pakistan vs training set')); print(dup(K,K,'inside training set',True)); print(dup(~K,~K,'inside Pakistan set',True))
