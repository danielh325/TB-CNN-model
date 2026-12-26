"""Run the findings model on healthy and TB X-rays, and on other pictures, to set what counts as normal and what is not a chest X-ray."""
import numpy as np,onnxruntime as ort,glob,os,sys,time
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
d=np.load('cache.npz'); X,y,s=d['X'],d['y'],d['s']; rng=np.random.default_rng(0)
o=ort.SessionOptions(); o.intra_op_num_threads=1; S=ort.InferenceSession('findings.onnx',o,providers=['CPUExecutionProvider'])
def run(im): r=S.run(None,{'image':im[None,None].astype('f4')}); return r[0][0],r[2][0]
pick={'nlm0':np.where((s=='NLM')&(y==0))[0],'nlm1':rng.permutation(np.where((s=='NLM')&(y==1))[0])[:200],'pk0':np.where((s=='Pakistan')&(y==0))[0],'pk1':rng.permutation(np.where((s=='Pakistan')&(y==1))[0])[:300]}
other=glob.glob('other_pictures/*')[:160]  # any pictures that are not chest X-rays
def load(p): return np.asarray(Image.open(p).convert('L').resize((224,224),Image.BILINEAR))
out={}; t=time.time()
with ThreadPoolExecutor(4) as ex:
    for k,i in pick.items(): r=list(ex.map(lambda j:run(X[j]),i)); out[k]=np.stack([a for a,_ in r]); out[k+'_e']=np.stack([b for _,b in r]); out[k+'_i']=i
    r=list(ex.map(lambda p:run(load(p)),other)); out['oth_e']=np.stack([b for _,b in r]); out['oth_f']=np.array(other)
np.savez('ref.npz',**out); print(len(other),'other pictures',round(time.time()-t),'s')
E=np.concatenate([out[k+'_e'] for k in pick]); m=E.mean(0); c=lambda e:(e@m)/np.linalg.norm(e,axis=1)/np.linalg.norm(m)
print('chest similarity 0.1/0.5/1/5%:',np.percentile(c(E),[0,.1,.5,1,5]).round(3)); q=c(out['oth_e']); print('others: max/95/50%',np.percentile(q,[100,95,90,50]).round(3)); print([os.path.basename(other[i]) for i in np.argsort(-q)[:12]],np.sort(q)[::-1][:12].round(3))
