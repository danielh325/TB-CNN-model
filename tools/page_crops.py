"""Cut every test X-ray the way the page does: lungs found by the findings model, then the same crop and contrast step. Writes shards/<name>-web.npy and <name>-webbox.npy"""
import sys,json,numpy as np,cv2,torch,torch.nn.functional as F; from concurrent.futures import ThreadPoolExecutor; from pool import *; import prepare; from lung_box import Box
net=torch.load('weights/txrv-all.pt',map_location='cpu',weights_only=False).features.eval().to('mps'); m=Box(); m.load_state_dict(torch.load('box.pt',map_location='cpu')); m=m.to('mps').eval()
def cut(a,b):   # docs/lungs.js does the same
    a=prepare.grey(a); h,w=a.shape; y0,x0,y1,x1=b; c=a[int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))]; lo,hi=np.percentile(c,(1,99)); return cv2.resize(cv2.createCLAHE(1.0,(8,8)).apply((np.clip((c-lo)/max(hi-lo,1),0,1)*255).astype('u1')),(336,336),interpolation=cv2.INTER_AREA)
for n in sys.argv[1].split(','):
    s=Shard(n); S=prepare.sources(n)
    with torch.no_grad(): b=torch.cat([m(F.relu(net((torch.from_numpy(np.ascontiguousarray(s.full[k:k+64])).to('mps').float()[:,None]/255*2-1)*1024))) for k in range(0,len(s),64)]).cpu().numpy()
    o=np.lib.format.open_memmap(f'shards/{n}-web.npy','w+','u1',(len(s),336,336))
    with ThreadPoolExecutor(4) as ex: 
        for i,c in enumerate(ex.map(lambda i:cut(cv2.imdecode(np.frombuffer(S[i][3](),'u1'),cv2.IMREAD_UNCHANGED),b[i]),range(len(s)))): o[i]=c
    o.flush(); np.save(f'shards/{n}-webbox.npy',b); print(n,len(s),flush=True)
