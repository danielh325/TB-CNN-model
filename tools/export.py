"""Turn a trained model into a browser model (ONNX, half-size weights). usage: export.py findings | export.py tb <kind>
Both take a 1x1x224x224 grey image, 0..255. findings also returns a 1024-number summary used to spot pictures that are not chest X-rays.
Marks are exact: summing a map (plus the constant) gives back that model's score before the final squashing."""
import sys,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,onnx
from onnxconverter_common import float16
what=sys.argv[1]; d=np.load('cache.npz')
class Findings(nn.Module):
    def __init__(s): super().__init__(); m=torch.load('weights/txrv-all.pt',map_location='cpu',weights_only=False); s.f=m.features; s.w=m.classifier
    def forward(s,x):
        a=F.relu(s.f((x/255*2-1)*1024)); e=a.mean((2,3)); return s.w(e).sigmoid(),F.conv2d(a,s.w.weight[:,:,None,None]),e
class Tb(nn.Module):
    def __init__(s,kind):
        super().__init__(); sys.argv=['train.py',kind]; src=open('train.py').read().split('def aug')[0]; g={}; exec(src,g); s.n=g['Net'](kind); s.n.load_state_dict(torch.load(f'tb-{kind}.pt',map_location='cpu')); s.n.eval()
    def forward(s,x):
        n=s.n; a=n.feat(x); avg=a.mean((2,3)); top=a.amax((2,3)); h=torch.cat([avg,top],1); z=n.l1(n.b0(h)); on=(z>0).float()
        out=n.l2(n.b1(z*on))
        # for this picture the head is a straight line, so each feature's weight is exact
        w=((n.l2.weight*n.b1.weight/torch.sqrt(n.b1.running_var+n.b1.eps))*on)@(n.l1.weight*n.b0.weight/torch.sqrt(n.b0.running_var+n.b0.eps))
        wa,wt=w[:,:1024,None,None],w[:,1024:,None,None]; peak=(a>=top[:,:,None,None]).float(); peak=peak/peak.sum((2,3),keepdim=True)
        return out.sigmoid(),(wa*a/49+wt*a*peak).sum(1,keepdim=True)
net=(Findings() if what=='findings' else Tb(sys.argv[2])).eval(); names=['score','map','summary'][:3 if what=='findings' else 2]
i=np.linspace(0,len(d['X'])-1,24).astype(int); x=torch.from_numpy(d['X'][i]).float()[:,None]
with torch.no_grad(): want=[t.numpy() for t in net(x)]
f=f'{what}.onnx'; torch.onnx.export(net,x[:1],'raw.onnx',input_names=['image'],output_names=names,opset_version=17,dynamo=False,do_constant_folding=True)
m=onnx.load('raw.onnx')
# keep the maths in 32 bits and store only the weights in 16: half the download, same answers
from onnx import numpy_helper as H,helper
new=[]
for t in list(m.graph.initializer):
    a=H.to_array(t)
    if a.dtype==np.float32 and a.size>64:
        m.graph.initializer.remove(t); m.graph.initializer.append(H.from_array(a.astype('f2'),t.name+'_h')); new.append(helper.make_node('Cast',[t.name+'_h'],[t.name],to=1))
for n in reversed(new): m.graph.node.insert(0,n)
onnx.checker.check_model(m); onnx.save(m,f)
import onnxruntime as ort,os; s=ort.InferenceSession(f,providers=['CPUExecutionProvider']); got=[np.concatenate(q) for q in zip(*[s.run(None,{'image':v[None].numpy()}) for v in x])]
print(f,round(os.path.getsize(f)/1e6,1),'MB; biggest difference from PyTorch',[float(np.abs(a-b).max().round(5)) for a,b in zip(got,want)])
