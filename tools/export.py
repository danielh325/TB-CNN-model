"""Turn the findings model into a browser model (ONNX, half-size weights): 18 findings, their maps, a 1024-number summary used to spot pictures that are not chest X-rays, and the lung box from lung_box.py.
Takes a 1x1x224x224 grey image, 0..255. Marks are exact: summing a map (plus the constant) gives back that finding's score before the final squashing."""
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,onnx
from lung_box import Box
d=np.load('cache.npz')
class Findings(nn.Module):
    def __init__(s): super().__init__(); m=torch.load('weights/txrv-all.pt',map_location='cpu',weights_only=False); s.f=m.features; s.w=m.classifier; s.b=Box(); s.b.load_state_dict(torch.load('box.pt'))
    def forward(s,x):
        a=F.relu(s.f((x/255*2-1)*1024)); e=a.mean((2,3)); return s.w(e).sigmoid(),F.conv2d(a,s.w.weight[:,:,None,None]),e,s.b(a)
net=Findings().eval(); names=['score','map','summary','box']
i=np.linspace(0,len(d['X'])-1,24).astype(int); x=torch.from_numpy(d['X'][i]).float()[:,None]
with torch.no_grad(): want=[t.numpy() for t in net(x)]
f='findings.onnx'; torch.onnx.export(net,x[:1],'raw.onnx',input_names=['image'],output_names=names,opset_version=17,dynamo=False,do_constant_folding=True)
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
