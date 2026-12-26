"""Turn the fine-tuned RAD-DINO into a browser model, tb.onnx: weights packed into 4 bits, 344 MB down to 57. usage: export_big.py <cells-*.pt>
Takes the lung crop, 1x1x336x336 grey, 0..255. Returns the score and a 12 x 12 map (how suspicious each patch looks)."""
import os,sys; os.environ['USE_TF']='0'
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,onnx
from transformers import Dinov2Model; from rad import R,SIDE,TOP
w=torch.load(sys.argv[1],map_location='cpu',weights_only=True); k=w['w']
class Big(nn.Module):
    def __init__(s):
        super().__init__(); m=Dinov2Model.from_pretrained('raddino',attn_implementation='eager').eval(); e=m.embeddings
        with torch.no_grad():
            e.position_embeddings=nn.Parameter(e.interpolate_pos_encoding(torch.zeros(1,(SIDE//14)**2+1,768),SIDE,SIDE)); n=0
            for name,l in m.named_modules():
                if f'rad.net.{name}.a' in k: l.weight+=k[f'rad.net.{name}.b']@k[f'rad.net.{name}.a']; n+=1
        assert n==sum(q.endswith('.a') for q in k),n; print(n,'adapters folded in'); e.interpolate_pos_encoding=lambda x,h,w:e.position_embeddings
        s.m=m; s.head=nn.Linear(768,1); s.head.load_state_dict({q[5:]:v for q,v in k.items() if q.startswith('head.')}); s.scale=nn.Parameter(k['scale']); s.bias=nn.Parameter(k['bias'])
    def forward(s,x):
        h=s.m(((x/255-.5307)/.2583).repeat(1,3,1,1)).last_hidden_state[:,1:]; c=F.avg_pool2d(s.head(h)[...,0].reshape(-1,1,SIDE//14,SIDE//14),2); return (c.flatten(1).topk(TOP,1)[0].mean(1)*s.scale+s.bias),c
if __name__=='__main__':
    from pool import *; net=Big().eval(); x=torch.from_numpy(np.stack([Shard('TBXval').crop[i] for i in(0,40,300,900,1500)])).float()[:,None]; torch.onnx.export(net,x[:1],'big32.onnx',input_names=['image'],output_names=['score','map'],opset_version=17,dynamo=False,do_constant_folding=True)
    with torch.no_grad(): o=net(x)[0].numpy()
    print('merged on CPU',o.round(3),'adapters on GPU',np.load(f'out-{os.path.basename(sys.argv[1])[:-3]}.npz')['TBXval'][[0,40,300,900,1500]].round(3)); print(round(os.path.getsize('big32.onnx')/1e6),'MB')
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer,DefaultWeightOnlyQuantConfig as Q
    q=MatMulNBitsQuantizer(onnx.load('big32.onnx'),bits=4,algo_config=Q(block_size=32,is_symmetric=True,accuracy_level=4,bits=4)); q.process(); q.model.save_model_to_file('tb.onnx'); print('tb.onnx',round(os.path.getsize('tb.onnx')/1e6),'MB')
