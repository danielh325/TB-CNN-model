"""Read the five sample X-rays with the same files the page downloads, so the page can show them at once. Writes samples.json"""
import json,sys,numpy as np,cv2,onnxruntime as ort; from PIL import Image
D=sys.argv[1] if len(sys.argv)>1 else '../docs'; s=lambda f:ort.InferenceSession(f,providers=['CPUExecutionProvider']); find,tb=s('findings.onnx'),s('tb.onnx'); R=[]
def cut(a,b):   # docs/lungs.js
    k=min(1,1280/max(a.shape)); a=cv2.resize(a,None,fx=k,fy=k,interpolation=cv2.INTER_AREA) if k<1 else a; h,w=a.shape; y0,x0,y1,x1=b; c=a[int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))]; lo,hi=np.percentile(c,(1,99)); return cv2.resize(cv2.createCLAHE(1.0,(8,8)).apply((np.clip((c-lo)/max(hi-lo,1),0,1)*255).astype('u1')),(336,336),interpolation=cv2.INTER_AREA)
for i in range(1,6):
    im=Image.open(f'{D}/samples/case-{i}.jpg').convert('L'); q=find.run(['box'],{'image':np.asarray(im.resize((224,224),Image.BILINEAR),'f4')[None,None]})[0][0]; a,m=tb.run(None,{'image':cut(np.asarray(im),q)[None,None].astype('f4')}); R.append(dict(box=[round(float(v),4) for v in q],score=[round(float(a[0]),3)],map=[round(float(v),2) for v in m.ravel()])); print(f'case {i}: size {im.size}, box {R[-1]["box"]}, raw score {a[0]:.3f}, strongest spot {m.max():.2f}')
json.dump(R,open('samples.json','w'))
