"""Which 12x12 cells of each lung crop lie inside a doctor's TB box, and which lie in the lungs."""
import json,numpy as np,cv2
from pool import Shard
def lungs(n,G=12):
    s=Shard(n); b=np.array(json.load(open(f'shards/{n}.json'))['box']); o=np.zeros((len(s),G,G),'f4')
    for k in range(len(s)):
        y0,x0,y1,x1=(b[k]*224); c=s.mask[k][int(y0):int(np.ceil(y1)),int(x0):int(np.ceil(x1))].astype('f4'); o[k]=cv2.resize(c,(G,G),interpolation=cv2.INTER_AREA)
    return o
def boxes(n,G=12):   # -> share of each cell covered by a TB box, and the same for scarred (healed) TB only
    d=json.load(open('boxes/TBX11K_trainval_only_tb.json')); im={i['id']:i['file_name'] for i in d['images']}; by={}
    for a in d['annotations']: by.setdefault(im[a['image_id']],[]).append((a['bbox'],a['category_id']))
    ids=Shard(n).id; b=np.array(json.load(open(f'shards/{n}.json'))['box']); o=np.zeros((len(ids),G,G),'f4')
    for k,i in enumerate(ids):
        m=np.zeros((512,512),'f4')
        for (x,y,w,h),_ in by.get(i.split('imgs/')[-1],[]): m[int(y):int(np.ceil(y+h)),int(x):int(np.ceil(x+w))]=1
        y0,x0,y1,x1=b[k]*512; o[k]=cv2.resize(m[int(y0):int(np.ceil(y1)),int(x0):int(np.ceil(x1))],(G,G),interpolation=cv2.INTER_AREA)
    return o
