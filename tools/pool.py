"""All prepared pictures. TRAIN is used for training (only TBX11K with its labels), VAL picks the settings, OUT is only ever tested on."""
import json,numpy as np
TRAIN=('RSNA','NLM','Belarus','TBXtrain'); VAL=('TBXval',); OUT=('Shenzhen','Montgomery','Delhi','India','Brazil','Pakistan')
class Shard:
    def __init__(s,n):
        j=json.load(open(f'shards/{n}.json')); s.name=n; s.id=j['id']; s.y=np.array(j['y'],'f4'); s.p=j['p']
        s.crop,s.full,s.mask=(np.load(f'shards/{n}-{a}.npy',mmap_mode='r') for a in('crop','full','mask')); s.sick=np.array(['/sick/' in i for i in s.id])
    def __len__(s): return len(s.y)
