import numpy as np,json
from sklearn.metrics import roc_auc_score
L=['Atelectasis','Consolidation','Infiltration','Pneumothorax','Edema','Emphysema','Fibrosis','Effusion','Pneumonia','Pleural_Thickening','Cardiomegaly','Nodule','Mass','Hernia','Lung Lesion','Fracture','Lung Opacity','Enlarged Cardiomediastinum']
r=np.load('ref.npz'); N=np.concatenate([r['nlm0'],r['pk0']]); T=np.concatenate([r['nlm1'],r['pk1']])
for q in (95,97.5,99):
    c=np.percentile(N,q,axis=0); n=(N>c).sum(1); t=(T>c).sum(1); print(q,'normal: mean flags',n.mean().round(2),'none',(n==0).mean().round(2),'| TB: mean',t.mean().round(2),'none',(t==0).mean().round(2),'max',t.max())
print({l:round(roc_auc_score(np.r_[np.zeros(len(N)),np.ones(len(T))],np.r_[N[:,i],T[:,i]]),2) for i,l in enumerate(L)})
c1=np.percentile(r['nlm0'],97.5,axis=0);c2=np.percentile(r['pk0'],97.5,axis=0);print('cut by site',list(zip(L,c1.round(3),c2.round(3))))
Q=[0,10,25,50,75,90,95,97.5,99,99.5,100]
json.dump({'n':len(N),'at':Q,'scores':{l:[float(f'{v:.4g}') for v in np.percentile(N[:,i],Q)] for i,l in enumerate(L)}},open('normal.json','w'))
E=np.concatenate([r[k] for k in ('nlm0_e','nlm1_e','pk0_e','pk1_e')]); m=E.mean(0); json.dump([float(f'{v:.4g}') for v in m/np.linalg.norm(m)],open('typical.json','w'))
