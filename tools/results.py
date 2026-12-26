"""Measure the TB model on the outside test and set the 0-100 score. usage: results.py <kind>"""
import sys,json,numpy as np
from sklearn.metrics import roc_auc_score,roc_curve
kind=sys.argv[1]; d=np.load('cache.npz'); y,s=d['y'],d['s']; q=np.load(f'pred-{kind}.npz'); P,part=q['P'].astype('f8'),q['part']
L=np.log(np.clip(P,1e-6,1-1e-6)/(1-np.clip(P,1e-6,1-1e-6))); pk=s=='Pakistan'; T,F=L[pk&(y==1)],L[pk&(y==0)]
rng=np.random.default_rng(0); a=[roc_auc_score(np.r_[np.ones(len(T)),np.zeros(len(F))],np.r_[rng.choice(T,len(T)),rng.choice(F,len(F))]) for _ in range(300)]
ho=(part=='test')|(part=='val'); nlm=ho&(s=='NLM')
res={'pk_auc':roc_auc_score(y[pk],P[pk]),'ci':np.percentile(a,[2.5,97.5]).tolist(),'nlm_auc':roc_auc_score(y[nlm],P[nlm]),'nlm_n':[int((y[nlm]==0).sum()),int((y[nlm]==1).sum())]}
mid=float(np.percentile(T,10)); spread=float((np.percentile(L[pk],95)-np.percentile(L[pk],5))/6)  # cut-off 50 finds 90 of 100 (WHO's floor for a screening test)
S=lambda v:np.round(100/(1+np.exp(-(v-mid)/spread)))
found=[int(round(100*(S(T)>=c).mean())) for c in range(101)]; flagged=[int(round(100*(S(F)>=c).mean())) for c in range(101)]
nl=L[nlm]; res['at50']={'pk':[found[50],flagged[50]],'nlm':[round(100*float((S(nl[y[nlm]==1])>=50).mean())),round(100*float((S(nl[y[nlm]==0])>=50).mean()))]}
print(kind,json.dumps(res),'mid',round(mid,3),'spread',round(spread,3)); print('scores TB pct',np.percentile(S(T),[5,25,50,75,95]),'no TB',np.percentile(S(F),[5,25,50,75,95])); print('found/flagged at 30,40,50,60,70',[(found[c],flagged[c]) for c in (30,40,50,60,70)])
json.dump(dict(res,mid=mid,spread=spread,found=found,flagged=flagged),open(f'result-{kind}.json','w'))
i=np.where((s=='NLM')&(part=='test'))[0]; f=d['f']; o=np.argsort(S(L[i])); print('held-out NLM:'); print([(f[i[k]].split('/')[-1],int(y[i[k]]),int(S(L[i[k]]))) for k in o if y[i[k]]==1]); print([(f[i[k]].split('/')[-1],0,int(S(L[i[k]]))) for k in o[::-1] if y[i[k]]==0][:14],'…'); 
