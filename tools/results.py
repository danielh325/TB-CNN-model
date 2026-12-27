"""Set the cut-off, then measure every outside place once. usage: results.py web cells-a-1200 [older tag]. Needs out-<tag>.npz for each. The first one is the file the page downloads.
Cut-off: finds 90 of 100 TB X-rays (WHO's floor for a screening test) in the three sources that are not outside tests, each counted equally. The outside places play no part in it."""
import sys,json,numpy as np; from pool import *; from report import row
KNOWN=('TBXval','NLM','Belarus'); PAIR=('Shenzhen','Montgomery','Delhi'); O={t:np.load(f'out-{t}.npz') for t in sys.argv[1:]}; S={n:Shard(n) for n in dict.fromkeys((*KNOWN,*OUT))}; R={}
def cutoff(o):
    c=[np.sort(o[n][S[n].y==1]) for n in KNOWN]; g=np.sort(np.concatenate(c)); return float(max(v for v in g if np.mean([(t>=v).mean() for t in c])>=.9))
for t,o in O.items():
    cut=cutoff(o) if all(n in o.files for n in KNOWN) else -1.2463; R[t]=dict(cut=cut,places={}); V=S['TBXval']
    for n,k,name in [('TBXval',~V.sick,'TBX11K, healthy'),('TBXval',V.sick|(V.y==1),'TBX11K, other illness')]+[(n,slice(None),n) for n in OUT]: s=S[n]; R[t]['places'][name]={a:(b if isinstance(b,int) else round(float(b),4)) for a,b in row(s.y[k],o[n][k],cut,np.array(s.p)[k],n=1000).items()}
    y,p=np.concatenate([S[n].y for n in PAIR]),np.concatenate([o[n] for n in PAIR]); R[t]['three']={a:(b if isinstance(b,int) else round(float(b),4)) for a,b in row(y,p,cut,n=1000).items()}
    R[t]['mean3']=round(float(np.mean([R[t]['places'][n]['auc'] for n in PAIR])),4); print(f'\n{t}: cut-off {cut:.3f}; mean AUC of {", ".join(PAIR)} {R[t]["mean3"]}'); print(f'{"":24}{"n":>5}{"TB":>6}   AUC (95% range)       finds  clears  clears when 90 are found  accuracy  precision  F1')
    for n,v in [*R[t]['places'].items(),('three together',R[t]['three'])]: print(f'{n:24}{v["n"]:5}{v["tb"]:6}   {v["auc"]:.3f} ({v["lo"]:.3f}-{v["hi"]:.3f})   {v["sens"]:.3f}  {v["spec"]:.3f}   {v["spec90"]:.3f}                     {v["acc"]:.3f}     {v["prec"]:.3f}      {v["f1"]:.3f}')
t=sys.argv[1]; o=O[t]; mid=R[t]['cut']; a=np.concatenate([o[n] for n in PAIR]); y=np.concatenate([S[n].y for n in PAIR]); spread=float((np.percentile(o['TBXval'],97)-np.percentile(o['TBXval'],3))/6); s=np.round(100/(1+np.exp(-(a-mid)/spread)))
R['page']=dict(mid=mid,spread=spread,n=len(a),found=[int(round(100*(s[y==1]>=c).mean())) for c in range(101)],flagged=[int(round(100*(s[y==0]>=c).mean())) for c in range(101)]); print('page scale',round(mid,4),round(spread,4),'at 50 finds/flags',R['page']['found'][50],R['page']['flagged'][50],'scores TB',np.percentile(s[y==1],(5,25,50,75,95)),'healthy',np.percentile(s[y==0],(5,25,50,75,95)))
json.dump(R,open('results.json','w'),indent=1)
