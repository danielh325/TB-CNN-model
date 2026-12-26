"""Replace the marked area with the same area from healthy X-rays, or from the other lung. Does the score fall there, and only there? usage: swaps.py <name> <n>"""
exec(open('covers.py').read().split("if __name__")[0])
part=g['part']; d=g['d']; h=np.where((y==0)&(part=='train')&np.isin(s,['NLM','RSNA']))[0]; h=h[np.isin(h,I)]; h=np.random.default_rng(0).permutation(h)[:300]
z=torch.sigmoid(logit(X[h].float()[:,None])); lung=dict(zip(I,range(len(I)))); kh=torch.stack([K[lung[i],0] for i in h]); mean_lung=k.mean(0)[0]; fit=((kh>.5)==(mean_lung>.5)).float().mean((1,2)); order=torch.argsort(fit-(z>.12)*9.,descending=True); don=X[h[order[:6].numpy()]].float(); print('donors score',page(logit(don[:,None])).round().tolist(),'lung overlap',[round(float(fit[a]),2) for a in order[:6]],'files',[str(d['f'][h[a]]).split('/')[-1] for a in order[:6]])
soft=lambda m:F.avg_pool2d(F.avg_pool2d(m,17,1,8,count_include_pad=False),17,1,8,count_include_pad=False)
def match(p,v,m):  # same brightness and contrast as what surrounds the hole
    r=((F.max_pool2d(m,41,1,20)-m)>0).float(); n=r.sum((2,3),keepdim=True).clamp(min=1); st=lambda q:((q*r).sum((2,3),keepdim=True)/n,(((q-(q*r).sum((2,3),keepdim=True)/n)**2*r).sum((2,3),keepdim=True)/n).sqrt()+1); (a,b),(c,e)=st(p.expand_as(v)),st(v); return (p-a)/b*e.clamp(max=60)+c
def after(v,m,donor): e=soft(m); return page(logit((v*(1-e)+match(donor,v,m).clamp(0,255)*e)))
ways={'grey':lambda v,m:page(logit(v*(1-m)+v.mean((2,3),keepdim=True)*m)),'other lung':lambda v,m:after(v,m,v.flip(3)),'healthy x1':lambda v,m:after(v,m,don[:1,None]),'healthy x4':lambda v,m:torch.stack([after(v,m,don[a:a+1,None]) for a in range(4)]).mean(0)}
def area(c,n): return up(torch.zeros(len(c),49).scatter_(1,c.flatten(1).argsort(1,descending=True)[:,:n],1.).view(-1,7,7))
nk,nn_=F.avg_pool2d(k,32)[:,0],F.avg_pool2d(kn,32)[:,0]; r=lambda v:torch.rand(v.shape,generator=G)*.3
for n in (3,6,10):
    A,B,C=area(m7,n),area((nk>.4)*(1.+r(nk))-9*(m7>=m7.flatten(1).sort(1,descending=True)[0][:,n-1,None,None]).float(),n),area((nn_>.4)*(1.+r(nn_)),n)
    for w,f in ways.items():
        a,b,c=base-f(x,A),base-f(x,B),f(xn,C)-bn; print(f'{n:2} cells {w:11} marked area -{a.mean():.0f} (median {a.median():.0f}, falls below 50 in {(base-a<50).float().mean():.0%})  other lung area -{b.mean():.0f}  marked beats other in {(a>b).float().mean():.0%}  healthy {c.mean():+.0f} (typical {c.abs().mean():.0f})',flush=True)
