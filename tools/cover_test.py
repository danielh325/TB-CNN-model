"""The page's cover test: paint the outlined area flat grey and score again; then do the same with that shape on the other side.
Uses X-rays from Pakistan, which the model never trained on. usage: cover_test.py <name> <n>"""
exec(open('covers.py').read().split("if __name__")[0])
n7=(torch.arange(224)+.5)/32; W=torch.exp(-((n7[:,None]-torch.arange(7)-.5)**2)/(2*.55**2)); W/=W.sum(1,keepdim=True)
def region(c): t=torch.einsum('yr,xc,nrc->nyx',W,W,c.clamp(min=0)); return (t/t.amax((1,2),keepdim=True)>.55).float()[:,None]
def cover(v,m): return page(logit(v*(1-m)+v.mean((2,3),keepdim=True)*m))
A=region(m7); B=A.flip(3); far=(A*B).sum((1,2,3))/A.sum((1,2,3))<.2; a,b=base-cover(x,A),base-cover(x,B)
rng=np.random.default_rng(1); ci=lambda v:[round(float(q),0) for q in np.percentile([rng.choice(v.numpy(),len(v)).mean() for _ in range(2000)],[2.5,97.5])]
print(f'{len(x)} TB X-rays, start {base.mean():.0f}; outline covers {A.mean():.0%} of the picture; other side is clear of it in {far.sum()}')
print(f'outlined area -{a.mean():.0f} {ci(a)} median {a.median():.0f}, falls below 50 in {(base-a<50).float().mean():.0%}; among the {far.sum()} -{a[far].mean():.0f}, same shape on the other side -{b[far].mean():.0f} {ci(b[far])}; outlined falls more in {(a>b)[far].float().mean():.0%}')
c=cover(xn,A[torch.randint(len(A),(len(xn),),generator=G)])-bn; print(f'{len(xn)} healthy: {c.mean():+.0f} {ci(c)}, typical {c.abs().mean():.0f}, pushed over 50: {((bn<50)&(bn+c>=50)).float().mean():.0%} of them')
q=don=None
if '--map' in sys.argv or len(sys.argv)>1:
    t=time.time(); u=slice(0,40); oc=occlusion(x[u],net,48,lambda v:v.mean((2,3),keepdim=True).expand_as(v)); O=region(oc); inter=((O*A[u]).sum((1,2,3))>0).float().mean(); e=base[u]-cover(x[u],O); print(f'cover map ({time.time()-t:.0f}s): covers {O.mean():.0%}, its outline -{e.mean():.0f} (evidence outline on the same {len(e)}: -{a[u].mean():.0f}); on lungs {((O*k[u]).sum()/O.sum()):.0%}; overlaps the evidence outline in {inter:.0%}, same strongest cell or a neighbour {((oc.flatten(1).argmax(1)//7-m7[u].flatten(1).argmax(1)//7).abs().le(1)&(oc.flatten(1).argmax(1)%7-m7[u].flatten(1).argmax(1)%7).abs().le(1)).float().mean():.0%}')
    both=((A[u]+O)>0).float(); f=base[u]-cover(x[u],both); print(f'covering both outlines -{f.mean():.0f}, below 50 in {(base[u]-f<50).float().mean():.0%}')
    gc=region(gradcam(x[u],net)); print(f'Grad-CAM outline covers {gc.mean():.0%}: -{(base[u]-cover(x[u],gc)).mean():.0f}')
