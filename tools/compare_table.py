"""One table for the page: cover each method's 5 strongest of 49 cells (a tenth of the picture) flat grey, on 32 TB X-rays from Pakistan; how far does the page's score fall?"""
exec(open('covers.py').read().split("keep=page(o)>=50")[0])
base=page(o); go=lambda c:(base-page(logit(x*(1-(m:=up(torch.zeros(len(c),49).scatter_(1,c.flatten(1).argsort(1,descending=True)[:,:5],1.).view(-1,7,7))))+x.mean((2,3),keepdim=True)*m)))
rng=np.random.default_rng(1); n7=F.avg_pool2d(k,32)[:,0]; ran=torch.stack([go((n7>.4)+torch.rand_like(n7)*.5) for _ in range(4)]).mean(0)
print(len(x),'start',round(float(base.mean())),'random lung cells',round(float(ran.mean()),1)); own=None
oc=occlusion(x,net,48,lambda v:v.mean((2,3),keepdim=True).expand_as(v)); np.savez('map-CoverTest.npz',c=oc.numpy())  # the page's cover test paints grey
for n in ('CoverTest','Grad-CAM','HiResCAM','Grad-CAM++','LayerCAM,','Integrated','RISE'):
    a=go(torch.from_numpy(np.load(f'map-{n}.npz')['c'])); own=a if n=='Grad-CAM' else own; b=(a-ran).numpy(); c=np.percentile([rng.choice(b,len(b)).mean() for _ in range(2000)],[2.5,97.5]); print(f'{n:12} -{a.mean():.1f}  better than random by {b.mean():.1f} [{c[0]:.1f}, {c[1]:.1f}]')
