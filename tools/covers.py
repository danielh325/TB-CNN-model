"""How should a covered spot be filled in, and how big should it be? A good cover lowers the score where the TB evidence is and does nothing to a healthy X-ray.
Scores are the page's 0-100 scores. usage: covers.py <name>"""
import sys,time,json,numpy as np
src=open('compare_maps.py').read().split('print(f\'{len(x)} X-rays')[0]; src=src[:src.rindex('moved=')]; exec(src)
R=json.load(open('result-chest.json')); page=lambda l:100*torch.sigmoid((l-R['mid'])/R['spread'])
def fill(v,m):  # carry the surroundings into the hole
    keep=1-m; return blur(v*keep)/blur(keep.expand_as(v)).clamp(min=1e-3)
def box(cy,cx,size):
    yy,xx=torch.meshgrid(torch.arange(224),torch.arange(224),indexing='ij'); h=size/2
    return ((yy[None]>=cy[:,None,None]-h)&(yy[None]<cy[:,None,None]+h)&(xx[None]>=cx[:,None,None]-h)&(xx[None]<cx[:,None,None]+h)).float()[:,None]
fills={'blur':lambda v,m:blur(v),'grey':lambda v,m:v.mean((2,3),keepdim=True).expand_as(v),'surroundings':fill}
G=torch.Generator().manual_seed(3)
def spots(mask): i=torch.multinomial(F.avg_pool2d(mask,32)[:,0].flatten(1)**4+1e-6,1,generator=G)[:,0]; return (i//7)*32+16,(i%7)*32+16
q0=(s[I]=='Pakistan')&(y[I]==0); xn=X[I[q0]].float()[:,None]; kn=K[torch.from_numpy(q0)]; pick=torch.randperm(len(xn),generator=G)[:N]; xn,kn=xn[pick],kn[pick]
keep=page(o)>=50; x,k,o=x[keep],k[keep],o[keep]; m7=hires(x,net); top=m7.flatten(1).argmax(1); cy,cx=(top//7)*32+16,(top%7)*32+16; ry,rx=spots(k); ny,nx=spots(kn); side=(cx-112).abs()>=32
base,bn=page(o),page(logit(xn)); print(f'{len(x)} TB X-rays the model flags, average score {base.mean():.0f}; {len(xn)} healthy, average {bn.mean():.0f}')
if __name__=='__main__':
    for size in (48,64,80):
        for n_,f in fills.items():
            d=lambda v,b,yy,xx:(b-page(logit(v*(1-(m:=box(yy,xx,size)))+f(v,m)*m)))
            a,b,c,h=d(x,base,cy,cx),d(x,base,cy,223-cx)[side],d(x,base,ry,rx),d(xn,bn,ny,nx)
            print(f'{size}px {n_:13} strongest spot -{a.mean():.0f} (median {a.median():.0f}, falls by 5+ in {(a>=5).float().mean():.0%})  same spot other lung -{b.mean():.0f}  random lung spot -{c.mean():.0f}  healthy {-h.mean():+.0f} (typical change {h.abs().mean():.0f})',flush=True)
