"""Independent paired outcomes with known finite-law pass denominators. See sim.cpp and sim.py."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import betabinom,hypergeom
def check(ds, policies, here):
    archive=np.load(policies)
    hf=np.asarray(archive['h_fresh'],dtype=np.float64)*(1-1e-7);hr=np.asarray(archive['h_rank'],dtype=np.float64)*(1-1e-7)
    rows=np.load(here/f'{ds}_samples.npy',mmap_mode='r')
    cover=np.load(here/f'{ds}_coverage.npy')
    n=400;N=700;k=361;M=cover.shape[1];G=np.arange(k,M-n+k+1);u=np.arange(301)
    pr=betabinom.pmf(u,N-n,k,n-k+1);pr/=pr.sum()
    gate=np.clip((.25-(np.cumsum(pr)-pr))/pr,0,1)
    pg=betabinom.pmf(G-k,M-n,k,n-k+1);pg/=pg.sum()
    t=np.where(gate>0)[0][-1];eg=hypergeom.cdf(t-1,M-n,G-k,N-n)+gate[t]*hypergeom.pmf(t,M-n,G-k,N-n)
    lo=.75**19;hi=(1-.75**20)/.25
    Lg=lo+(hi-lo)*eg;Lr=lo+(hi-lo)*gate
    ED=(pg*(1-Lg))@cover[:,G-1].mean(axis=0)
    # P(G,R)=P(G)P(R|G), X = R-k conditional on G.
    pR=0.;pQ=0.
    for start in range(0,len(G),100):
        g=G[start:start+100];pgs=pg[start:start+100]
        active=pgs>1e-22
        if not np.any(active): continue
        g=g[active];pgs=pgs[active]
        pairs=pgs[:,None]*np.exp(hypergeom.logpmf(u[None,:],M-n,(g-k)[:,None],N-n))
        pR+=(pairs*hr[:,g-1,:].mean(axis=0)).sum()
        pQ+=(pairs*hr[:,g-1,:].mean(axis=0)*Lr).sum()
    falsef=pg@hf[:,G-1].mean(axis=0)
    alarmf=(pg*Lg)@hf[:,G-1].mean(axis=0)
    si,gi,ri,s,g,r=rows.T
    D=cover[si,gi]-cover[s,g]
    v1=hf[s,g]
    v2=hr[s,g,r]
    zf=(ED-D*v1)/(1-alarmf)
    zr=(ED-D*v2)/(1-pQ)
    def ms(x):
        return {'pp':100*x.mean(),'se':100*x.std(ddof=1)/np.sqrt(len(x))}
    return dict(dataset=ds,N=len(rows),false_f=float(falsef),false_r=float(pR),honest_false_mc_f=float(hf[si,gi].mean()),honest_false_mc_r=float(hr[si,gi,ri].mean()),pass_f=float(1-alarmf),pass_r=float(1-pQ),unfiltered=ms(D),fresh=ms(zf),rank=ms(zr),gain=ms(zf-zr))
if __name__=='__main__':
    import json
    ds=sys.argv[1]
    print(json.dumps(check(ds,sys.argv[2],Path(__file__).parent),indent=2))
