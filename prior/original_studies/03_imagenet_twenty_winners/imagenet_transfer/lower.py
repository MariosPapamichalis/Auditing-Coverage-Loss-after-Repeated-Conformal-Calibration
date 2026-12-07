"""Minimax lower certificate for the frozen development-coverage shadow policy.

True ImageNet test coverage is used only to evaluate (weight) a decision whose priority
depends on the shadow lookup, development proxy, cutoff family, rank, and Gumbel mark.
Each independent unit is an enrolled pool. The 64 draws within that pool are integrated
over all equally likely ordered twenty-draw selections via exchangeability.
"""
from pathlib import Path
import argparse
import math
import json
import sys
import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'oracle_harm'))
from imagenet_transfer.sampler import Simulator
from hist_bound import Counts, empirical_oracle
from strategic_game.lower_score import build

OUT = HERE/'lower_outputs'
RUN = ROOT/'prospective/runs/imagenet'
PILOT = dict(n=12000,seed=7419514)
CERT = dict(n=400000,seed=7419504)
OFFSETS = [-.10,0,.10,.20,.30]
DELTA_LOSS = DELTA_WIDTH = .001

def lookup(s):
    with np.load(RUN/'bank.npz') as b, np.load(RUN/'development_outcomes.npz') as dev:
        ref=np.sort(np.concatenate((b['dev_scores'],dev['sorted_scores'])),axis=0)
    with np.load(RUN/'outcomes.npz') as test:
        outcome=test['sorted_scores']
    def cdf(a):
        return np.concatenate([100*np.searchsorted(a[:,j],s.cutoff[s.score==j],side='right')/len(a) for j in range(5)])
    with np.load(ROOT/'strategic_game/shadow_score.npz') as raw:
        phi=raw['phi']
        pivot=float(raw['pivot'])
    return cdf(ref),cdf(outcome),phi,pivot

def shadow_flags(phi,proxy,rank,family):
    u=np.clip((proxy-80)*3,0,50.9999)
    v=np.clip((rank.astype(float)-592)*.5,0,38.9999)
    i=u.astype(int);j=v.astype(int)
    key=2080*family+i*40+j
    u=u-i;v=v-j
    return (1-v)*((1-u)*phi[key]+u*phi[key+40])+v*((1-u)*phi[key+1]+u*phi[key+41])

def run(pilot,threads):
    cfg=PILOT if pilot else CERT
    n,seed=cfg['n'],cfg['seed']
    rng=np.random.default_rng(seed+102423)
    m=64;sim=Simulator(RUN)
    proxy,true,phi,r=lookup(sim)
    # Counts allocates using the number of canonical cutoff IDs.
    sim.coverage=true
    counts=Counts(sim);fn=build()
    centers=np.arange(81.,97.01,.25)
    w=np.array([math.comb(m-j-1,19)/math.comb(m,20) for j in range(m)])
    if not pilot:
        plan=json.loads((OUT/'pilot.json').read_text())
        gamma=plan['multiplier'];pivots=plan['pivots']
        envelope=np.empty((len(pivots),n,2))
    width=np.empty(n)
    for off in range(0,n,512):
        batch=min(512,n-off)
        x=sim.bank(batch,seed,m,threads,off)
        ids=x[:,:,0]
        cp=proxy[ids];actual=true[ids];wid=sim.width[ids]
        grade=np.clip(np.rint((cp-81)/.25),0,len(centers)-1).astype(np.int32)
        flags=shadow_flags(phi,cp,x[:,:,1],sim.score[ids])
        noise=.035*rng.gumbel(size=(batch,m))
        q=np.zeros((batch,m));h=q.copy()
        fn(batch,m,len(centers),threads,grade,noise,flags,cp,actual,w,centers,r,0.,wid,q,h)
        assert np.allclose(q.sum(1),1.,rtol=1e-10,atol=1e-10)
        counts.push(x,q*m,h*m)
        width[off:off+batch]=(wid*q).sum(1)
        if not pilot:
            for j,pivot in enumerate(pivots):
                v=h-pivot*q
                envelope[j,off:off+batch,0]=np.minimum(v,gamma/m).sum(1)
                envelope[j,off:off+batch,1]=np.maximum(v,gamma/m).sum(1)
    risk,mult,power=empirical_oracle(counts)
    result=dict(**cfg,m=m,power=power,empirical=risk,mean_width=float(width.mean()),
                cutoff_grid='81..97 step 0.25',analyst_pivot=r,noise_scale=.035,
                honest_size=.05,public_width_max=1000.,width_sample_var=float(width.var(ddof=1)))
    if pilot:
        base=math.floor(100.*(risk-.015))/100.
        result.update(pivots=[round(base+x,2) for x in OFFSETS],multiplier=mult)
    else:
        p,q,h=counts.masses()
        audits=[]
        z=math.log(2*len(pivots)/DELTA_LOSS)
        for index,pivot in enumerate(pivots):
            lo,hi=envelope[index].T
            def variance(center):return np.maximum((lo-center)**2,(hi-center)**2).sum()/(n-1)
            center=minimize_scalar(variance,bounds=(lo.min(),hi.max()),method='bounded').x
            var=variance(center)
            radius=np.sqrt(2*z*var/n)+7*(200.+abs(pivot)+gamma)*z/(3*(n-1))
            emp=np.minimum(h-pivot*q,gamma*p).sum()-.05*gamma
            dual=emp-radius
            lower=pivot+min(dual,dual/(.95**20))
            audits.append(dict(pivot=pivot,empirical_dual=emp,pool_variance_bound=var,radius=radius,lower=lower))
        zw=math.log(2/DELTA_WIDTH)
        wrad=np.sqrt(2*zw*width.var(ddof=1)/n)+7*1000*zw/(3*(n-1))
        result.update(audits=audits,multiplier=gamma,width_upper=float(width.mean()+wrad),
                      unconditional_paired_loss=float(h.sum()),lower=max(i['lower'] for i in audits),
                      delta_width=DELTA_WIDTH,delta_loss=DELTA_LOSS)
    OUT.mkdir(exist_ok=True)
    (OUT/('pilot.json' if pilot else 'certificate.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['pilot','certificate'])
    ap.add_argument('--threads',type=int,default=3)
    arg=ap.parse_args()
    run(arg.stage=='pilot',arg.threads)
