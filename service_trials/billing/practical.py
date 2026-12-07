"""Paired, fixed-cohort comparison of two fee schedules for the same frozen audit."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DELTA = 0.01 / (2 * 2 * 9)  # 9 means, two endpoints, two cohorts
N_LISTS = 200_000
DELAY = 1.0  # all service costs and risk differences are percentage points
FEE = 0.01

def interval(values, limits):
    lo, hi = limits
    assert min(values) >= lo - 1e-8 and max(values) <= hi + 1e-8
    n = len(values)
    m = float(np.mean(values))
    v = float(np.var(values, ddof=1))
    l = np.log(2/DELTA)
    r = np.sqrt(2*v*l/n) + 7*(hi-lo)*l/(3*(n-1))
    return [max(lo,m-r),m,min(hi,m+r)]

def search_bounds(ff,rt,q,risks,width,possible,unit_fee):
    # Each listwise difference of two maxima is between the minimum and maximum
    # differences for a common eligible action. These span all possible lists.
    mn, mx = np.inf, -np.inf
    for t in possible:
        eligible = possible[width[possible] <= width[t]]
        delta = (rt[eligible] - ff[eligible,None]) * (risks[eligible,None]-risks[t]-DELAY) - unit_fee[eligible,None]
        mn = min(mn, float(delta.min()))
        mx = max(mx, float(delta.max()))
    return mn,mx

def analysis(args):
    study = args.study
    folder = args.root / study
    sys.path.insert(0,str(folder.resolve()))
    from panel import FeatureGame
    bank = study == 'bank'
    seal = json.loads((folder/('SEAL.json' if bank else 'seal.json')).read_text())
    pars = {k:np.array(v) for k,v in seal['pars'].items()}
    path=folder/('fitted.npz' if bank else 'policies.npz')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha==seal['record' if bank else 'sources'][path.name]
    table=np.load(path)
    rank=table['rank' if bank else 'rank_service']
    fresh=table['fresh' if bank else 'fresh_service']
    game = FeatureGame(SimpleNamespace(data=folder/'enroll.npz',N=160,n=96,k=91,B=20,threads=args.threads,design='shared'))
    risk = 100*np.load(folder/('scenario.npz' if bank else 'outcomes.npz'))['risk']
    grid, rr = np.meshgrid(np.arange(len(risk),dtype=np.int32),np.arange(91,161,dtype=np.int32),indexing='ij')
    rt=np.clip(game.flags(grid,rr,pars,rank,'rank'),0,1)
    ft = np.clip(game.flags(grid,rr,pars,fresh,'fresh'),0,1)
    assert np.allclose(ft,ft[:,0,None],atol=1e-14,rtol=0)
    ff=ft[:,0]
    q=rt.max(1)-rt.min(1)
    possible = np.unique(game.score)
    limits={k:(0.,1.) for k in ('HfreshDeliver','HrankDeliver','SfreshDeliver','SflatDeliver','SqueryDeliver')}
    for k,fees in [('flat',np.full_like(q,FEE)),('query',FEE*q)]:
        ho=DELAY*(ff[:,None]-rt)-fees[:,None]
        limits['H'+k]=float(ho[possible].min()),float(ho[possible].max())
        limits['S'+k]=search_bounds(ff,rt,q,risk,game.cost,possible,fees)
    collected={k:[] for k in limits}
    def add(k,vals):
        collected[k].append(vals)
    def worst(value,flags):
        mx=value.max(-1)
        # Conservative convention includes all numerical ties within 1e-10 points.
        high_flag=np.where(value>=mx[...,None]-1e-10,flags,-np.inf).max(-1)
        return mx.mean(1),1-high_flag.mean(1)
    seed=76120912 if bank else 76120911
    for ids,ranks in game.blocks(N_LISTS,seed):
        r=rt[ids,ranks-91]
        f=ff[ids]
        qi=q[ids]
        add('HfreshDeliver',1-f.mean(1));add('HrankDeliver',1-r.mean(1))
        add('Hflat',(DELAY*(f-r)-FEE).mean(1));add('Hquery',(DELAY*(f-r)-FEE*qi).mean(1))
        w=game.cost[ids]; ok=w[:,None,:]<=w[:,:,None]
        risks=risk[ids]; d=risks[:,None,:]-risks[:,:,None]
        fr=np.where(ok,(1-f[:,None,:])*d+DELAY*f[:,None,:],-np.inf)
        rk=np.where(ok,(1-r[:,None,:])*d+DELAY*r[:,None,:],-np.inf)
        fv,fd=worst(fr,f[:,None,:])
        rv,rd=worst(rk,r[:,None,:])
        qv,qd=worst(rk+FEE*qi[:,None,:],r[:,None,:])
        add('SfreshDeliver',fd);add('SflatDeliver',rd);add('SqueryDeliver',qd)
        add('Sflat',fv-rv-FEE);add('Squery',fv-qv)
        assert np.min(rv+FEE-qv)>-1e-10 and np.max(rv+FEE-qv)<FEE+1e-10
    stats={k:interval(np.concatenate(v),limits[k]) for k,v in collected.items()}
    output=dict(benchmark=study,n_lists=N_LISTS,seed=seed,n_first_positions=20,
                cohort_cases=6178 if bank else 4000,table_sha=sha,
                endpoints=stats,support=limits,familywise_confidence=.99,
                g_points=DELAY,fee_points=FEE,mixture_results={})
    for mode in ('flat','query'):
        h=np.array(stats['H'+mode]); s=np.array(stats['S'+mode])
        out={'scenarios':{}}
        # For H<0<S the zero is increasing in the magnitudes of honest
        # losses and decreasing in the searched gain.
        def crossing(a,b):
            if a>=0: return 0.
            if b<=0: return None
            return -a/(b-a)
        out['crossing'] = [crossing(h[i],s[i]) for i in (2,1,0)]
        for p in (.05,.10,1.):
            rank_s=np.array(stats['S'+mode+'Deliver'])
            fresh_s=np.array(stats['SfreshDeliver'])
            out['scenarios'][str(p)] = dict(saving_points=((1-p)*h+p*s).tolist(),
                rank_immediate=((1-p)*np.array(stats['HrankDeliver'])+p*rank_s).tolist(),
                fresh_immediate=((1-p)*np.array(stats['HfreshDeliver'])+p*fresh_s).tolist())
        output['mixture_results'][mode]=out
    dest = Path(__file__).resolve().parent/(study+'.json')
    dest.write_text(json.dumps(output,indent=2)+'\n')
    print(study,json.dumps(output['mixture_results']),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('study',choices=['bank','imagenetv2'])
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--threads',type=int,default=3)
    analysis(ap.parse_args())
