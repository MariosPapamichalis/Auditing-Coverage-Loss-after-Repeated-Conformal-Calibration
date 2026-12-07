"""Informed selection among twenty whole pools, from archived LAC score tables."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import betabinom
from whole_pool import oracle

def cutoff_law(folder,development=False):
    with np.load(folder/'bank.npz') as data:
        assert data['menu'][0]=='lac'
        scores=np.sort(data['dev_scores' if development else 'eval_scores'][:,0])
    with np.load(folder/('development_outcomes.npz' if development else 'outcomes.npz')) as data:
        target=data['sorted_scores'][:,0]
    n=700;k=631;gaps=np.arange(len(scores)-n+1)
    weights=betabinom.pmf(gaps,len(scores)-n,k,n+1-k)
    weights/=weights.sum()
    covers=100*np.searchsorted(target,scores[k-1+gaps],side='right')/len(target)
    cuts,starts=np.unique(scores[k-1+gaps],return_index=True)
    cuts=cuts.astype(float)
    weights=np.add.reduceat(weights,starts)
    covers=covers[starts]
    keep=weights>0
    return cuts[keep],weights[keep],covers[keep]

def load_law(folder,development=False):
    _,weights,covers=cutoff_law(folder,development)
    raw,starts=np.unique(covers,return_index=True)
    weights=np.add.reduceat(weights,starts)
    keep=weights>0
    return weights[keep],raw[keep]

def protected_value(pf,xf,bins=90,B=20,c=0.,alpha=.05,steps=450,rule_only=False):
    sf=np.cumsum(pf)
    lo,hi=xf[np.searchsorted(sf,[1e-10,1-1e-10])]
    cut_points=np.linspace(lo,hi,bins+1)[1:-1]
    groups=np.searchsorted(cut_points,xf)
    # Some bins may be empty when many covered fractions coincide.
    cells,groups=np.unique(groups,return_inverse=True)
    p=np.bincount(groups,weights=pf); K=len(p)
    x=np.bincount(groups,weights=pf*xf)/p
    planes=[];rhs=[];slopes=[];constants=[]
    f=np.full(K,alpha); ub=np.inf
    for it in range(steps):
        f=np.clip(f,0,1);f*=min(1.,(alpha-1e-13)/max(p@f,1e-15))
        a=1-f
        v,g,d=oracle(a,p,x,B,c)
        if v<ub: ub=v;best=a.copy()
        planes.append(np.r_[-g,-1]);rhs.append(-v-g@f)
        slopes.append(d);constants.append(v-g@a)
        lp=linprog(np.r_[np.zeros(K),1.],A_ub=np.vstack([np.r_[p,0],*planes]),b_ub=np.r_[alpha,rhs],bounds=[(0,1)]*K+[(None,None)],method='highs')
        if not lp.success:raise RuntimeError(lp.message)
        if ub-lp.fun<.0015:break
        f=lp.x[:-1]
    if rule_only:
        return best[groups]
    weights=np.maximum(0.,-lp.ineqlin.marginals[1:]);weights/=weights.sum()
    grad=-weights@np.array(planes)[:,:-1]
    d=weights@np.array(slopes)
    h=(grad[groups]-d[groups]*(xf-x[groups]))/p[groups]
    idx=np.argsort(-h)
    past=np.r_[0.,np.cumsum(pf[idx])[:-1]]
    flagged=np.minimum(pf[idx],np.maximum(0,alpha-past))*(h[idx]>0)
    lower=float(weights@constants+sum(grad)-flagged@h[idx])
    # Merge tail states only for the upper bound. A list containing one changes
    # its utility by at most 200+c points; honest budget uses unmerged states.
    mask=(pf>1e-13)
    tail=float(np.sum(pf[~mask]))
    marginal=pf[mask]/(1-tail)
    upper=oracle(best[groups][mask],marginal,xf[mask],B,c)[0]+B*tail*(200+c)
    # Observing every fine atom is affordable after removing negligible tails.
    base=oracle(np.ones(mask.sum()),marginal,xf[mask],B,0.)[0]
    # Mandatory tie randomization at the detector boundary for a discrete law.
    detf=np.clip((alpha-np.r_[0,np.cumsum(pf)[:-1]])/pf,0,1)
    deth=oracle(1-detf[mask],marginal,xf[mask],B,c)[0]
    return dict(eligible_coverage_values=len(xf),fitting_bins=K,nonnegligible_values=int(mask.sum()),tail_error=B*tail*(200+c),limits=[lower,upper],honest_flags=float(p@ (1-best)),no_audit=base,detector_response=deth,lp_iterations=it+1)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('data',type=Path)
    args=ap.parse_args()
    print(json.dumps({ds:protected_value(*load_law(args.data/ds)) for ds in ['cifar100','imagenet']},indent=2))
