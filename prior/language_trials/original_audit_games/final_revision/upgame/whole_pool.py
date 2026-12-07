"""Per-submission inspection of independent calibration pools with one fixed score.
Units of payoffs and the flag cost are percentage points.
"""
from itertools import product
import argparse, json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.stats import beta

def threshold_response(k=631, n=700, count=20, alpha=.05, cost=0.):
    law=beta(k,n+1-k)
    q=law.ppf(alpha)
    m=count-1
    # If first pool passes, it is always an available nonnegative outcome.
    good=100*quad(lambda t:law.sf(t)*(1-(alpha+law.sf(t))**m),q,1,epsabs=1e-13)[0]
    # If the first fails, a pass has negative paired harm.
    # A cost-zero outside option or a cost-zero flag removes this term.
    first_fail=law.expect(lambda u:u,lb=0,ub=q)/alpha
    neg=100*alpha*((first_fail-q)*(1-alpha**m)-quad(lambda t:(alpha+law.sf(t))**m-alpha**m,q,1,epsabs=1e-13)[0])
    # Integrate over the loss to be paid before the analyst switches to a flag.
    # With first x<q, min(c,100*(min passing pool - x)_+) is incurred.
    def given_x(x):
        if x>=q: return 0.
        minimum=min(cost,100*(q-x))
        end=min(1,x+cost/100)
        if end>q:
            minimum+=100*quad(lambda t:(alpha+law.sf(t))**m,q,end,epsabs=1e-12)[0]
        if x+cost/100>1:
            minimum+=(cost-100*(1-x))*alpha**m
        return minimum
    compulsory=0. if cost==0 else quad(lambda x:law.pdf(x)*given_x(x),max(0,law.ppf(1e-15)),q,epsabs=5e-12)[0]
    return dict(cutoff=q, always_minimum_passing_harm=good+neg,
                all_fail_probability=alpha**count,optimal_with_abstention=good,
                optimal_compulsory=good-compulsory, cost=cost)

def quantize(K,k=631,n=700,count=20,means=False):
    """Clip only the extreme tails and round to interval midpoints."""
    law=beta(k,n+1-k)
    lo,hi=law.ppf([1e-8,1-1e-8]); edges=np.linspace(lo,hi,K+1)
    mid=(edges[:-1]+edges[1:])/2
    # Add tails to endpoint bins. For rounding errors, max distortion on any
    # list is bounded by step + |first clip error| + sum_i |clip error_i|.
    p=law.cdf(np.r_[edges[1:-1],1])-law.cdf(np.r_[0,edges[1:-1]])
    tails=quad(law.cdf,0,lo)[0]+quad(law.sf,hi,1)[0]
    epsilon=100*((hi-lo)/K+(1+count)*tails)
    if means:
        edges[0]=0; edges[-1]=1
        momentlaw=beta(k+1,n+1-k)
        mid=law.mean()*np.diff(momentlaw.cdf(edges))/p
    return p, 100*mid, epsilon, edges

def oracle(a,p,x,B,c,decline=False):
    # For fixed first x, sort other candidates by their payoff. Powers of the
    # cumulative masses give exactly the winning probability, including ties.
    m=B-1
    delta=x[:,None]-x[None,:]+c
    values=a[None,:]*delta-c
    order=np.argsort(values,axis=1,kind='stable')
    values_sorted=np.take_along_axis(values,order,axis=1)
    cumul=np.cumsum(p[order],axis=1)
    max_p=np.diff(cumul**m,axis=1,prepend=0.)
    fallback=-c*(1.-a)
    choose=(values_sorted>np.maximum(0 if decline else -np.inf,fallback[:,None]))
    w=max_p*choose
    rest=1.-w.sum(axis=1)
    remaining_weight=p*rest*(np.logical_or(not decline,fallback>=0))
    winning_weight=p[:,None]*w
    g=np.bincount(order.ravel(),weights=(winning_weight*np.take_along_axis(delta,order,axis=1)).ravel(),minlength=len(x))+remaining_weight*c
    value=(winning_weight*values_sorted).sum()+np.sum(p*rest*(np.maximum(0,fallback) if decline else fallback))
    return float(value),g,np.bincount(order.ravel(),weights=winning_weight.ravel(),minlength=len(x))

def solve(K,B,c,alpha,decline=False,steps=501,tol=.003):
    """A deterministic cutting-plane LP supplies primal/dual bounds."""
    p,x,epsilon,edges=quantize(K,count=B,means=True)
    # Flag coordinates improve scaling since p*sum(1-a) is small.
    # Drop no atoms. Index directions are f=(1-a). Free z lower bounds.
    planes=[]; rhs=[]; slopes=[]; constants=[]; upper=float('inf'); best=None; lower=-np.inf
    a=np.ones_like(p)*(1-alpha)
    for it in range(steps):
        flags=np.clip(1-a,0.,1.)
        size=p@flags
        if size>alpha-1e-13:
            flags*=max(0.,alpha-1e-13)/size
        a=1-flags
        value,grad,slope=oracle(a,p,x,B,c,decline)
        slopes.append(slope); constants.append(value-grad@a)
        if value<upper: upper=value;best=a.copy()
        # z >= value + grad*(1-f-a).
        planes.append(np.r_[-grad,-1]); rhs.append(-value-grad@(1-a))
        res=linprog(np.r_[np.zeros(K),1.],A_ub=np.vstack([np.r_[p,0],*planes]),
                    b_ub=np.r_[alpha,rhs],bounds=[(0,1)]*K+[(None,None)],method='highs')
        if not res.success: raise RuntimeError(res.message)
        lower=res.fun
        if upper-lower<tol: break
        a=1-res.x[:-1]
    weights=-res.ineqlin.marginals[1:]
    # Roundoff guards. Nonnegative weights summing to one give a legal mixture
    # of analyst policies regardless of the accuracy of the LP dual.
    weights=np.maximum(0.,weights);weights/=weights.sum()
    all_grad=-np.asarray(planes)[:,:-1]
    grad=weights@all_grad
    nonfirst=weights@np.array(slopes)
    constant=weights@np.array(constants)
    # The mixture chooses from the bin labels only. Given the selected pool's
    # true coverage, its marginal utility per honest observation is affine.
    # Find the best full-record audit for this fixed randomized analyst.
    law=beta(631,70)
    moment=beta(632,70)
    def integral_at(price):
        with np.errstate(divide='ignore',invalid='ignore'):
            cut=(x+(grad-price*p)/nonfirst)/100.
        cut=np.where(nonfirst>0,cut,np.where(grad>price*p,1.,0.))
        cut=np.clip(cut,edges[:-1],edges[1:])
        mass=law.cdf(cut)-law.cdf(edges[:-1])
        first=100.*law.mean()*(moment.cdf(cut)-moment.cdf(edges[:-1]))
        excess=((grad/p-price)*mass+(nonfirst/p)*(x*mass-first)).sum()
        return mass.sum(),excess
    lo=0.;hi=max(1.,float(np.max((grad+nonfirst*x)/p)))
    for _ in range(85):
        price=(lo+hi)/2
        if integral_at(price)[0]>alpha:lo=price
        else:hi=price
    price=hi
    fixed_policy_lower=constant+sum(grad)-alpha*price-integral_at(price)[1]
    # Refine each coarse bin before evaluating the best-informed response to
    # the piecewise-constant pass rule. Use midpoint error for a rigorous upper.
    fine=12
    fp,fx,error,_=quantize(fine*K,count=B,means=False)
    fixed_audit_upper=oracle(np.repeat(best,fine),fp,fx,B,c,decline)[0]+error
    return dict(bins=K, attempts=B, cost=c, outside_option=decline, iterations=it+1,
                discrete_upper=upper, discrete_lower=lower, continuous_error=epsilon,
                lower=fixed_policy_lower,upper=fixed_audit_upper, price=price,expected_honest_flags=float(p@(1-best)))

def verify_small_game():
    p=np.array([.15,.35,.5]); x=np.array([85.,90.,92.])
    for c in (0.,1.,20.):
        for outside in (True,False):
            a=np.array([.72,.96,.998]); B=3
            value,g,slope=oracle(a,p,x,B,c,outside)
            expected=0.
            for idx in product(range(len(p)),repeat=B):
                v=[a[i]*(x[idx[0]]-x[i]+c)-c for i in idx]
                expected+=np.prod(p[list(idx)])*max(v+([0.] if outside else []))
            np.testing.assert_allclose(value,expected,atol=1e-13)
            trial=np.array([.8,.98,.979])
            np.testing.assert_array_less(value+g@(trial-a)-1e-12,oracle(trial,p,x,B,c,outside)[0])
            assert np.min(slope)>=0 and np.sum(slope)<=1+1e-12

if __name__=='__main__':
    verify_small_game()
    ap=argparse.ArgumentParser()
    ap.add_argument('--bins',type=int,default=100);ap.add_argument('--steps',type=int,default=501);ap.add_argument('--cost',type=float,default=0.);ap.add_argument('--outside-option',action='store_true')
    args=ap.parse_args()
    print(json.dumps(threshold_response(cost=args.cost),indent=2),flush=True)
    print(json.dumps(solve(args.bins,20,args.cost,.05,args.outside_option,steps=args.steps),indent=2))
