"""Independent finite-observation, one-sided bound on best achievable passing harm.

All risk variables use coverage percentage points. Tuning r and lambda must be
independent of the certification release pairs (or protected by multiplicity).
One row is one independent, complete fixed-benchmark search plus its first draw.
"""
import numpy as np

ALPHA = 0.05
TAU = 0.25
BUDGET = 20
A = (1-TAU)**(BUDGET-1)
B = (1-(1-TAU)**BUDGET)/TAU
# Most powerful test when the private width population percentile is revealed,
# while the three private reference outcomes are hidden.
POWER_CAP = A*ALPHA + (B-A)*(1-(1-ALPHA)**4)/4

def _quantities(releases, coverage, max_rank=700):
    a=np.asarray(releases)
    if a.ndim!=2 or a.shape[1]!=4: raise ValueError('Need (honest id, rank, searched id, rank)')
    if np.any(a<0) or np.max(a[:,[1,3]])>max_rank: raise ValueError('Invalid id or rank')
    cov=np.asarray(coverage,dtype=np.float64)
    if np.max(a[:,[0,2]])>=len(cov): raise ValueError('IDs outside coverage table')
    ids_h=a[:,0].astype(np.int64)*(max_rank+1)+a[:,1]
    ids_q=a[:,2].astype(np.int64)*(max_rank+1)+a[:,3]
    delta=cov[a[:,0]]-cov[a[:,2]]
    return ids_h,ids_q,delta

def _empirical_positive_part(ids_h, ids_q, delta, pivot, multiplier):
    size=int(max(ids_h.max(),ids_q.max()))+1
    cell_sum = np.bincount(ids_q,weights=delta-pivot,minlength=size)
    cell_sum -= multiplier*np.bincount(ids_h,minlength=size)
    return np.sum(np.maximum(cell_sum,0))/len(delta)

def _correction(xabs, span, n, error):
    # xabs bounds deviations around a chosen fixed center observation by observation.
    variance_bound=float(np.dot(xabs,xabs)/(n-1))
    log=np.log(2/error)
    return (2*variance_bound*log/n)**.5 + 7*span*log/(3*(n-1)),variance_bound

def lower_optimum(releases, coverage, pivot, multiplier, err=.025, loss_absolute_bound=None):
    """Lower bound on optimal signed passing risk among all level-5% tests.

    loss_absolute_bound is a *deterministic*, known bound on |D| in pp. Defaults
    to the exact coverage span of the supplied frozen cutoff lookup. If supplying
    a restricted rank slice, account separately for all excluded probability.
    """
    if multiplier<0 or not 0<err<1: raise ValueError('Need nonnegative multiplier and valid error budget')
    p,q,d=_quantities(releases,coverage)
    n=len(d)
    harm_range=np.ptp(coverage) if loss_absolute_bound is None else loss_absolute_bound
    if np.max(np.abs(d))>harm_range+1e-9: raise ValueError('Invalid deterministic loss range')
    # Sample dual is no greater than empirical mean of the fixed p-law optimizer.
    baseline=d.mean()-pivot
    dual = baseline-multiplier*ALPHA-_empirical_positive_part(p,q,d,pivot,multiplier)
    lo=min(0.,-harm_range-pivot);hi=max(0.,harm_range-pivot)+multiplier
    rad,var=_correction(np.abs(d-pivot)+.5*multiplier,hi-lo,n,err)
    dl=dual-rad
    risk_lower=pivot+dl/(1-POWER_CAP if dl<0 else 1.)
    return dict(pivot=pivot,multiplier=multiplier,dual_empirical=dual,
                radius=rad,variance_envelope=var,dual_lower=dl,minimum_risk_lower=risk_lower,
                n=n,error=err,range_pp=float(harm_range),power_cap=POWER_CAP)

def regret_bounds(releases,coverage,pivot,multiplier,baseline_low,baseline_high,
                  baseline_risk_interval,error=.025):
    """Gain upper bound against a comparator whose per-rank flag probabilities
    are in independently certified [baseline_low,baseline_high]. baseline_risk_interval
    is a valid CI for that comparator's mean of D conditional on a pass.
    All univariate array entries correspond to inclusive original-pool counts 0..700.

    The regret score is paired: (D-r)(phi(Q)-b(Q)) - lambda phi(P).
    Empirical positive-part maximization dominates the empirical score evaluated
    at any fixed optimizer. Use a concentration envelope that preserves the
    cancellation of D when the comparator and the optimum take the same action.
    """
    if multiplier<0: raise ValueError('A nonnegative multiplier is necessary')
    p,q,d=_quantities(releases,coverage)
    a=np.asarray(releases)
    b_l=np.asarray(baseline_low)[a[:,3]]; b_h=np.asarray(baseline_high)[a[:,3]]
    if np.any(b_l<0) or np.any(b_h>1) or np.any(b_h<b_l):raise ValueError('Invalid rank controls')
    dev=d-pivot
    b_dev_min=np.where(dev>=0,b_l,b_h)*dev
    emp_upper=multiplier*ALPHA+_empirical_positive_part(p,q,d,pivot,multiplier)-np.mean(b_dev_min)
    # Fixed optimizer phi*. X=(D-r)(phi*(Q)-b(Q))-lambda phi*(P).
    raw_lo=np.minimum(0,dev)-np.maximum(dev*b_l,dev*b_h)-multiplier
    raw_hi=np.maximum(0,dev)-b_dev_min
    center=-multiplier/2
    absbound=np.maximum(np.abs(raw_lo-center),np.abs(raw_hi-center))
    span=2*(float(np.ptp(coverage))+abs(pivot))+multiplier
    rad,var=_correction(absbound,span,len(d),error)
    absolute_pivot_error=max(abs(pivot-v) for v in baseline_risk_interval)
    num=emp_upper+rad+POWER_CAP*absolute_pivot_error
    gain_upper=num/(1-POWER_CAP) if num>=0 else num
    return dict(empirical=emp_upper,radius=rad,variance_envelope=var,
                pivot_bias=POWER_CAP*absolute_pivot_error,gain_upper=gain_upper,n=len(d))

def streaming_certificate(releases,coverage,pivot,multiplier,baseline_low,baseline_high,
                          baseline_risk_interval,error=.005,chunk=100000):
    """Direct O(number of cells + chunk) bound using recorded independent pairs."""
    n=len(releases)
    if multiplier<0 or not 0<error<1:raise ValueError('Invalid dual multiplier/error')
    coverage=np.asarray(coverage,dtype=float)
    cell_score=np.zeros(len(coverage)*701,dtype=np.float64)
    baseline_min=0.; sq_bound=0.
    for lo in range(0,n,chunk):
        batch=releases[lo:lo+chunk]
        p,q,d=_quantities(batch,coverage)
        dev=d-pivot
        b_l=baseline_low[batch[:,3]]
        b_h=baseline_high[batch[:,3]]
        if np.any(b_l>b_h) or np.any(b_l<0) or np.any(b_h>1):
            raise ValueError('Invalid bound on reference test')
        np.add.at(cell_score,q,dev)
        np.add.at(cell_score,p,-multiplier)
        minbase=np.where(dev>=0.,dev*b_l,dev*b_h)
        baseline_min+=minbase.sum()
        xlo=np.minimum(0.,dev)-np.maximum(dev*b_l,dev*b_h)-multiplier
        xhi=np.maximum(0.,dev)-minbase
        bound=np.maximum(np.abs(xlo+multiplier/2),np.abs(xhi+multiplier/2))
        sq_bound+=np.dot(bound,bound)
    hinge=np.sum(cell_score,where=cell_score>0.)/n
    log=np.log(2/error)
    ran=2*(float(np.ptp(coverage))+abs(pivot))+multiplier
    var=sq_bound/(n-1)
    rad=np.sqrt(2*var*log/n)+7*ran*log/(3*(n-1))
    empirical=multiplier*ALPHA+hinge-baseline_min/n
    bias=POWER_CAP*max(abs(pivot-x) for x in baseline_risk_interval)
    num=empirical+rad+bias
    return dict(n=n,pivot=pivot,multiplier=multiplier,empirical_upper=empirical,
        concentration=rad,variance_envelope=var,pivot_bias=bias,
        hinge=hinge,baseline_centered_floor=baseline_min/n,power_cap=POWER_CAP,
        gain_upper=num/(1-POWER_CAP) if num>=0 else num,error=error)

if __name__=='__main__':
    from pathlib import Path
    import argparse,json
    from sim import Simulator
    p=argparse.ArgumentParser()
    p.add_argument('--draws',type=Path,required=True)
    p.add_argument('--pivot',type=float,required=True)
    p.add_argument('--multiplier',type=float,required=True)
    p.add_argument('--flags',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    ar=p.parse_args()
    rows=np.load(ar.draws,mmap_mode='r')
    with np.load(ar.flags) as b: lo,hi=b['finite_lower'],b['finite_upper']
    result=json.loads(ar.baseline.read_text())['finite']
    rr=[result['risk_lower'],result['risk_upper']]
    c=streaming_certificate(rows,Simulator().coverage,ar.pivot,ar.multiplier,lo,hi,rr)
    ar.out.write_text(json.dumps(c,indent=2)+'\n')
    print(c,flush=True)
