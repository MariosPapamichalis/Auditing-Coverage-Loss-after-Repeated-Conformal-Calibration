"""Certified unlimited-retry values for the scalar monitored-rank game.

SciPy proposes audits and selection masses. Python integer and Fraction arithmetic
checks the feasibility and evaluates both certificates under the exact rank law.
The script needs numpy and scipy and writes bridge_results.json beside itself.
"""
from fractions import Fraction as Q
from math import comb, floor
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def certified_values(N, n, k, alpha):
    r = np.arange(k, k + N - n + 1)
    m = len(r)
    counts = [comb(int(s)-1, k-1)*comb(N-int(s), n-k) for s in r]
    total = comb(N,n)
    assert sum(counts) == total
    p = np.array([s/total for s in counts])
    cost_unit = Q(100,N+1)
    I,J = np.tril_indices(m,-1)
    pairs = len(I)
    ii = np.arange(pairs)
    constraints = coo_matrix((np.r_[(I-J)*float(cost_unit),-np.ones(pairs),-p],
                              (np.r_[ii,ii,np.full(m,pairs)],np.r_[J,I+m,np.arange(m)])),
                             shape=(pairs+1,2*m)).tocsr()
    solution = linprog(np.r_[np.zeros(m),p],A_ub=constraints,
                       b_ub=np.r_[np.zeros(pairs),float(alpha)-1],
                       bounds=[(0,1)]*m+[(0,None)]*m, method='highs')
    assert solution.success,solution.message

    den = 10**10
    flags = [max(0,min(den,floor((1-a)*den))) for a in solution.x[:m]]
    size = Q(sum(x*y for x,y in zip(flags,counts)),den*total)
    scale = min(Q(1),alpha/size) if size else Q(1)
    audit_den = den*scale.denominator
    accepted = [audit_den-scale.numerator*f for f in flags]
    assert sum((audit_den-a)*c for a,c in zip(accepted,counts)) <= alpha*total*audit_den
    upp_num = sum(counts[i]*max(accepted[j]*(i-j) for j in range(i+1)) for i in range(m))
    upper = cost_unit*Q(upp_num,total*audit_den)

    masses = np.zeros((m,m))
    masses[I,J] = np.maximum(0.,-solution.ineqlin.marginals[:pairs])
    h = [0]*m
    for i in range(1,m):
        # Rational mixture over nonnegative-loss destinations. Any rounding
        # remainder is assigned to the first rule, which incurs zero loss.
        raw = masses[i,:i].copy()
        denom=max(p[i],raw.sum())
        if denom:
            raw /= denom
        weights=[floor(z*den) for z in raw]
        if sum(weights)>den:
            weights[max(range(i),key=lambda j:weights[j])]-=sum(weights)-den
        assert min(weights)>=0 and sum(weights)<=den
        for j,w in enumerate(weights):
            h[j] += counts[i]*w*(i-j)

    # The dual witness is one valid analyst strategy against every audit.
    # Spend the honest rejection budget greedily on the largest damage per
    # honest unit, ordering the rational ratios without floating arithmetic.
    order=sorted(range(m),key=lambda i:Q(h[i],counts[i]),reverse=True)
    budget=alpha*total
    prevented=Q(0)
    for j in order:
        use=min(budget,counts[j])
        prevented+=use*Q(h[j],counts[j])
        budget-=use
        if not budget: break
    lower=cost_unit*(sum(h)-prevented)/(total*den)
    assert 0<=lower<=upper

    t_idx=next(j for j in range(m) if sum(counts[:j+1])>alpha*total)
    t=int(r[t_idx])
    strict_size=Q(sum(counts[:t_idx]),total)
    boundary=1-(alpha*total-sum(counts[:t_idx]))/counts[t_idx]
    assert 0<=boundary<=1
    hard_cap=cost_unit*Q(sum(counts[i]*(i-t_idx) for i in range(t_idx+1,m)),total)
    # Full-information threshold cap computed with outward rational bounds
    # on powers of the exact, rational boundary pass probability. Interval
    # rounding keeps denominator size small.
    grid=10**20
    alo=(boundary.numerator*grid)//boundary.denominator
    ahi=-((-boundary.numerator*grid)//boundary.denominator)
    powlo=powhi=grid
    lsum=hsum=0
    for i in range(t_idx+1,m):
        powlo=powlo*alo//grid
        powhi=-((-powhi*ahi)//grid)
        lsum+=counts[i]*((i-t_idx-1)*grid+powlo)
        hsum+=counts[i]*((i-t_idx-1)*grid+powhi)
    quant_lo=cost_unit*Q(lsum,total*grid)
    quant_hi=cost_unit*Q(hsum,total*grid)
    def round_down(x,precision=7):
        return float(Q((x.numerator*10**precision)//x.denominator,10**precision))
    def round_up(x,precision=7):
        return -round_down(-x,precision)
    return dict(N=N,n=n,k=k,alpha=float(alpha),t=t,nonrandom_honest_flags=float(strict_size),
                nonrandom_hard_cap=[round_down(hard_cap),round_up(hard_cap)],
                exact_size_threshold_cap=[round_down(quant_lo),round_up(quant_hi)],
                boundary_pass=float(boundary),
                optimal_unlimited_monitored=[round_down(lower),round_up(upper)])

if __name__=='__main__':
    rows=[certified_values(N,n,k,a) for N,n,k in [(700,400,361),(700,400,369),(160,96,91)]
          for a in [Q(1,100),Q(1,20),Q(1,10)]]
    out=Path(__file__).with_name('bridge_results.json')
    out.write_text(json.dumps(rows,indent=2)+'\n')
    for z in rows:
        print(z['N'],z['k'],z['alpha'],z['exact_size_threshold_cap'],z['optimal_unlimited_monitored'])
