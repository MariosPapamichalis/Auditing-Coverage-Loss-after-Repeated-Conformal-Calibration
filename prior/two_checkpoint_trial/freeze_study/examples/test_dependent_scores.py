"""Independent checks by enumerating iid labeled pools and ordered subset lists."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import log
import numpy as np
from scipy.optimize import linprog
from dependent_scores import evaluate

COVERAGE_FRACTION = Fraction(9,10)
DELTA = 100*(1-COVERAGE_FRACTION)
POPULATION = {
    (0,0): Fraction(1,20), (1,0): Fraction(1,20),
    (0,1): Fraction(1,20), (1,1): Fraction(17,20),
}
ALPHA = Fraction(1,20)

def exhaustive(N, n, k, B, record):
    draws = list(combinations(range(N),n))
    health = defaultdict(Fraction)
    scenarios = defaultdict(Fraction)
    for pool in product(POPULATION,repeat=N):
        prob=Fraction(1)
        for z in pool: prob*=POPULATION[z]
        r=[sum(z[j] for z in pool) for j in range(2)]
        summary=[]
        for draw in draws:
            qualified=[sum(pool[i][j] for i in draw)>=k for j in range(2)]
            j=next((j for j,v in enumerate(qualified) if v),None)
            artifact=-1 if j is None else j if record=="fresh" else (j,r[j])
            summary.append(artifact)
            health[artifact]+=prob/len(draws)
        for seq in product(summary,repeat=B):
            if seq[0]==-1:
                harms=frozenset(a for a in seq[1:] if a!=-1)
                if harms: scenarios[harms]+=prob/Fraction(len(draws)**B)
    labels={p:i for i,p in enumerate(k for k in health if k!=-1)}
    m=len(labels)
    rows=[]
    coeff=[0.]*m
    coeff.extend(float(q*DELTA) for q in scenarios.values())
    rows.append([*[-float(health[a]) for a in labels],*[0.]*len(scenarios)])
    rhs=[float(ALPHA-sum(health[a] for a in labels))]
    for j,scenario in enumerate(scenarios):
        for artifact in scenario:
            row=np.zeros(len(coeff))
            row[labels[artifact]]=1
            row[m+j]=-1
            rows.append(row)
            rhs.append(0.)
    result=linprog(coeff,A_ub=rows,b_ub=rhs,bounds=(0,1),method="highs")
    assert result.success
    return result.fun

if __name__=="__main__":
    for N,n,k in [(3,2,1),(3,2,2),(4,3,2),(4,3,3)]:
        for B in [2,3,4]:
            alt=evaluate(N,n,k,float(COVERAGE_FRACTION),.05,float(ALPHA),B)
            predicted=[alt['fresh_pp'],alt['rank_pp']]
            independently=[exhaustive(N,n,k,B,record) for record in ["fresh","rank"]]
            assert np.max(np.abs(np.asarray(predicted)-independently))<1e-9
    print("Twenty-four fresh/rank results agree with independent exhaustive LPs to <1e-9 points.")
