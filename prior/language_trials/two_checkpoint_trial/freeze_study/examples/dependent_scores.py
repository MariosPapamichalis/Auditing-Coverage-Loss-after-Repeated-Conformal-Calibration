"""Sharp audit-game values for two dependent scores under iid enrollment."""
import argparse
from functools import lru_cache
from math import comb, lgamma, log
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

def counts(total):
    for a in range(total + 1):
        for b in range(total - a + 1):
            for c in range(total - a - b + 1):
                yield a, b, c, total - a - b - c

def lp(h1, h2, w1, w2, w12, alpha):
    n = h1.size
    rr, ss = np.nonzero(w12 > 0)
    combinations = len(rr)
    target = np.r_[w1, w2, w12[rr, ss]]
    aux = 2*n + np.arange(combinations)
    rel = np.arange(combinations)
    rows = np.r_[np.zeros(2*n, dtype=int), 1+rel, 1+rel, 1+combinations+rel, 1+combinations+rel]
    cols = np.r_[np.arange(2*n), rr, aux, n+ss, aux]
    blocks = np.r_[-h1,-h2,np.ones(combinations),-np.ones(combinations),np.ones(combinations),-np.ones(combinations)]
    mat = coo_matrix((blocks,(rows,cols)),shape=(1+2*combinations,2*n+combinations))
    rhs = np.r_[alpha - h1.sum()-h2.sum(), np.zeros(2*combinations)]
    result = linprog(target,A_ub=mat,b_ub=rhs,bounds=(0.,1.),method="highs")
    if not result.success:
        raise ValueError(result.message)
    a1 = result.x[:n]
    a2 = result.x[n:2*n]
    value = float(w1@a1 + w2@a2 + np.sum(w12*np.maximum(a1[:,None],a2[None,:])))
    assert abs(value-result.fun)<1e-8
    assert (h1@(1-a1)+h2@(1-a2)) < alpha+1e-8
    # The opposing feasible policy splits the both-present mass using LP marginals.
    share = np.clip(-result.ineqlin.marginals[1:1+combinations],0.,w12[rr,ss])
    mass = np.r_[w1 + np.bincount(rr,weights=share,minlength=n),
                 w2 + np.bincount(ss,weights=w12[rr,ss]-share,minlength=n)]
    honest = np.r_[h1,h2]
    order = np.argsort(np.divide(mass,honest,out=np.zeros_like(mass),where=honest>0))[::-1]
    budget=alpha
    removable=0.
    for i in order:
        if not honest[i]>0 or budget<=0: continue
        spent=min(honest[i],budget)
        removable += spent/honest[i]*mass[i]
        budget -= spent
    lower=mass.sum()-removable
    assert abs(lower-value)<1e-8
    return value,(a1,a2),max(0,lower)

@lru_cache(maxsize=None)
def tables(N,n,k):
    small_c = [[comb(i,j) if j<=i else 0 for j in range(n+1)] for i in range(N+1)]
    sums=[]
    compatible=[s for s in counts(n) if s[1]+s[3]<k and s[2]+s[3]>=k]
    denominator=comb(N,n)
    p1=np.zeros(N+1)
    for r in range(N+1):
        p1[r]=sum(small_c[r][j]*small_c[N-r][n-j] for j in range(k,n+1))/denominator
    for a,b,c,d in counts(N):
        t = b+d
        r = c+d
        f0,f1,f2,f3 = small_c[a],small_c[b],small_c[c],small_c[d]
        p2 = sum(f0[i]*f1[j]*f2[l]*f3[m] for i,j,l,m in compatible)/denominator
        sums.append((a,b,c,d,t,r,p1[t],p2))
    mat=np.asarray(sums)
    return mat[:,:4].astype(int),mat[:,4:6].astype(int),mat[:,6:]

def evaluate(N,n,k,q,eps,alpha,B):
    probs = [1-q-eps,eps,eps,q-eps]
    if min(probs) < -1e-12: raise ValueError("invalid q/eps")
    probs=[max(t,0) for t in probs]
    c,r,p = tables(N,n,k)
    supported = np.ones(len(c),dtype=bool)
    for j,prob in enumerate(probs):
        if prob == 0:
            supported &= c[:,j]==0
    c,r,p=c[supported],r[supported],p[supported]
    ln=np.array([lgamma(1+i) for i in range(N+1)])
    weight=np.exp(lgamma(N+1)-ln[c].sum(axis=1)+c@np.array([log(u) if u else 0. for u in probs]))
    assert np.isclose(weight.sum(),1)
    h1=np.bincount(r[:,0],weights=weight*p[:,0],minlength=N+1)
    h2=np.bincount(r[:,1],weights=weight*p[:,1],minlength=N+1)
    p0=np.clip(1-p.sum(axis=1),0,1)
    tail=p0**(B-1)
    g1=(1-p[:,1])**(B-1)
    g2=(1-p[:,0])**(B-1)
    w1=np.bincount(r[:,0],weights=weight*p0*np.maximum(g1-tail,0),minlength=N+1)
    w2=np.bincount(r[:,1],weights=weight*p0*np.maximum(g2-tail,0),minlength=N+1)
    w12=np.bincount(r[:,0]*(N+1)+r[:,1],weights=weight*p0*np.maximum(1-g1-g2+tail,0),minlength=(N+1)**2).reshape(N+1,N+1)
    fresh,ff,fresh_lp_lower=lp(np.array([h1.sum()]),np.array([h2.sum()]),np.array([w1.sum()]),np.array([w2.sum()]),np.array([[w12.sum()]]),alpha)
    rank,fr,rank_lp_lower=lp(h1,h2,w1,w2,w12,alpha)
    unaudited=(w1.sum()+w2.sum()+w12.sum())
    cap=N-n+k
    ster=np.array([h1[cap:].sum(),h2[cap:].sum()])
    hrs=np.array([h1.sum(),h2.sum()])
    flags=1-np.concatenate(ff)
    freed=ster@flags
    eligible=(1-flags)@(hrs-ster)
    cert=fresh*min(1.,freed/eligible) if eligible>0 else 0.
    d=100*(1-q)
    if eps==0 and hrs[0]>alpha:
        index=0
        known=0.
        for h,m in zip(h1,w1):
            rt=min(h,max(0,alpha-index))
            if h>0: known+=m*(1-rt/h)
            index+=h
        assert abs(rank-known)<1e-8
    assert fresh>=rank-1e-8
    assert fresh-rank+1e-8>=cert
    return dict(N=N,n=n,k=k,B=B,alpha=alpha,q=q,disagreement=2*eps,
                no_audit_pp=d*unaudited,fresh_pp=d*fresh,rank_pp=d*rank,
                incremental_pp=d*(fresh-rank),strict_gap_bound_pp=d*cert, fresh_lp_lower_pp=d*fresh_lp_lower, rank_lp_lower_pp=d*rank_lp_lower, rank_budget_for_zero=float(hrs.sum()-ster.sum()) if min(probs)>0 else None)

def write_grid(path):
    entries=[]
    # Keep one high nominal coverage and examine the agreement of the low-score indicators,
    # number of attempts and sampling fraction independently.
    for n in [4,8,12,16,20]:
        for eps in [0,.025,.05,.075,.1]:
            for B in [1,2,5,20]:
                entries.append(evaluate(20,n,int(np.ceil(.9*n)),.9,eps,.05,B))
    for n,k in [(18,17),(29,27),(30,28)]:
        for eps in [0,.01,.025,.05,.075,.099,.1]:
            for B in [2,5,20,100]:
                entries.append(evaluate(30,n,k,.9,eps,.05,B))
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]))
        w.writeheader();w.writerows(entries)
    for n,e in [(8,.05),(12,.05),(16,.05)]:
        print(next(r for r in entries if r['n']==n and abs(r['disagreement']-2*e)<1e-7 and r['B']==20))
    print(*(r for r in entries if (r["N"],r["n"],r["disagreement"])==(30,18,.1)),sep='\n')

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--table',default=Path(__file__).with_name('dependent_grid.csv'))
    args=ap.parse_args()
    write_grid(args.table)
