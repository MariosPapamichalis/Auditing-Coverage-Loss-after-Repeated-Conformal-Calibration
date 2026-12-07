"""Validate the two-stratum kernel and optimizers against exhaustive enumeration on a tiny coupled population."""
from ctypes import CDLL, c_int
from itertools import combinations
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.optimize import linprog

from solve import optimize

SOURCE = Path(__file__).resolve().parent
M, N, n, k = 9, 5, 3, 2
TAU, ALPHA = .4, .05
PRIVATE = np.array([np.arange(M), [3, 7, 1, 0, 8, 2, 4, 5, 6]]) * 2
OUTCOMES = np.array([[-1, 1, 5, 7, 13, 15], [1, 5, 7, 9, 11, 13]])
J, T = OUTCOMES.shape
local_order = np.arange(1, N+1)
rank_pmf = np.array([comb(r-1,k-1)*comb(N-r,n-k)/comb(N,n) if k<=r<=N-n+k else 0. for r in local_order])
# Randomize at the boundary so that qualification probability is TAU for every pool.
gate = np.clip((TAU-np.r_[0.,rank_pmf.cumsum()[:-1]])/np.maximum(rank_pmf,1e-300),0,1)
assert abs(rank_pmf @ gate - TAU)<1e-14
fail_pmf = rank_pmf*(1-gate)/(1-TAU)
surv = np.maximum(0.,np.r_[1.,1.-fail_pmf.cumsum()])
shape=(J,M,N)


def enumerate_pairs():
    p,q,b,f = (np.zeros(shape) for _ in range(4))
    pools=list(combinations(range(M),N))
    for pool in pools:
        # One call samples an n-subset and score independently, with replacement across calls.
        attempts=[]
        for sample in combinations(pool,n):
            for j in range(J):
                score=sorted(PRIVATE[j,list(sample)])[k-1]
                g=np.count_nonzero(PRIVATE[j]<=score)-1
                r=np.count_nonzero(PRIVATE[j,list(pool)]<=score)-1
                c=np.mean(OUTCOMES[j]<=score)
                attempts.append(((j,g,r),gate[r],c))
        w=1/(len(pools)*len(attempts))
        failmean=sum((1-a)*c for _,a,c in attempts)/(len(attempts)*(1-TAU))
        for key1,a1,c1 in attempts:
            p[key1]+=w
            f[key1]+=w*failmean
            for key2,a2,c2 in attempts:
                # Under the two-attempt protocol we switch only when first fails and second qualifies.
                switch=(1-a1)*a2
                q[key1]+=w*(1-switch)/len(attempts)
                q[key2]+=w*switch/len(attempts)
                b[key2]+=w*switch*(c1-c2)/len(attempts)
    f=np.divide(f,p,out=np.zeros(shape),where=p>0)
    np.testing.assert_allclose([p.sum(),q.sum()],1.,atol=1e-12)
    return p,q,b,f


def kernel(lib,j,lo,hi,r,stride):
    order=PRIVATE[j].argsort()
    ary=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    flt=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn=lib.eval
    fn.argtypes=[c_int]*5+[ary, c_int, ary,ary,ary,flt,flt,c_int]
    fn.restype=None
    gs=np.array([[lo,hi]],dtype=np.int32)
    rs=np.array([r],np.int32)
    result=np.zeros(2)
    for h in range(J):
        x=PRIVATE[h,order]; y=OUTCOMES[h]
        pre=np.ascontiguousarray([np.searchsorted(np.sort(x[:t]),y) for t in (lo-1,hi-1,lo,hi)],np.int32)
        allx=np.ascontiguousarray(np.searchsorted(np.sort(x),y),np.int32)
        v=np.zeros(2)
        fn(M,N,T,stride,1,gs,1,rs,pre,allx,surv,v,1)
        result+=v/J
    return result


def lpopt(p,q,b):
    # Charnes-Cooper with variables x=t*h, t=1/(1-q@h). Impose x<=t and p@x<=alpha*t.
    ok=p>0
    p,q,b=p[ok],q[ok],b[ok]
    size=len(p)
    inequalities=np.block([[np.eye(size),-np.ones((size,1))],[p[None,:], np.array([[-ALPHA]])]])
    lp=linprog(np.r_[-b,b.sum()], A_ub=inequalities,b_ub=np.zeros(size+1),
               A_eq=np.r_[-q,1.][None,:],b_eq=[1.],bounds=(0,None),method='highs')
    assert lp.success
    return lp.fun


def main():
    p,q,b,m=enumerate_pairs()
    coverage=np.array([np.searchsorted(OUTCOMES[j],np.sort(PRIVATE[j]),side='right')/T for j in range(J)])
    # Positive records from the first attempt or fallback have zero paired loss.
    qformula=p*((1-TAU)+gate)
    bformula=p*((1-TAU)*gate)*(m-coverage[:,:,None])
    np.testing.assert_allclose(q,qformula,rtol=0,atol=2e-12)
    np.testing.assert_allclose(b,bformula,rtol=0,atol=2e-12)
    atoms=blocks=0
    with TemporaryDirectory() as tmp:
        libpath=Path(tmp)/'kernel.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-fopenmp',str(SOURCE/'kernel.cpp'),'-o',str(libpath)],check=True)
        lib=CDLL(str(libpath))
        for j,g0,r0 in zip(*np.nonzero(p>0)):
            g,r=int(g0+1),int(r0+1)
            bounds=kernel(lib,j,g,g,r,1)
            np.testing.assert_allclose(bounds,m[j,g0,r0],rtol=0,atol=2e-12)
            atoms+=1
            # Allow both pivots on every test with inner blocks that retain sufficient members in both strata.
            if g>=r+1 and M-g-2>=N-r and p[j,g0+1,r0]>0:
                lo,hi=kernel(lib,j,g,g+1,r,2)
                truth=m[j,g0:g0+2,r0]
                assert lo-2e-12<=min(truth) and max(truth)<=hi+2e-12
                blocks+=1
    for interface,arrays in [('fresh',[x.sum(axis=2) for x in (p,q,b)]),('rank',[p,q,b])]:
        dinkelbach,power=optimize(*arrays,b.sum(),alpha=ALPHA)
        exact_lp=lpopt(*arrays)
        np.testing.assert_allclose(dinkelbach,exact_lp,rtol=0,atol=2e-12)
        print(f'{interface}: minimum passing loss {exact_lp:.10f}, rejection under search {power:.8f}')
    print(f'{len(list(combinations(range(M),N)))} enrolled pools, {atoms} exact cells, {blocks} block enclosures passed.')

if __name__=='__main__':
    main()
