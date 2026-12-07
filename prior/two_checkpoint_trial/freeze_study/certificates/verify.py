"""Independently enumerate the frozen witness and check the solver gradients."""

import itertools

import numpy as np

from frozen import CENTER, NP, NR, audit_oracle, subset_mass, witness_oracle


def enumerated_witness():
    rng = np.random.default_rng(117)
    m,b = 7,4
    proxy = rng.uniform(88,92,size=(3,m))
    truth = proxy+rng.normal(0,.3,size=proxy.shape)
    grade = np.rint((proxy-CENTER[0])/.25).astype(np.int32)
    flags = rng.uniform(0,.8,size=proxy.shape)
    w = rng.integers(1,5,size=proxy.shape).astype(float)
    keys = rng.gumbel(size=proxy.shape)*.055
    h,c = np.zeros_like(proxy),np.zeros_like(proxy)
    fn = witness_oracle()
    fn(len(h),m,len(CENTER),2,grade,keys,flags,proxy,truth,w,subset_mass(m,b),CENTER,h,c)
    expect_h,expect_c = np.zeros_like(h),np.zeros_like(c)
    for j in range(len(h)):
        total = 0
        for f in range(m):
            avail = [i for i in range(m) if i!=f]
            for subset in itertools.combinations(avail,b-1):
                candidates = [i for i in (*subset,f) if w[j,i]<=w[j,f]]
                selected = max(candidates,key=lambda i:(1-flags[j,i])*(CENTER[grade[j,f]]-proxy[j,i])+keys[j,i])
                expect_h[j,selected] += truth[j,f]-truth[j,selected]
                expect_c[j,selected] += 1
                total += 1
        expect_h[j] /= total
        expect_c[j] /= total
    assert np.allclose(c,expect_c,rtol=1e-13,atol=1e-12)
    assert np.allclose(h,expect_h,rtol=1e-13,atol=1e-12)


def gradient():
    rng = np.random.default_rng(118)
    n,m,t = 4,3,.055
    l = rng.normal(size=(n,m)); l[:,0] = 0.
    x,y = rng.random((n,m)),rng.random((n,m))
    k = rng.integers(0,5*NP*NR-NR-1,size=(n,m),dtype=np.int32)
    e = rng.integers(0,2,size=(n,m),dtype=np.uint8);e[:,0]=1
    v = rng.uniform(0,.7,5*NP*NR)
    f = audit_oracle()
    def go(v):
        g = np.zeros(len(v))
        return f(n,m,NR,k,x,y,l,e,v,t,g),g
    a,g = go(v)
    direction=.5*(rng.normal(size=len(v)))
    vp = go(v+direction*1e-6)[0]
    vq = go(v-direction*1e-6)[0]
    assert abs(((vp-vq)/2e-6)-(g@direction))<1e-8


if __name__=='__main__':
    enumerated_witness()
    gradient()
    print('Exact enumeration and optimizer-gradient checks passed.')
