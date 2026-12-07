"""Smooth fresh audit with honest-size projection, analogous to the original ImageNet projected fit."""
import numpy as np
from smooth import NR,NP,design,cfn

def projected_fit(sim,cov,out,threads,seed,record='fresh'):
    assert record=='fresh'
    n=85000
    idx,rs=sim.bank(n,seed,20,threads).transpose(2,0,1)
    c=cov[idx];d=c[:,:1]-c
    k,x,y=design(idx,np.full_like(rs,630),c,sim.nrows)
    p=np.zeros(5*NR*NP)
    for off,w in [(0,(1-x)*(1-y)),(1,(1-x)*y),(NR,x*(1-y)),(NR+1,x*y)]:
        p+=np.bincount((k+off).ravel(),w.ravel(),minlength=len(p))/k.size
    f=cfn(); metric=np.maximum(p,1e-8); target=.049
    def objective(v):
        g=np.zeros_like(v)
        value=f(n,20,NR,k,x,y,d,v,.055,g)
        return value,g
    def project(v):
        u=np.clip(v,0,1)
        if u@p<=target:return u
        slope=p/metric
        lo=0.;hi=max(1.,np.max(np.maximum(0,v[p>0])/slope[p>0]))
        for _ in range(40):
            mid=(lo+hi)/2
            if np.clip(v-mid*slope,0,1)@p>target:lo=mid
            else:hi=mid
        return np.clip(v-hi*slope,0,1)
    v=np.zeros_like(p);q=v.copy();step=.06;mom=1.
    for _ in range(125):
        obj,g=objective(q)
        for _ in range(30):
            nxt=project(q-step*g/metric);delta=nxt-q
            if objective(nxt)[0] <= obj+g@delta+(metric@(delta**2))/(2*step)+1e-12:break
            step*=.5
        newmom=(1+np.sqrt(1+4*mom*mom))/2
        q=nxt+((mom-1)/newmom)*(nxt-v);v=nxt;mom=newmom;step=min(1.,step*1.12)
    np.savez_compressed(out,table=v,record=record)
    print('projected fit',n,p@v,flush=True)
