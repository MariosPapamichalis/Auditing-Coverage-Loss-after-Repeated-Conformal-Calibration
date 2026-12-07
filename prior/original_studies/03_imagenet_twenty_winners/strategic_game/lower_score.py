"""Certify a score-changing best-response policy using conditional subset integration."""
import argparse
import ctypes
import hashlib
import json
import math
import sys
import tempfile
import subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from numpy.ctypeslib import ndpointer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'oracle_harm'),str(ROOT)]
from sim import Simulator
from hist_bound import Counts, empirical_oracle
from strategic_game.fit_score import get_proxy,features,apply

def audit_proxy(s):
    audit=np.load(ROOT/'strategic_game/shadow_score.npz')
    return get_proxy(),audit['phi'],float(audit['pivot'])

def build():
    src=ROOT/'game_saddle/weights.cpp'
    lib=Path(tempfile.gettempdir())/('game_saddle_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not lib.exists():
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',str(src),'-o',str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).weights
    I=ctypes.c_int; d=ctypes.c_double
    doubles=ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[I]*4+[ndpointer(np.int32,flags='C_CONTIGUOUS')]+[doubles]*6+[d,d]+[doubles]*3
    return fn

def run(a):
    s=Simulator(); fn=build(); c=Counts(s); m=a.m
    cp,audit,r=audit_proxy(s)
    centers=np.arange(81.,97.01,a.bin)
    w=np.array([math.comb(m-j-1,19)/math.comb(m,20) for j in range(m)])
    rng=np.random.default_rng(a.seed+102423)
    lowerpivot,lam=a.pivot,a.lam
    st=[]
    x0=np.load(a.bank,mmap_mode='r') if a.bank else None
    for lo in range(0,a.n,512):
        n=min(a.n-lo,512)
        x=s.bank(n,a.seed,m,a.threads,lo) if x0 is None else x0[lo:n+lo,:m]
        ids=x[:,:,0]; proxies=cp[ids]; true=s.coverage[ids]
        grades=np.clip(np.rint((proxies-centers[0])/a.bin),0,len(centers)-1).astype(np.int32)
        _,ii,uu,vv=features(ids,x[:,:,1]);p=apply(audit,ii,uu,vv)
        key=rng.gumbel(size=(n,m))*max(1e-10,a.t)
        q=np.zeros((n,m)); h=q.copy(); width=s.width[ids]
        fn(n,m,len(centers),a.threads,grades,key,p,proxies,true,w,centers,r,a.nu,width,q,h)
        assert np.allclose(q.sum(1),1.)
        c.push(x,q*m,h*m)
        v=h-lowerpivot*q
        st.extend(np.column_stack([np.minimum(v,lam/m).sum(1),np.maximum(v,lam/m).sum(1),(q*width).sum(1)]))
    cv,lambda_hat,power=empirical_oracle(c)
    y=np.array(st)
    p,q,h=c.masses()
    dual=float(np.minimum(h-lowerpivot*q,lam*p).sum()-lam*.05)
    def variance(c):
        return np.maximum((y[:,0]-c)**2,(y[:,1]-c)**2).sum()/(len(y)-1)
    v=variance(minimize_scalar(variance).x)
    z=np.log(2/a.delta)
    ub=np.sqrt(2*v*z/len(y))+7*(200+abs(lowerpivot)+lam)*z/(3*(len(y)-1))
    wid=y[:,2].mean(); wub=wid+np.sqrt(2*y[:,2].var(ddof=1)*z/len(y))+7*100*z/(3*(len(y)-1))
    val=dual-ub
    obj=dict(**vars(a),mass=float(h.sum()),width=wid,width_upper=wub,empirical=cv,lambda_hat=lambda_hat,power=power,dual=dual,radius=ub,lower=lowerpivot+(val/.95**20 if val<0 else val))
    print(json.dumps(obj,indent=2),flush=True)
    if a.out: Path(a.out).write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k,ty,d in [('n',int,5000),('m',int,64),('seed',int,4891321),('bin',float,1.),('threads',int,2),('t',float,.15),('nu',float,0.),('pivot',float,1.75),('lam',float,5.),('delta',float,.003),('out',str,None),('bank',str,None)]:
        ap.add_argument('--'+k,type=ty,default=d)
    run(ap.parse_args())
