"""Any-auditor classifier-independent upper and held-out attainable lower bounds."""
from pathlib import Path
import argparse,ctypes, math
import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
GATE=.25; ALPHA=.05
TGRID=np.arange(0,1.001,.05)
N_FIT=12000; N_EVAL=64000
def simulate(ds):
    data=np.load(BASE/'ordinary/data'/f'{ds}_lookup.npz')
    ix=np.load(BASE/'audit_private'/f'{ds}_partition.npz')['eval_private']
    sc=data['true_scores'][ix]; widths=np.ascontiguousarray(data['widths'][ix])
    ids=np.empty(sc.shape,dtype=np.int32)
    last=0
    for j in range(5):
        uniq,bid=np.unique(sc[:,j],return_inverse=True); ids[:,j]=bid+last;last+=len(uniq)
    A=ndpointer(np.int32, flags='C_CONTIGUOUS'); D=ndpointer(np.float64,flags='C_CONTIGUOUS')
    op=ctypes.CDLL(str(HERE/'certificate.so')).witnesses
    op.argtypes=[ctypes.c_uint64,ctypes.c_int,ctypes.c_int,A,D,A,ndpointer(np.int16,flags='C_CONTIGUOUS'),ndpointer(np.uint8,flags='C_CONTIGUOUS')]
    def stream(n,stage):
        rng=np.random.default_rng([13412357,int(ds=='imagenet'),stage])
        for off in range(0,n,160):
            h=min(160,n-off); out=np.empty((h,200),np.int32); rank=np.empty_like(out,dtype=np.int16); gate=np.empty_like(out,dtype=np.uint8)
            op(int(rng.bit_generator.random_raw()),h,len(ix),ids,widths,out,rank,gate)
            assert np.all(gate.sum(axis=1)==50) and rank.min()>=361
            yield [out,340*out+(rank-361)],gate
    def counts():return [[np.zeros(n,dtype=np.int32) for _ in range(2)] for n in (last,340*last)]
    train=counts()
    def accumulate(hist,codes,z):
        for tab,i in zip(hist,codes):
            for g in (0,1):
                a,c=np.unique(i[z==g],return_counts=True);tab[g][a]+=c.astype(np.int32)

    for codes,z in stream(N_FIT,0):accumulate(train,codes,z)
    tests=[]
    # Analyses fixed using the independent first-stage calculation.
    for j,(c0,c1) in enumerate(train):
        obs=c0+c1; eta=(c1+.5)/(obs+2.)
        target=.065
        ixpos=np.flatnonzero(obs);ixpos=ixpos[np.argsort(-eta[ixpos])]
        prob=np.cumsum(obs[ixpos]);cut=eta[ixpos[np.searchsorted(prob,target*prob[-1])]]
        above=eta>cut;equal=eta==cut
        tie=(target*prob[-1]-obs[above].sum())/obs[equal].sum()
        tests.append(above.astype(np.float32)+np.float32(tie)*equal)
    del train,eta,above,equal,obs
    threshold=.75 if ds=='cifar' else .70
    grvals=[]; records=[[],[]]
    for codes,z in stream(N_EVAL,1):
        # Different 160-pool groups are independent.
        code=codes[0].ravel(); yes=z.ravel().astype(bool)
        cnt=np.bincount(code,minlength=last);pos=np.bincount(code[yes],minlength=last)
        grvals.append(np.maximum(0,pos-threshold*cnt).sum()/code.size)
        for j,code in enumerate(codes):
            r=tests[j][code]
            records[j].append(np.column_stack([r.mean(1),(r*(1-z)).mean(1)]))
    # Two benchmark dual bounds; P and P(Z=0,A) for two arms × two benchmarks.
    # Probability spent is 5% for the ten one-sided statements (shared over B).
    def ebr(v,span=1.):
        n=len(v);return np.sqrt(2*v.var(ddof=1)*np.log(2*10/.05)/n)+7*span*np.log(2*10/.05)/(3*(n-1))
    grvals=np.asarray(grvals);eps=ebr(grvals,(1-threshold)*GATE)
    ups=min(ALPHA,ALPHA*threshold+grvals.mean()+eps)
    result=[]
    for j,rec in enumerate(records):
        fr,ng=np.vstack(rec).T
        prob=fr.mean();prlo=max(0.,prob-ebr(fr))
        bad=ng.mean();badhi=min(1.,bad+ebr(ng,1-GATE))
        condlo=max(0.,1-badhi/prlo) if prlo>0 else 0
        for B in (5,20):
            l0=(1-GATE)**(B-1);l1=(1-(1-GATE)**B)/GATE
            lower=min(ALPHA,prlo)*(l0+(l1-l0)*condlo)
            upper=ALPHA*l0+(l1-l0)*(ALPHA if j else ups)
            result.append(dict(dataset=ds,B=B,evidence=['fresh','fresh_and_rank'][j],fit_pools=N_FIT,validation_pools=N_EVAL,witnesses=200*(N_FIT+N_EVAL),t=threshold,dual_S=grvals.mean(),dual_eps=eps,event_mass=prob,event_mass_lower95=prlo,gate_reject_joint=bad,gate_reject_joint_upper95=badhi,achievable_lower95=lower,oracle_upper95=upper,scaled_gate_power_estimate=min(ALPHA,prob)*(l0+(l1-l0)*(1-bad/prob)),cap=l1*ALPHA))
    out=pd.DataFrame(result);out.to_csv(HERE/f'{ds}_refined.csv',index=False);print(out.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['cifar','imagenet']);simulate(p.parse_args().dataset)
