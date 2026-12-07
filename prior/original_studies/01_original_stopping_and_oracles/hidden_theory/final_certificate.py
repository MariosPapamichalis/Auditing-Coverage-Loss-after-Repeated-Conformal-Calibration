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
    c0=np.zeros(last,dtype='int64');c1=np.zeros_like(c0)
    n=96000
    t=.75 if ds=='cifar' else .70
    for (code,_),z in stream(n,8):
        xi=code.ravel(); q=z.ravel().astype(bool)
        c0+=np.bincount(xi[~q],minlength=last);c1+=np.bincount(xi[q],minlength=last)
    S=np.maximum((1-t)*c1-t*c0,0).sum()/(200*n)
    # Independent of the pilot that chose t. One-sided with alpha=.05/12 for
    # each upper. Lower bounds recomputed below with the same 12-statement budget.
    err=((1-t)*GATE+t*(1-GATE))*np.sqrt(np.log(12/.05)/(2*n))
    rows=[]
    old=pd.read_csv(HERE/f'{ds}_refined.csv')
    # Increase original empirical-Bernstein radii conservatively when replacing
    # the original 10-statement Bonferroni budget by a 12-statement budget.
    adj=np.log(2*12/.05)/np.log(2*10/.05)
    for _,r in old.iterrows():
        B=int(r.B);l0=(1-GATE)**(B-1);l1=(1-(1-GATE)**B)/GATE
        pu=r.event_mass-adj*(r.event_mass-r.event_mass_lower95)
        vu=r.gate_reject_joint+adj*(r.gate_reject_joint_upper95-r.gate_reject_joint)
        lo=min(ALPHA,pu)*(l0+(l1-l0)*max(0.,1-vu/pu))
        up=l0*ALPHA+(l1-l0)*min(ALPHA,t*ALPHA+S+err) if r.evidence=='fresh' else l1*ALPHA
        rows.append(dict(dataset=ds,B=B,evidence=r.evidence,upper_pools=n,S=S,mcdiarmid_eps=err,t=t,lower95=lo,upper95=up,rank_blind_cap=ALPHA*l1))
    df=pd.DataFrame(rows);df.to_csv(HERE/f'{ds}_final.csv',index=False);print(df.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['cifar','imagenet']);simulate(p.parse_args().dataset)
