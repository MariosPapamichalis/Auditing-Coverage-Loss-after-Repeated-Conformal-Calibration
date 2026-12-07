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
N_FIT=24000; N_EVAL=16000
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
        rng=np.random.default_rng([1419852,int(ds=='imagenet'),stage])
        for off in range(0,n,250):
            h=min(250,n-off); out=np.empty((h,200),np.int32); rank=np.empty_like(out,dtype=np.int16); gate=np.empty_like(out,dtype=np.uint8)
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
    # NP ranking estimated only from fitting split. Mild Bayesian smoothing in rare cells.
    tests=[]
    for c0,c1 in train:
        observed=c0+c1
        eta=(c1+2*.25)/(observed+2.)
        ixpos=np.flatnonzero(observed)
        ixpos=ixpos[np.argsort(-eta[ixpos])]
        prob=np.cumsum(observed[ixpos])
        cutoff=eta[ixpos[np.searchsorted(prob,.05*prob[-1])]]
        above=eta>cutoff;equal=eta==cutoff
        tie=(.05*prob[-1]-observed[above].sum())/observed[equal].sum()
        tests.append(above.astype(np.float32)+np.float32(tie)*equal)
    # Test clusters are independent of fixed tests. Aggregate clusters in upper histogram too.
    records=[[],[]]
    for codes,z in stream(N_EVAL,1):
        accumulate(train,codes,z)
        for j,code in enumerate(codes):
            r=tests[j][code]
            records[j].append(np.column_stack([r.mean(1),(r*z).mean(1)]))
    result=[]
    for j,(mass,rst) in enumerate(zip(train,records)):
        n=N_FIT+N_EVAL; c0,c1=mass
        ix0=(c0+c1)>0
        v0=c0[ix0].astype(float)/(200*n);v1=c1[ix0].astype(float)/(200*n)
        pairs=np.vstack(rst)
        def eb(y):
            # empirical Bernstein, honest/mixed search statistics are cluster means in [0,1].
            k=len(y); log=math.log(2*2*2*2*2/.025)
            return math.sqrt(2*y.var(ddof=1)*log/k)+7*log/(3*(k-1))
        pf=pairs[:,0].mean(); upperf=pf+eb(pairs[:,0])
        # Joint over the grid, both benchmarks, both observation models (independent of B).
        slack=np.sqrt(np.log(2*2*len(TGRID)/.025)/(2*n))
        for B in [5,20]:
            l0=(1-GATE)**(B-1); l1=(1-(1-GATE)**B)/GATE
            powi=l0*pairs[:,0]+(l1-l0)*pairs[:,1]
            lower=max(0.,powi.mean()-eb(powi))*min(1,ALPHA/upperf)
            bounds=[];pts=[]
            for t in TGRID:
                pos=np.maximum(v1*(1-t)-v0*t,0).sum()
                # A replacement cluster adds/deletes at most (1-t)p+t(1-p).
                pts.append(ALPHA*t+pos)
                bounds.append(pts[-1]+slack*((1-t)*GATE+t*(1-GATE)))
            k=np.argmin(bounds);upper=l0*ALPHA+(l1-l0)*min(ALPHA,bounds[k])
            result.append(dict(dataset=ds,B=B,evidence=['fresh','fresh_and_rank'][j],fit_pools=N_FIT,validation_pools=N_EVAL,witnesses=200*n,tail_cells=ix0.sum(),threshold=TGRID[k],oracle_upper_95=upper,estimator_optimistic=l0*ALPHA+(l1-l0)*min(ALPHA,min(pts)),achieved_lower_95=lower,heldout_FPR=pf,heldout_power=powi.mean(),cap=ALPHA*l1))
    out=pd.DataFrame(result);out.to_csv(HERE/f'{ds}_certificates.csv',index=False);print(out.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['cifar','imagenet']);simulate(p.parse_args().dataset)
