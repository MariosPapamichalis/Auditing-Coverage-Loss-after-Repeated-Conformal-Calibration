"""Validate the fast generator against original independently generated test releases and analytic marginals."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import betabinom
from sim import Simulator, RUN


def main():
    s=Simulator()
    n=240_000
    seed=8307451
    a=s.draw(n,seed,threads=2)
    same=s.draw(100,seed,threads=1,offset=17153)
    assert np.array_equal(same,a[17153:17253])
    honest=s.bank(200,seed,1,threads=2).reshape(-1,2)
    assert np.array_equal(honest,a[:200,:2])
    # Explicit bounds on first/selected enrolled ranks for a 361-of-400 order
    # statistic, plus inclusive ties. Public artifacts depend only on (j,cutoff).
    assert min(a[:,1].min(),a[:,3].min())>=361
    assert max(a[:,1].max(),a[:,3].max())<=700
    assert np.array_equal(a[:,0],s.canon.ravel()[a[:,0]])
    assert np.array_equal(a[:,2],s.canon.ravel()[a[:,2]])
    original=pd.read_csv(RUN/'test.csv.gz',float_precision='round_trip')
    key=pd.read_csv(RUN/'test_key.csv.gz',float_precision='round_trip')
    assert np.array_equal(original.bundle,key.bundle)
    comparisons={}
    def record(name,x,reference):
        delta=float(np.mean(x)-np.mean(reference))
        se=np.sqrt(np.var(x,ddof=1)/len(x)+np.var(reference,ddof=1)/len(reference))
        z=delta/se if se else 0.
        comparisons[name]=dict(sim=float(np.mean(x)),original=float(np.mean(reference)),
                               difference=delta,standard_errors=float(z))
        assert abs(z)<5.0, (name,z)
    for prefix,j in [('first_',0),('',2)]:
        record(prefix+'width',s.width[a[:,j]],original[prefix+'width'])
        record(prefix+'rank',a[:,j+1],original[prefix+'rank'])
        cov=key['first_coverage' if j==0 else 'coverage']
        record(prefix+'coverage',s.coverage[a[:,j]],100*cov)
        for score in range(5):
            record(prefix+'score_'+str(score),s.score[a[:,j]]==score,
                   original[prefix+'score']==score)
    record('paired_loss',s.loss(a),key.loss_pp)
    bank=s.bank(400,seed+1,21,threads=2)
    assert np.array_equal(bank[8:20],s.bank(12,seed+1,21,threads=1,offset=8))

    # Identical menu scores and integer widths give a tractable finite-population law.
    # The conditional rank of the 361st order statistic on a 400-subset of 700
    # is 361 plus a beta-binomial draw. A rank's chance of winning against three
    # independent replays (uniform ties) is the min-of-four mass divided by 4p.
    N=s.nrows
    q=np.arange(N,dtype=np.int32)
    s.order=np.tile(q[::-1],(5,1)).copy()
    s.key=np.tile(q,(5,1)).copy()
    s.wints=s.key.copy()
    s.canon=np.arange(5*N,dtype=np.int32).reshape(5,N)
    sample=s.draw(n,seed+2,threads=2)
    assert np.all(sample[:,[0,2]]<N)
    rr=np.arange(361,662)
    ph=betabinom.pmf(rr-361,300,361,40)
    ph/=ph.sum()
    ge=np.cumsum(ph[::-1])[::-1]
    gt=np.r_[ge[1:],0.]
    # This factorization of (ge**4-gt**4)/(4*ph) avoids subtraction near one.
    g=(ge+gt)*(ge**2+gt**2)/4
    a0=.75**19;b0=4*(1-.75**20)
    pq=ph*(a0+(b0-a0)*g)
    assert np.isclose(pq.sum(),1,atol=1e-11)
    synthetic={}
    for col,law in [(1,ph),(3,pq)]:
        rank=sample[:,col]
        values=(rr,np.asarray(rr<622,dtype=float),np.asarray(rr==622,dtype=float))
        observations=(rank,rank<622,rank==622)
        for name,exact,measured in zip(('mean','low','point'),values,observations):
            expectation=law@exact
            se=np.sqrt(law@(exact-expectation)**2/n)
            z=(measured.mean()-expectation)/se
            assert abs(z)<4.5,(col,name,z)
            synthetic[f'{col}_{name}']=dict(exact=float(expectation),sim=float(measured.mean()),z=float(z))
    out=dict(seed=seed,n=n,original_n=len(original),comparisons=comparisons,
             max_abs_z=max(abs(r['standard_errors']) for r in comparisons.values()),
             analytically_solved_synthetic=synthetic,chunking_and_thread_invariance=True)
    path=Path(__file__).with_name('sim_validation.json')
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(path,out['max_abs_z'],comparisons['paired_loss'])

if __name__=='__main__':
    main()
