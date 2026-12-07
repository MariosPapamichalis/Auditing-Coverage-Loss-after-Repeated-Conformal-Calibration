"""Exact size-five-percent comparison policy and finite Monte Carlo uncertainty.

The historical protocol ranked the new low verified count against 9999 iid
honest counts. We integrate out this random bank and its tie marks under the
fixed benchmark law, retaining exactly 5% marginal false alarms.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import betainc, betaincc, betaincinv

RANKS = np.arange(701)
N_REFERENCE = 9999
K = 500
ALPHA = K / (N_REFERENCE + 1)
CALIB_SEED = 9184071
EVALUATE_SEED = 9184072
CDF_DELTA = .0025
EVAL_DELTA = .0025
CENTER = 1.0   # percentage points, fixed before fitting or evaluating
HERE = Path(__file__).resolve().parent


def integrated_rank(a, b, mode='finite'):
    """Mean rank-test decision as honest CDF goes linearly from a to b."""
    a,b = np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    if np.any((a>b+1e-14)|(a<0)|(b>1)):
        raise ValueError('Invalid CDF endpoints')
    if mode == 'ideal':
        return np.clip(np.divide(ALPHA-a,b-a,out=np.asarray(a < ALPHA,dtype=float).copy(),where=b>a),0,1)
    def primitive(x):
        # Integral_0^x P{T>u} du = E[min(x,T)], T ~ Beta(k,M+1-k).
        aa,bb=K,N_REFERENCE+1-K
        return ALPHA*betainc(aa+1,bb,x)+x*betaincc(aa,bb,x)
    at_a = betaincc(K,N_REFERENCE+1-K,a)
    return np.clip(np.divide(primitive(b)-primitive(a),b-a,out=np.asarray(at_a).copy(),where=b>a),0,1)


def cdf_bands(hist, delta=CDF_DELTA):
    """Clopper--Pearson bands for each feasible interior rank, union bound."""
    hist=np.asarray(hist,dtype=np.int64)
    n=int(hist.sum())
    # Winning calibration threshold covers >=361 of the fit rows, and there
    # are 700 enrolled rows. R=700 is the deterministic terminal endpoint.
    if hist.shape!=(701,) or hist[:361].sum() or n<2:
        raise ValueError('Expected finite calibration rank histogram.')
    n_bounds=700-361
    eps=delta/(2*n_bounds)
    count=np.cumsum(hist)
    cdf=count/n
    lo=np.zeros(701);hi=np.ones(701)
    nonzero=count>0
    nonfull=count<n
    lo[nonzero]=betaincinv(count[nonzero], n-count[nonzero]+1,eps)
    hi[nonfull]=1-betaincinv(n-count[nonfull],count[nonfull]+1,eps)
    lo[:361]=hi[:361]=0.
    lo[-1]=hi[-1]=1.
    return lo,cdf,hi


def flag_bands(hist):
    lo,cdf,hi=cdf_bands(hist)
    probs={}
    for mode in ('finite','ideal'):
        for key,x in [('lower',hi),('point',cdf),('upper',lo)]:
            probs[f'{mode}_{key}']=integrated_rank(np.r_[0.,x[:-1]],x,mode)
        # Make floating-point error unimportant for interval ordering.
        probs[mode+'_lower']=np.maximum(0,np.minimum(probs[mode+'_lower'],probs[mode+'_point'])-1e-12)
        probs[mode+'_upper']=np.minimum(1,np.maximum(probs[mode+'_upper'],probs[mode+'_point'])+1e-12)
    return probs


def empirical_bernstein(x,width,delta):
    return np.sqrt(2*x.var(ddof=1)*np.log(2/delta)/len(x)) + 7*width*np.log(2/delta)/(3*(len(x)-1))


def estimate(flags, ranks, losses, delta=EVAL_DELTA):
    out={}
    p=1-flags
    for i,mode in enumerate(('finite','ideal')):
        pmin,point,pmax=p[i*3+np.array([2,1,0])][:,ranks]
        sign=losses-CENTER
        nlo=np.minimum(pmin*sign,pmax*sign)
        nhi=np.maximum(pmin*sign,pmax*sign)
        # Signed losses are in [-100,100] percentage points. CENTER is one,
        # so clipping by any pass probability keeps the range at width 200.
        d=delta/8   # lower/upper for numerator and pass mass, for both modes.
        nl=nlo.mean()-empirical_bernstein(nlo,200,d)
        nh=nhi.mean()+empirical_bernstein(nhi,200,d)
        pl=max(1-(1-.75**20)/.25*.05,pmin.mean()-empirical_bernstein(pmin,1,d))
        ph=min(1,pmax.mean()+empirical_bernstein(pmax,1,d))
        bounds=[CENTER+num/den for num in (nl,nh) for den in (pl,ph)]
        out[mode]=dict(risk_pp=float(np.average(losses,weights=point)),
                       risk_lower=float(min(bounds)),risk_upper=float(max(bounds)),
                       search_detection=float(1-point.mean()),pass_min=float(pl),pass_max=float(ph),
                       signed_centered_numerator_lower=float(nl),signed_centered_numerator_upper=float(nh))
    return out


def describe_original_bank(hist, path):
    """Realized 9,999-reference threshold; the CDF bands already protect its size."""
    import pandas as pd
    ref=np.sort(pd.read_csv(path, usecols=['first_rank']).first_rank.to_numpy())
    if len(ref)!=N_REFERENCE:
        raise ValueError('The original comparator requires the fixed 9999-row bank')
    r=int(ref[K-1])
    below=int((ref<r).sum());eq=int((ref==r).sum())
    at=(K-below)/(eq+1)
    lo,cdf,hi=cdf_bands(hist)
    def size(x):
        return float((1-at)*x[r-1]+at*x[r])
    return dict(count_threshold=r,reference_strictly_below=below,reference_equal=eq,
                flag_probability_at_threshold=at,size_given_saved_bank=size(cdf),
                size_lower=size(lo),size_upper=size(hi),
                confidence_annotation='Covered by original simultaneous reference-CDF event (.0025 failure probability).')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['calibrate','estimate'])
    parser.add_argument('--n',type=int,default=1000000)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--out',type=Path,default=HERE/'baseline_outputs')
    args=parser.parse_args()
    try:
        from sim import Simulator
    except ImportError:
        from oracle_harm.sim import Simulator
    args.out.mkdir(parents=True,exist_ok=True)
    s=Simulator()
    if args.command=='calibrate':
        hist=np.zeros(701,dtype=np.int64)
        for start in range(0,args.n,100000):
            rows=s.bank(min(100000,args.n-start),CALIB_SEED,draws=1,threads=args.threads,offset=start)
            hist+=np.bincount(rows[:,0,1],minlength=701)
        f=flag_bands(hist)
        np.savez_compressed(args.out/'rank_flags.npz',hist=hist,**f)
        original=describe_original_bank(hist,s.run/'ref.csv.gz')
        (args.out/'original_bank.json').write_text(json.dumps(original,indent=2)+'\n')
        print('Calibrated',hist.sum(),'honest draws; ideal transition',[(r,p) for r,p in enumerate(f['ideal_point']) if 0<p<1],flush=True)
    else:
        bank=np.load(args.out/'rank_flags.npz')
        flags=np.stack([bank[m+'_'+k] for m in ['finite','ideal'] for k in ['lower','point','upper']])
        ranks=np.empty(args.n,np.int16); losses=np.empty(args.n)
        for start in range(0,args.n,100000):
            end=min(args.n,start+100000)
            rows=s.draw(end-start,EVALUATE_SEED,threads=args.threads,offset=start)
            ranks[start:end]=rows[:,3]
            losses[start:end]=s.loss(rows)
        out=estimate(flags,ranks,losses)
        out.update(calibration_size=int(bank['hist'].sum()),evaluation_size=args.n,calibrating_error=CDF_DELTA,
                   risk_error=EVAL_DELTA)
        (args.out/'result.json').write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps(out,indent=2))

if __name__=='__main__':
    main()
