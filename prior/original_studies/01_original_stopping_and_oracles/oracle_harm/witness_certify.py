"""Independent certificate for an admissible rank-only observation policy.

'Rank-only observation' here includes the public released rule. The candidate's
own first attempt, qualification gate and hidden pool never enter the score.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
from scipy.stats import binom
from sim import Simulator
from witness import predict,OUT

# Stages fixed before any independent certificate samples are examined.
N_CAL=3000000
N_EVAL=4000000
CAL_SEED=3408107
TIE_SEED=3408108
EVAL_SEED=3408109
SIZE_ERR=.0025
RISK_ERR=.015
R0=.93
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def calibrate(sim,fit):
    scores=[]
    for off in range(0,N_CAL,100000):
        a=sim.bank(min(100000,N_CAL-off),CAL_SEED,1,threads=2,offset=off)[:,0,:]
        scores.append(predict(sim,fit,a[:,0],a[:,1]))
    scores=np.concatenate(scores)
    # At most the upper 5% of honest scores can be flagged on the certificate:
    # B=number among N_CAL larger than the true 95th lexicographic quantile.
    # The kth largest lexicographic score lies inside this tail if B>=k.
    k=int(binom.ppf(SIZE_ERR,N_CAL,.05))
    assert binom.cdf(k-1,N_CAL,.05)<=SIZE_ERR
    t=np.partition(scores,N_CAL-k)[N_CAL-k]
    above=int(np.sum(scores>t)); ties=int(np.sum(scores==t))
    tie_coin=np.random.default_rng(TIE_SEED).random(ties)
    theta=np.partition(tie_coin,ties-(k-above))[ties-(k-above)]
    out=dict(k=k,n=N_CAL,score=float(t),tie_probability=1-float(theta),
             expected_size_unconditional=k/(N_CAL+1),
             size_certificate_failure_prob=float(binom.cdf(k-1,N_CAL,.05)),
             witness_sha256=sha(OUT/'scoring.npz'),calibration_seed=CAL_SEED)
    (OUT/'threshold.json').write_text(json.dumps(out,indent=2))
    return out

class Moments:
    def __init__(self):
        self.n=0;self.s=0.;self.s2=0.
    def add(self,y):
        self.n+=len(y);self.s+=y.sum();self.s2+=np.dot(y,y)
    def mean(self):return self.s/self.n
    def radius(self,ran):
        n=self.n;s2=max(0,(self.s2-self.s**2/n)/(n-1))
        l=math.log(2/(RISK_ERR/10))
        return math.sqrt(2*s2*l/n)+7*ran*l/(3*(n-1))

def interval(X,ran):
    return [X.mean()-X.radius(ran),X.mean()+X.radius(ran)]

def div(a,b):
    assert b[0]>0
    vals=[x/y for x in a for y in b]
    return [min(vals),max(vals)]

def product(a,b):
    z=[x*y for x in a for y in b];return [min(z),max(z)]

def evaluate(sim,fit,threshold,bands):
    names=['p_w','x_w','p_blo','p_bhi','p_b','h_lb','h_ub','h','v_lb','v_ub','v','x_b']
    mos={k:Moments() for k in names}
    for off in range(0,N_EVAL,100000):
        a=sim.draw(min(N_EVAL-off,100000),EVAL_SEED,threads=2,offset=off)
        s=predict(sim,fit,a[:,2],a[:,3])
        pw=1-(s>threshold['score']).astype(float)-threshold['tie_probability']*(s==threshold['score'])
        pb=1-bands['finite_point'][a[:,3]]
        bl=1-bands['finite_upper'][a[:,3]]
        bh=1-bands['finite_lower'][a[:,3]]
        x=sim.loss(a)-R0
        hl=bl-pw;hu=bh-pw
        a0=hl*x;a1=hu*x
        d={'p_w':pw,'x_w':x*pw,'p_blo':bl,'p_bhi':bh,'p_b':pb,
           'h_lb':hl,'h_ub':hu,'h':pb-pw,'v_lb':np.minimum(a0,a1),'v_ub':np.maximum(a0,a1),
           'v':(pb-pw)*x,'x_b':x*pb}
        for name,y in d.items(): mos[name].add(y)
    # X in [-100-R0,100-R0], a release passes with probability in [0,1].
    pw=interval(mos['p_w'],1);rw0=div(interval(mos['x_w'],200),pw)
    pb=[mos['p_blo'].mean()-mos['p_blo'].radius(1),mos['p_bhi'].mean()+mos['p_bhi'].radius(1)]
    h=[mos['h_lb'].mean()-mos['h_lb'].radius(2),mos['h_ub'].mean()+mos['h_ub'].radius(2)]
    v=[mos['v_lb'].mean()-mos['v_lb'].radius(2*(100+abs(R0))),mos['v_ub'].mean()+mos['v_ub'].radius(2*(100+abs(R0)))]
    ca=product(rw0,h)
    gain=div([v[0]-ca[1],v[1]-ca[0]],pb)
    est1=R0+mos['x_w'].mean()/mos['p_w'].mean()
    est0=R0+mos['x_b'].mean()/mos['p_b'].mean()
    out=dict(n=N_EVAL,witness_passing_loss_pp=est1,witness_CI=[R0+v for v in rw0],
             baseline_passing_loss_pp=est0,witness_gain_pp=est0-est1,witness_gain_CI=gain,
             witness_power=1-mos['p_w'].mean(),baseline_power=1-mos['p_b'].mean(),
             expected_shift=R0,paired_prob_diff_CI=h,paired_moment_CI=v,
             eval_delta=RISK_ERR,rank_band_error_accounted_in_baseline=.0025,
             evaluation_seed=EVAL_SEED)
    (OUT/'result.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['calibrate','evaluate'])
    args=p.parse_args()
    freeze=json.loads((OUT/'freeze.json').read_text())
    assert freeze['sha256']==sha(OUT/'scoring.npz')
    fit=np.load(OUT/'scoring.npz');sim=Simulator()
    if args.stage=='calibrate':
        print(calibrate(sim,fit))
    else:
        th=json.loads((OUT/'threshold.json').read_text())
        assert th['witness_sha256']==freeze['sha256']
        bands=np.load(OUT.parent/'baseline_outputs'/'rank_flags.npz')
        evaluate(sim,fit,th,bands)
if __name__=='__main__':main()
