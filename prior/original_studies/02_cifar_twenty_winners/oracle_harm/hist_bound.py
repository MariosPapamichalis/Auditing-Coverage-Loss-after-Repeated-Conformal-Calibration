"""Finite-observation lower certificate for the least possible passing loss.

Samples are iid enrolled pools. Within each pool, two independent halves of
honest candidates yield unbiased joint masses p, q and q-times-harm for
every public artifact and verified rank. All units are coverage points.
"""
from pathlib import Path
import argparse, json
import numpy as np
from scipy.optimize import minimize_scalar
from sim import Simulator

HERE = Path(__file__).resolve().parent
ALPHA = .05
TAU = .25
A = .75**19
S = 1-.75**20
B = S/TAU
K = (S-TAU)/TAU
MAX_POWER = A*ALPHA+(B-A)*(1-(1-ALPHA)**4)/4
SPAN_C = 100.0
PILOT_SEED = 58873001
CERT_SEED = 58873002

def gate_by_order(widths):
    """Expected win vs 3 fresh others sampled without replacement, all ties integrated."""
    n,m = widths.shape
    idx=np.argsort(widths,axis=1,kind='stable')
    sort=np.take_along_axis(widths,idx,axis=1)
    ranks=np.broadcast_to(np.arange(m),(n,m))
    left=np.maximum.accumulate(np.where(np.c_[np.ones(n,dtype=bool),sort[:,1:]!=sort[:,:-1]],ranks,0),axis=1)
    right=np.minimum.accumulate(np.where(np.c_[sort[:,1:]!=sort[:,:-1],np.ones(n,dtype=bool)],ranks+1,m)[:,::-1],axis=1)[:,::-1]
    remaining=m-1-np.arange(m,dtype=float)
    prob=(remaining*(remaining-1)*(remaining-2))/((m-1)*(m-2)*(m-3))
    cumulative=np.r_[0.,np.cumsum(prob)]
    tied=(cumulative[right]-cumulative[left])/(right-left)
    g=np.empty_like(tied)
    np.put_along_axis(g,idx,tied,axis=1)
    return g

def weights(draws, sim):
    n,m,_=draws.shape
    assert m%2==0 and m>=8
    gates=gate_by_order(sim.wints.ravel()[draws[:,:,0]].reshape(n*2,m//2)).reshape(n,2,m//2)
    cov=sim.coverage[draws[:,:,0]].reshape(n,2,m//2)
    fail_mu=np.mean(cov*(1-gates),axis=2)/(1-TAU)
    joint_harm=K*gates*(fail_mu[:,::-1,None]-cov)
    q=A+(B-A)*gates
    # Each half's integrated rank probabilities average to exactly 1/4.
    if not np.allclose(q.mean(axis=2),1.,atol=2e-12):
        raise ArithmeticError('Gate normalization failed')
    return q.reshape(n,m),joint_harm.reshape(n,m)

class Counts:
    """Allocate bins only for the canonical honest cutoffs and admissible rank values."""
    def __init__(self,sim):
        ids=np.unique(sim.canon.ravel())
        self.decode=ids
        self.map=np.zeros(len(sim.coverage),np.int32)
        self.map[ids]=np.arange(len(ids))
        self.shape=(len(ids),340)
        size=np.prod(self.shape)
        self.p=np.zeros(size,np.int64)
        self.q=np.zeros(size,np.float64)
        self.h=np.zeros(size,np.float64)
        self.n=0
    def push(self,draws,q,h):
        cells=(340*self.map[draws[:,:,0]]+draws[:,:,1]-361).ravel()
        assert np.all((draws[:,:,1]>=361)&(draws[:,:,1]<=700))
        np.add.at(self.p,cells,1)
        np.add.at(self.q,cells,q.ravel())
        np.add.at(self.h,cells,h.ravel())
        self.n+=len(cells)
    def masses(self):
        live=self.p>0
        return self.p[live]/self.n,self.q[live]/self.n,self.h[live]/self.n

def empirical_oracle(counts):
    p,q,h=counts.masses()
    r=h.sum()
    for _ in range(50):
        score=(h-r*q)/p
        order=np.argsort(-score)
        prev=np.r_[0.,np.cumsum(p[order][:-1])]
        phi=np.clip((ALPHA-prev)/p[order],0.,1.)*(score[order]>0)
        passing=1-np.sum(phi*q[order])
        new_r=(np.sum(h)-np.sum(phi*h[order]))/passing
        if abs(r-new_r)<1e-10: break
        r=new_r
    index=np.searchsorted(np.cumsum(p[order]),ALPHA)
    lam=max(0.,float(score[order[index]]))
    return float(r),lam, float(1-passing)

def calculate(sim,n,draw_count,seed,threads,bank_path=None,pivot=None,lam=None):
    counts=Counts(sim)
    envelope=[]
    paired_envelope=[]
    if pivot is not None:
        with np.load(HERE/'baseline_outputs'/'rank_flags.npz') as flags:
            base_lo=flags['finite_lower'];base_hi=flags['finite_upper']
    bank=np.load(bank_path,mmap_mode='r') if bank_path else None
    if bank is not None: assert bank.shape==(n,draw_count,2)
    for off in range(0,n,1024):
        size=min(1024,n-off)
        records=bank[off:off+size] if bank is not None else sim.bank(size,seed,draw_count,threads=threads,offset=off)
        q,h=weights(records,sim)
        counts.push(records,q,h)
        if pivot is not None:
            v=h-pivot*q
            lo=np.minimum(v,lam).mean(axis=1)
            hi=np.maximum(v,lam).mean(axis=1)
            envelope.append(np.column_stack([lo,hi]))
            # The baseline source is one of the level-alpha audits. Consequently
            # its lambda*size cancels the additive lambda*alpha exactly.
            t=v-lam
            weighted_l=base_lo[records[:,:,1]]*t
            weighted_h=base_hi[records[:,:,1]]*t
            l=(np.minimum(0.,t)-np.maximum(weighted_l,weighted_h)).mean(axis=1)
            u=(np.maximum(0.,t)-np.minimum(weighted_l,weighted_h)).mean(axis=1)
            paired_envelope.append(np.column_stack([l,u]))
    if pivot is None:return empirical_oracle(counts)
    p,q,h=counts.masses()
    # Optimizing over exact released score, cutoff and count cells. Width is deterministic given score and cutoff.
    emp_dual=np.sum(np.minimum(h-pivot*q,lam*p))-lam*ALPHA
    lo,hi=np.vstack(envelope).T
    # The actual sample variance of the unknowable population optimizer's
    # pool statistic is at most this quantity for EVERY choice of center.
    def variance(c):
        return np.maximum((lo-c)**2,(hi-c)**2).sum()/(n-1)
    center=minimize_scalar(variance,bounds=(lo.min(),hi.max()),method='bounded').x
    v=variance(center)
    # For every possible pool, sum g_i/m = 1/4, mean q_i=1,
    # and |mu_fail_other - C_i| <= 100 percentage points.
    span=2*(S-TAU)*SPAN_C+abs(pivot)+lam
    ranks=np.where(counts.p>0)[0]%340+361
    t_sum=h-pivot*q-lam*p
    weighted=np.bincount(ranks,weights=t_sum,minlength=701)
    paired_emp=np.maximum(t_sum,0).sum()-np.minimum(weighted*base_lo,weighted*base_hi).sum()
    le,ue=np.vstack(paired_envelope).T
    def vpair(center):
        return np.maximum((le-center)**2,(ue-center)**2).sum()/(n-1)
    pc=minimize_scalar(vpair,bounds=(le.min(),ue.max()),method='bounded').x
    return dict(paired_empirical_regret=float(paired_emp),paired_variance_bound=float(vpair(pc)),
                paired_center=float(pc),paired_range_bound=2*((S-TAU)*SPAN_C+abs(pivot)+lam),
                n=n,draws=draw_count,pivot=pivot,multiplier=lam,empirical_dual=emp_dual,
                variance_bound=v,center=center,range_bound=span,number_nonempty=len(p),
                empirical_harm=h.sum(),empirical_optimum=empirical_oracle(counts)[0])

def certify(data,error):
    n=data['n'];z=np.log(2/error)
    rad=(2*data['variance_bound']*z/n)**.5+7*data['range_bound']*z/(3*(n-1))
    dual=data['empirical_dual']-rad
    pair_rad=(2*data['paired_variance_bound']*z/n)**.5+7*data['paired_range_bound']*z/(3*(n-1))
    base=json.loads((HERE/'baseline_outputs'/'result.json').read_text())['finite']
    pivot_gap=max(abs(base['risk_lower']-data['pivot']),abs(base['risk_upper']-data['pivot']))
    pair_gain=(data['paired_empirical_regret']+pair_rad+pivot_gap*MAX_POWER)/(1-MAX_POWER)
    return {**data,'pair_radius':pair_rad,'baseline_pivot_error':pivot_gap,'paired_gain_upper':pair_gain,
            'baseline_risk_interval':[base['risk_lower'],base['risk_upper']],
            'one_sided_error':error,'eb_margin':rad,'dual_lower':dual,
            'oracle_min_loss_lower':data['pivot']+(dual/(1-MAX_POWER) if dual<0 else dual)}

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('action',choices=['pilot','certify'])
    ap.add_argument('--n',type=int,required=True)
    ap.add_argument('--draws',type=int,default=128)
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--seed',type=int)
    ap.add_argument('--bank',type=Path)
    ap.add_argument('--config',type=Path,default=HERE/'hist_pilot.json')
    ap.add_argument('--out',type=Path,default=HERE/'hist_cert.json')
    ap.add_argument('--delta',type=float,default=.00625)
    a=ap.parse_args()
    sim=Simulator()
    if a.action=='pilot':
        r,lam,power=calculate(sim,a.n,a.draws,a.seed or PILOT_SEED,a.threads,a.bank)
        obj=dict(pivot=r,multiplier=lam,power=power,n=a.n,draws=a.draws,seed=a.seed or PILOT_SEED)
        dest=a.config
    else:
        pilot=json.loads(a.config.read_text())
        obj=certify(calculate(sim,a.n,a.draws,a.seed or CERT_SEED,a.threads,a.bank,pilot['pivot'],pilot['multiplier']),a.delta)
        obj['seed']=a.seed or CERT_SEED
        dest=a.out
    dest.write_text(json.dumps(obj,indent=2)+'\n')
    print(json.dumps(obj,indent=2),flush=True)

if __name__=='__main__':main()
