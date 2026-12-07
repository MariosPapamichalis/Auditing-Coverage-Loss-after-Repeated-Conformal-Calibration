"""Independent upper certificate on achievable harm reduction by giving the auditor the entire enrolled pool.

The Monte Carlo observations in the confidence inequality are independent enrolled
pools, not the correlated proposals drawn inside them. Coverage units are pp.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import betabinom
from sim import Simulator
from witness import integrated_gate

HERE = Path(__file__).resolve().parent
RUN = HERE/'enhanced'
PRIMARY = HERE.parent/'prospective'/'runs'/'cifar100'
ALPHA=.05
TAU=.25
A=(1-TAU)**19
S=1-(1-TAU)**20
B=S/TAU
K=(S-TAU)/TAU
M=128
PILOT_SEED=91280711
FINAL_SEED=91280712
PILOT_N=8000
FINAL_N=600000
TAIL_LEVEL=.010
COV_LOW=78.
COV_HIGH=96.

def clip_cost():
    """Upper expected absolute error of one honest candidate's coverage from clipping."""
    b=np.load(PRIMARY/'bank.npz')['eval_scores']
    outcomes=np.load(PRIMARY/'outcomes.npz')['sorted_scores']
    n=len(b)
    k=361
    g=np.arange(k,n-400+k+1)
    p=betabinom.pmf(g-k,n-400,k,400+1-k)
    costs=[]
    for j in range(b.shape[1]):
        v=np.sort(b[:,j])[g-1]
        c=100*np.searchsorted(outcomes[:,j].astype(float),v.astype(float),side='right')/len(outcomes)
        costs.append(np.dot(p,np.abs(np.clip(c,COV_LOW,COV_HIGH)-c)))
    return float(sum(costs)),list(map(float,costs))

def construct_bank(name,n,seed):
    infile=Path(os.environ.get('ORACLE_UPPER_BANKS','/dev/shm'))/('oracle_harm_enhanced_'+name+'.npy')
    rng=Simulator()
    arr=np.lib.format.open_memmap(infile.with_suffix('.partial.npy'),mode='w+',shape=(n,M,2),dtype=np.int16)
    for lo in range(0,n,1000):
        arr[lo:lo+1000]=rng.bank(min(n-lo,1000),seed,M,threads=2,offset=lo)
        if lo%20000==0:print(name,lo,flush=True)
    arr.flush()
    del arr
    infile.with_suffix('.partial.npy').replace(infile)
    return infile

def evidence_components(z,sim):
    ids=z[:,:,0]
    m=z.shape[1]//2
    cov=np.clip(sim.coverage[ids],COV_LOW,COV_HIGH)
    widths=sim.width[ids]
    g1=integrated_gate(widths[:,:m]);g2=integrated_gate(widths[:,m:])
    mu1=np.mean((1-g1)*cov[:,:m],axis=1)/(1-TAU)
    mu2=np.mean((1-g2)*cov[:,m:],axis=1)/(1-TAU)
    g=np.hstack((g1,g2))
    harm=K*np.hstack((g1*(mu2[:,None]-cov[:,:m]),g2*(mu1[:,None]-cov[:,m:])))
    return harm,A+(B-A)*g

def train_grid(bank,sim):
    h,L=evidence_components(bank,sim)
    w0=h.ravel();w1=L.ravel()
    # Each proposed r and its scalar Lagrange multiplier are now fixed independently of certification.
    r=.9
    for _ in range(20):
        w=w0-r*w1
        t=max(0.,float(np.quantile(w,1-ALPHA)))
        passed=(w<=t)
        rnew=np.sum(w0[passed])/np.sum(w1[passed])
        if abs(rnew-r)<2e-7:break
        r=rnew
    grid=np.round(r-np.array([.035,.020,.015,.012,.009,.007,.005,.003,.001,0.]),6)
    parameters=[(float(v),max(0.,float(np.quantile(w0-v*w1,1-ALPHA)))) for v in grid]
    return {'r_pilot':float(r),'grid':parameters,'m':M,'n_pilot':len(bank),'n_final':FINAL_N,
            'alpha':ALPHA,'delta_family':TAIL_LEVEL,'coverage_clip':[COV_LOW,COV_HIGH],'seed_final':FINAL_SEED}

def certify(bank,sim,design):
    p=design['grid']
    rows=np.zeros((len(bank),len(p)))
    for start in range(0,len(bank),800):
        z=bank[start:start+800]
        h,L=evidence_components(z,sim)
        for j,(r,t) in enumerate(p):
            rows[start:start+len(z),j]=np.mean(np.minimum(h-r*L,t),axis=1)-ALPHA*t
    eta,by_score=clip_cost()
    n=len(rows); log=np.log(2*len(p)/TAIL_LEVEL)
    records=[]
    for j,(r,t) in enumerate(p):
        yrange=(K*TAU*(COV_HIGH-COV_LOW))+r+min(t,K*TAU*(COV_HIGH-COV_LOW)-r)
        mean=rows[:,j].mean()
        se=rows[:,j].std(ddof=1)/np.sqrt(n)
        pen=np.sqrt(2*log)*se+7*yrange*log/(3*(n-1))
        lc=mean-pen-(1+B)*eta
        records.append({'r_candidate':r,'lambda':t,'mean':float(mean),'SE':float(se),
                        'EB_penalty':float(pen),'lower_residual':float(lc),'passes':bool(lc>0)})
    accepted=[v['r_candidate'] for v in records if v['passes']]
    return {'lower_passing_signed_loss_pp':max(accepted) if accepted else None,
            'replicate_unit':'one independent complete enrolled pool','records':records,
            'clip_error_pp':eta,'single_score_clip_cost':by_score,'n':n}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['pilot','bank','certify'])
    p.add_argument('--path',type=Path,default=None)
    args=p.parse_args();RUN.mkdir(exist_ok=True)
    sim=Simulator()
    if args.stage=='pilot':
        path=args.path or construct_bank('pilot',PILOT_N,PILOT_SEED)
        report=train_grid(np.load(path,mmap_mode='r'),sim)
        (RUN/'design.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)
    elif args.stage=='bank':
        assert (RUN/'design.json').is_file()
        print(construct_bank('cert',FINAL_N,FINAL_SEED),flush=True)
    else:
        design=json.loads((RUN/'design.json').read_text())
        path=args.path or Path(os.environ.get('ORACLE_UPPER_BANKS','/dev/shm'))/'oracle_harm_enhanced_cert.npy'
        bank=np.load(path,mmap_mode='r')
        assert len(bank)==FINAL_N
        report=certify(bank,sim,design)
        (RUN/'result.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)

if __name__=='__main__':main()
