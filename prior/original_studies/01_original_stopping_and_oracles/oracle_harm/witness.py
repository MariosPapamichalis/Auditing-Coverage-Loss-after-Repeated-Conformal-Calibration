"""Known-law harm-audit witness learned from independent conditional replays.

No rejected candidate or counterfactual from the submitted bundle is used when
scoring it. The lookup depends only on the benchmark table, submitted score and
cutoff, and the verified original-pool count. All score ties share an entry.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from sim import Simulator

HERE=Path(__file__).resolve().parent
OUT=HERE/'witness'
TAU=.25
A=(1-TAU)**19
S=1-(1-TAU)**20
B=S/TAU
K=(S-TAU)/TAU
CENTER=90.
SHAPE=(5,2001,701)

def integrated_gate(width):
    """Each position's chance to beat 3 random distinct peers, integrating tie keys."""
    m=width.shape[1]
    sort=np.argsort(width,axis=1,kind='stable')
    ws=np.take_along_axis(width,sort,axis=1)
    ii=np.arange(m)
    start=np.maximum.accumulate(np.where(np.c_[np.ones(len(ws),bool),ws[:,1:]!=ws[:,:-1]],ii,0),axis=1)
    end=np.minimum.accumulate(np.where(np.c_[ws[:,1:]!=ws[:,:-1],np.ones(len(ws),bool)],ii,m)[:,::-1],axis=1)[:,::-1]
    better=m-1-ii
    base=better*(better-1)*(better-2)/((m-1)*(m-2)*(m-3))
    prefix=np.r_[0,np.cumsum(base)]
    sorted_gate=(prefix[end+1]-prefix[start])/(end-start+1)
    gate=np.empty_like(width,dtype=float)
    np.put_along_axis(gate,sort,sorted_gate,axis=1)
    return gate

def rao_blackwell(sim,z):
    """Cross-fit the honest gate and the mean first-failure coverage per pool."""
    m=z.shape[1]//2
    ids=z[:,:,0]; rs=z[:,:,1]
    cov=sim.coverage[ids]; w=sim.width[ids]
    gate=np.c_[integrated_gate(w[:,:m]),integrated_gate(w[:,m:])]
    mu_left=np.mean((1-gate[:,:m])*cov[:,:m],axis=1)/(1-TAU)
    mu_right=np.mean((1-gate[:,m:])*cov[:,m:],axis=1)/(1-TAU)
    gmu=np.empty_like(gate)
    gmu[:,:m]=gate[:,:m]*(mu_right[:,None]-CENTER)
    gmu[:,m:]=gate[:,m:]*(mu_left[:,None]-CENTER)
    return ids.ravel(),rs.ravel(),gate.ravel(),gmu.ravel()

def atom_index(sim,ids,ranks):
    return (sim.score[ids].astype(np.int64)*SHAPE[1]+sim.global_rank[ids])*SHAPE[2]+ranks

def stats(sim,n,m,seed):
    idxs=[]; counts=[]; gs=[]; gcs=[]
    for off in range(0,n,1500):
        z=sim.bank(min(n-off,1500),seed,m,threads=2,offset=off)
        ids,rs,g,gc=rao_blackwell(sim,z)
        u,idx,cnt=np.unique(atom_index(sim,ids,rs),return_inverse=True,return_counts=True)
        idxs.append(u);counts.append(cnt);gs.append(np.bincount(idx,weights=g));gcs.append(np.bincount(idx,weights=gc))
    u,inv=np.unique(np.concatenate(idxs),return_inverse=True)
    v=[np.bincount(inv,weights=np.concatenate(a)) for a in [counts,gs,gcs]]
    return u,*v

def atom_coverage(sim):
    cv=np.full(SHAPE[:2],CENTER)
    cv[sim.score,sim.global_rank]=sim.coverage
    return cv

def fit_surfaces(summ,cv,sigma):
    u,cnt,gs,gcs=summ
    score,g,r=np.unravel_index(u,SHAPE)
    # Fit on a window containing virtually all positive null mass, retaining
    # support outside it as a smoothly extrapolated boundary.
    g0=max(g.min()-18,0); g1=min(g.max()+21,2001)
    r0=max(r.min()-6,0); r1=min(r.max()+8,701)
    shape=(5,g1-g0,r1-r0)
    loc=(score,g-g0,r-r0)
    arr=np.zeros(shape); arr[loc]=cnt
    kern=(0,sigma[0],sigma[1])
    den=gaussian_filter(arr,kern, mode='constant')
    gs_grid=np.zeros(shape);gs_grid[loc]=gs
    gc_grid=np.zeros(shape);gc_grid[loc]=gcs
    sg=gaussian_filter(gs_grid,kern,mode='constant')
    sc=gaussian_filter(gc_grid,kern,mode='constant')
    # Vanishing regularization only in sparse tail cells; scoring these cells
    # does not require any outcome information about the particular pool.
    reg=.04
    gate=(sg+reg*TAU)/(reg+den)
    gmu=(sc+reg*TAU*(np.sum(gcs)/np.sum(gs)))/(reg+den)
    ell=A+(B-A)*gate
    harm=K*(gmu+(CENTER-cv[:,g0:g1,None])*gate)
    return (g0,r0,ell,harm)

def surfaces_at(u,surface):
    score,g,r=np.unravel_index(u,SHAPE)
    g0,r0,ell,harm=surface
    key=(score,np.clip(g-g0,0,ell.shape[1]-1),np.clip(r-r0,0,ell.shape[2]-1))
    return ell[key],harm[key]

def fpr_threshold(scores,cnt,alpha=.05):
    order=np.argsort(-scores)
    j=np.searchsorted(np.cumsum(cnt[order]),alpha*cnt.sum())
    t=scores[order[j]]
    return t,(alpha*cnt.sum()-cnt[scores>t].sum())/cnt[scores==t].sum()

def apply_threshold(scr,bound):
    t,p=bound
    return (scr>t)+p*(scr==t)

def eval_moments(summ, cv):
    u,cnt,g,gc=summ
    j,k,r=np.unravel_index(u,SHAPE)
    return A*cnt+(B-A)*g, K*(gc+g*(CENTER-cv[j,k]))

def choose(sim,train,valid,save):
    cv=atom_coverage(sim)
    hv,dv=eval_moments(valid,cv)
    options=[]; best=float('inf')
    for sg,sr in [(2,.55),(3.5,.85),(5.,1.),(7.,1.25),(10.,1.5),(12.,2.)]:
        surf=fit_surfaces(train,cv,(sg,sr))
        ell,harm=surfaces_at(valid[0],surf)
        r=.93
        for _ in range(15):
            score=harm-r*ell
            bound=fpr_threshold(score,valid[1])
            accept=1-apply_threshold(score,bound)
            newr=np.dot(accept,dv)/np.dot(accept,hv)
            if abs(r-newr)<1e-7:break
            r=newr
        options.append({'sigma_g':sg,'sigma_r':sr,'value':newr})
        if newr<best:
            best=newr
            g0,r0,el,hm=surf
            np.savez_compressed(save,g0=g0,r0=r0,score=hm-r*el,sigma_g=sg,sigma_r=sr,offset_pp=r)
    return options

def predict(sim,fit,ids,ranks):
    arr=fit['score'];g0=int(fit['g0']);r0=int(fit['r0'])
    return arr[sim.score[ids],np.clip(sim.global_rank[ids].astype(int)-g0,0,arr.shape[1]-1),
               np.clip(ranks.astype(int)-r0,0,arr.shape[2]-1)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['stats','fit'])
    p.add_argument('--n',type=int)
    p.add_argument('--m',type=int,default=64)
    p.add_argument('--seed',type=int)
    p.add_argument('--name')
    args=p.parse_args();OUT.mkdir(exist_ok=True)
    sim=Simulator()
    if args.action=='stats':
        s=stats(sim,args.n,args.m,args.seed)
        np.savez_compressed(OUT/(args.name+'.npz'),u=s[0],cnt=s[1],g=s[2],gc=s[3])
    elif args.action=='fit':
        def read(name):
            f=np.load(OUT/(name+'.npz'));return [f[k] for k in ['u','cnt','g','gc']]
        fit=OUT/'scoring.npz'
        options=choose(sim, read('train'),read('valid'),fit)
        print(options,flush=True)
        (OUT/'freeze.json').write_text(json.dumps({'sha256':hashlib.sha256(fit.read_bytes()).hexdigest(),
            'validation':options,'design':'known-law permitted score/cutoff+rank only'},indent=2))

if __name__=='__main__':main()
