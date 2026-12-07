"""Known-law minimax delivered harm over 20 within-draw width winners at 5% honest flags."""
from pathlib import Path
import argparse,sys,math,json
import numpy as np
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SUPPORT=ROOT/'review_revision/penalty'
sys.path.insert(0,str(SUPPORT))
from sampler import Simulator
from run import load_tables
NTRAIN=42000
NUP=160000
NLOW=180000
GAMMA=(3.,5.,7.,9.,12.)
COSTS=(0.,)
# upper certificate and lower shadow are trained on independent pools from all evaluation.
def cell(ids,rs,c,nrows):
    return ((ids//nrows)*64+np.clip(np.floor((c-77)*3).astype(int),0,63))*34+np.clip((rs-590)//2,0,33)

def fit(name,threads):
    sim=Simulator(SUPPORT/'inputs'/name)
    dev,c,wmax=load_tables(sim)
    bank=sim.bank(NTRAIN,920721,20,threads)
    ids,ranks=bank.transpose(2,0,1)
    bins=cell(ids,ranks,c[ids],sim.nrows).ravel()
    losses=c[ids[:,:1]]-c[ids]
    ncell=5*64*34
    live,labels=np.unique(bins,return_inverse=True)
    labels=labels.reshape(ids.shape)
    p=np.bincount(labels.ravel(),minlength=len(live))/labels.size
    # Smooth convex approximation to max. A quadratic penalty enforces training size.
    beta=.09
    def obj(v):
        values=(1.-v[labels])*losses
        maxima=np.max(values,axis=1,keepdims=True)
        soft=np.exp((values-maxima)/beta)
        norm=soft.sum(axis=1,keepdims=True)
        exceed=max(0.,v@p-.0485)
        tau=5000.
        l=(maxima+beta*np.log(norm)).mean()+tau*exceed**2
        grad=np.bincount(labels.ravel(),weights=(-(soft/norm)*losses/NTRAIN).ravel(),minlength=len(live))+2*tau*exceed*p
        return l,grad
    # Rescaling coordinates improves the condition number of rare disclosure cells.
    scale=np.sqrt(p/p.max()).clip(.04,1.)
    def scaled(v):
        f,g=obj(v/scale)
        return f,g/scale
    res=minimize(scaled,np.zeros(len(live)),jac=True,method='L-BFGS-B',bounds=list(zip(np.zeros(len(live)),scale)),options=dict(maxiter=110,ftol=1e-10))
    v=res.x/scale
    v=v*min(1.,.049/(p@v))
    table=np.zeros(ncell)
    table[live]=v
    np.save(HERE/(name+'_audit.npy'),table)
    print(name,'fit',res.nit,p@v, flush=True)
def eb(xs,span,delta):
    z=np.log(2/delta);n=len(xs)
    return np.sqrt(2*xs.var(ddof=1)*z/n)+7*span*z/(3*(n-1))
def upper(sim,c,table,threads):
    size=[];units=[]
    for off in range(0,NUP,2000):
        ids,ranks=sim.bank(min(2000,NUP-off),920735,20,threads,off).transpose(2,0,1)
        size.extend(table[cell(ids,ranks,c[ids],sim.nrows)].mean(1))
    size=np.asarray(size)
    sizeub=size.mean()+eb(size,1,.001)
    scale=min(1.,.05/sizeub)
    for off in range(0,NUP,2000):
        ids,ranks=sim.bank(min(2000,NUP-off),920739,20,threads,off).transpose(2,0,1)
        flag=scale*table[cell(ids,ranks,c[ids],sim.nrows)]
        loss=c[ids[:,:1]]-c[ids]
        units.extend(np.max((1-flag)*loss,axis=1))
    units=np.array(units)
    return dict(size=float(size.mean()),sizeub=float(sizeub),scale=scale,mean=units.mean(),upper=units.mean()+eb(units,100,.001))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('dataset');ap.add_argument('--threads',type=int,default=2);a=ap.parse_args()
    name=a.dataset
    if a.stage=='fit':fit(name,a.threads);sys.exit()
    sim=Simulator(SUPPORT/'inputs'/name)
    dev,c,wmax=load_tables(sim);table=np.load(HERE/(name+'_audit.npy'))
    if a.stage=='upper':
        result=upper(sim,c,table,a.threads)
        print(result,flush=True)
        (HERE/(name+'_upper.json')).write_text(json.dumps(result,indent=2)+'\n')
