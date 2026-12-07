"""Fit an interpolated audit on independent training lists; certify its worst response."""
import argparse,ctypes,hashlib,json,tempfile,subprocess
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.optimize import minimize
from certify import HERE,SUPPORT,Simulator,load_tables,eb
NP=48;NR=31
def design(ids,rs,c,nrows):
    x=np.clip((c-80)*3,0,NP-1.000001);y=np.clip((rs.astype(float)-600)*.5,0,NR-1.000001)
    i=x.astype(np.int32);j=y.astype(np.int32)
    k=(ids//nrows*NP*NR+i*NR+j).astype(np.int32)
    return np.ascontiguousarray(k),np.ascontiguousarray(x-i),np.ascontiguousarray(y-j)
def interp(learned,ids,rs,c,nrows):
    v=learned['table']
    if 'record' in learned and str(learned['record'])=='fresh':
        rs=np.full_like(rs,630)
    k,x,y=design(ids,rs,c,nrows)
    return (1.-x)*((1-y)*v[k]+y*v[k+1])+x*((1-y)*v[k+NR]+y*v[k+NR+1])
def cfn():
    src=HERE/'smooth.cpp';so=__import__('pathlib').Path(tempfile.gettempdir())/('flag_smooth_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not so.exists():
        with tempfile.TemporaryDirectory() as t:
            tmp=__import__('pathlib').Path(t)/'fn.so';subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(src),'-o',str(tmp)],check=True);tmp.replace(so)
    f=ctypes.CDLL(str(so)).oracle
    ia=ndpointer(np.int32,flags='C_CONTIGUOUS');da=ndpointer(np.float64,flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int]*3+[ia]+[da]*4+[ctypes.c_double,da];f.restype=ctypes.c_double
    return f
def fit(sim,coverage,output,threads,seed,record='rank'):
    N=85000;bank=sim.bank(N,seed,20,threads)
    ids,rs=bank.transpose(2,0,1);c=coverage[ids];d=c[:,:1]-c
    if record=='fresh':
        rs=np.full_like(rs,630)
    k,x,y=design(ids,rs,c,sim.nrows);total=5*NP*NR
    p=np.zeros(total)
    for offset,weight in [(0,(1-x)*(1-y)),(1,(1-x)*y),(NR,x*(1-y)),(NR+1,x*y)]:
        p+=np.bincount((k+offset).ravel(),weights=weight.ravel(),minlength=total)/k.size
    def obj(z):
        v=z/scale
        g=np.zeros(total);val=f(N,20,NR,k,x,y,d,v,.065,g)
        over=max(0.,v@p-.0475)
        return val+5000*over**2,(g+10000*over*p)/scale
    f=cfn();scale=np.sqrt(p/max(p)).clip(.035,1.)
    res=minimize(obj,np.zeros(total),jac=True,method='L-BFGS-B',bounds=list(zip(np.zeros(total),scale)),options=dict(maxiter=130,ftol=4e-10))
    v=res.x/scale
    v*=min(1.,.0497/(p@v))
    np.savez_compressed(output,table=v,record=record)
    print('trained',output,res.nit,p@v,flush=True)
def eval_upper(sim,actual,feature,learned,seed,threads):
    n=320000
    honest=[]
    for i in range(0,n,2000):
        ids,rs=sim.bank(2000,seed,20,threads,i).transpose(2,0,1)
        honest.extend(interp(learned,ids,rs,feature[ids],sim.nrows).mean(1))
    honest=np.array(honest);sizeub=honest.mean()+eb(honest,1,.0003);scale=min(1.,.05/sizeub)
    vals=[]
    for i in range(0,n,2000):
        ids,rs=sim.bank(2000,seed+1,20,threads,i).transpose(2,0,1)
        phi=scale*interp(learned,ids,rs,feature[ids],sim.nrows)
        vals.extend(((1-phi)*(actual[ids[:,:1]]-actual[ids])).max(1))
    vals=np.array(vals)
    return dict(honest=honest.mean(),sizeub=sizeub,scale=scale,upper=vals.mean()+eb(vals,100,.0003),mean=vals.mean())
def development_run(sim,threads,loc):
    from pathlib import Path
    from shutil import copyfile
    with np.load(sim.run/'bank.npz') as z:
        dscore=z['dev_scores']; dw=z['dev_widths']
    with tempfile.TemporaryDirectory() as t:
        t=Path(t)
        np.savez(t/'bank.npz',eval_scores=dscore,eval_widths=dw)
        copyfile(sim.run/'partitions.npz',t/'partitions.npz')
        train=Simulator(t)
        with np.load(sim.run/'development_outcomes.npz') as z: ref=z['sorted_scores']
        coverage=np.concatenate([100*np.searchsorted(ref[:,j],dscore[:,j],side='right')/len(ref) for j in range(5)])
        fit(train,coverage,loc,threads,937452)
        return np.concatenate([100*np.searchsorted(ref[:,j],sim.cutoff[sim.score==j],side='right')/len(ref) for j in range(5)])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('model',choices=['smooth','dev','fresh']);ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args();name=args.name
    sim=Simulator(SUPPORT/'inputs'/name)
    dev,c,wmax=load_tables(sim);loc=HERE/(name+'_'+args.model+'.npz')
    if args.model=='dev':feature=development_run(sim,args.threads,loc)
    else:
        fit(sim,c,loc,args.threads,927791 if args.model=='smooth' else 316580432,'rank' if args.model=='smooth' else 'fresh')
        feature=c
    res=eval_upper(sim,c,feature,np.load(loc),929731 if args.model!='fresh' else 38915517,args.threads)
    print(name,args.model,res,flush=True)
    loc.with_suffix('.json').write_text(json.dumps(res,indent=2)+'\n')
