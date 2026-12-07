"""Finite-table post-primary ResNet-50 certificate. Run fit, then evaluate."""
import argparse, ctypes as ct, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR/'original'))
import frozen as F
from sampler import Simulator
def dump(name,x): (DIR/'results'/name).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def frozen_deps():
    files=[DIR/'study.py',DIR/'kernel.cpp',DIR/'PROTOCOL.md',*sorted((DIR/'original').glob('*.py')),*sorted((DIR/'original').glob('*.cpp')),*sorted((DIR/'inputs').glob('*.npz')),DIR/'frozen/fitted.npz',DIR/'frozen/frozen_audits.json']
    return {str(f.relative_to(DIR)):digest(f) for f in files}
class Study:
    def __init__(self,threads):
        self.k=threads;self.base=67609100;self.g=Simulator(DIR/'inputs');self.J=5
        self.raw=dict(np.load(DIR/'frozen/fitted.npz'));self.orig=json.loads((DIR/'frozen/frozen_audits.json').read_text())
        self.proxy=self.raw['feature'];self.w=self.g.width
        self.nd=len(self.w)
        path=Path(tempfile.gettempdir())/('cam_refit_'+digest(DIR/'kernel.cpp')[:18]+'.so')
        if not path.exists():
            subprocess.run(['g++','-O3','-fopenmp','-shared','-fPIC','-std=c++17',str(DIR/'kernel.cpp'),'-o',str(path)],check=True)
        self.lib=ct.CDLL(str(path))
        self.lib.grad.argtypes=[F.I]*5+[F.I4]+[F.F8]*3+[F.D]*2+[F.F8];self.lib.grad.restype=F.D
        self.lib.outcomes.argtypes=[F.I]*3+[F.F8]*5;self.lib.outcomes.restype=None
        self.lib.witness.argtypes=[F.I]*3+[F.D]*2+[F.F8]*4;self.lib.witness.restype=None
    def bank(self,n,off):
        x=self.g.bank(n,self.base+off,20,self.k)
        return np.ascontiguousarray(x[:,:,0]),np.ascontiguousarray(x[:,:,1])
    def flag(self,ids,rs,table,mode):return F.flag(table,ids,rs,self.proxy[ids],self.g.nrows,mode)
    def refit(self):
        ids,rs=self.bank(48000,1);tables={}
        for r in ('fresh','rank'):
            tables[r],_ =F.fit_table(ids,rs,self.proxy,self.w,self.g.nrows,r)
        mass={r:[] for r in tables}
        for ids,rs in F.sim_blocks(self.g,100000,self.base+2,20,self.k):
            for r in tables:mass[r].append(self.flag(ids,rs,tables[r],r).mean(axis=1))
        sizes={}
        for r in tables:
            size=F.interval(np.concatenate(mass[r]),1,delta=.0005)
            scale=1. if size['interval'][1]<=.05 else .04985/size['interval'][1]
            tables[r]*=scale;sizes[r]={'scale':scale,**size}
        np.savez_compressed(DIR/'results/refit.npz',**tables)
        dump('refit_sizes.json',sizes)
    def train(self):
        self.refit()
        self.risk=1-F.pooled_outcomes(self.g)[0]/100
        ids,_=self.bank(60000,3)
        fresh=np.load(DIR/'results/refit.npz')['fresh']
        allids=np.arange(self.nd).reshape(-1,1)
        origin=self.flag(allids,np.zeros_like(allids),fresh,'fresh').ravel()
        p=np.bincount(ids.ravel(),minlength=self.nd)/ids.size
        keep=np.flatnonzero(p);scale=np.sqrt(p[keep]);q=p[keep]
        def fit(lam):
            temp=.0003;reg=.0006
            def fn(v):
                a=origin.copy(); a[keep]=v/scale; grad=np.zeros(self.nd)
                value=self.lib.grad(len(ids),20,self.nd,4,self.k,ids,self.risk,self.w,a,temp,.2,grad)
                d=a[keep]-origin[keep]
                return value+lam*(q@a[keep])+.5*reg*(q@(d*d)), (grad[keep]+lam*q+reg*q*d)/scale
            res=minimize(fn,origin[keep]*scale,jac=True,method='L-BFGS-B',bounds=list(zip(np.zeros(len(q)),scale)),options={'maxiter':75,'ftol':5e-11,'gtol':4e-6,'maxls':18})
            final=origin.copy();final[keep]=np.clip(res.x/scale,0,1)
            return final
        candidates=[('development',origin,.0004)]
        for lam in [.035,.05,.065,.08,.095,.11,.125]:
            candidates.append((str(lam),fit(lam),.00030))
        ids,_=self.bank(60000,4)
        risk=self.risk[ids];w=self.w[ids];p=np.bincount(ids.ravel(),minlength=self.nd)/ids.size
        grid=np.linspace(.01,.145,136); win=(-1.,);rows=[]
        for label,tab,temp in candidates:
            c=np.zeros_like(risk);self.lib.witness(len(ids),20,self.k,temp,.2,risk,w,tab[ids],c)
            h=np.bincount(ids.ravel(),c.ravel(),minlength=self.nd)/len(ids)
            du=np.minimum(h[:,None],grid*p[:,None]).sum(0)-.05*grid
            k=int(du.argmax());val=float(du[k]);rows.append([label,val,float(grid[k]),temp])
            if win[0]<val:win=(val,label,tab,temp,float(grid[k]))
        val,label,tab,temp,lam=win
        np.save(DIR/'results/witness.npy',tab)
        dump('seal.json',{'selected':[label,val,lam,temp],'comparisons':rows,'inputs':frozen_deps(),'witness':digest(DIR/'results/witness.npy'),'refit':digest(DIR/'results/refit.npz')})
        print('Sealed:',label,val,lam,flush=True)
    def test(self):
        s=json.loads((DIR/'results/seal.json').read_text())
        assert s['inputs']==frozen_deps() and s['witness']==digest(DIR/'results/witness.npy') and s['refit']==digest(DIR/'results/refit.npz')
        _,_,lam,temp=s['selected'];witness=np.load(DIR/'results/witness.npy')
        self.risk=1-F.pooled_outcomes(self.g)[0]/100
        allsizes={};fnew=np.load(DIR/'results/refit.npz')
        cols=['frozen_fresh','frozen_rank','refit_fresh','refit_rank']
        est=np.zeros((1000000,11));P=np.zeros(self.nd);H=np.zeros(self.nd);off=0
        for ids0,ranks in F.sim_blocks(self.g,len(est),self.base+5,20,self.k,1000):
            ids=np.ascontiguousarray(ids0);risk=self.risk[ids];w=self.w[ids];z=np.zeros_like(risk);N=len(ids)
            b=est[off:off+N];fs=[]
            for prefix,tables in [('frozen',self.raw),('refit',fnew)]:
                for r in ('fresh','rank'):
                    flag=self.flag(ids,ranks,tables[r],r)*(self.orig[r]['size_scale'] if prefix=='frozen' else 1.)
                    fs.append(flag)
            for j in [0,2,4]:
                tmp=np.zeros((N,2))
                self.lib.outcomes(N,20,self.k,risk,w,fs[j] if j<4 else z,fs[j+1] if j<4 else z,tmp)
                if j<4:b[:,j:j+2]=tmp
                else:b[:,4]=tmp[:,0]
            for j,flag in enumerate(fs):b[:,5+j]=flag.mean(1)
            self.lib.witness(N,20,self.k,temp,.2,risk,w,witness[ids],z)
            P+=np.bincount(ids.ravel(),minlength=self.nd)/20;H+=np.bincount(ids.ravel(),z.ravel(),minlength=self.nd)
            b[:,9]=np.minimum(z,lam/20).sum(1);b[:,10]=np.maximum(z,lam/20).sum(1);off+=N
        assert abs(P.sum()/off-1)<1e-8
        lo,hi=est[:,9:].T
        def varup(t):return np.maximum((lo-t)**2,(hi-t)**2).sum()/(off-1)
        m=minimize_scalar(varup,bounds=(lo.min(),hi.max()+1e-14),method='bounded').x
        L=float(np.minimum(H/off,lam*P/off).sum()-.05*lam)
        rad=F.radius(varup(m),off,.2+lam,.0005)
        res={'n':off,'fresh_optimum_lower':100*(L-rad),'dual_raw':100*L,'dual_radius':100*rad,'arms':{}}
        for j,label in enumerate(cols+['none']):
            a=100*est[:,j];loss=F.interval(a,100,.0005)
            arm={'loss':loss}
            if j<4:arm['honest_size']=F.interval(est[:,5+j],1,.0005)
            res['arms'][label]=arm
        for r in ['frozen_rank','refit_rank']:
            arm=res['arms'][r];upper=arm['loss']['interval'][1]; L0=res['arms']['none']['loss']
            arm['minimum_gain_points']=res['fresh_optimum_lower']-upper
            arm['minimum_fraction_of_total_saving']=(res['fresh_optimum_lower']-upper)/(L0['interval'][1]-arm['loss']['interval'][0])
        dump('precision.json',res);print(json.dumps(res),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','evaluate']);p.add_argument('--threads',type=int,default=3);a=p.parse_args();t=Study(a.threads)
    if a.phase=='fit':t.train()
    else:t.test()
