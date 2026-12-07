"""Post-primary independent, high-precision audit certificate. See PROTOCOL.md."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'engine'))
import audit
sys.path.insert(0,str(BASE))
from panel import FeatureGame,TAGS

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, x): path.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')

class Trial:
    def __init__(self, name,threads):
        self.name=name
        self.out=HERE/name
        self.out.mkdir(exist_ok=True)
        self.seed=58041310+100*TAGS.index(name)
        self.old=BASE/'results'/name/'shared'
        self.original=json.loads((self.old/'freeze.json').read_text())
        args=SimpleNamespace(N=160,n=96,k=91,B=20,design='shared',threads=threads,data=BASE/'games'/(name+'.npz'))
        self.threads=threads
        self.game=FeatureGame(args)
        self.pars={k:np.array(v) for k,v in self.original['pars'].items()}
        self.tables=dict(np.load(self.old/'tables.npz'))
        assert self.original['data_sha256']==digest(args.data) and self.original['tables_sha256']==digest(self.old/'tables.npz')
        source=HERE/'kernel.cpp'
        libfile=Path(tempfile.gettempdir())/('witness_saddle_'+digest(source)[:16]+'.so')
        if not libfile.exists():
            with tempfile.TemporaryDirectory() as t:
                tmp=Path(t)/'k.so'
                subprocess.run(['g++','-O3','-fopenmp','-std=c++17','-fPIC','-shared',str(source),'-o',str(tmp)],check=True)
                tmp.replace(libfile)
        self.lib=ct.CDLL(str(libfile))
        self.lib.grad.argtypes=[audit.I]*5+[audit.INT]+[audit.DOUBLE]*3+[audit.D]*2+[audit.DOUBLE]
        self.lib.grad.restype=audit.D
        self.lib.outcomes.argtypes=[audit.I]*3+[audit.DOUBLE]*5
        self.lib.outcomes.restype=None
    def full_flags(self):
        g=self.game
        allids=np.flatnonzero(g.family>=0).reshape(-1,1).astype(np.int32)
        z=np.zeros(g.D)
        z[allids.ravel()]=g.flags(allids,np.zeros_like(allids),self.pars,self.tables['fresh'],'fresh').ravel()
        return z
    def training(self):
        g=self.game
        ids,_=g.bank(40000,self.seed+1)
        p=np.bincount(ids.ravel(),minlength=g.D)/ids.size
        keep=np.flatnonzero(p>0)
        original=self.full_flags()
        sigma=np.sqrt(p[keep]); q=p[keep]; cap=.2
        def fit(lam, T):
            def loss(scaled):
                flag=original.copy(); flag[keep]=scaled/sigma
                gradient=np.zeros(g.D)
                value=self.lib.grad(len(ids),20,g.D,2,self.threads,ids,g.risk,g.cost,flag,T,cap,gradient)
                reg=.002
                d=flag[keep]-original[keep]
                penalty=lam*(q@flag[keep])+reg*.5*(q@d**2)
                grad=(gradient[keep]+lam*q+reg*q*d)/sigma
                return value+penalty,grad
            res=minimize(loss,original[keep]*sigma,jac=True,method='L-BFGS-B',bounds=list(zip(np.zeros(len(keep)),sigma)),options={'maxiter':60,'ftol':2e-10,'gtol':7e-6,'maxls':16})
            flags=original.copy(); flags[keep]=np.clip(res.x/sigma,0.,1.)
            return flags
        candidates=[('primary',original,max(.0001,.055*self.original['scale']))]
        for lam in [.115,.13,.145,.16,.175]:
            T=.00045
            candidates.append((f'full-{lam:g}',fit(lam,T),T))
        ids,_=g.bank(32000,self.seed+2)
        risk=g.risk[ids]; w=g.cost[ids]
        p=np.bincount(ids.ravel(),minlength=g.D)/ids.size
        grid=np.linspace(.095,.195,51)
        best=None; records=[]
        for label,flags,T in candidates:
            c=np.zeros_like(risk); flag=flags[ids]
            g.lib.witness(len(ids),20,self.threads,T,cap,risk,w,flag,c)
            h=np.bincount(ids.ravel(),c.ravel(),minlength=g.D)/len(ids)
            dual=np.minimum(h[:,None],p[:,None]*grid).sum(0)-.05*grid
            ix=int(np.argmax(dual)); lam=float(grid[ix]); obj=float(dual[ix]);records.append([label,T,lam,obj])
            if best is None or obj>best[0]:best=(obj,label,T,lam,flags)
        obj,label,T,lam,flags=best
        np.save(self.out/'witness.npy',flags)
        save(self.out/'seal.json',{'training_lists':40000,'selection_lists':32000,'evaluation_lists':1000000,'training_seed':self.seed+1,'selection_seed':self.seed+2,'eval_seed':self.seed+3,'witness':label,'T':T,'lambda':lam,'cap':cap,'development_objective':obj,'candidates':records,'witness_hash':digest(self.out/'witness.npy'),'original_tables_hash':self.original['tables_sha256'],'game_hash':self.original['data_sha256'],'source_hashes':{x:digest(HERE/x) for x in ['kernel.cpp','run.py','PROTOCOL.md']}})
        print(self.name,'witness sealed',label,lam,obj,flush=True)
    def test(self):
        s=json.loads((self.out/'seal.json').read_text()); g=self.game
        assert s['original_tables_hash']==self.original['tables_sha256'] and s['game_hash']==self.original['data_sha256']
        assert all(digest(HERE/x)==y for x,y in s['source_hashes'].items())
        assert digest(self.out/'witness.npy')==s['witness_hash']
        flags=np.load(self.out/'witness.npy'); cap=s['cap']; T=s['T']; lam=s['lambda']; M=s['evaluation_lists']
        assert s['eval_seed']==self.seed+3
        H=np.zeros(g.D);P=np.zeros(g.D);stats=np.zeros((M,6))
        off=0
        for ids,ranks in g.blocks(M,self.seed+3):
            R=g.risk[ids]; W=g.cost[ids]
            rf=g.flags(ids,ranks,self.pars,self.tables['rank'],'rank');ff=g.flags(ids,ranks,self.pars,self.tables['fresh'],'fresh')
            c=np.zeros_like(R)
            g.lib.witness(len(ids),20,self.threads,T,cap,R,W,flags[ids],c)
            H+=np.bincount(ids.ravel(),c.ravel(),minlength=g.D);P+=np.bincount(ids.ravel(),minlength=g.D)/20
            z=np.zeros((len(ids),2));self.lib.outcomes(len(ids),20,self.threads,R,W,rf,ff,z)
            block=stats[off:off+len(ids)];block[:,:2]=z;block[:,2]=rf.mean(1);block[:,3]=ff.mean(1)
            block[:,4]=np.minimum(c,lam/20).sum(1);block[:,5]=np.maximum(c,lam/20).sum(1);off+=len(ids)
        assert off==M and abs(P.sum()/M-1)<1e-9
        alpha=.05;delta=.001
        Lhat=np.minimum(H/M,lam*P/M).sum()-alpha*lam
        lo,hi=stats[:,4],stats[:,5]
        def varup(mu):return np.maximum((lo-mu)**2,(hi-mu)**2).sum()/(M-1)
        m=minimize_scalar(varup,bounds=(float(lo.min()),float(hi.max()+1e-12)),method='bounded').x
        rad=audit.eb(varup(m),M,cap+lam,delta)
        vals={'fresh_dual':float(Lhat),'fresh_oracle_lower':float(Lhat-rad),'fresh_dual_radius':float(rad)}
        for name,col in zip(['rank_loss','fresh_loss','rank_size','fresh_size'],stats.T[:4]):
            upper=float(col.mean()+audit.eb(col.var(ddof=1),M,1.,delta));vals[name+'_upper']=upper;vals[name+'_mean']=float(col.mean())
        vals['oracle_gain_lower']=vals['fresh_oracle_lower']-vals['rank_loss_upper']
        vals['number_of_independent_evaluation_pools']=M
        vals['pointwise_error_per_bound']=delta; vals['seeds']=[self.seed+i for i in (1,2,3)]
        save(self.out/'high_precision.json',vals)
        print(self.name,json.dumps(vals),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['dev','test']);p.add_argument('name',choices=TAGS);p.add_argument('--threads',type=int,default=3)
    a=p.parse_args(); t=Trial(a.name,a.threads)
    if a.phase=='dev':t.training()
    else:t.test()
