"""Finite-population, common-random-pool conformal release audit. Risks are probabilities."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
INT = ndpointer(np.int32, flags='C_CONTIGUOUS')
DOUBLE = ndpointer(np.float64, flags='C_CONTIGUOUS')
BYTE = ndpointer(np.uint8, flags='C_CONTIGUOUS')
I, U, D = ct.c_int, ct.c_uint64, ct.c_double
ALPHA = .05
FIT_TARGET = .049
N_X = 16
N_Y = 13
STEPS = 65
TEMP = .055
# Per-run confidence spending. Four primary cells together use <= 0.04.
SIZE_DELTA = .0005
UPPER_DELTA = .001
LOWER_DELTA = .002
DIAGNOSTIC_DELTA = .01
LAMBDA = np.array([0,.002,.005,.01,.02,.04,.06,.08,.1,.12,.15,.2,.25,.3,.4,.5,.75,1.])
CAP = .20

def compile_lib():
    source = [HERE/'sim.cpp', HERE/'soft.cpp']
    key = hashlib.sha256(b''.join(p.read_bytes() for p in source)).hexdigest()
    so = Path(tempfile.gettempdir())/('benchmark_audit_'+key[:20]+'.so')
    if not so.exists():
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)/'lib.so'
            subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-fPIC','-shared',*map(str,source),'-o',str(out)],check=True)
            out.replace(so)
    lib = ct.CDLL(str(so))
    lib.bank.argtypes = [I]*8 + [U,U,I,INT,DOUBLE,INT,INT]
    lib.bank.restype = None
    lib.soft_loss.argtypes = [I,I,I,INT,DOUBLE,DOUBLE,DOUBLE,BYTE,DOUBLE,D,DOUBLE]
    lib.soft_loss.restype = D
    lib.witness.argtypes = [I,I,I,D,D,DOUBLE,DOUBLE,DOUBLE,DOUBLE]
    lib.witness.restype = None
    return lib

class Game:
    def __init__(self,args):
        self.a = args
        data = np.load(args.data,allow_pickle=False)
        self.score = np.ascontiguousarray(data['scores'],dtype=np.int32)
        self.risk = np.ascontiguousarray(data['risk'],dtype=np.float64)
        self.cost = np.ascontiguousarray(data['cost'],dtype=np.float64)
        self.metrics = {s[7:]:np.asarray(data[s],dtype=float) for s in data.files if s.startswith('metric_')}
        assert self.score.ndim==2 and self.risk.ndim == 1 and len(self.risk)==len(self.cost)
        self.M,self.J = self.score.shape
        self.D = len(self.risk)
        self.family = np.full(self.D,-1,dtype=np.int32)
        for j in range(self.J):
            u = np.unique(self.score[:,j])
            assert u.min()>=0 and u.max()<self.D and np.all(self.family[u]==-1)
            assert np.isfinite(self.risk[u]).all() and np.isfinite(self.cost[u]).all()
            assert np.all((self.risk[u]>=0)&(self.risk[u]<=1))
            self.family[u] = j
        assert all(v.shape==self.risk.shape for v in self.metrics.values())
        assert 1<=args.k<=args.n<=args.N and args.B>0
        self.lib = compile_lib()
    def bank(self,n,seed,off=0):
        a=self.a
        ids=np.empty((n,a.B),np.int32); ranks=np.empty_like(ids)
        self.lib.bank(n,self.M,self.J,a.N,a.n,a.k,a.B,a.design=='shared',seed,off,a.threads,self.score,self.cost,ids,ranks)
        return ids,ranks
    def blocks(self,n,seed):
        for off in range(0,n,2000):
            yield self.bank(min(n-off,2000),seed,off)
    def coordinates(self,ids,ranks,pars,mode):
        family=self.family[ids]
        x = np.clip((self.risk[ids]-pars['xmin'][family])/pars['xstep'][family],0,N_X-1.0000001)
        if mode == 'fresh':
            y = np.zeros_like(x)
        else:
            y = np.clip((ranks-pars['ymin'][family])/pars['ystep'][family],0,N_Y-1.0000001)
        ix=x.astype(np.int32); iy=y.astype(np.int32)
        key=(family*N_X*N_Y+ix*N_Y+iy).astype(np.int32)
        return key,np.ascontiguousarray(x-ix),np.ascontiguousarray(y-iy)
    def flags(self,ids,ranks,pars,table,mode):
        q,x,y=self.coordinates(ids,ranks,pars,mode)
        return (1-x)*((1-y)*table[q]+y*table[q+1])+x*((1-y)*table[q+N_Y]+y*table[q+N_Y+1])
    def pars(self,ids,ranks):
        family=self.family[ids]; rs=self.risk[ids]
        pars={k:np.empty(self.J) for k in ('xmin','xstep','ymin','ystep')}
        for j in range(self.J):
            region=(family==j)
            for key,val,n in [('x',rs,N_X),('y',ranks,N_Y)]:
                v=val[region] if region.any() else val.ravel()
                lo,hi=np.quantile(v,[.001,.999])
                pars[key+'min'][j]=lo
                pars[key+'step'][j]=max((hi-lo)/(n-1),1 if key=='y' else 1e-7)
        return pars
    def fit(self,ids,ranks,pars,mode,scale):
        weight,cost=self.risk[ids],self.cost[ids]
        loss=np.ascontiguousarray((weight-weight[:,:1])/scale)
        good=np.ascontiguousarray(cost<=cost[:,:1],dtype=np.uint8)
        key,x,y=self.coordinates(ids,ranks,pars,mode)
        length=self.J*N_X*N_Y
        mass=np.zeros(length)
        for off,w in [(0,(1-x)*(1-y)),(1,(1-x)*y),(N_Y,x*(1-y)),(N_Y+1,x*y)]:
            mass+=np.bincount((key+off).ravel(),w.ravel(),minlength=length)/key.size
        metric=np.maximum(mass,1e-7)
        slope=mass/metric
        def project(v):
            trial=np.clip(v,0,1)
            if mass@trial <= FIT_TARGET:
                return trial
            lo,hi=0,max(1.,np.max(np.maximum(v[mass>0],0)/slope[mass>0]))
            for _ in range(35):
                mid=(lo+hi)/2
                if mass@np.clip(v-mid*slope,0,1)>FIT_TARGET: lo=mid
                else: hi=mid
            return np.clip(v-hi*slope,0,1)
        def obj(v):
            grad=np.zeros(length)
            value=self.lib.soft_loss(len(key),key.shape[1],N_Y,key,x,y,loss,good,v,TEMP,grad)
            return value,grad
        current=np.zeros(length); ypoint=current.copy(); momentum=1.; step=.05
        for it in range(STEPS):
            value,g=obj(ypoint)
            for attempt in range(25):
                nxt=project(ypoint-step*g/metric)
                delta=nxt-ypoint
                if obj(nxt)[0] <= value+g@delta+(metric@(delta**2))/(2*step)+1e-12: break
                step *= .5
            newmoment=(1+np.sqrt(1+4*momentum**2))/2
            ypoint=nxt+(momentum-1)/newmoment*(nxt-current)
            current=nxt; momentum=newmoment; step=min(1.,step*1.12)
        return current

def interval(x,span=1.,delta=DIAGNOSTIC_DELTA):
    x=np.asarray(x); n=len(x)
    avg=x.mean(); radius=eb(x.var(ddof=1),n,span,delta)
    return {'mean':float(avg),'lo':float(avg-radius),'hi':float(avg+radius),'se':float(x.std(ddof=1)/np.sqrt(n))}
def eb(variance,n,span,delta):
    z=np.log(2/delta)
    return np.sqrt(2*variance*z/n)+7*span*z/(3*(n-1))
def dump(x,path):
    path.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def floatpars(pars):
    return {k:v.tolist() for k,v in pars.items()}
def shapes(a):
    return {k:getattr(a,k) for k in ['N','n','k','B','seed','design','train','size','test','lower']}
def train(game):
    a=game.a; ids,ranks=game.bank(a.train,a.seed+1)
    pars=game.pars(ids,ranks)
    scale=max(.005,float(np.std(game.risk[ids])))
    tables={r:game.fit(ids,ranks,pars,r,scale) for r in ('fresh','rank')}
    size={r:[] for r in tables}
    for ids,ranks in game.blocks(a.size,a.seed+2):
        for r,v in tables.items():
            size[r].append(game.flags(ids,ranks,pars,v,r).mean(1))
    cal={'settings':shapes(a),'data_sha256':digest(a.data),'pars':floatpars(pars),'scale':scale,'audits':{}}
    for r in tables:
        m=interval(np.concatenate(size[r]),1,SIZE_DELTA)
        factor=min(1.,ALPHA/max(ALPHA,m['hi']))
        tables[r] *= factor
        cal['audits'][r]={'raw_honest_size':m,'scale_factor':factor}
    np.savez_compressed(a.out/'tables.npz',**tables)
    cal['tables_sha256']=digest(a.out/'tables.npz')
    dump(cal,a.out/'freeze.json')
def evaluate(game):
    a=game.a
    fr=json.loads((a.out/'freeze.json').read_text())
    assert fr['settings']==shapes(a) and fr['tables_sha256']==digest(a.out/'tables.npz') and fr['data_sha256']==digest(a.data)
    pars={k:np.array(v) for k,v in fr['pars'].items()}
    tt=np.load(a.out/'tables.npz')
    names=('honest','none','fresh','rank')
    records={r:[] for r in names}
    metrics={'risk':game.risk,'cost':game.cost,**game.metrics}
    honest_size={r:[] for r in ('fresh','rank')}
    for ids,ranks in game.blocks(a.test,a.seed+3):
        risk=game.risk[ids]; w=game.cost[ids]
        D=risk-risk[:,:1]; eligible=w<=w[:,:1]
        row=np.arange(len(ids))
        for r in names:
            f=game.flags(ids,ranks,pars,tt[r],r) if r in honest_size else np.zeros_like(D)
            idx=np.zeros(len(ids),dtype=int) if r=='honest' else np.argmax(np.where(eligible,(1-f)*D,-np.inf),axis=1)
            acceptance=1-f[row,idx]; got=ids[row,idx]
            records[r].append(np.column_stack([acceptance*D[row,idx],acceptance]+[acceptance*v[got] for v in metrics.values()]))
            if r in honest_size: honest_size[r].append(f.mean(1))
    results={}
    rows={}
    for r in names:
        x=np.concatenate(records[r]); rows[r]=x
        results[r]={'loss_per_submission':interval(x[:,0],1,UPPER_DELTA),'withhold':interval(1-x[:,1])}
        if r in honest_size: results[r]['honest_false_alarm']=interval(np.concatenate(honest_size[r]),1,SIZE_DELTA)
        for i,(name,vec) in enumerate(metrics.items(),2):
            p=x[:,1].mean()
            if p==0: continue
            mu=x[:,i].mean()/p
            # Delta-method standard error, descriptive denominator-safe limit in ordinary regimes.
            se=np.std((x[:,i]-mu*x[:,1])/p,ddof=1)/np.sqrt(len(x))
            results[r]['delivered_'+name]={'mean':float(mu),'se':float(se)}
    out={'arm':results,'fitted_fresh_minus_rank':interval(rows['fresh'][:,0]-rows['rank'][:,0],2)}
    dump(out,a.out/'evaluation.json')
    return out
def lower(game):
    a=game.a
    fr=json.loads((a.out/'freeze.json').read_text())
    pars={k:np.array(v) for k,v in fr['pars'].items()}
    fresh=np.load(a.out/'tables.npz')['fresh']
    env=np.empty((len(LAMBDA),a.lower,2))
    p=np.zeros(len(game.risk)); h=np.zeros_like(p)
    temp=max(.0001,TEMP*fr['scale'])
    off=0
    for ids,ranks in game.blocks(a.lower,a.seed+4):
        weight=game.risk[ids]; w=game.cost[ids]
        flag=game.flags(ids,ranks,pars,fresh,'fresh')
        c=np.zeros(weight.shape)
        game.lib.witness(len(ids),a.B,a.threads,temp,CAP,weight,w,flag,c)
        h+=np.bincount(ids.ravel(),c.ravel(),minlength=len(h))
        p+=np.bincount(ids.ravel(),minlength=len(h))/a.B
        for j,lam in enumerate(LAMBDA):
            tmp=env[j,off:off+len(ids)]
            tmp[:,0]=np.minimum(c,lam/a.B).sum(1)
            tmp[:,1]=np.maximum(c,lam/a.B).sum(1)
        off+=len(ids)
    assert off==a.lower and abs(p.sum()/off-1)<1e-8
    h/=off; p/=off
    bounds=[]
    for j,lam in enumerate(LAMBDA):
        lo,hi=env[j].T
        def vmax(x):
            return np.maximum((lo-x)**2,(hi-x)**2).sum()/(off-1)
        c=minimize_scalar(vmax,bounds=(float(lo.min()),float(hi.max()+1e-10)),method='bounded').x
        delta=LOWER_DELTA/(2*len(LAMBDA))
        r1=eb(vmax(c),off,CAP+lam,delta)
        r2=(CAP+lam)*np.sqrt(np.log(1/delta)/(2*off))
        est=float(np.minimum(h,lam*p).sum()-ALPHA*lam)
        bounds.append({'lambda':float(lam),'dual':est,'eb_radius':float(r1),'mcdiarmid_radius':float(r2),'lower':float(est-min(r1,r2))})
    evaluation=json.loads((a.out/'evaluation.json').read_text())
    upper=evaluation['arm']['rank']['loss_per_submission']['hi']
    best=max(0.,max(y['lower'] for y in bounds))
    ans={'every_fresh_lower':best,'fitted_rank_upper':upper,'fitted_fresh_upper':evaluation['arm']['fresh']['loss_per_submission']['hi'],'certified_gain_lower':best-upper,'witness_temp':temp,'witness_loss_cap':CAP,'grid':bounds,'independence_exact_zero_applies':a.design=='independent'}
    dump(ans,a.out/'oracle.json')
    return ans
def main():
    parser=argparse.ArgumentParser()
    for nm in ('data','out'): parser.add_argument('--'+nm,type=Path,required=True)
    parser.add_argument('--stage',choices=['fit','eval','all'],default='all')
    parser.add_argument('--design',choices=['shared','independent'],required=True)
    for key,val in dict(N=160,n=96,k=91,B=20,seed=161270,train=18000,size=30000,test=55000,lower=65000,threads=2).items():
        parser.add_argument('--'+key,type=int,default=val)
    a=parser.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    game=Game(a)
    if a.stage in ('fit','all'): train(game)
    if a.stage in ('eval','all'):
        ev=evaluate(game); cert=lower(game)
        print(json.dumps({'point_loss':{r:v['loss_per_submission']['mean'] for r,v in ev['arm'].items()},'oracle_lower':cert['every_fresh_lower'],'rank_upper':cert['fitted_rank_upper'],'certified_gain_lower':cert['certified_gain_lower']}),flush=True)
if __name__=='__main__':
    main()
