"""Predeclared paired comparison on UCI Bank Marketing. All internal units are probabilities."""
import sys, json, hashlib
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from priced import PricedGame
from panel import audit
D=Path(__file__).resolve().parent
BASE=26539811; PRICES=[0,.0125,.025,.0375,.05,.065,.08]; GRID=[0,.0025,.01,.02,.05]
DELTA=.0001
def game(tag):
    return PricedGame(SimpleNamespace(N=160,n=96,k=91,B=20,threads=2,design='shared',data=D/(tag+'.npz')))
def write(name,obj):(D/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def hashfile(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def pick(r,w,allowed,f,g):
    diff=r-r[:,:1]; vals=np.where(allowed,(1-f)*diff+g*f,-np.inf); m=vals.max(1)
    ties=vals>=m[:,None]-1e-12
    ix=np.argmax(np.where(ties,f,-np.inf),axis=1);ii=np.arange(len(r))
    fmax=f[ii,ix];fmin=np.min(np.where(ties,f,np.inf),axis=1)
    return dict(loss=m,fmax=fmax,fmin=fmin,coverage_mass=(1-fmax)*(1-r[ii,ix]),width_mass=(1-fmax)*w[ii,ix],harm=(1-fmax)*diff[ii,ix],chosen=ix)
def fit():
    dev=game('dev'); ids,ranks=dev.bank(18000,BASE+1);pars=dev.pars(ids,ranks)
    scale=max(.005,float(dev.risk[ids].std()))
    manifests={};selected={}
    for mode in ['fresh','rank']:
        tables=[]
        for price in PRICES:
            tab=dev.priced_fit(ids,ranks,pars,mode,scale,price)
            mass=dev.flags(ids,ranks,pars,tab,mode).mean()
            tables.append(tab*min(1,.05/max(.05,mass)))
        tables.append(np.zeros_like(tables[0]))
        vs=np.zeros((len(tables),2))
        for t,l in dev.blocks(40000,BASE+2):
            r=dev.risk[t];w=dev.cost[t];allowed=w<=w[:,:1]
            for j,tab in enumerate(tables):
                f=np.clip(dev.flags(t,l,pars,tab,mode),0,1); outcome=pick(r,w,allowed,f,.01)
                vs[j]+=np.array([outcome['loss'].sum(),outcome['fmax'].sum()])
        vs/=40000
        candidates=np.flatnonzero(vs[:,1]<=.18)
        ix=candidates[np.argmin(vs[candidates,0])] if len(candidates) else np.argmin(vs[:,1])
        selected[mode]=tables[ix].copy();selected[mode+'_plain']=tables[0].copy()
        manifests[mode]={'candidate_costs':PRICES+[None],'validation':vs.tolist(),'index':int(ix)}
    H=game('enroll');honest={name:[] for name in selected}
    for ids,ranks in H.blocks(100000,BASE+3):
        for name,tab in selected.items():
            honest[name].append(np.clip(H.flags(ids,ranks,pars,tab,name.split('_')[0]),0,1).mean(1))
    for name,tab in selected.items():
        u=audit.interval(np.concatenate(honest[name]),1,DELTA)
        fac=min(1,.05/max(.05,u['hi']));tab*=fac
        manifests[name+'_size']={'raw':u,'shrink':fac}
    np.savez(D/'fitted.npz',**selected)
    for x in ['PROTOCOL.md','MIXTURE_ADDENDUM.md','dev.npz','enroll.npz','grids.npy','fitted.npz','models.joblib','study.py','prepare.py','panel.py','priced.py','engine/audit.py','engine/sim.cpp','engine/soft.cpp']:
        manifests[x]=hashfile(x)
    write('SEAL.json',dict(pars=audit.floatpars(pars),record=manifests))
    print('Audit seal',hashfile('SEAL.json'),flush=True)
class Means:
    def __init__(self):self.a=defaultdict(lambda:np.zeros(3,dtype=float))
    def add(self,k,x):self.a[k]+=np.array([len(x),x.sum(),x@x])
    def basic(self,k):
        n,s,ss=self.a[k];v=max(0.,(ss-s*s/n)/(n-1));return float(s/n),v,int(n)
    def mean(self,k):return self.basic(k)[0]
    def ci(self,k,span):
        v,variance,n=self.basic(k);rad=audit.eb(variance,n,span,DELTA)
        return {'mean':v,'lo':float(v-rad),'hi':float(v+rad),'se':float(np.sqrt(variance/n))}
def evaluate():
    man=json.loads((D/'SEAL.json').read_text())
    for name,val in man['record'].items():
        if isinstance(val,str):assert hashfile(name)==val,name
    h=game('scenario');pars={k:np.array(v) for k,v in man['pars'].items()}
    tabs=np.load(D/'fitted.npz')
    stats=Means()
    for ids,ranks in h.blocks(450000,BASE+4):
        r=h.risk[ids];w=h.cost[ids];rw=h.metrics['width'][ids];allowed=w<=w[:,:1]
        stats.add('honest_coverage',1-r[:,0]);stats.add('honest_width',rw[:,0])
        flags={name:np.clip(h.flags(ids,ranks,pars,tab,name.split('_')[0]),0,1) for name,tab in tabs.items()}
        for name,f in flags.items():stats.add('honest_'+name,f.mean(1))
        for j,g in enumerate(GRID):
            obs={}
            for name,ff in flags.items():
                u=pick(r,rw,allowed,ff,g);obs[name]=u;prefix=f'{j}_{name}_'
                for k in ['loss','fmax','fmin','coverage_mass','width_mass','harm']:stats.add(prefix+k,u[k])
            none=pick(r,rw,allowed,np.zeros_like(r),g)
            if j==0:
                for k in ['loss','width_mass','coverage_mass']:stats.add('none_'+k,none[k])
            for suffix in ['', '_plain']:
                rank=obs['rank'+suffix];fresh=obs['fresh'+suffix]
                for k,a in [('gain',fresh['loss']-rank['loss']),('nogain',none['loss']-rank['loss']),
                            ('delaydiff',rank['fmax']-fresh['fmin'])]:
                    stats.add(f'{j}_{k}{suffix}',a)
                if j==2 and suffix=='':
                    for pi in [.1,.5,1.]:
                        pre=f'mix_{pi}_'
                        hf=flags['fresh'].mean(1);hr=flags['rank'].mean(1)
                        stats.add(pre+'gain',pi*(fresh['loss']-rank['loss'])+(1-pi)*g*(hf-hr))
                        stats.add(pre+'dfresh',1-(pi*fresh['fmax']+(1-pi)*hf))
                        stats.add(pre+'drank',1-(pi*rank['fmax']+(1-pi)*hr))
                        stats.add(pre+'norig',(none['loss']-rank['loss'])*pi-(1-pi)*g*hr)
    out={'n':450000,'delta':DELTA,'grid':{},'mixture':{},'honest':{x:stats.ci('honest_'+x,1) for x in tabs.files},'honest_coverage':stats.mean('honest_coverage'),'honest_width':stats.mean('honest_width'),'none':{k:stats.mean('none_'+k) for k in ['loss','width_mass','coverage_mass']}}
    for j,g in enumerate(GRID):
        rec={}
        for suffix in ['','_plain']:
            info={k:stats.ci(f'{j}_{k}{suffix}',2) for k in ['gain','nogain','delaydiff']}
            for mode in ['fresh','rank']:
                pre=f'{j}_{mode}{suffix}_'
                withholding=stats.ci(pre+'fmax',1)
                info[mode]=dict(service_loss=stats.mean(pre+'loss'),harm=stats.mean(pre+'harm'),withholding=withholding,
                    timely_delivery_lower=1-withholding['hi'],coverage_delivered=stats.mean(pre+'coverage_mass')/(1-withholding['mean']),
                    width_delivered=stats.mean(pre+'width_mass')/(1-withholding['mean']))
            rec[suffix or 'priced']=info
        out['grid'][str(g)]=rec
    for pi in [.1,.5,1.]:
        prefix=f'mix_{pi}_'
        out['mixture'][str(pi)]={k:stats.ci(prefix+k,1 if k.startswith('d') else 2) for k in ['gain','dfresh','drank','norig']}
    write('results.json',out)
    print(json.dumps(dict(honest=out['honest'],primary=out['grid']['0.01']['priced'],mix=out['mixture']),indent=1))
if __name__=='__main__':{'fit':fit,'test':evaluate}[sys.argv[1]]()
