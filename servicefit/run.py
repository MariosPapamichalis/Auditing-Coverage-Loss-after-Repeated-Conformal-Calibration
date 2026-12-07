"""Compare development-fitted availability-aware auditors with the frozen fresh controls."""
import json,sys,hashlib,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PANEL=Path(os.environ.get('FIVE_PANEL',str(HERE.parent/'multi')))
sys.path.insert(0,str(PANEL))
from panel import FeatureGame,TAGS,settings,audit
from priced import PricedGame
from types import SimpleNamespace

PRICES=(.0125,.025,.0375,.05,.065,.08)
MODES=('fresh','new')
def save(p,data): p.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
def tables(tag):
    a=settings(tag)
    fr=json.loads((a.out/'freeze.json').read_text())
    return ({k:np.array(v) for k,v in fr['pars'].items()},np.load(a.out/'tables.npz')['fresh'])
def decisions(g,ids,ranks,pars,tab,mode):
    r=g.risk[ids]
    diff=r-r[:,:1]
    cost=g.cost[ids]
    f=np.clip(g.flags(ids,ranks,pars,tab,'fresh' if mode=='fresh' else 'rank'),0.,1.)
    z=np.where(cost<=cost[:,:1],(1-f)*diff,-np.inf)
    m=z.max(1)
    ties=z>=m[:,None]-1e-12
    idx=np.argmin(np.where(ties,f,np.inf),axis=1) if mode=='fresh' else np.argmax(np.where(ties,f,-np.inf),axis=1)
    ii=np.arange(len(ids));ff=f[ii,idx];art=ids[ii,idx]
    width=g.metrics.get('width',g.cost)
    return np.column_stack((m,ff,f.mean(1),(1-ff)*(1-g.risk[art]),(1-ff)*width[art]))
def dev(tag):
    a=settings(tag);seed=72944200+100*TAGS.index(tag)
    out=HERE/tag;out.mkdir(exist_ok=True)
    d=SimpleNamespace(**vars(a));d.data=PANEL/'devgames'/(tag+'.npz')
    g=PricedGame(d)
    ids,ranks=g.bank(18000,seed+1)
    pars=g.pars(ids,ranks); scale=max(.005,float(np.std(g.risk[ids])))
    candidates=[]
    for price in PRICES:
        tab=g.priced_fit(ids,ranks,pars,'rank',scale,price)
        m=g.flags(ids,ranks,pars,tab,'rank').mean()
        tab*=min(1.,.05/max(.05,m));candidates.append(tab)
    refpars,ref=tables(tag)
    accum=np.zeros((len(candidates)+1,5))
    for ids,ranks in g.blocks(40000,seed+2):
        accum[0]+=decisions(g,ids,ranks,refpars,ref,'fresh').sum(0)
        for j,v in enumerate(candidates,1):accum[j]+=decisions(g,ids,ranks,pars,v,'new').sum(0)
    accum/=40000
    possible=[j for j in range(len(PRICES)) if accum[j+1,1]-accum[0,1]<=-.02]
    ix=min(possible,key=lambda j:accum[1+j,0]) if possible else min(range(len(PRICES)),key=lambda j:accum[j+1,1])
    selected=candidates[ix].copy()
    target=FeatureGame(a);honest=[]
    for ids,ranks in target.blocks(80000,seed+3):
        honest.append(target.flags(ids,ranks,pars,selected,'rank').mean(1))
    m=audit.interval(np.concatenate(honest),1,.0005)
    factor=min(1.,.05/max(.05,m['hi'])); selected*=factor
    np.save(out/'selected.npy',selected)
    manifest=dict(tag=tag,selected_price=PRICES[ix],prices=PRICES,dev_results=accum.tolist(),pars=audit.floatpars(pars),honest_size=m,shrink=factor,seed=seed,table=audit.digest(out/'selected.npy'),fresh=audit.digest(a.out/'tables.npz'),protocol=audit.digest(HERE/'PROTOCOL.md'),source={k:audit.digest(HERE/k) for k in ['run.py','priced.py']})
    save(out/'seal.json',manifest)
    print(tag,'sealed',PRICES[ix],flush=True)
def evaluate(tag):
    a=settings(tag);seed=72944200+100*TAGS.index(tag);out=HERE/tag
    d=json.loads((out/'seal.json').read_text())
    assert d['protocol']==audit.digest(HERE/'PROTOCOL.md') and d['table']==audit.digest(out/'selected.npy') and d['fresh']==audit.digest(a.out/'tables.npz') and all(d['source'][k]==audit.digest(HERE/k) for k in d['source'])
    pars={k:np.array(v) for k,v in d['pars'].items()}
    refpars,ref=tables(tag);new=np.load(out/'selected.npy')
    g=FeatureGame(a);res=[[],[]]
    for ids,ranks in g.blocks(400000,seed+4):
        res[0].append(decisions(g,ids,ranks,refpars,ref,'fresh'))
        res[1].append(decisions(g,ids,ranks,pars,new,'new'))
    old,new=map(np.concatenate,res)
    ib=lambda x,span:audit.interval(x,span,.001)
    collect=lambda X:dict(loss_points=100*X[:,0].mean(),withheld_pct=100*X[:,1].mean(),honest_size=ib(X[:,2],1),delivered_coverage_pct=100*X[:,3].mean()/(1-X[:,1].mean()),delivered_width=X[:,4].mean()/(1-X[:,1].mean()))
    gain=ib(old[:,0]-new[:,0],2);extra=ib(new[:,1]-old[:,1],2)
    result=dict(tag=tag,lambda_selected=d['selected_price'],fresh=collect(old),new=collect(new),incremental_gain=gain,extra_withholding=extra)
    size=max(result['fresh']['honest_size']['hi'],result['new']['honest_size']['hi'])<=.05
    result['meets_service_margin']=bool(size and gain['lo']>.001 and extra['hi']<=.01)
    result['meets_exact_parity']=bool(size and gain['lo']>.001 and extra['hi']<=0)
    save(out/'evaluation.json',result);print(tag,'result',gain['lo']*100,extra['hi']*100,result['meets_service_margin'],flush=True)
if __name__=='__main__':
    stage,tag=sys.argv[1:];(dev if stage=='train' else evaluate)(tag)
