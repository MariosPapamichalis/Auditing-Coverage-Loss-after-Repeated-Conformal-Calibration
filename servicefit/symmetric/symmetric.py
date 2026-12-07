"""Fit withholding-aware artifact-only comparators by the same rule as the rank audit."""
from pathlib import Path
import os,sys,numpy as np,json
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run
from run import TAGS,settings,audit,PANEL,FeatureGame,PricedGame,PRICES,tables,save
def decisions(g,ids,ranks,pars,tab,record,maxtie):
    r=g.risk[ids];d=r-r[:,:1];w=g.cost[ids]
    f=np.clip(g.flags(ids,ranks,pars,tab,record),0,1)
    z=np.where(w<=w[:,:1],(1-f)*d,-np.inf);m=z.max(1);ties=z>=m[:,None]-1e-12
    idx=np.argmax(np.where(ties,f,-np.inf),axis=1) if maxtie else np.argmin(np.where(ties,f,np.inf),axis=1)
    ii=np.arange(len(ids));flag=f[ii,idx];art=ids[ii,idx];width=g.metrics.get('width',g.cost)
    return np.column_stack((m,flag,f.mean(1),(1-flag)*(1-g.risk[art]),(1-flag)*width[art]))
def fit(tag):
    a=settings(tag); seed=72944200+100*TAGS.index(tag)
    out=HERE/tag;out.mkdir(exist_ok=True)
    d=SimpleNamespace(**vars(a));d.data=PANEL/'devgames'/(tag+'.npz')
    g=PricedGame(d)
    ids,ranks=g.bank(18000,seed+1);pars=g.pars(ids,ranks)
    scale=max(.005,float(np.std(g.risk[ids])));candidates=[]
    for price in PRICES:
        tab=g.priced_fit(ids,ranks,pars,'fresh',scale,price)
        m=g.flags(ids,ranks,pars,tab,'fresh').mean()
        tab*=min(1.,.05/max(.05,m));candidates.append(tab)
    refpars,ref=tables(tag);accum=np.zeros((1+len(candidates),5))
    for ids,ranks in g.blocks(40000,seed+2):
        accum[0]+=decisions(g,ids,ranks,refpars,ref,'fresh',False).sum(0)
        for j,tab in enumerate(candidates,1):accum[j]+=decisions(g,ids,ranks,pars,tab,'fresh',True).sum(0)
    accum/=40000
    possible=[j for j in range(len(PRICES)) if accum[j+1,1]-accum[0,1]<=-.02]
    ix=min(possible,key=lambda j:accum[j+1,0]) if possible else min(range(len(PRICES)),key=lambda j:accum[j+1,1])
    tab=candidates[ix].copy();g=FeatureGame(a);honest=[]
    for ids,ranks in g.blocks(80000,seed+3):honest.append(g.flags(ids,ranks,pars,tab,'fresh').mean(1))
    m=audit.interval(np.concatenate(honest),1,.0005);factor=min(1.,.05/max(.05,m['hi']));tab*=factor
    np.save(out/'selected.npy',tab);rankpath=HERE.parent/tag
    seal=dict(tag=tag,selected_price=PRICES[ix],prices=PRICES,dev_results=accum.tolist(),pars=audit.floatpars(pars),honest_size=m,shrink=factor,table=audit.digest(out/'selected.npy'),rank=audit.digest(rankpath/'selected.npy'),protocol=audit.digest(HERE/'PROTOCOL.md'),source=audit.digest(Path(__file__)))
    save(out/'seal.json',seal);print('sealed',tag,PRICES[ix],flush=True)
def test(tag):
    a=settings(tag);idx=TAGS.index(tag);out=HERE/tag;rp=HERE.parent/tag
    d=json.loads((out/'seal.json').read_text());r=json.loads((rp/'seal.json').read_text())
    assert d['source']==audit.digest(Path(__file__)) and d['protocol']==audit.digest(HERE/'PROTOCOL.md')
    assert d['rank']==audit.digest(rp/'selected.npy') and d['table']==audit.digest(out/'selected.npy')
    fp={k:np.array(v) for k,v in d['pars'].items()};pp={k:np.array(v) for k,v in r['pars'].items()};ft=np.load(out/'selected.npy');rt=np.load(rp/'selected.npy');op,ot=tables(tag)
    sets=[[],[],[]];g=FeatureGame(a)
    for ids,ranks in g.blocks(400000,81032400+100*idx+4):
        for cell,(p,t,mode,hi) in enumerate([(fp,ft,'fresh',False),(pp,rt,'rank',True),(op,ot,'fresh',False)]):sets[cell].append(decisions(g,ids,ranks,p,t,mode,hi))
    fresh,rank,old=map(np.concatenate,sets)
    ib=lambda x,span:audit.interval(x,span,.001)
    collect=lambda X:dict(loss_points=100*X[:,0].mean(),withheld_pct=100*X[:,1].mean(),honest_size=ib(X[:,2],1),delivered_coverage_pct=100*X[:,3].mean()/(1-X[:,1].mean()),delivered_width=X[:,4].mean()/(1-X[:,1].mean()))
    gain=ib(fresh[:,0]-rank[:,0],2);extra=ib(rank[:,1]-fresh[:,1],2)
    data=dict(tag=tag,fresh_price=d['selected_price'],rank_price=r['selected_price'],fresh=collect(fresh),rank=collect(rank),original_fresh=collect(old),incremental_gain=gain,extra_withholding=extra)
    good=max(data['fresh']['honest_size']['hi'],data['rank']['honest_size']['hi'])<=.05
    data['meets_service_margin']=bool(good and gain['lo']>.001 and extra['hi']<=.01)
    data['meets_exact_parity']=bool(good and gain['lo']>.001 and extra['hi']<=0)
    save(out/'evaluation.json',data);print(tag,100*gain['lo'],100*extra['hi'],data['meets_service_margin'],flush=True)
if __name__=='__main__':
    stage,tag=sys.argv[1:];(fit if stage=='train' else test)(tag)
