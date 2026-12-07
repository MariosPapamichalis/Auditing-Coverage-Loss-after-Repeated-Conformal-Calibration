"""Exact on-demand implementation of the frozen count audit on declared public artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

def estimate(x, span):
    x=np.concatenate(x)
    n=len(x); alpha=.0001
    assert n==100000 and x.max()-x.min()<=span+1e-9
    v=float(x.var(ddof=1)); m=float(x.mean()); log=np.log(2/alpha)
    d=float(np.sqrt(2*v*log/n)+7*span*log/(3*(n-1)))
    return dict(mean=m,lower=m-d,upper=m+d)

def run(study):
    root=Path(__file__).resolve().parents[1]
    folder=root/study
    sys.path.insert(0,str(folder))
    from panel import FeatureGame
    bank=study=='bank'
    source=folder/('SEAL.json' if bank else 'seal.json')
    metadata=json.loads(source.read_text())
    p={k:np.array(v) for k,v in metadata['pars'].items()}
    file=folder/('fitted.npz' if bank else 'policies.npz')
    h=hashlib.sha256(file.read_bytes()).hexdigest()
    assert h==metadata['record' if bank else 'sources'][file.name]
    tables=np.load(file)
    rank=tables['rank' if bank else 'rank_service']
    fresh=tables['fresh' if bank else 'fresh_service']
    g=FeatureGame(SimpleNamespace(data=folder/'enroll.npz',N=160,n=96,k=91,B=20,threads=2,design='shared'))
    risks=np.load(folder/('scenario.npz' if bank else 'outcomes.npz'))['risk']
    repertoire=np.arange(len(risks),dtype=np.int32)
    ranks=np.arange(91,161,dtype=np.int32)
    idx,rr=np.meshgrid(repertoire,ranks,indexing='ij')
    flag_table=np.clip(g.flags(idx,rr,p,rank,'rank'),0,1)
    flo=flag_table.min(1); fhi=flag_table.max(1); q=fhi-flo
    def add(name,values,span):
        series.setdefault(name,(span,[]))[1].append(values)
    series={}
    for ids,cts in g.blocks(100000,2849001 if bank else 2849002):
        rflag=np.clip(g.flags(ids,cts,p,rank,'rank'),0,1)
        fflag=np.clip(g.flags(ids,cts,p,fresh,'fresh'),0,1)
        assert np.all(cts>=91) and np.all(cts<=160)
        assert np.allclose(rflag,flag_table[ids,cts-91],rtol=0,atol=1e-14)
        ok=g.cost[ids]<=g.cost[ids[:,:1]]
        harm=risks[ids]-risks[ids[:,:1]]
        def loss(flag):
            return np.where(ok,(1-flag)*harm+.01*flag,-np.inf)
        fresh_value=loss(fflag); rank_value=loss(rflag)
        freshmax=fresh_value.max(1);rankmax=rank_value.max(1)
        def high_at_max(a, b):
            return np.where(a>=a.max(1)[:,None]-1e-12,b,-np.inf).max(1)
        qlist=q[ids]
        add('honest_saved',1-qlist[:,0],1)
        add('searched_saved',1-high_at_max(rank_value,qlist),1)
        add('arbitrary_policy_saved',1-np.where(ok,qlist,-np.inf).max(1),1)
        add('fresh_immediate',1-high_at_max(fresh_value,fflag),1)
        for fee in (.0001,.0025):
            v=rank_value+fee*qlist
            maxv=v.max(1)
            suffix=str(round(fee*100,2))
            add('full_minus_deferred_'+suffix,(rankmax+fee)-maxv,fee)
            add('fresh_minus_deferred_'+suffix,freshmax-maxv,2+fee)
            add('deferred_immediate_'+suffix,1-high_at_max(v,rflag),1)
            add('queries_saved_at_fee_'+suffix,1-high_at_max(v,qlist),1)
    result={k:estimate(vals,span) for k,(span,vals) in series.items()}
    out=dict(benchmark=study,prices_pp=[.01,.25],tables_sha256=h,all_values_in_fraction_units=True,
             size=100000,delta=.0001,estimates=result)
    (Path(__file__).resolve().parent/(study+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(study,[(k,round(100*v['mean'],5),round(100*v['lower'],5)) for k,v in result.items()])
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('study',choices=['bank','imagenetv2']);run(ap.parse_args().study)
