"""Equal-access fitting and prospective audit evaluation on independently collected cases."""
import argparse,json
from pathlib import Path
import numpy as np
from panel import HERE,FeatureGame,audit,cfg
from priced import PricedGame

GRID=(0,.0125,.025,.0375,.05,.065,.08)
PRICES=(0,.0025,.01,.02,.05)
DELTA=.0001
N_TEST=400000

def records(ids,flag,risks,widths,eligible,cost):
    """Extremal flag probabilities across (numerically) tied best responses."""
    diff=risks-risks[:,[0]]
    value=(1-flag)*diff+cost*flag
    value=np.where(eligible,value,-np.inf);best=value.max(1)
    ties=value>=best[:,None]-1e-12
    ixhi=np.argmax(np.where(ties,flag,-np.inf),axis=1)
    ixlo=np.argmin(np.where(ties,flag,np.inf),axis=1)
    ar=np.arange(len(ids))
    def row(ix):
        f=flag[ar,ix];r=risks[ar,ix];p=1-f
        return np.column_stack([best, p*diff[ar,ix], f, p*(1-r), p*widths[ar,ix]])
    return row(ixhi),row(ixlo)

def fit():
    dev=PricedGame(cfg('dev.npz'));en=PricedGame(cfg('enroll.npz'))
    idx,rnk=dev.bank(18000,6196701);par=dev.pars(idx,rnk);scale=max(.005,dev.risk[idx].std());policy={}
    for record in ['fresh','rank']:
        tabs=[dev.priced_fit(idx,rnk,par,record,scale,gamma) for gamma in GRID]
        for tab in tabs:
            h=dev.flags(idx,rnk,par,tab,record).mean()
            if h>.05:tab*=.05/h
        tabs.append(np.zeros_like(tabs[0]))
        accum=np.zeros((len(tabs),2))
        for ids,rr in dev.blocks(40000,6196702):
            w=dev.cost[ids];ok=w<=w[:,[0]];risk=dev.risk[ids]
            for i,tab in enumerate(tabs):
                f=dev.flags(ids,rr,par,tab,record)
                hi,_=records(ids,f,risk,w,ok,.01)
                accum[i]+=hi[:,[0,2]].sum(0)
        accum/=40000
        legal=np.flatnonzero(accum[:,1]<=.18)
        sel=int(legal[np.argmin(accum[legal,0])])
        policy[record]={'plain':tabs[0].copy(),'service':tabs[sel].copy(),'selected':(list(GRID)+['all-pass'])[sel], 'dev_val':accum.tolist()}
    metadata={'settings':{'alpha':.05,'N':160,'n':96,'B':20,'k':91,'g':1.,'v':.01,'delivery':.8},'pars':audit.floatpars(par),'records':{},'sources':{}}
    tables={}
    for record,fields in policy.items():
        summary={'selected':fields['selected'],'dev_val':fields['dev_val']}
        for key in ('plain','service'):
            table=fields[key]
            h=np.concatenate([en.flags(ids,rr,par,table,record).mean(1) for ids,rr in en.blocks(80000,6196703)])
            b=audit.interval(h,1,.00025);factor=min(1.,.05/max(.05,b['hi']))
            table*=factor
            summary[key]={'honest_raw':b,'scale':factor,'size_upper':b['hi']*factor}
            tables[record+'_'+key]=table
        metadata['records'][record]=summary
    np.savez_compressed(HERE/'policies.npz',**tables)
    for n in ['dev.npz','enroll.npz','policies.npz','PROTOCOL.md','PROTOCOL.sha256','prepare.py','priced.py','panel.py','trial.py','scores.py','engine/audit.py','engine/sim.cpp','engine/soft.cpp']:
        metadata['sources'][n]=audit.digest(HERE/n)
    audit.dump(metadata,HERE/'seal.json')

def acc(X,stats):
    stats[0]+=len(X);stats[1]+=np.asarray(X,dtype='d').sum(0);stats[2]+=np.square(X).sum(0)

def ib(n,summ,ssq,span,project=None):
    mean=summ/n;variance=max(0,(ssq-n*mean**2)/(n-1));radius=audit.eb(variance,n,span,DELTA)
    lo=mean-radius;hi=mean+radius
    if project is not None:lo=max(lo,project[0]);hi=min(hi,project[1])
    return dict(mean=float(mean),lo=float(lo),hi=float(hi),se=float(np.sqrt(variance/n)))
def report_st(s,labels,spans):
    n,sm,sq=s
    return {lab:ib(n,sm[i],sq[i],spans[i]) for i,lab in enumerate(labels)}
def stats(n):return [0,np.zeros(n),np.zeros(n)]
def evaluate(prices):
    meta=json.loads((HERE/'seal.json').read_text());assert all(audit.digest(HERE/n)==v for n,v in meta['sources'].items())
    out=np.load(HERE/'outcomes.npz');rrisk=out['risk'];ww=out['width'];g=FeatureGame(cfg('enroll.npz'));t=np.load(HERE/'policies.npz')
    par={k:np.array(v) for k,v in meta['pars'].items()};sl=['value','physical_harm','flag','delivered_cov_numerator','delivered_width_numerator'];joint=['value_gain','physical_harm_gain','extra_flags','best_extra_flags']
    keys=['plain','service'];meas={(k,c,m):stats(5) for k in keys for c in prices for m in ('fresh','rank','freshworst','rankbest','none')}
    diff={(k,c):stats(4) for k in keys for c in prices};hon={k:stats(5) for k in keys};first=stats(2)
    for ids,ranks in g.blocks(N_TEST,6196704):
        r=rrisk[ids];width=ww[ids];cost=g.cost[ids];ok=cost<=cost[:,[0]]
        acc(np.column_stack([1-r[:,0],width[:,0]]),first)
        nf=np.zeros_like(r)
        rr,_=records(ids,nf,r,width,ok,0);nod=rr
        for key in keys:
            flags={rec:np.clip(g.flags(ids,ranks,par,t[rec+'_'+key],rec),0,1) for rec in ('fresh','rank')}
            fh=flags['fresh'].mean(1);rh=flags['rank'].mean(1);acc(np.column_stack([fh,rh,fh-rh,fh+rh,fh*rh]),hon[key])
            for c in prices:
                frworst,fr=records(ids,flags['fresh'],r,width,ok,c)
                rk,rkb=records(ids,flags['rank'],r,width,ok,c)
                for m,x in [('fresh',fr),('freshworst',frworst),('rank',rk),('rankbest',rkb),('none',nod)]:acc(x,meas[key,c,m])
                acc(np.column_stack([fr[:,0]-rk[:,0],fr[:,1]-rk[:,1],rk[:,2]-fr[:,2],rkb[:,2]-frworst[:,2]]),diff[key,c])
    result={'N_test':N_TEST,'one_sided_delta':DELTA,'one_draw':report_st(first,['coverage','width'],[1,1000]),'honest':{},'trial':{}}
    for key in keys:
        h=report_st(hon[key], ['fresh','rank','fresh_minus_rank','sum','product'],[1,1,2,2,1]);result['honest'][key]={j:h[j] for j in ['fresh','rank','fresh_minus_rank']}
        result['trial'][key]={}
        for c in prices:
            arms={}
            for m in ('fresh','freshworst','rank','rankbest','none'):
                st=meas[key,c,m];frac=st[1][2]/N_TEST
                arms[m]=dict(worst_service_loss=st[1][0]/N_TEST,physical_harm=st[1][1]/N_TEST,flag=report_st(st,sl,[1,2,1,1,1000])['flag'],delivered_cov=st[1][3]/N_TEST/(1-frac),delivered_width=st[1][4]/N_TEST/(1-frac))
            pair=report_st(diff[key,c],joint,[2,4,2,2])
            status=pair['value_gain']['lo']>.0001 and max(arms['freshworst']['flag']['hi'],arms['rank']['flag']['hi'])<=.20
            result['trial'][key][f'{c*100:g}']=dict(arms=arms,paired=pair,passes_at_fixed_fee_and_rate=bool(status),ceiling_fee_points=100*pair['value_gain']['lo'],net_lower_points=100*pair['value_gain']['lo']-.01)
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('fit','test','price'));ap.add_argument('--g',type=float,help='price in percentage points per delayed submission');a=ap.parse_args()
    if a.stage=='fit':fit()
    else:
        prices=PRICES if a.stage=='test' else [a.g/100];out=evaluate(prices);audit.dump(out,HERE/('results.json' if a.stage=='test' else 'arbitrary_price.json'))
