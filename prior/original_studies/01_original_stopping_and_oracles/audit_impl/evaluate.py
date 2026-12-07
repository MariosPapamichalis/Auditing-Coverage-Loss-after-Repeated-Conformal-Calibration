"""Read locked scores, join protected keys, and evaluate two paired audits.

Run after the prediction commitment. Reference calibration is exactly the
randomized upper-tail conformal rank. The empirical ROC crossing fits to
honest test scores and is descriptive. The bootstrap resamples two independent
banks (reference and test) and synchronizes menus inside each dataset.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from inference import HARM_LABELS, bootstrap_stratum, harm_bins, interval, wilson_count

BASE=Path(__file__).resolve().parent.parent
OUT=BASE/'audit_results'
PRIVATE=BASE/'audit_private'
METHODS=('fresh','augmented','rank_only','universal_rank','audit_hits_only','width_only')
BUDGETS=(1,5,20)
STRATA=(('cifar','near'),('cifar','diverse'),('imagenet','near'),('imagenet','diverse'))
ROWS=4000
REF_ROWS=2500


def load_stage(dataset, stage):
    scores=pd.read_csv(OUT/f'{dataset}_{stage}_pred.csv.gz')
    key=pd.read_csv(PRIVATE/f'{dataset}_{stage}_key.csv.gz')
    join=['release_id','dataset','stage','menu']
    match=scores.merge(key,on=join,validate='one_to_one')
    if len(match)!=len(scores) or len(match)!=len(key) or set(match.dataset)!={dataset} or set(match.stage)!={stage}:
        raise ValueError('incomplete or inconsistent release key')
    if match.duplicated(['bundle','B','menu']).any():
        raise ValueError('nonunique release within bundle, B and menu')
    return match


def data_arrays(reference,test,menu):
    ref=reference.query('menu == @menu').sort_values('bundle')
    assert set(ref.B)=={1} and np.array_equal(ref.bundle,np.arange(REF_ROWS))
    by_budget=[test.query('menu == @menu and B == @b').sort_values('bundle') for b in BUDGETS]
    honest=by_budget[0]
    for v in by_budget:
        assert np.array_equal(v.bundle,np.arange(ROWS)) and np.allclose(v.oneshot_coverage,honest.heldout_coverage)
    return (ref[list(METHODS)].to_numpy(),
            np.stack([v[list(METHODS)].to_numpy() for v in by_budget],axis=1),
            (honest.heldout_coverage.to_numpy(),by_budget[-1].heldout_coverage.to_numpy()))


def add_point(table,name,v,samples):
    table[name]=float(v)
    lo,hi=interval(samples)
    table[name+'_low']=float(lo)
    table[name+'_high']=float(hi)


def with_ratio(x,axis_a,axis_b):
    a=x[...,axis_a];b=x[...,axis_b]
    return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)


def abstracts(m):
    return dict(miss_probability=m[...,0],miss_and_loss_above_2pp=m[...,1],
                loss_above_2pp_given_miss=with_ratio(m,1,0),
                miss_given_loss_above_2pp=with_ratio(m,1,5),
                mean_loss_pp_given_miss=with_ratio(m,2,0),
                mean_nominal_gap_pp_given_miss=with_ratio(m,3,0),
                mean_positive_shortfall_pp_given_miss=with_ratio(m,4,0),
                loss_above_2pp=m[...,5],mean_loss_pp=m[...,6],
                mean_nominal_gap_pp=m[...,7],mean_positive_shortfall_pp=m[...,8],
                mean_honest_coverage=.90+(m[...,6]-m[...,7])/100,
                mean_searched_coverage=.90-m[...,7]/100)


def collect(name,run,tables,n):
    rs,hs,bs=tables
    for regime in ['locked','matched']:
        point=run[regime+'_rates']
        boot=run[regime+'_draws']
        for k,b in enumerate(BUDGETS):
            for j,label in list(enumerate(METHODS))+[(-1,'augmented_minus_fresh'),(-2,'augmented_minus_rank_only')]:
                r=dict(stratum=name,budget=b,operating_point=regime,method=label,test_releases=n)
                if j>=0: v,s=point[k,j],boot[:,k,j]
                else:
                    base=0 if j==-1 else 2
                    v,s=point[k,1]-point[k,base],boot[:,k,1]-boot[:,k,base]
                add_point(r,'alarm_rate',v,s)
                rs.append(r)
    pp=abstracts(run['harm_points']);dd=abstracts(run['harm_draws'])
    for j,label in [(0,'fresh'),(1,'augmented')]:
        r=dict(stratum=name,budget=20,method=label,operating_point='locked',test_releases=n)
        for metric in pp: add_point(r,metric,pp[metric][j],dd[metric][:,j])
        hs.append(r)
    r=dict(stratum=name,budget=20,method='augmented_minus_fresh',operating_point='locked',test_releases=n)
    for metric in pp:
        add_point(r,metric,pp[metric][1]-pp[metric][0],dd[metric][:,1]-dd[metric][:,0])
    hs.append(r)
    p=run['bin_points'];d=run['bin_draws']
    for k,bb in enumerate(HARM_LABELS):
        count=int(round(n*p[0,k,0]))
        r=dict(stratum=name,budget=20,bin_paired_loss_pp=bb,bundles=count,total=n,
               share=float(p[0,k,0]),operating_point='locked')
        vals=['alarm_rate','mean_paired_loss_pp','mean_nominal_gap_pp','mean_positive_shortfall_pp']
        if count:
            for l,metric in enumerate(vals,start=1):
                for j,label in [(0,'fresh'),(1,'augmented')] if l==1 else [(0,'')]:
                    col=metric+'_'+label if label else metric
                    point=p[j,k,l]/p[j,k,0]
                    draws=with_ratio(d[:,j,k,:],l,0)
                    add_point(r,col,point,draws[np.isfinite(draws)])
            gain=p[1,k,1]/p[1,k,0]-p[0,k,1]/p[0,k,0]
            gains=with_ratio(d[:,1,k,:],1,0)-with_ratio(d[:,0,k,:],1,0)
            add_point(r,'augmented_minus_fresh',gain,gains[np.isfinite(gains)])
            if 'tie_counts' in run:
                for j,label in [(0,'fresh'),(1,'augmented')]:
                    hits=int(run['tie_counts'][k,j])
                    r['coin_realized_count_'+label]=hits
                    if name!='overall':
                        lo,hi=wilson_count(hits,count)
                        r['wilson_coin_rate_low_'+label]=lo
                        r['wilson_coin_rate_high_'+label]=hi
        bs.append(r)


def run(n_boot):
    tables=([],[],[])
    results=[]
    for dataset,seed in [('cifar',101419),('imagenet',103009)]:
        reference=load_stage(dataset,'reference')
        test=load_stage(dataset,'test')
        for menu in ('near','diverse'):
            r,x,c=data_arrays(reference,test,menu)
            v=bootstrap_stratum(r,x,seed=seed,n_boot=n_boot,resample_reference=True,paired_coverages=c)
            # A shared tie draw yields binary alarms for Wilson intervals only.
            # Main estimates integrate over the tie randomization exactly.
            coins=np.random.default_rng(seed+406).random(len(x))[:,None]<v['locked_alarms'][:,-1,:2]
            bins=harm_bins(100*(c[0]-c[1]))
            v['tie_counts']=np.array([coins[bins==k].sum(0) for k in range(4)])
            collect(dataset+'_'+menu,v,tables,ROWS)
            print(dataset,menu,v['matched_rates'][-1,:2],v['locked_rates'][[0,-1],:2],flush=True)
            results.append({k:val for k,val in v.items() if k.endswith(('_draws','_rates','_points')) and k!='matched_points' or k=='tie_counts'})
    # Menus use synchronized bundle weights within dataset in every replicate.
    aggregate={k:np.mean([r[k] for r in results],axis=0) for k in results[0] if k!='tie_counts'}
    aggregate['tie_counts']=sum(r['tie_counts'] for r in results)
    collect('overall',aggregate,tables,ROWS*len(STRATA))
    for name,table in zip(['operating_points','missed_harm','harm_bins'],tables):
        pd.DataFrame(table).to_csv(OUT/f'audit_{name}.csv',index=False)
    info=dict(strata=STRATA,methods=METHODS,budgets=BUDGETS,target_false_alarm=.05,
              n_bootstrap=n_boot,interval='paired stratified whole-bundle percentile bootstrap',
              reference='2,500 one-shot bundles per stratum; independent resampling; exact randomized upper-tail rank',
              null='B=1 selects the narrowest of five score settings with a single calibration split',
              matched='held-out empirical ROC at exactly 5% false positives, ties interpolated',
              test='4,000 test bundles per dataset; same underlying bundle for both menus, all auditors and budgets',
              aggregate='unweighted mean of four strata for rates; conditional rates are pooled linear numerators divided by pooled linear denominators',
              conditional='fixed finite reservoirs and scoring models, independent conditional reference and test release bundles',
              bin_definition='100*(oneshot coverage minus 20-attempt coverage) on separate truth bank; nominal gap = 100*(.90 - 20-attempt coverage); positive shortfall truncates at zero',
              wilson='binomial Wilson intervals use binary alarms from a coupled tie coin per bundle conditional on fitted reference; pooled intervals use clustered paired resampling',
              ties='All detection, miss and harm estimates integrate the randomized tie rule. Only separately named coin/Wilson columns use simulated tie outcomes.')
    (OUT/'audit_inference_notes.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--bootstrap',type=int,default=2000)
    run(ap.parse_args().bootstrap)
