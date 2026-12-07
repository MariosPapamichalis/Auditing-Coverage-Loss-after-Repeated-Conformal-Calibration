"""Coverage-rematched crossed bootstrap for the frozen exploratory selectors.

Resample group and image marginal effects together for every candidate curve.
Keep each development-selected floor and tie priority specification fixed.
When a bootstrap draw fails to bracket target coverage, its paired contrast
is undefined; report the usable fraction alongside the percentile interval.
"""
import argparse
import json
import numpy as np
from alternative_selector import curves_for
from matched import bootstrap, estimate, margin_points
from run_pilot import LEVELS, OUT, Outcome, dump, load_pool, local_samples, partition


def run(dataset):
    pool=load_pool(dataset)
    parts=partition(len(pool.true_scores),dataset)
    ref=pool.widths(parts['features'])
    local=local_samples(pool,parts,'eval',dataset)
    rows=parts['eval_out']
    out=Outcome(pool,rows)
    locks=json.loads((OUT/f'{dataset}_alternative_locked.json').read_text())
    for menu in ('near','diverse'):
        summary=json.loads((OUT/f'{dataset}_{menu}_alternative.json').read_text())
        curves=curves_for(pool,ref,local,menu)
        sol={}
        for name,skey in [('floor','locked_floor_curve'),('score_only','score_only_curve')]:
            cfg=locks[menu][name]
            sol[name]=margin_points(pool,rows,local,out,curves[cfg['key']],summary[skey],LEVELS,cfg['level'])
        ls=np.arange(88,93)
        with np.load(OUT/f'{dataset}_{menu}_modsel.npz') as m:
            gs=np.stack([m[f'g{x}'] for x in ls])
            ims=np.stack([m[f'i{x}'] for x in ls])
        sol['modsel']=dict(level=ls/100,point=gs.mean(1),ag=np.full(len(ls),np.nan),
                           g=gs,im=ims,anchor=.90)
        draws=bootstrap(sol,seed=9001,reps=1200)
        point={}
        for name,curve in sol.items():
            width,agree,idx,frac=estimate(curve,curve['point'])
            if idx < 0:
                raise RuntimeError(f'No coverage crossing for {menu} {name}')
            point[name]=dict(size=width,agreement=float(agree) if np.isfinite(agree) else None,
                             rank_levels=curve['level'][idx:idx+2],fraction_upper=frac)
        paired={}
        for method in ('floor','score_only'):
            delta=draws[method]-draws['modsel']
            ok=np.isfinite(delta)
            paired[method]=dict(delta=point[method]['size']-point['modsel']['size'],
                                ci=np.quantile(delta[ok],[.025,.975]) if ok.any() else None,
                                usable_bootstraps=int(ok.sum()),total=len(ok),
                                method_crossings=int(np.isfinite(draws[method]).sum()),
                                modsel_crossings=int(np.isfinite(draws['modsel']).sum()))
        dump(OUT/f'{dataset}_{menu}_alternative_matched.json',dict(table=point,paired_vs_modsel=paired))
        print(dataset,menu,paired,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=('cifar','imagenet'))
    run(p.parse_args().dataset)
