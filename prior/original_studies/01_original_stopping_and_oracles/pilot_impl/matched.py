"""Descriptive, empirical 90% frontiers and paired first-order crossed bootstrap."""
import argparse
import json
import numpy as np
from run_pilot import (OUT, load_pool, partition, local_samples, build_curves, LEVELS,
                       DEV_GROUPS, EVAL_GROUPS, TARGET, Rules, Outcome, dump)

def per_image_mix(pool, rows, scores, thresholds):
    width=np.zeros(len(rows));cov=np.zeros(len(rows))
    for j in np.unique(scores):
        cond=scores==j
        ts,ns=np.unique(thresholds[cond],return_counts=True)
        if len(ts)<12:
            for t,n in zip(ts,ns):
                width+=n*pool.counts(rows,j,t);cov+=n*pool.hits(rows,j,t)
            continue
        suffix=np.r_[np.cumsum(ns[::-1])[::-1],0]
        cov+=suffix[np.searchsorted(ts,pool.true_scores[rows,j])]
        for st in range(0,len(rows),192):
            sub=rows[st:st+192]
            r=int(np.max(pool.counts(sub,j,float(ts[-1]))))
            if r:
                sc=pool.by_rank(sub,j,r).astype(np.float64)
                width[st:st+len(sub)]+=np.sum(suffix[np.searchsorted(ts,sc)],axis=1)
    return np.column_stack([width/len(scores),cov/len(scores)])

def pair_cross(covs,levels,anchor):
    crossings=np.flatnonzero((covs[:-1]<=TARGET)&(covs[1:]>=TARGET)&(covs[1:]>covs[:-1]))
    if not len(crossings):
        return None
    i=crossings[np.argmin(abs((levels[crossings]+levels[crossings+1])/2-anchor))]
    return int(i),float((TARGET-covs[i])/(covs[i+1]-covs[i]))

def margin_points(pool,rows,local,out,rule,curves,levels,anchor):
    cv=np.asarray(curves['cov']);sz=np.asarray(curves['size']);ag=np.asarray(curves['agreement'])
    # Keep complete crossings in a ±2 pp band and a few points on each side for the bootstrap.
    loc=pair_cross(cv,levels,anchor)
    idx=set(np.arange(0,len(cv),4))
    idx.update(np.where(abs(cv-.9)<.019)[0].tolist())
    idx.update([len(cv)-1])
    if loc: idx.update([loc[0],loc[0]+1])
    idx=np.array(sorted(idx));g=[];im=[]
    for i in idx:
        sub=Rules(rule.j[:,i],rule.t[:,i])
        c,s=out.evaluate(sub)
        gs=np.column_stack([s,c]).reshape(local['groups'],-1,2).mean(1)
        ims=per_image_mix(pool,rows,sub.j,sub.t)
        assert np.allclose(gs.mean(0),ims.mean(0),atol=1e-4)
        g.append(gs);im.append(ims)
    return dict(level=levels[idx],point=np.stack([sz[idx],cv[idx]],axis=1),ag=ag[idx],
                g=np.stack(g),im=np.stack(im),anchor=anchor)

def estimate(curve,mean):
    loc=pair_cross(mean[:,1],curve['level'],curve['anchor'])
    if loc is None: return np.nan,np.nan,-1,-1
    i,f=loc
    return (1-f)*mean[i,0]+f*mean[i+1,0],(1-f)*curve['ag'][i]+f*curve['ag'][i+1],i,f

def bootstrap(allcur,seed=9001,reps=1200):
    rng=np.random.default_rng(seed)
    first=next(iter(allcur.values()))
    ng=first['g'].shape[1]; ni=first['im'].shape[1]
    names=list(allcur)
    boots={key:[] for key in names}
    for block in range(0,reps,40):
        n=min(40,reps-block)
        gw=rng.multinomial(ng,np.full(ng,1/ng),size=n)/ng-1/ng
        iw=rng.multinomial(ni,np.full(ni,1/ni),size=n)/ni-1/ni
        for name,curve in allcur.items():
            g=curve['g'];im=curve['im']
            gt=gw@g.transpose(1,0,2).reshape(ng,-1)
            it=iw@im.transpose(1,0,2).reshape(ni,-1)
            pert=(gt+it).reshape(n,-1,2)+curve['point']
            boots[name].extend([estimate(curve,x)[0] for x in pert])
    return {key:np.asarray(v) for key,v in boots.items()}

def run(dataset):
    pool=load_pool(dataset);parts=partition(len(pool.true_scores),dataset);ref=pool.widths(parts['features'])
    local=local_samples(pool,parts,'eval',dataset);rows=parts['eval_out'];out=Outcome(pool,rows)
    locks=json.loads((OUT/f'{dataset}_locked.json').read_text())
    for menu in ('near','diverse'):
        print(dataset,menu,flush=True)
        curves=build_curves(pool,ref,local,menu)
        summaries=json.loads((OUT/f'{dataset}_eval_{menu}_curves.json').read_text())['results']
        sol={}
        for method in ('replicable','raised'):
            lock=locks[menu][method]
            sol[method]=margin_points(pool,rows,local,out,curves[lock['key']],summaries[lock['key']],LEVELS,lock['level'])
        mp=np.load(OUT/f'{dataset}_{menu}_modsel.npz')
        le=np.arange(88,93)
        gs=np.stack([mp[f'g{x}'] for x in le]);ims=np.stack([mp[f'i{x}'] for x in le])
        sol['modsel']=dict(level=le/100,point=gs.mean(1),ag=np.full(len(le),np.nan),g=gs,im=ims,anchor=.90)
        boots=bootstrap(sol)
        point={}
        for k,v in sol.items():
            w,a,i,f=estimate(v,v['point'])
            if i<0: raise RuntimeError('No .90 crossing')
            point[k]={'size':w,'agreement':a if np.isfinite(a) else None,'rank_levels':v['level'][i:i+2],'fraction_upper':f}
        paired={}
        for k in ['raised','modsel']:
            delta=boots['replicable']-boots[k];sel=np.isfinite(delta)
            paired[k]=dict(delta=point['replicable']['size']-point[k]['size'],ci=np.quantile(delta[sel],[.025,.975]),usable_bootstraps=int(sel.sum()),total=len(delta))
        dump(OUT/f'{dataset}_{menu}_matched.json',dict(table=point,paired=paired))
        print(point,paired,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');run(p.parse_args().dataset)
