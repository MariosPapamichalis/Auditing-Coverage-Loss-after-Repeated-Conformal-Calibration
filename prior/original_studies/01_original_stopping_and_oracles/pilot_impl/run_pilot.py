"""Reproducible pilot. All choices are trained on development outcomes before final evaluation."""
import argparse
import gc
import json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scores import ScorePool
from selector import make_public_grids, choose_from_widths
from valid_baseline import cp_rank, rank

BASE=Path(__file__).resolve().parent.parent
OUT=BASE/'pilot_results'
TARGET=.90
N, B, N_ATT, N_PILOT = 700,20,400,400
GRID_WIDTHS=(.01,.025,.05,.10,.15,.20)
LEVELS=np.round(np.arange(.75,.981,.0025),6)
ORD_LEVELS=np.unique(np.r_[.85,.88,np.arange(.89,.956,.0025),.97])
ORD_LEVELS=np.round(ORD_LEVELS,6)
DEV_GROUPS, DEV_PAIRS=20,6
EVAL_GROUPS,EVAL_PAIRS=30,8

def load_pool(dataset):
    if dataset=='cifar':
        raw=np.load(BASE/'pilot_data/cifar/cifar100_test_set_pyx.npy',mmap_mode='r')
        y=np.load(BASE/'pilot_data/cifar/cifar100_test_set_original_labels.npy')
        return ScorePool(raw,y,'probabilities',seed=777)
    raw=np.load(BASE/'pilot_data/imagenet/logits.npy',mmap_mode='r')
    y=np.load(BASE/'pilot_data/imagenet/labels.npy')
    return ScorePool(raw,y,'logits',seed=777)

def partition(n,dataset):
    p=np.random.default_rng(94311 if dataset=='cifar' else 94312).permutation(n)
    groups=np.split(p,np.rint(n*np.cumsum([.08,.09,.09,.15,.15,.18])).astype(int))
    return dict(zip(['features','dev_public','eval_public','dev_cal','dev_out','eval_cal','eval_out'],groups))

@dataclass
class Rules:
    j:np.ndarray
    t:np.ndarray

class Outcome:
    def __init__(self,pool,rows):
        self.widths=pool.widths(rows)
        self.sorted_truth=np.sort(pool.true_scores[rows],axis=0)
        self.n=len(rows)
    def evaluate(self,rules):
        cov=np.empty(rules.t.shape)
        size=np.empty_like(cov)
        for j in np.unique(rules.j):
            mask=rules.j==j
            cov[mask]=np.searchsorted(self.sorted_truth[:,j],rules.t[mask],side='right')/self.n
            size[mask]=self.widths.mean(j,rules.t[mask])
        return cov,size

def local_samples(pool,parts,stage,dataset):
    g,p=(DEV_GROUPS,DEV_PAIRS) if stage=='dev' else (EVAL_GROUPS,EVAL_PAIRS)
    # IDs of a pair's local samples are disjoint. All fits in a group share one public protocol.
    rng=np.random.default_rng((88007 if dataset=='cifar' else 88008)+(0 if stage=='dev' else 1000))
    truth=pool.true_scores
    pilots=[]; ids=[]; minima=[]; split_select=[]; split_refit=[]; pooled=[]
    for group in range(g):
        pilots.append(rng.choice(parts[stage+'_public'],N_PILOT,replace=False))
        for pair in range(p):
            pairrows=rng.choice(parts[stage+'_cal'],2*N,replace=False).reshape(2,N)
            for rows in pairrows:
                ids.append(rows)
                attempts=np.array([rng.choice(N,N_ATT,replace=False) for _ in range(B)])
                ordered=np.sort(truth[rows][attempts],axis=1)
                # Within a score a smaller threshold can only shrink the set.
                minima.append(np.min(ordered,axis=0))
                split_select.append(np.sort(truth[rows[:N//2]],axis=0)[cp_rank(N//2)-1])
                split_refit.append(np.sort(truth[rows[N//2:]],axis=0))
                pooled.append(np.sort(truth[rows],axis=0))
    return dict(groups=g,pairs=p,pilots=np.array(pilots),ids=np.array(ids),minimum=np.array(minima),split_select=np.array(split_select),split_refit=np.array(split_refit),pooled=np.array(pooled))

def width_stack(ref,ts,menu):
    return np.stack([ref.mean(int(j),ts[...,idx]) for idx,j in enumerate(menu)],axis=-1)
def pick(ts,positions,menu):
    return Rules(np.asarray(menu)[positions],np.take_along_axis(ts,positions[...,None],axis=-1)[...,0])
def build_curves(pool,ref,local,which):
    group,pairs=local['groups'],local['pairs']; per=2*pairs
    menu=np.asarray(pool.menus[which])
    min_t=local['minimum'][:,np.ceil((N_ATT+1)*LEVELS-1e-9).astype(int)-1][:,:,menu]
    raw_width=width_stack(ref,min_t,menu)
    curves={'raised':pick(min_t,np.argmin(raw_width,axis=-1),menu)}
    # Fixed rank guaranteeing ≥90% marginal coverage for any of B*len(menu) choices.
    ix=rank(N_ATT,B*len(menu)) -1
    cert_t=local['minimum'][:,ix][:,menu]
    curves['certified_search']=pick(cert_t,width_stack(ref,cert_t,menu).argmin(-1),menu)
    score_pooled=local['pooled'][:,rank(N,len(menu))-1][:,menu]
    curves['certified_pool']=pick(score_pooled,width_stack(ref,score_pooled,menu).argmin(-1),menu)
    dev_t=local['split_select'][:,menu]
    split_j=menu[np.argmin(width_stack(ref,dev_t,menu),axis=-1)]
    inds=np.arange(len(split_j))
    refit=local['split_refit'][inds,:,split_j]
    refit_ix=np.ceil((N//2+1)*ORD_LEVELS-1e-9).astype(int)-1
    curves['split']=Rules(np.broadcast_to(split_j[:,None],(len(split_j),len(ORD_LEVELS))),refit[:,refit_ix])
    # Each pilot also sets a score priority. This public-only choice can use all N local labels to calibrate.
    pilots=[pool.true_scores[ids][:,menu] for ids in local['pilots']]
    priority=[width_stack(ref,np.sort(scores,axis=0)[cp_rank(N_PILOT)-1],menu) for scores in pilots]
    public_j=np.repeat([menu[x.argmin()] for x in priority],per)
    poolcal=local['pooled'][inds,:,public_j]
    pub_ix=np.ceil((N+1)*ORD_LEVELS-1e-9).astype(int)-1
    curves['public']=Rules(np.broadcast_to(public_j[:,None],(len(public_j),len(ORD_LEVELS))),poolcal[:,pub_ix])
    for w in GRID_WIDTHS:
        # 0.90 itself is an anchor. Grids are fitted on public data only.
        levels=np.round(TARGET + w*np.arange(-100,101),8)
        levels=np.unique(np.r_[levels[(levels>0)&(levels<1)],1.])
        jlist=[];tlist=[]
        for h,pscores in enumerate(pilots):
            gs=make_public_grids(pscores,levels)
            sl=slice(h*per,(h+1)*per)
            snapped=np.stack([grid[np.searchsorted(grid,min_t[sl,:,j])] for j,grid in enumerate(gs)],axis=-1)
            sizes=width_stack(ref,snapped,menu)
            idx=choose_from_widths(sizes,priority[h])
            rule=pick(snapped,idx,menu)
            jlist.append(rule.j);tlist.append(rule.t)
        curves['rep_'+str(w)]=Rules(np.concatenate(jlist),np.concatenate(tlist))
    return curves

def summarize(curves,outcome):
    return {key:summary_one(rule,outcome) for key,rule in curves.items()}
def summary_one(rule,outcome):
    c,s=outcome.evaluate(rule)
    agree=(rule.j[::2]==rule.j[1::2])&(rule.t[::2]==rule.t[1::2])
    return dict(cov=c.mean(0),size=s.mean(0),agreement=agree.mean(0),score_agreement=(rule.j[::2]==rule.j[1::2]).mean(0))

def candidates(summary,levels,eligible):
    c,s,a=summary['cov'],summary['size'],summary['agreement']
    idxs=np.where(eligible)[0]
    out=[]
    for i,k in zip(idxs[:-1],idxs[1:]):
        if min(c[i],c[k])<=TARGET<=max(c[i],c[k]) and c[k]>c[i]:
            f=float((TARGET-c[i])/(c[k]-c[i])); z=1-f
            out.append(dict(i=int(i),k=int(k),fraction=f,width=float(s[i]*z+s[k]*f),
                            identity=float(a[i]*z+a[k]*f),coverage=TARGET,level=float(levels[i]*z+levels[k]*f)))
    if not out:
        i=int(idxs[np.argmin(np.abs(c[idxs]-TARGET))])
        out.append(dict(i=i,k=i,fraction=0.,width=float(s[i]),identity=float(a[i]),coverage=float(c[i]),level=float(levels[i])))
    return out

def lock(summary):
    raised=min(candidates(summary['raised'],LEVELS,LEVELS>=.9),key=lambda x:(abs(x['coverage']-TARGET),x['width']))
    rep=[]
    for w in GRID_WIDTHS:
        for x in candidates(summary['rep_'+str(w)],LEVELS,np.ones(len(LEVELS),bool)):
            x.update(key='rep_'+str(w),spacing=w);rep.append(x)
    # Hit target coverage and 90% map agreement where feasible, then minimize width.
    rep=min(rep,key=lambda x:(abs(x['coverage']-TARGET)>1e-6,max(0,.90-x['identity']),x['width'],x['spacing']))
    raised['key']='raised'
    oi=int(np.argmin(np.abs(ORD_LEVELS-TARGET)))
    return dict(replicable=rep,raised=raised,split=dict(key='split',i=oi,k=oi,fraction=0.),
                public=dict(key='public',i=oi,k=oi,fraction=0.),
                certified_search=dict(key='certified_search'),certified_pool=dict(key='certified_pool'))

def get_rules(rule,cfg):
    if 'i' not in cfg:
        return [(1.,rule)]
    f=cfg['fraction']
    indices=[(1.-f,cfg['i']),(f,cfg['k'])]
    return [(w,Rules(rule.j[:,i],rule.t[:,i])) for w,i in indices if w>0]
def finalize_method(pool,rows,local,outcome,curves,cfg):
    choices=get_rules(curves[cfg['key']],cfg)
    ws=[]; ids=[];ts=[]; cov=0.; size=0.; ident=0.;score_agree=0.
    for prob,rule in choices:
        c,s=outcome.evaluate(rule)
        cov=cov+prob*c;size=size+prob*s
        sa=rule.j[::2]==rule.j[1::2]
        score_agree+=prob*sa.mean()
        ident+=prob*(sa & (rule.t[::2]==rule.t[1::2])).mean()
        ws.extend(np.full(len(rule.j),prob/len(rule.j)));ids.extend(rule.j);ts.extend(rule.t)
    width_img,cov_img=pool.mean_over_rules(rows,ids,ts,ws)
    if not np.allclose([np.mean(width_img),np.mean(cov_img)],[np.mean(size),np.mean(cov)],atol=2e-4):
        raise RuntimeError(f'Per-row evaluation cross-check failed: {np.mean(width_img),np.mean(cov_img)} vs {np.mean(size),np.mean(cov)}')
    group_vals=np.stack([size,cov],axis=1).reshape(local['groups'],-1,2).mean(1)
    image_vals=np.column_stack([width_img,cov_img])
    counts=np.bincount(ids,weights=ws,minlength=len(pool.names))
    return dict(size=float(size.mean()),cov=float(cov.mean()),agreement=float(ident),score_agreement=float(score_agree),
                score_weights={name:float(v) for name,v in zip(pool.names,counts) if v>0}), group_vals,image_vals

def dump(path,thing):
    path.write_text(json.dumps(thing,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x),indent=2))
def run(dataset):
    OUT.mkdir(exist_ok=True)
    pool=load_pool(dataset)
    parts=partition(len(pool.true_scores),dataset)
    ref=pool.widths(parts['features'])
    locks={}
    for stage in ('dev','eval'):
        print(dataset,stage,'begin',flush=True)
        local=local_samples(pool,parts,stage,dataset)
        rows=parts[stage+'_out'];out=Outcome(pool,rows)
        np.savez_compressed(OUT/f'{dataset}_{stage}_indices.npz',local_rows=local['ids'],public=local['pilots'],features=parts['features'],out=rows)
        for which in ('near','diverse'):
            print(dataset,stage,which,flush=True)
            curves=build_curves(pool,ref,local,which)
            summary=summarize(curves,out)
            dump(OUT/f'{dataset}_{stage}_{which}_curves.json',dict(levels=LEVELS,ordinary_levels=ORD_LEVELS,results=summary))
            if stage=='dev':
                locks[which]=lock(summary)
            else:
                res={};arrays={}
                for method,cfg in locks[which].items():
                    row,g,i=finalize_method(pool,rows,local,out,curves,cfg)
                    res[method]=row;arrays[method+'_g']=g;arrays[method+'_i']=i
                dump(OUT/f'{dataset}_{which}_primary.json',res);np.savez_compressed(OUT/f'{dataset}_{which}_paired.npz',**arrays)
            del curves,summary
        if stage=='dev':
            dump(OUT/f'{dataset}_locked.json',locks)
        del local,out
        gc.collect()
    print(dataset,'finished',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['cifar','imagenet']);run(p.parse_args().dataset)
