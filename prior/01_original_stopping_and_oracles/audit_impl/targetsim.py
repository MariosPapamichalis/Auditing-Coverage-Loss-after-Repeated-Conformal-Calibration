"""Supplemental target-reservoir simulations; existing search-budget keys excluded from fitting."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from auditors import build,model
from inference import roc_at_fpr
from releases import BASE, Widths, load, partition, DATASETS

OUT = BASE/'audit_results'
PUBLIC = ['release_id','dataset','stage','menu','score_id','cutoff','public_width','audit_hits','verified_rank']

def seeds(dataset, stage, component):
    return np.random.default_rng(np.random.SeedSequence([662339,DATASETS.index(dataset),stage,component]))

def simulate(dataset,stage,nb,pool,parts,width_lookup):
    private=parts['eval_private']; audit_bank=parts['eval_fresh']
    local_rng,subset_rng,audit_rng=(seeds(dataset,stage,c) for c in (0,1,2))
    records=[]
    for b in range(nb):
        local=local_rng.choice(private,size=700,replace=False)
        fresh=audit_rng.choice(audit_bank,size=1000,replace=False)
        attempts=np.stack([subset_rng.choice(700,size=400,replace=False) for _ in range(20)])
        local_s=pool.true_scores[local]
        subs=np.ascontiguousarray(local_s[attempts].transpose(0,2,1))
        subs.partition(360,axis=-1)
        cut=subs[:,:,360]; sizes=width_lookup.at(cut)
        for name, candidate in pool.menus.items():
            menu=np.array(candidate)
            j=menu[np.argmin(sizes[:,menu],axis=1)]
            w=sizes[np.arange(20),j]
            for B in (1,20):
                a=int(np.argmin(w[:B])); s=int(j[a]); q=float(cut[a,s])
                h=int(np.count_nonzero(pool.true_scores[fresh,s].astype(float)<=q))
                r=int(np.count_nonzero(local_s[:,s].astype(float)<=q))
                records.append((name,b,B,s,q,float(w[a]),h,r))
    return pd.DataFrame(records,columns=['menu','bundle','B','score_id','cutoff','public_width','audit_hits','verified_rank'])

class DensityRatio:
    """Smoothed empirical likelihood on conditional width, optionally verified rank.

    Within-score mixed-training width quantiles define approximately equally
    populated cells. The smoothed counts retain the score ID's marginal evidence.
    """
    def __init__(self,frame,add_rank,bins=36):
        self.maps={}
        self.add_rank=add_rank
        self.bins=bins
        self.r_edges=np.asarray([570]+list(range(591,645,3))+[655,670],dtype=float)
        for j in np.unique(frame.score_id):
            x=frame[frame.score_id==j]
            if len(x)<40:
                continue
            edges=np.unique(np.quantile(x.public_width,np.arange(1,bins)/bins))
            k=len(edges)+1
            w=np.searchsorted(edges,x.public_width,side='right')
            y=x.B.to_numpy()==20
            c=[]
            if add_rank:
                r=np.searchsorted(self.r_edges,x.verified_rank,side='right')
                for mask in (~y,y):
                    counts=np.zeros((k,len(self.r_edges)+1))
                    np.add.at(counts,(w[mask],r[mask]),1)
                    c.append(gaussian_filter(counts,sigma=(1.15,1.10),mode='reflect')+.25)
            else:
                for mask in (~y,y):
                    counts=np.bincount(w[mask],minlength=k).astype(float)
                    c.append(gaussian_filter(counts,sigma=1.35,mode='reflect')+.75)
            self.maps[j]=edges,np.log(c[1]/c[0])
    def predict(self,x):
        result=np.zeros(len(x))
        for j,(edges,ratio) in self.maps.items():
            mask=x.score_id.to_numpy()==j
            w=np.searchsorted(edges,x.public_width.to_numpy()[mask],side='right')
            if self.add_rank:
                r=np.searchsorted(self.r_edges,x.verified_rank.to_numpy()[mask],side='right')
                result[mask]=ratio[w,r]
            else:
                result[mask]=ratio[w]
        return result

def fit_menu(train,valid,menu):
    h=train[train.B==1]
    X0=build(train,h,menu); X1=build(valid,h,menu)
    y=train.B.to_numpy()==20; alt=valid.B.to_numpy()==20
    fresh=['width','fresh_count','conditional_cutoff','conditional_width']; aug=['rank']
    val_scores=dict(X1[2]); fitted={}
    for idx, keys in [(0,fresh),(1,aug)]:
        for m in ('logistic','boost'):
            key=f'{m}_{idx}'
            estimator=model(m).fit(X0[idx],y)
            val_scores[key]=estimator.predict_proba(X1[idx])[:,1]
            fitted[key]=(m,idx,estimator);keys.append(key)
        key=f'density_ratio_{idx}'
        estimator=DensityRatio(train,idx==1)
        val_scores[key]=estimator.predict(valid)
        fitted[key]=('density',idx,estimator);keys.append(key)
    vp={k:float(roc_at_fpr(v[~alt],v[alt])) for k,v in val_scores.items()}
    f=max(fresh,key=vp.get);a=max([f]+aug,key=vp.get)
    return h,fitted,dict(fresh=f,augmented=a,validation_power=vp,train_bundles=2500,validation_bundles=1200)

def predict(frame,menu,h,fits,cfg):
    X=build(frame,h,menu)
    out=frame[['release_id','menu']].copy()
    for f in ('fresh','augmented'):
        k=cfg[f]
        if k in X[2]:
            out[f]=X[2][k]
        else:
            m,i,e=fits[k]
            out[f]=e.predict(frame) if m=='density' else e.predict_proba(X[i])[:,1]
    out['width_only']=X[2]['width']
    out['hits_only']=X[2]['fresh_count']
    return out

def run(dataset):
    pool=load(dataset);parts=partition(pool.n,dataset)
    look=Widths(pool,parts['features'],parts['eval_private'])
    train=simulate(dataset,0,2500,pool,parts,look)
    valid=simulate(dataset,1,1200,pool,parts,look)
    menus=('near','diverse')
    fits={}
    for m in menus:
        tr=train[train.menu==m].reset_index(drop=True); va=valid[valid.menu==m].reset_index(drop=True)
        fits[m]=fit_menu(tr,va,m)
    cfg={m:fits[m][2] for m in menus}
    locked=OUT/f'{dataset}_targetsim_locked.json'
    locked.write_text(json.dumps(cfg,indent=2))
    print(dataset,'frozen',[(m,cfg[m]['fresh'],cfg[m]['augmented']) for m in menus],flush=True)
    assets=[locked,Path(__file__).resolve()]
    for stage in ('reference','test'):
        path=OUT/f'{dataset}_{stage}_blind.csv.gz'
        frame=pd.read_csv(path,usecols=PUBLIC)
        scores=[predict(frame[frame.menu==m].reset_index(drop=True),m,*fits[m]) for m in menus]
        dest=OUT/f'{dataset}_targetsim_{stage}_pred.csv.gz'
        pd.concat(scores,ignore_index=True).to_csv(dest,index=False)
        assets.extend([path,dest])
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in assets}
    (OUT/f'{dataset}_targetsim_commitment.json').write_text(json.dumps(hashes,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    for d in parser.parse_args().datasets:
        run(d)
