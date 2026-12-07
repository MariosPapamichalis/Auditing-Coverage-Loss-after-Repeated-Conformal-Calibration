"""Fit auditors with development releases only, freeze on separate validation bundles, then score blind data."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from inference import roc_at_fpr

BASE=Path(__file__).resolve().parents[1]; OUT=BASE/'audit_results'; KEY=BASE/'audit_private'
def read(d,stage):
    a=pd.read_csv(OUT/f'{d}_{stage}_blind.csv.gz'); assert a.release_id.is_unique
    if stage in ('dev','valid'):
        k=pd.read_csv(KEY/f'{d}_{stage}_key.csv.gz',usecols=['release_id','B'])
        return a.merge(k,on='release_id',validate='one_to_one')
    return a
def vec(x):return np.asarray(x,dtype=float)
def normrank(train,x):
    arr=np.sort(vec(train))
    return np.clip(ndtri((.5*(np.searchsorted(arr,x,'left')+np.searchsorted(arr,x,'right'))+.5)/(len(arr)+1)), -4.,4.)
def build(frame,honest,menu):
    width=vec(frame.public_width); hits=vec(frame.audit_hits)/1000
    fc=np.empty(len(frame));wc=fc.copy()
    for j in np.unique(frame.score_id):
        mask=frame.score_id.to_numpy()==j; h=honest[honest.score_id==j]
        if len(h)<25: h=honest
        fc[mask]=normrank(h.cutoff,frame.cutoff.to_numpy()[mask])
        wc[mask]=normrank(h.public_width,width[mask])
    fw=normrank(honest.public_width,width);hit_z=(hits-.90)/.016
    common=[hit_z,fw,fc,wc,np.log1p(width),hits]
    possible=(0,1,2,3,4) if menu=='near' else (5,6,7,2,8)
    for j in possible:
        one=(frame.score_id.to_numpy()==j).astype(float);common.extend([one,one*fc,one*fw])
    r=(vec(frame.verified_rank)-630)/7.
    return np.column_stack(common),np.column_stack(common+[r,r*r,np.minimum(r,0)*fw,r*hit_z]),{
        'width':-width,'fresh_count':-hits,'conditional_cutoff':-fc,'conditional_width':-wc,
        'rank':-vec(frame.verified_rank)}
def model(kind):
    if kind=='logistic':return make_pipeline(StandardScaler(),LogisticRegression(C=.35,max_iter=1000))
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=65,
               l2_regularization=5,learning_rate=.07,early_stopping=False,random_state=803)
def fit_all(d):
    frames={s:read(d,s) for s in ('dev','valid','reference','test')}
    outs={s:[] for s in ('reference','test')}
    records={}
    for menu in ('near','diverse'):
        f={s:a[a.menu==menu].reset_index(drop=True) for s,a in frames.items()}
        h=f['dev'][f['dev'].B==1]
        matrices={s:build(a,h,menu) for s,a in f.items()}
        null=f['valid'].B.to_numpy()==1; alt=f['valid'].B.to_numpy()==20
        train=np.isin(f['dev'].B,[1,20]); y=(f['dev'].B.to_numpy()[train]==20)
        pred={s:dict(a[2]) for s,a in matrices.items()}
        fresh_keys=['width','fresh_count','conditional_cutoff','conditional_width']
        aug_keys=['rank']
        for idx,suffix in ((0,'f'),(1,'r')):
            for kind in ('logistic','boost'):
                key=kind+'_'+suffix
                fitted=model(kind).fit(matrices['dev'][idx][train],y)
                for stage in ('valid','reference','test'):
                    pred[stage][key]=fitted.predict_proba(matrices[stage][idx])[:,1]
                (fresh_keys if idx==0 else aug_keys).append(key)
        def val(k):
            a=pred['valid'][k];return roc_at_fpr(a[null],a[alt])
        fresh=max(fresh_keys,key=val)
        aug=max([fresh]+aug_keys,key=val)
        records[menu]={'fresh':fresh,'augmented':aug,'valid_power':{k:val(k) for k in fresh_keys+aug_keys},'train_n':int(sum(train))}
        for s in outs:
            rr=f[s][['release_id','dataset','stage','menu']].copy()
            rr['fresh']=pred[s][fresh];rr['augmented']=pred[s][aug];rr['rank_only']=pred[s]['rank']
            rr['universal_rank']=pred[s]['rank'];rr['audit_hits_only']=pred[s]['fresh_count'];rr['width_only']=pred[s]['width']
            outs[s].append(rr)
    (OUT/f'{d}_locked_models.json').write_text(json.dumps(records,indent=2))
    for s,frames in outs.items():
        pd.concat(frames,ignore_index=True).to_csv(OUT/f'{d}_{s}_pred.csv.gz',index=False)
    print(d,[(k,v['fresh'],v['augmented']) for k,v in records.items()],flush=True)

def commitment():
    artifacts=[BASE/'audit_impl/auditors.py',BASE/'audit_impl/releases.py',BASE/'audit_impl/inference.py',
        *sorted(OUT.glob('*_locked_models.json')),*sorted(OUT.glob('*_pred.csv.gz')),*sorted(OUT.glob('*_test_blind.csv.gz'))]
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    result={str(p.relative_to(BASE)):digest(p) for p in artifacts}
    (OUT/'primary_prediction_commitment.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    pars=argparse.ArgumentParser();pars.add_argument('--datasets',nargs='+',default=['cifar','imagenet'])
    for ds in pars.parse_args().datasets:fit_all(ds)
    commitment()
