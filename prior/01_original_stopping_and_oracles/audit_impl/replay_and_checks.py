"""Evaluate blind custodian replay and fixed-reference matched diagnostics after unblinding."""
import numpy as np
import pandas as pd
from pathlib import Path
from diagnostics import BASE,O,P
from inference import fit_operating_point,alarm_probabilities
def run():
    merged=pd.read_csv(O/'per_release_evaluation.csv.gz')
    summaries=[];bins=[]; compar=[]
    for d in ('cifar','imagenet'):
        r=pd.read_csv(O/f'{d}_test_replay_certificate.csv.gz')
        pa=[col for col in r if 'alarm' in col][0]
        df=merged[merged.dataset==d].merge(r[['release_id',pa]],on='release_id',validate='one_to_one')
        pred=pd.read_csv(O/f'{d}_test_pred.csv.gz')
        df=df.merge(pred[['release_id','fresh','augmented','rank_only','audit_hits_only','width_only']],on='release_id',validate='one_to_one')
        for menu,z0 in df.groupby('menu'):
            z=z0.copy();honest=z.B==1
            for m in ('fresh','augmented','rank_only','audit_hits_only','width_only'):
                op=fit_operating_point(z.loc[honest,m])
                z[m+'_m']=alarm_probabilities(z[m],op)
            for b,sub in z.groupby('B'):
                summaries.append(dict(dataset=d,menu=menu,B=b,n=len(sub),alarm=sub[pa].mean(),**{m:sub[m+'_m'].mean() for m in ['width_only','fresh','augmented','rank_only','audit_hits_only']}))
                if b==20:
                    diff=sub.augmented_m-sub.width_only_m
                    compar.append(dict(dataset=d,menu=menu,raw_rank_minus_width_at_matched_5=diff.mean(),replay_minus_primary=sub[pa].mean()-sub.augmented_m.mean()))
                    for lo,hi in [(-np.inf,0),(0,1),(1,2),(2,np.inf)]:
                        ids=(sub.loss.round(10)>lo)&(sub.loss.round(10)<=hi)
                        ss=sub[ids]
                        bins.append(dict(dataset=d,menu=menu,range=f'{lo}_{hi}',n=len(ss),avg_loss=ss.loss.mean(),fresh_matched=ss.fresh_m.mean(),augmented_matched=ss.augmented_m.mean(),fresh_locked=ss.fresh_a.mean(),augmented_locked=ss.augmented_a.mean(),replay=ss[pa].mean()))
    pd.DataFrame(summaries).to_csv(O/'replay_and_matched.csv',index=False)
    pd.DataFrame(bins).to_csv(O/'matched_harm_bins.csv',index=False)
    pd.DataFrame(compar).to_csv(O/'public_width_comparison.csv',index=False)
if __name__=='__main__':run()
