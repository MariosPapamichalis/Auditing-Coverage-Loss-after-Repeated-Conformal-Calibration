"""Secondary tests and score-switch diagnostics, run after primary commitment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import hypergeom,beta
from inference import fit_operating_point, alarm_probabilities

BASE=Path(__file__).resolve().parents[1];O=BASE/'audit_results';P=BASE/'audit_private'
def conformal_alarm(ref,x,a=.05):
    ref=np.sort(ref); l=np.searchsorted(ref,x,side='left');r=np.searchsorted(ref,x,side='right')
    return np.clip((a*(len(ref)+1)-(len(ref)-r))/(1+r-l),0,1)
def hyper_alarm(R,a):
    # CDF of the full-pool rank of the 361st of a uniform 400-subset of 700.
    r=np.arange(1,701); f=hypergeom.sf(360,700,r,400)
    i=np.searchsorted(f,a);cut=r[i]
    prev=f[i-1] if i else 0.
    coin=(a-prev)/(f[i]-prev)
    return (R<cut).astype(float)+coin*(R==cut),int(cut),float(coin)
def high_conf(ref,x,rngsn):
    # Threshold on lexicographically ordered (score, tie-uniform). 95% simultaneous upper bound
    # on conditional FPR <=.05 for 8 frozen auditors by a union bound.
    nn=len(ref); alpha=.05; delta=.05/8
    ranks=np.arange(1,nn+1)
    k=int(np.max(ranks[beta.sf(alpha,ranks,nn+1-ranks)<=delta]))
    ties=np.random.default_rng(rngsn).uniform(size=nn)
    order=np.lexsort((ties,ref))[::-1];j=order[k-1]
    return (x>ref[j]).astype(float)+(1-ties[j])*(x==ref[j]),k

def run():
    assert (O/'primary_prediction_commitment.json').exists()
    summaries=[]; individual=[]
    for d in ['cifar','imagenet']:
        r=pd.read_csv(O/f'{d}_reference_pred.csv.gz')
        p=pd.read_csv(O/f'{d}_test_pred.csv.gz').merge(pd.read_csv(P/f'{d}_test_key.csv.gz'),on=['release_id','dataset','stage','menu'],validate='one_to_one')
        for menu in ['near','diverse']:
            z=p[p.menu==menu].copy();ref=r[r.menu==menu]
            for m in ['fresh','augmented','rank_only','audit_hits_only','width_only']:
                z[m+'_a']=conformal_alarm(ref[m].to_numpy(),z[m].to_numpy())
                z[m+'_hc'],k=high_conf(ref[m].to_numpy(),z[m].to_numpy(),491)
            for nm,alpha in [('single',.05),('safe_five',.01)]:
                z[nm],cut,coin=hyper_alarm(-z.universal_rank.to_numpy(),alpha)
            z['loss']=100*(z.oneshot_coverage-z.heldout_coverage)
            for b in [1,5,20]:
                z1=z[z.B==b]
                for subset,sub in [('all',z1),('changed',z1[z1.changed_score]),('same',z1[~z1.changed_score])]:
                    if len(sub)==0: continue
                    sums=dict(dataset=d,menu=menu,B=b,subset=subset,n=len(sub),share=len(sub)/len(z1),loss=sub.loss.mean(),coverage=sub.heldout_coverage.mean(),single_score_threshold_rule=sub.single.mean(),universal_five_rule=sub.safe_five.mean())
                    for m in ['fresh','augmented','rank_only','audit_hits_only','width_only']:
                        sums[m+'_power']=sub[m+'_a'].mean();sums[m+'_conservative']=sub[m+'_hc'].mean()
                    summaries.append(sums)
            z['alarm_gain']=z.augmented_a-z.fresh_a
            individual.append(z[['release_id','dataset','menu','B','bundle','loss','changed_score','fresh_a','augmented_a','rank_only_a','single','safe_five']])
    pd.DataFrame(summaries).to_csv(O/'sensitivity.csv',index=False)
    pd.concat(individual).to_csv(O/'per_release_evaluation.csv.gz',index=False)
if __name__=='__main__':run()
