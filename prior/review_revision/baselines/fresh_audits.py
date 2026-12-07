"""Compare fresh hit-count tests with frozen monitors on paired quarter-width searches."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
HERE=Path(__file__).resolve().parent
N_FRESH=1000
ALPHA=.05
def from_archive(root,dataset):
    out={}
    for split in ('test','ref'):
        feat=np.load(root/'features'/f'{dataset}_{split}_emp.npz')
        hits=np.rint(N_FRESH*feat['values'][:,list(feat['names']).index('hit')]).astype('int16')
        pred=pd.read_csv(root/'pred'/f'{dataset}_{split}.csv.gz')
        key=pd.read_csv(root/'private'/f'{dataset}_{split}_key.csv.gz')
        tbl=pd.DataFrame({'release_id':feat['release_id'].astype(str),'hits':hits}).merge(key,on='release_id',validate='one_to_one').merge(pred,on='release_id',validate='one_to_one')
        assert len(tbl)==len(key)
        for b in (5,20):
            conds={'ref':list(tbl.B==1)} if split=='ref' else {'honest':list(tbl.B==1),'searched':list((tbl.B==b)&(tbl.tau==.25))}
            for sub,keep in conds.items():
                part=tbl.loc[keep].sort_values('bundle')
                assert len(part)==(2500 if split=='ref' else 4000)
                suffix=f'{b}_{sub}'
                out['hit_'+suffix]=part.hits.to_numpy()
                out['fresh_'+suffix]=part[f't25b{b}_fresh'].to_numpy()
                out['rank_'+suffix]=part[f't25b{b}_rank'].to_numpy()
                if sub=='searched':
                    out[f'loss_{b}']=100*(part.oneshot_coverage-part.heldout_coverage).to_numpy()
    np.savez_compressed(HERE/f'{dataset}_audit_inputs.npz',**out)
def reference_flags(ref,score):
    # Integrate uniform tie-breaking over all 2,501 rank positions,
    # including the test draw, with fractional rejection at the alpha boundary.
    ordered=np.sort(ref); below=np.searchsorted(ordered,score,'left'); through=np.searchsorted(ordered,score,'right')
    above=len(ref)-through; tied=1+through-below
    return np.clip((ALPHA*(len(ref)+1)-above)/tied,0,1)
def nominal_binomial(hits):
    # Ordinary, non-randomized one-sided exact binomial test of H0: coverage >= .90.
    k=int(binom.ppf(ALPHA,N_FRESH,.90))-1
    assert binom.cdf(k,N_FRESH,.90)<=ALPHA<binom.cdf(k+1,N_FRESH,.90)
    return np.asarray(hits<=k,float)
def matched_flags(honest,score):
    # Match a retrospective ROC at exact 5% empirical honest rejections.
    budget=ALPHA*len(honest)
    cut=np.sort(honest)[-1-int(budget)]
    prob=(budget-np.count_nonzero(honest>cut))/np.count_nonzero(honest==cut)
    return (score>cut).astype(float)+prob*(score==cut)

def compute(a,b,mode):
    def scores(s,method):
        if method=='count':return -a['hit_'+str(b)+'_'+s]
        return a[method+'_'+str(b)+'_'+s]
    out={}
    for method in ('none','nominal_binomial','count','fresh','rank'):
        if method=='none': h=q=np.zeros_like(a[f'loss_{b}'])
        elif method=='nominal_binomial':
            h,q=(nominal_binomial(a[f'hit_{b}_{s}']) for s in ('honest','searched'))
        elif mode=='reference':
            h,q=(reference_flags(scores('ref',method),scores(s,method)) for s in ('honest','searched'))
        else:
            h,q=(matched_flags(scores('honest',method),scores(s,method)) for s in ('honest','searched'))
        loss=a[f'loss_{b}']
        out[method]=dict(honest_flags=100*h.mean(),power=100*q.mean(),passing_loss_pp=np.average(loss,weights=1-q),admitted_loss_per_submission_pp=np.mean(loss*(1-q)))
    return out
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--extract',type=Path,help='directory containing hidden/features, pred, private (pass hidden/)');args=parser.parse_args()
    rows=[]
    for ds in ('cifar','imagenet'):
        if args.extract:from_archive(args.extract,ds)
        with np.load(HERE/f'{ds}_audit_inputs.npz') as a:
            for b in (5,20):
                for mode in ('reference','matched'):
                    for method,v in compute(a,b,mode).items():
                        rows.append(dict(dataset=ds,B=b,operating_point=mode,method=method,**v))
    pd.DataFrame(rows).to_csv(HERE/'fresh_results.csv',index=False)
if __name__=='__main__':main()
