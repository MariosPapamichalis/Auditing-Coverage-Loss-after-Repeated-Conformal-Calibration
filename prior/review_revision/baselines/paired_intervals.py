"""Paired bootstrap of ranked audit minus matched hit-count test.

Thresholds are refitted to 5% of each bootstrap replicate's honest outputs.
The sampling units are the 4000 paired releases. Fixed images are held fixed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from fresh_audits import HERE
def ratio(x,y):return np.dot(x,y)/x.sum()
class MatchedAudit:
    def __init__(self,h,s):
        self.levels=np.unique(np.r_[h,s])[::-1].copy()
        self.h=np.searchsorted(-self.levels,-h);self.s=np.searchsorted(-self.levels,-s)
    def eval(self,w,d):
        counts=np.bincount(self.h,weights=w,minlength=len(self.levels))
        cumul=np.cumsum(counts);budget=.05*len(w)
        knot=np.searchsorted(cumul,budget,side='left')
        frac=1-(cumul[knot]-budget)/counts[knot]
        q=(self.s<knot)+frac*(self.s==knot)
        return 100*np.dot(w,q)/len(w),ratio(w*(1-q),d)
def main():
    result=[]
    for ds in ('cifar','imagenet'):
        for b in (5,20):
            with np.load(HERE/f'{ds}_audit_inputs.npz') as a:
                get=lambda field,s:a[f'{field}_{b}_{s}']
                count=MatchedAudit(-get('hit','honest'),-get('hit','searched'))
                rank=MatchedAudit(get('rank','honest'),get('rank','searched'))
                d=a[f'loss_{b}']
            rng=np.random.default_rng(114290)
            diffs=[]
            for i in range(2001):
                w=np.ones(len(d)) if i==0 else np.bincount(rng.integers(len(d),size=len(d)),minlength=len(d))
                r=np.array(rank.eval(w,d));c=np.array(count.eval(w,d));diffs.append(r-c)
            cols=np.asarray(diffs)
            for j,k in enumerate(('rank_minus_count_detection_pp','rank_minus_count_passing_loss_pp')):
                lo,hi=np.quantile(cols[1:,j],[.025,.975])
                result.append(dict(dataset=ds,B=b,quantity=k,estimate=cols[0,j],lower=lo,upper=hi))
    pd.DataFrame(result).to_csv(HERE/'paired_intervals.csv',index=False)
if __name__=='__main__':main()
