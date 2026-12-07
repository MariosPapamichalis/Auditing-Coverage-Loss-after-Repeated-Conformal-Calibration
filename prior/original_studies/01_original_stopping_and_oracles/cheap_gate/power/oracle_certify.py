"""Finite closed-benchmark certificates for the best level-.05 achievable true power."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingRegressor

HERE=Path(__file__).resolve().parent
TAUS=(.25,)
MODE=('released','released_and_rank')
ALPHA=.05
def upper(ds):
    dev=np.load(HERE/f'oracle_{ds}_801320.npz')['posterior']
    val=np.load(HERE/f'oracle_{ds}_801321.npz')['posterior']
    out=[]
    for arm,name in enumerate(MODE):
        for idx,tau in enumerate(TAUS):
            v=val[:,arm,idx];n=len(v)
            t=np.quantile(dev[:,arm,idx],.95)
            u=np.maximum(v-t,0)
            # One-sided empirical Bernstein inequality. Bonferroni for four dataset-disclosure combinations.
            log=np.log(2/(.025/4))
            add=np.sqrt(2*u.var(ddof=1)*log/n)+7*(1-t)*log/(3*(n-1))
            pos=min(ALPHA,ALPHA*t+u.mean()+add)
            for b in (5,20):
                a=(1-tau)**(b-1);d=(1-a)/tau
                out.append(dict(dataset=ds,disclosure=name,tau=tau,B=b,oracle_upper=min(a*ALPHA+d*pos, a*ALPHA+d*(1-(1-ALPHA)**4)/4),certificate_slack=d*add,threshold=t,rows=n,completions=64))
    return out

def audit_features(m,arm):
    ids,cut,w,r=m.T
    feats=[cut,np.log1p(w)]+[(ids==i).astype(float) for i in range(5)]
    if arm:feats += [r]
    return np.column_stack(feats)


if __name__=='__main__':
    pd.DataFrame(upper('cifar')+upper('imagenet')).to_csv(HERE/'oracle_uppers.csv',index=False)
