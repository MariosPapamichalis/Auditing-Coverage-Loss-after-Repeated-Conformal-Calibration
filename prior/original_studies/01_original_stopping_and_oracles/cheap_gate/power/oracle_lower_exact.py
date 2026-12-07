"""Attainable oracle-power bounds for an explicitly level-controlled release test."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta,binom
from sklearn.ensemble import HistGradientBoostingRegressor
from oracle_certify import audit_features,ALPHA,MODE,TAUS
BASE=Path(__file__).resolve().parent
def truncated_binomial(n,p,alpha):
    # If n independent honest reference/candidate scores are screened and there
    # are Z positives, uniformly flag up to floor(alpha*n) of those positives.
    k=int(round(n*alpha))
    if not np.isclose(k,n*alpha): raise ValueError('require integer rejection count')
    return p*binom.cdf(k-2,n-1,p)+(k/n)*binom.sf(k-1,n,p)
def run(ds):
    training=np.load(BASE/f'oracle_{ds}_801322.npz'); cert=np.load(BASE/f'oracle_{ds}_801324.npz')
    out=[]
    for arm in (0,1):
        x=audit_features(training['meta'],arm);test=audit_features(cert['meta'],arm);mid=len(x)//2
        for j,tau in enumerate(TAUS):
            gate=training['posterior'][:,1,j]
            model=HistGradientBoostingRegressor(max_iter=140,min_samples_leaf=100,max_leaf_nodes=12,l2_regularization=5,random_state=4882)
            model.fit(x[:mid],gate[:mid]);raw=model.predict(x[mid:]);s=model.predict(test)
            threshold=np.quantile(raw,.94,method='lower')
            tie=np.clip((.06*len(raw)-(raw>threshold).sum())/(raw==threshold).sum(),0,1)
            rng=np.random.default_rng(915100+arm*19+j)
            flag=(s>threshold)|((s==threshold)&(rng.random(len(s))<tie))
            active=rng.random(len(s))<cert['posterior'][:,1,j]
            n=len(s); nf=flag.sum();na=(flag&active).sum()
            # Reserve 2.5% for all lower bounds, 2.5% for all upper bounds.
            # Conditional on nf, na is binomial with parameter P(A | flag).
            delta=.025/(4*2)
            p_lo=beta.ppf(delta,nf,n-nf+1)
            eta_lo=beta.ppf(delta,na,nf-na+1) if na else 0.
            nref=10000
            mass=truncated_binomial(nref,p_lo,ALPHA)
            for b in (5,20):
                a=(1-tau)**(b-1);d=(1-a)/tau
                out.append(dict(dataset=ds,disclosure=MODE[arm],tau=tau,B=b,oracle_lower=mass*(a+d*eta_lo),
                           base_event_probability=nf/n,qualification_given_event=na/nf,
                           qualification_given_event_lower=eta_lo,min_honest_rejection_mass=mass,cert_rows=n,
                           development_rows=len(x),honest_reference_releases=nref-1))
    return out
if __name__=='__main__':
    out=pd.DataFrame(sum([run(d) for d in ('cifar','imagenet')],[]))
    out.to_csv(BASE/'oracle_lowers_exact.csv',index=False)
    combined=out.merge(pd.read_csv(BASE/'oracle_uppers.csv'),on=['dataset','disclosure','tau','B'])
    cols=['dataset','disclosure','tau','B','oracle_lower','oracle_upper']
    combined[cols].to_csv(BASE/'oracle_intervals.csv',index=False)
    print(combined[cols].to_string(index=False))
