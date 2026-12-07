"""Fit a pool-selection audit using development outcomes, match honest cutoff percentiles on the final enrollment reservoir."""
import argparse
import json
from pathlib import Path
import numpy as np
from finite_benchmarks import cutoff_law,load_law,protected_value

def response(p,x,passed,m=20):
    # Cells with negligible mass can be excluded at an additive error of
    # 200 * M * total mass, for signed losses in [-100,100].
    keep=p>1e-14
    err=200*m*np.sum(p[~keep])
    pp,xx,aa=p[keep],x[keep],passed[keep]
    pp=pp/pp.sum()
    value=0.
    for first,weight in zip(xx,pp):
        v=aa*(first-xx)
        order=np.argsort(v,kind='stable')
        prob=np.diff(np.cumsum(pp[order])**(m-1),prepend=0.)
        value+=weight*np.dot(prob,np.maximum(0.,v[order]))
    return value,float(err)

def run(directory):
    p,coverage=load_law(directory,development=True)
    dev_pass=protected_value(p,coverage,rule_only=True)
    # Honest rank percentile under the development law, with uniform tie keys.
    cdf=np.r_[0,np.cumsum(p)];cdf[-1]=1.
    integrated=np.r_[0,np.cumsum(p*dev_pass)]
    positive=np.r_[True,np.diff(cdf)>0.]
    # Final law is ordered by cutoff value, independently of final outcomes.
    thresholds,pf,actual=cutoff_law(directory,development=False)
    end=np.cumsum(pf);end[-1]=1.
    with np.errstate(under='ignore',over='ignore'):
        final_pass=np.clip(np.diff(np.interp(np.r_[0,end],cdf[positive],integrated[positive]))/pf,0.,1.)
        baseline_flag=np.clip((.05-np.r_[0,end[:-1]])/pf,0,1)
    flag=1-final_pass
    flag*=min(1.,(.05-1e-13)/max(1e-15,pf@flag))
    final_pass=1-flag
    loss,err=response(pf,actual,final_pass)
    base,_=response(pf,actual,1-baseline_flag)
    return dict(eligible_thresholds=len(thresholds),development_target_coverage_atoms=len(coverage),final_honest_flags=float(pf@flag),baseline_honest_flags=float(pf@baseline_flag),transferred_worst_loss=loss,detector_worst_loss=base,extra_loss_prevented=base-loss,absolute_error_per_reported_value=err)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('data',type=Path);args=ap.parse_args()
    print(json.dumps({ds:run(args.data/ds) for ds in ('cifar100','imagenet')},indent=2))
