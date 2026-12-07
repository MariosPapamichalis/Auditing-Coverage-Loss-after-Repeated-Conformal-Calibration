"""Absolute outcome coverage for a fixed feasible policy, conditional on passing under search."""
import json
from pathlib import Path
import numpy as np
from go import content
path=Path(__file__).resolve().parent
out={}
for ds in ('cifar','imagenet'):
    _,cov,mass,_,_,_,_,_,_,lr,_=content(ds)
    pol=np.load(path/f'{ds}_policy.npz')
    q=mass*lr
    vals={}
    for name,policy in [('fresh',pol['h_fresh'][:,:,None]),('rank',pol['h_rank'])]:
        h=policy*(1-1.e-7)
        acc=(q[None,:,:]*(1-h)).sum(2)/len(cov)
        vals[name]=dict(pass_rate=acc.sum(),approved_classifier_coverage=(acc*cov).sum()/acc.sum())
    out[ds]=vals
(path/'absolute_coverage.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
