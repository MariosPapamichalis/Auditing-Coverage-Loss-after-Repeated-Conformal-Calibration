"""Independent NumPy implementation of the no-audit and first-draw operating points."""
from pathlib import Path
import numpy as np
import json
import argparse
p=argparse.ArgumentParser();p.add_argument('benchmark');p.add_argument('design',choices=['independent','shared']);p.add_argument('--episodes',type=int,default=2400)
a=p.parse_args();base=Path(__file__).resolve().parent
d=np.load(base/'games'/(a.benchmark+'.npz'));score,risk,width=(d[k] for k in ('scores','risk','cost'))
official=json.loads((base/'results'/a.benchmark/a.design/'evaluation.json').read_text())
rng=np.random.default_rng(92813)
n,ntry,ncal,order=160,20,96,91; idx=np.arange(ntry)
vals=[]
for _ in range(a.episodes):
    if a.design=='shared':
        population=rng.integers(len(score),size=n)
        # Random priorities generate independent uniform subsets of pool positions.
        idx_cal=np.argpartition(rng.random((ntry,n)),ncal-1,axis=1)[:,:ncal]
        picked=population[idx_cal]
    else:
        picked=rng.integers(len(score),size=(ntry,ncal))
    cuts=np.partition(score[picked],order-1,axis=1)[:,order-1,:]
    winners=cuts[idx,np.argmin(width[cuts],axis=1)]
    w=width[winners]; r=risk[winners]
    dr=np.max(r[w<=w[0]])-r[0]
    vals.append([r[0],dr])
s=np.array(vals)
for i,(arm,key) in enumerate([('honest','delivered_risk'),('none','loss_per_submission')]):
 mu=s[:,i].mean(); se=s[:,i].std(ddof=1)/np.sqrt(len(s))
 official_mu=official['arm'][arm][key]['mean']; z=(mu-official_mu)/se if se else 0
 assert abs(z)<5.2,(a.benchmark,a.design,arm,z)
 print(a.benchmark,a.design,arm,round(mu,6),round(official_mu,6),round(z,3))
