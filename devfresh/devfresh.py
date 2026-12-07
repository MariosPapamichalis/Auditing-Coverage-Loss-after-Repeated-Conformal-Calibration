"""Matched development-only fresh and verified auditors on the original two checkpoint laws.

Replication input is the project tree in the earlier replication release. Output is written beside this script.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
p=argparse.ArgumentParser();p.add_argument('project',type=Path);p.add_argument('name',choices=['cifar100','imagenet']);p.add_argument('--threads',type=int,default=2);p.add_argument('--projected',action='store_true')
args=p.parse_args()
project=args.project.resolve()
sys.path.insert(0,str(project/'final_revision/fivegame'))
from certify import Simulator,eb
from smooth import fit,interp
if args.projected:
    from projectedfit import projected_fit as fit

home=Path(__file__).resolve().parent
name=args.name
base=project/'review_revision/penalty/inputs'/name
prior=project/'final_revision/fivegame'
sim=Simulator(base)
key=627024135 if name=='cifar100' else 827024135
tag=name+("_projected" if args.projected else "")
key+=100 if args.projected else 0
n=240000; threads=args.threads

def coverage(scores,ref):
    return np.concatenate([100*np.searchsorted(ref[:,j],scores[:,j],side='right')/len(ref) for j in range(5)])

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def ci(x,span,err=.0002):
    x=np.asarray(x);m=float(x.mean());e=float(eb(x,span,err));return dict(mean=m,lo=m-e,hi=m+e)
with np.load(base/'bank.npz') as d:
    devscores=d['dev_scores'];devwidths=d['dev_widths'];finalscores=d['eval_scores'];widths=d['eval_widths']
with np.load(base/'development_outcomes.npz') as d:
    devref=d['sorted_scores']
devc=coverage(devscores,devref)
target_features=coverage(finalscores,devref)
out=home/(tag+'_fresh.npz')
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    np.savez(tmp/'bank.npz',eval_scores=devscores,eval_widths=devwidths)
    shutil.copyfile(base/'partitions.npz',tmp/'partitions.npz')
    devsim=Simulator(tmp)
    # Same training lists, smooth objective, features and optimizer as historical rank; the verified rank is omitted.
    fit(devsim,devc,out,threads,937452,record='fresh')
fits=[np.load(out),np.load(prior/(name+'_dev.npz'))]
cal=[]
for off in range(0,n,2000):
    idx,rs=sim.bank(2000,key+1,20,threads,off).transpose(2,0,1)
    cal.extend(interp(fits[0],idx,rs,target_features[idx],sim.nrows).mean(1))
upper=ci(cal,1)
scales=[min(1,.05/upper['hi']),json.loads((prior/(name+'_dev.json')).read_text())['scale']]
seal={'training_units':85000,'training_seed':937452,'size_units':n,'size_seed':key+1,'eval_seed':key+2,'evaluation_units':n,
      'fresh_table_digest':digest(out),'rank_table_digest':digest(prior/(name+'_dev.npz')),
      'dev_outcomes_digest':digest(base/'development_outcomes.npz'),'development_enrollments':len(devscores),'development_outcomes':len(devref),
      'scale':scales,'fresh_raw_honest_mean_ci':upper}
(home/(tag+'_seal.json')).write_text(json.dumps(seal,indent=2)+'\n')
# Open the separate final outcome partition only after fit, size calibration and seal creation.
with np.load(base/'outcomes.npz') as d:
    target=coverage(finalscores,d['sorted_scores'])
historical=json.loads((project/'review_revision/noaudit/results.json').read_text())[name]
width_cap_lower=historical['metrics']['width_reference']['interval'][0]
attainable=historical['width_support'][1]
fields=['loss','width','withheld','honest_flag','delivered_hits','delivered_width']
saved={r:{k:[] for k in fields} for r in ['none','fresh','rank']}
for off in range(0,n,2000):
    idx,rs=sim.bank(2000,key+2,20,threads,off).transpose(2,0,1)
    proxy=target_features[idx]
    c=target[idx]; w=sim.width[idx]; D=c[:,:1]-c
    for m,r in enumerate(saved):
        flags=0.*c if r=='none' else scales[m-1]*interp(fits[m-1],idx,rs,proxy,sim.nrows)
        vals=(1-flags)*D; best=vals.max(axis=1,keepdims=True);choose=np.argmin(np.where(vals==best,w,np.inf),axis=1)
        ids=(np.arange(len(choose)),choose)
        prob=1-flags[ids]
        data=[best.ravel(),w[ids],1-prob,flags.mean(1),prob*c[ids],prob*w[ids]]
        for k,v in zip(fields,data):saved[r][k].append(v)
measure={r:{k:np.concatenate(x) for k,x in z.items()} for r,z in saved.items()}
# Whole lists are the independent replication units for all confidence statements.
summary={'seal':seal,'historical_width_cap_LCB':width_cap_lower,'error_per_bound':.0002}
for r,z in measure.items():
    summary[r]={k:ci(z[k],bnd) for k,bnd in zip(fields,[100,attainable,1,1,100,attainable])}
    summary[r]['delivered_coverage_mean']=z['delivered_hits'].mean()/(1-z['withheld'].mean())
    summary[r]['delivered_public_width_mean']=z['delivered_width'].mean()/(1-z['withheld'].mean())
    summary[r]['width_feasible']=summary[r]['width']['hi']<width_cap_lower
summary['paired_fresh_minus_rank']=ci(measure['fresh']['loss']-measure['rank']['loss'],200)
summary['paired_none_minus_rank']=ci(measure['none']['loss']-measure['rank']['loss'],100)
summary['paired_none_minus_fresh']=ci(measure['none']['loss']-measure['fresh']['loss'],100)
summary['fitted_share_mean']=summary['paired_fresh_minus_rank']['mean']/summary['paired_none_minus_rank']['mean']
summary['fitted_share_interval']=[summary['paired_fresh_minus_rank']['lo']/summary['paired_none_minus_rank']['hi'],summary['paired_fresh_minus_rank']['hi']/summary['paired_none_minus_rank']['lo']]
(home/(tag+'_evaluation.json')).write_text(json.dumps(summary,indent=2)+'\n')
print(name,'fresh upper',summary['fresh']['loss'],'rank upper',summary['rank']['loss'],'diff',summary['paired_fresh_minus_rank'],'width',summary['fresh']['width'],width_cap_lower,flush=True)
