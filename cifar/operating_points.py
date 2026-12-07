"""Secondary delivery metrics for the four fixed ResNet-50 audits."""
import argparse
from pathlib import Path
import json,numpy as np
from study import Study, F, DIR, dump
p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=3);args=p.parse_args()
t=Study(args.threads);tab=np.load(DIR/'results/refit.npz')
cov,target_width,_=F.pooled_outcomes(t.g)
out={};measures={}
for ids,rank in F.sim_blocks(t.g,80000,t.base+6,20,t.k):
    loss=cov[ids[:,:1]]-cov[ids]; eligible=t.w[ids]<=t.w[ids[:,:1]]
    for name,tt in [('frozen',t.raw),('refit',tab)]:
        for mode in ['fresh','rank']:
            flag=t.flag(ids,rank,tt[mode],mode)*(t.orig[mode]['size_scale'] if name=='frozen' else 1.)
            a=1.-flag
            i=np.argmax(np.where(eligible,a*loss,-np.inf),axis=1);z=np.arange(len(i));pay=a[z,i];art=ids[z,i]
            measures.setdefault(name+'_'+mode,[]).append(np.column_stack([pay,pay*loss[z,i],pay*cov[art],pay*target_width[art]]))
for key,rows in measures.items():
    m=np.concatenate(rows).mean(0)
    out[key]={'withhold':1-m[0],'loss_pp':m[1],'delivered_coverage_pct':m[2]/m[0],'delivered_width':m[3]/m[0]}
dump('operating_points.json',{'data':'same fixed original partitions','evaluation_lists':80000,'seed':t.base+6,'arms':out})
print(out)
