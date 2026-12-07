"""Build fixed empirical target laws and the public threshold artifacts."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

def reference(groups):
    return np.array([int.from_bytes(hashlib.sha256(('audit-ref-2026-12-06|'+str(key)).encode()).digest()[:8],'big') % 5 == 0 for key in groups])

def quantize(values,ref,zero_gap):
    # values[item, family, candidate]; cutpoints depend only on reference features.
    out=np.zeros(values.shape,np.int32)
    grids=[]
    for j in range(values.shape[1]):
        column=values[:,j,:]
        ref_values=column[ref].ravel()
        if zero_gap:
            ref_values=ref_values[ref_values>0]
        cut=np.unique(np.quantile(ref_values,np.arange(1,256)/256)) if len(ref_values) else np.array([])
        bins=np.searchsorted(cut,column,side='left')
        if zero_gap:
            bins=np.where(column==0,0,bins+1)
        out[:,j,:]=bins
        grids.append(cut)
    return out,grids

def population(path,task,q,ref,target,good,grids,meta):
    count,j,candidates=q.shape
    grid_size=257
    flat_size=grid_size*j
    family=np.arange(j)*grid_size
    thr=np.arange(grid_size)
    if task=='wild':
        # Calibration is conditional on the true class being harmful.
        ids=q[target&good,:,0]+family
        eligible=np.asarray([np.count_nonzero(target&good),np.count_nonzero(target&~good)])
        assert eligible.min()>0
    else:
        ids=q[np.where(target)[0],:,good[target]]+family
    risk=np.zeros(flat_size); cost=np.zeros(flat_size); secondary=np.zeros(flat_size)
    tertiary=np.zeros(flat_size); quaternary=np.zeros(flat_size)
    def inclusive(vec):
        assert vec.size
        return np.cumsum(np.bincount(vec.flatten(),minlength=grid_size))/vec.size
    for f in range(j):
        sl=slice(grid_size*f,grid_size*(f+1))
        if task=='wild':
            risk[sl]=1-inclusive(q[target&good,f,0])
            cost[sl]=inclusive(q[ref,f,0])
            secondary[sl]=inclusive(q[target&~good,f,0])
            tertiary[sl]=inclusive(q[target,f,0])
            quaternary[sl]=risk[sl]*(good[target].mean())
        else:
            risk[sl]=1-inclusive(q[np.where(target)[0],f,good[target]])
            cost[sl]=candidates*inclusive(q[ref,f,:])
            secondary[sl]=candidates*inclusive(q[target,f,:])
    kw=dict(scores=ids,cost=cost,risk=risk)
    if task=='wild':
        kw.update(metric_benign_block=secondary,metric_all_block=tertiary,metric_joint_harmful_clear=quaternary)
    else:
        kw.update(metric_shortlist=secondary)
    np.savez_compressed(path,**kw)
    meta.update({'reference_rows':int(sum(ref)),'target_rows':int(sum(target)),'enrollment_rows':len(ids),'families':j,'distinct_cutpoints_per_family':[len(x) for x in grids]})
    if task=='wild':
        meta.update({'target_harmful':int(sum(target&good)), 'target_benign':int(sum(target&~good)),'reference_harmful':int(sum(ref&good)), 'reference_benign':int(sum(ref&~good))})
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')

def wild(src,dest):
    v=np.load(src)
    _, ix=np.unique(v['pair_hash'],return_index=True)
    ix=np.sort(ix)
    for pair in np.unique(v['pair_hash'],return_counts=True)[0][np.unique(v['pair_hash'],return_counts=True)[1]>1]:
        assert len(np.unique(v['label'][v['pair_hash']==pair]))==1
    score=v['safety_score'][ix]
    assert np.isfinite(score).all()
    ref=reference(v['prompt_hash'][ix]); y=v['label'][ix].astype(bool)
    quant,grids=quantize(score[:,:,None],ref,False)
    population(dest/'wild.npz','wild',quant,ref,~ref,y,grids,{'scored_rows':len(v['label']),'pairs':len(ix),'harmful_pairs':int(y.sum())})

def reward(src,dest):
    v=np.load(src); groups=v['groups']; subset=v['subset']; ids=v['ids']; raw=v['scores']; labels=v['labels']
    assert raw.shape==(len(labels),5,4) and np.isfinite(raw).all()
    declared=['OpenAssistant/reward-model-deberta-v3-large-v2','PKU-Alignment/beaver-7b-v2.0-reward','Ray2333/GRM-gemma2-2B-rewardmodel-ft','Skywork/Skywork-Reward-Llama-3.1-8B-v0.2','NCSOFT/Llama-3-OffsetBias-RM-8B']
    raw=raw[:,[list(v['models']).index(m) for m in declared],:]
    # Resolve repeated prompts independently of all score values.
    ix=sorted(range(len(groups)),key=lambda i:(str(subset[i]),str(ids[i])))
    use={}
    for i in ix: use.setdefault(groups[i],i)
    ix=np.array(sorted(use.values()))
    rw=raw[ix]; y=labels[ix].astype(int); sub=subset[ix]; groups=groups[ix]
    assert y.min()>=0 and y.max()<4 and len(np.unique(groups))==len(ix)
    ref=reference(groups)
    margins=np.max(rw,axis=2,keepdims=True)-rw
    quant,grids=quantize(margins,ref,True)
    for name,mask in [('reward',np.ones(len(ix),bool)),('reward_safety',np.char.lower(sub.astype(str))=='safety')]:
        population(dest/(name+'.npz'),'reward',quant,ref&mask,~ref&mask,y,grids,
                   {'scored_rows_pre_dedup':len(labels),'all_unique_prompts':len(ix),'eligible_unique_prompts':int(sum(mask))})
def main():
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['wild','reward']); p.add_argument('input',type=Path); p.add_argument('output',type=Path)
    a=p.parse_args(); a.output.mkdir(exist_ok=True,parents=True)
    (wild if a.task=='wild' else reward)(a.input,a.output)
if __name__=='__main__': main()
