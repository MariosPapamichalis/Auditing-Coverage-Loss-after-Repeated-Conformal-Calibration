"""Secondary hold-fixed exclusion of final rows whose logits repeat across reservoirs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from imagenet_transfer.study import flags, load_problem, phi_oracle, summarize

def rebuild():
    """Regenerate the 17x5 true-label scores by the original ordered-tie RNG sequence."""
    import pandas as pd
    sys.path.insert(0,str(ROOT/'prospective'/'in_inputs'))
    from prepare_large import mapped_logits, MENU_NAMES, ScorePool
    folder=ROOT/'prospective'/'runs'/'imagenet'
    x,y=mapped_logits(ROOT/'prospective'/'in_inputs'/'imagenet_convnext.npz')
    with np.load(folder/'partitions.npz') as parts:
        final=parts['eval_outcome']
        rest=np.concatenate([parts[k] for k in parts if k!='eval_outcome'])
    hashes={hashlib.sha256(x[i]).digest() for i in rest}
    removed=np.array(sorted(i for i in final if hashlib.sha256(x[i]).digest() in hashes))
    assert len(removed)==17
    menu=[ScorePool.names.index(name) for name in MENU_NAMES]
    generator=np.random.default_rng(777)
    vals=[]
    for start in range(0,len(y),512):
        stop=min(len(y),start+512)
        which=removed[(start<=removed)&(removed<stop)]-start
        if len(which)==0:
            generator.random(stop-start)
        else:
            truth=ScorePool(x[start:stop],y[start:stop],input_kind='logits',seed=generator).true_scores
            vals.extend(truth[which][:,menu])
    vals=np.array(vals)
    with np.load(folder/'outcomes.npz') as o:
        for j in range(5):
            v,k=np.unique(vals[:,j],return_counts=True)
            a=o['sorted_scores'][:,j]
            assert np.all(np.searchsorted(a,v,'right')-np.searchsorted(a,v,'left')>=k)
    # Independently recover every stored sensitivity count for the earlier 10,000-release experiment.
    release=pd.read_csv(folder/'test.csv.gz',float_precision='round_trip')
    full=pd.read_csv(folder/'test_key.csv.gz',float_precision='round_trip')
    reduced=pd.read_csv(folder/'distinct_final_logits'/'key.csv.gz',float_precision='round_trip')
    assert release.bundle.equals(full.bundle) and full.bundle.equals(reduced.bundle)
    for prefix in ['first_','']:
        score=release[prefix+'score'].to_numpy()
        hits=(vals[:,score]<=release[prefix+'cutoff'].to_numpy()).sum(0)
        assert np.array_equal(np.rint(17500*full[prefix+'coverage'])-hits,np.rint(17483*reduced[prefix+'coverage']))
    np.savez_compressed(HERE/'duplicate_scores.npz',removed_rows=removed,true_scores=vals)

def run():
    s,proxy,cov=load_problem()
    with np.load(HERE/'duplicate_scores.npz') as f:
        omitted=f['true_scores']
    hits=np.concatenate([np.searchsorted(np.sort(omitted[:,j]),s.cutoff.reshape(5,-1)[j],side='right') for j in range(5)])
    reduced=100*(np.rint(17500*cov/100)-hits)/17483
    phi=phi_oracle()
    pivot=float(np.load(ROOT/'strategic_game/shadow_score.npz')['pivot'])
    threshold=json.loads((HERE/'calibration.json').read_text())['oracle']
    groups=[]
    for off in range(0,1000000,4000):
        x=s.bank(4000,7419501,20,3,off)
        ids=x[:,:,0];rank=x[:,:,1];c=cov[ids];cp=proxy[ids]
        a=1-np.clip(flags(phi,ids,rank,c,s.nrows)-threshold,0,1)
        j=(a*(cp[:,:1]-cp-pivot)).argmax(1);row=np.arange(len(x));p=a[row,j]
        old=c[:,0]-c[row,j];first=reduced[ids[:,0]];new=reduced[ids[row,j]]
        groups.append(np.column_stack([p,p*(old-1.95),p*((first-new)-1.95),p*first,p*new]))
    m,rad,_=summarize(np.concatenate(groups),[1,200,200,100,100])
    old=1.95+m[1]/m[0];new=1.95+m[2]/m[0]
    L,U=m[2]-rad[2],m[2]+rad[2];pl,pu=m[0]-rad[0],m[0]+rad[0]
    out=dict(n=1000000,seed=7419501,omitted=17,remaining=17483,original_passing_loss=old,
             cache_validation='Reconstructed omitted true-label scores reproduce all 20000 earlier full-to-reduced coverage counts.',
             verified_rank_and_policy='Original 17500-row oracle feature, same thresholds, selected candidate indices and passing weights.',
             reduced_passing_loss=new,reduced_minus_original=new-old,pass_probability=m[0],first_coverage=m[3]/m[0],published_coverage=m[4]/m[0],reduced_ci=[1.95+min(L/pl,L/pu),1.95+max(U/pl,U/pu)])
    (HERE/'duplicate_result.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rebuild',action='store_true')
    args=parser.parse_args()
    if args.rebuild:rebuild()
    run()
