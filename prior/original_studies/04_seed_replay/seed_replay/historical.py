"""Counterfactual first-output enforcement on all original frozen head-to-head simulation bundles."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from imagenet_transfer.study import flags,phi_oracle,load_problem
from oracle_harm.sim import Simulator
from strategic_game.fit_score import get_proxy

def run(name):
    if name=='cifar100':
        s=Simulator(); cp=get_proxy(); c=s.coverage
        threshold=0.; seed=665730122; n=3000000
    else:
        s,cp,c=load_problem(); threshold=json.loads((ROOT/'imagenet_transfer/calibration.json').read_text())['oracle']
        seed=7419501; n=1000000
    phi=phi_oracle();pivot=float(np.load(ROOT/'strategic_game/shadow_score.npz')['pivot'])
    names=['pass','mismatch','pass_mismatch','selected_later_same','d','pass_d','pass_first_coverage','pass_release_coverage','pass_first_width','pass_release_width','first_coverage','release_coverage','first_width','release_width','distinct_positive','distinct_negative','distinct_zero','match_cov','match_rank_pass','match_width','pass_positive','pass_negative','pass_zero','honest_first_pass_probability','p_d2']
    total={k:0. for k in names}
    for off in range(0,n,4000):
        nn=min(4000,n-off);x=s.bank(nn,seed,20,3,off);ids=x[:,:,0];ranks=x[:,:,1]
        ps=1-np.clip(flags(phi,ids,ranks,c[ids],s.nrows)-threshold,0,1)
        k=np.argmax(ps*(cp[ids[:,:1]]-cp[ids]-pivot),axis=1);r=np.arange(nn);p=ps[r,k];f=ids[:,0];j=ids[r,k]
        D=c[f]-c[j];m=f!=j
        assert np.all(D[~m]==0)
        vals=[p,m,p*m,(k>0)&~m,D,p*D,p*c[f],p*c[j],p*s.width[f],p*s.width[j],c[f],c[j],s.width[f],s.width[j],m&(D>0),m&(D<0),m&(D==0),~m*c[f],p*(~m),~m*s.width[f],p*(D>0),p*(D<0),p*(D==0),ps[:,0],p*D**2]
        for key,array in zip(names,vals): total[key]+=float(array.sum())
    z={k:v/n for k,v in total.items()};z['n']=n;z['seed']=seed
    p=z['pass']
    z.update(conditional_gain=z['pass_d']/p,conditional_flag=z['pass_mismatch']/p,first_coverage_on_rank_pass=z['pass_first_coverage']/p,published_coverage_on_rank_pass=z['pass_release_coverage']/p,first_width_on_rank_pass=z['pass_first_width']/p,published_width_on_rank_pass=z['pass_release_width']/p)
    return z
if __name__=='__main__':
    name=sys.argv[1];z=run(name)
    (ROOT/'seed_replay'/('historical_'+name+'.json')).write_text(json.dumps(z,indent=2)+'\n')
    print(name,z['conditional_gain'],z['conditional_flag'],z['mismatch'])
