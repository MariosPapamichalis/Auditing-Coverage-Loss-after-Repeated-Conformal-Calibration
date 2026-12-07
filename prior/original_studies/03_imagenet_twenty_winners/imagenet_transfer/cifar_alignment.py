"""Secondary CIFAR check using the same honest-only recalibration as ImageNet."""
from pathlib import Path
import sys,json,math
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
from oracle_harm.sim import Simulator
from imagenet_transfer.study import flags,phi_oracle
from strategic_game.fit_score import get_proxy

def run():
    s=Simulator();cov=s.coverage;proxy=get_proxy();phi=phi_oracle()
    pivot=float(np.load(ROOT/'strategic_game/shadow_score.npz')['pivot'])
    ref_seed,uniform_seed,search_seed,honest_seed=39286021,39286022,39286023,39286024
    ids,ranks=s.bank(199999,ref_seed,1,3)[:,0].T
    raw=flags(phi,ids,ranks,cov[ids],s.nrows)
    threshold=float(np.partition(raw-np.random.default_rng(uniform_seed).random(len(raw)),189999)[189999])
    def q(ids,k):return np.clip(flags(phi,ids,k,cov[ids],s.nrows)-threshold,0,1)
    honest=[]
    for off in range(0,200000,5000):
        ids,k=s.bank(5000,honest_seed,1,3,off)[:,0].T
        honest.append(q(ids,k))
    honest=np.concatenate(honest)
    vals=[]
    for off in range(0,400000,5000):
        x=s.bank(5000,search_seed,20,3,off);ids=x[:,:,0];k=x[:,:,1]
        cp=proxy[ids];c=cov[ids];p=1-q(ids,k)
        selected=(np.arange(len(x)),np.argmax(p*(cp[:,:1]-cp-pivot),axis=1))
        d=c[:,0]-c[selected];pa=p[selected]
        vals.append(np.column_stack([pa,pa*(d-1.95)]))
    vals=np.concatenate(vals);m=vals.mean(0);v=vals.var(0,ddof=1)
    log=math.log(2/.001)
    def rad(v,s,n):return np.sqrt(2*v*log/n)+7*s*log/(3*(n-1))
    ep,ex=rad(v,np.array([1,200]),len(vals))
    ci0=min((m[1]-ex)/(m[0]-ep),(m[1]-ex)/(m[0]+ep))
    ci1=max((m[1]+ex)/(m[0]-ep),(m[1]+ex)/(m[0]+ep))
    he=rad(honest.var(ddof=1),1,len(honest));hm=honest.mean()
    out=dict(nsearch=len(vals),nhonest=len(honest),nref=len(raw),seeds=[ref_seed,uniform_seed,search_seed,honest_seed],threshold=threshold,honest_fa=hm,honest_fa_ci=[hm-he,hm+he],pass_probability=m[0],loss=1.95+m[1]/m[0],loss_ci=[1.95+ci0,1.95+ci1],means=m.tolist(),variances=v.tolist(),means_radius=[ep,ex],family_error=.006)
    (HERE/'cifar_alignment.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':run()
