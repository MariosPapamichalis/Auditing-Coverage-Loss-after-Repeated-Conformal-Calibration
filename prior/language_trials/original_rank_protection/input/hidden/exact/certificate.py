"""Exact finite benchmark ROC and prospective direct simulation for a rank-gated score-changing search."""
from pathlib import Path
import argparse,sys,ctypes,subprocess,tempfile
import numpy as np
import pandas as pd
from scipy.stats import betabinom, hypergeom
RDIR=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(RDIR/'audit_impl'))
from releases import partition
n,N,k=400,700,361
alpha=.05

def distribution(m):
    x=k+np.arange(m-n+1)
    p=betabinom.pmf(x-k,m-n,k,n-k+1)
    assert abs(p.sum()-1)<2e-8
    return x,p/p.sum()

def lower_gate(prob,tau):
    i=int(np.searchsorted(np.cumsum(prob),tau)); a=np.zeros(len(prob))
    a[:i]=1.;a[i]=np.clip((tau-prob[:i].sum())/prob[i],0,1)
    return a,i

def roc(p,ell):
    order=np.argsort(-ell,kind='stable')
    gates,_=lower_gate(p[order],alpha)
    return float(np.dot(p[order]*ell[order],gates))

def residual_mass(mass, ell):
    # Spend the entire allowed false-positive mass on the most detectable harmful outputs.
    order=np.argsort(-ell,kind='stable')
    x=mass[order]; allocated=np.minimum(x,np.maximum(0.,alpha-np.r_[0.,np.cumsum(x[:-1])]))
    return float((x-allocated)@ell[order])


def main(ds,rep):
    src=np.load(RDIR/'hidden'/'data'/f'{ds}_lookup.npz')
    scores=src['true_scores'];menu=src['menu']
    parts=partition(len(scores),ds)
    priv=parts['eval_private'];out=parts['eval_outcomes'];M=len(priv)
    # Fixed public row keys impose a total order per score also at an exact numeric tie.
    # Each complete prediction rule compares (candidate-label score, case key) lexicographically.
    idx=np.arange(len(scores))
    ordinals=np.column_stack([np.lexsort((idx,scores[:,j])).argsort() for j in range(scores.shape[1])])
    local=np.column_stack([ordinals[priv,j].argsort().argsort() for j in range(len(menu))])+1
    oi=np.sort(ordinals[out],axis=0);pi=np.sort(ordinals[priv],axis=0)
    g,pg=distribution(M);r,pr=distribution(N)
    # Coverage of a score chosen uniformly using an independent per-attempt public-protocol coin.
    cover=np.column_stack([np.searchsorted(oi[:,j],pi[g-1,j],side='right')/len(out) for j in range(len(menu))])
    ga,_=lower_gate(pg,alpha);ra,_=lower_gate(pr,alpha)
    alts={};summ=[]
    for tau in [.25,.5]:
        gate,i=lower_gate(pr,tau); u=r[i]-k
        eg=hypergeom.cdf(u-1,M-n,g-k,N-n)+gate[i]*hypergeom.pmf(u,M-n,g-k,N-n)
        assert abs(pg@eg-tau)<1.e-8
        for b in [5,20]:
            q=1-(1-tau)**b; l0=(1-tau)**(b-1); l1=q/tau
            lg=l0+(l1-l0)*eg;lr=l0+(l1-l0)*gate
            assert max(abs(pg@lg-1),abs(pr@lr-1))<1.e-8
            pw0,pw1=roc(pg,lg),roc(pr,lr)
            assert abs(pw0-(pg*lg)@ga)<1e-8 and abs(pw1-alpha*l1)<1e-8
            c0=pg@cover.mean(axis=1);c1=(pg*lg)@cover.mean(axis=1)
            alts[tau,b]=(gate,lg,lr)
            summ.append(dict(dataset=ds,tau=tau,B=b,M=M,honest=c0,selected=c1,loss_pp=100*(c0-c1),
                             optimal_fresh=pw0,optimal_rank=pw1,miss_fresh=1-pw0,miss_rank=1-pw1,
                             cap=alpha*l1,abs_under_88=((pg*lg)[:,None]*(cover<.88)).sum()/len(menu)))
            for name, target in [('under_88',.88),('under_honest_by_2',c0-.02)]:
                bad=cover<target
                maxg=np.array([g[x].max() if x.any() else 0 for x in bad.T])
                mass_g=pg*bad.mean(axis=1)
                # Conditional on local order rank r, global threshold is the rth
                # order statistic of a uniform N-subset from M.
                mass_r=pr*np.mean([hypergeom.sf(r-1,M,int(stop),N) for stop in maxg],axis=0)
                assert abs(mass_r@lr-mass_g@lg)<1e-7
                summ[-1][name+'_all']=mass_g@lg
                summ[-1][name+'_escapes_fresh']=residual_mass(mass_g,lg)
                summ[-1][name+'_escapes_rank']=residual_mass(mass_r,lr)
    rng=np.random.default_rng(9616031+(ds=='imagenet'))
    rows={(t,b):[] for t,b in alts}
    # Direct independently seeded validation draws genuine 400-of-700 subsets;
    # evaluate the k-th of all five score vectors before looking at the gate.
    from numpy.ctypeslib import ndpointer
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'sample.so'
        subprocess.run(['g++','-O3','-fPIC','-shared','-std=c++17',str(RDIR/'hidden'/'sample.cpp'),'-o',str(so)],check=True)
        lib=ctypes.CDLL(str(so)); engine=lib.sample
    ary=ndpointer(np.int32,flags='C_CONTIGUOUS')
    engine.argtypes=[ctypes.c_uint64,ctypes.c_int,ary,ary];engine.restype=None
    cand=np.empty((20,5),np.int32);ix=np.arange(20)
    for _ in range(rep):
        h=rng.choice(M,N,replace=False); lh=local[h]
        desc=np.ascontiguousarray(np.argsort(lh.T,axis=1)[:,::-1],np.int32)
        engine(int(rng.bit_generator.random_raw()),20,desc,cand)
        j=rng.integers(len(menu),size=20); gs=lh[cand[ix,j],j]
        ranks=(lh[:,j]<=gs[None,:]).sum(axis=0)
        cov=cover[gs-k,j]; coin=rng.random(20)
        for (tau,b),(gate,lg,lr) in alts.items():
            good=np.flatnonzero(coin[:b]<gate[ranks[:b]-k]); chosen=good[0] if len(good) else 0
            rows[tau,b].append([100*(cov[0]-cov[chosen]),ga[gs[chosen]-k],ra[ranks[chosen]-k],j[chosen]!=j[0],100*(cov[0]-cov[chosen])>=2-1e-10])
    for row in summ:
        v=np.array(rows[row['tau'],row['B']])
        for i,key in enumerate(['loss_pp','power_fresh','power_rank','score_changed','paired_loss_ge2']):
            row['mc_'+key]=v[:,i].mean()
            row['mc_se_'+key]=v[:,i].std(ddof=1)/np.sqrt(rep)
        row['mc_bundles']=rep
    result=pd.DataFrame(summ);result.to_csv(Path(__file__).parent/f'{ds}_certificate.csv',index=False)
    print(result[['dataset','tau','B','honest','selected','loss_pp','optimal_fresh','optimal_rank','mc_loss_pp','mc_power_fresh','mc_power_rank']].round(4).to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dataset',choices=['cifar','imagenet']);a.add_argument('--rep',type=int,default=50000);args=a.parse_args();main(args.dataset,args.rep)
