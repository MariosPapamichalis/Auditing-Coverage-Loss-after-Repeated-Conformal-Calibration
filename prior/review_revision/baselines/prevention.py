"""One-shot and declared search prevention controls on identical 700-case pools.

The default rebuilds the table using anonymous per-fit summaries. --refit ROOT
recomputes each rule from the pilot's score engine, raw logits and 480 pool lists.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom,binom
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc
HERE=Path(__file__).resolve().parent
N,n,B,J=700,400,20,5
def ranklaw(k):
    r=np.arange(k,N-n+k+1)
    surv=hypergeom.cdf(k-1,N,r,n)**B
    m=-np.diff(np.r_[1.,surv])
    keep=m>0
    return r[keep],m[keep]/m[keep].sum()
def expected_min(k,J):
    r,m=ranklaw(k)
    if J==1:return (m*r).sum()/(N+1)
    def cdf(x):return m@betainc(r,N+1-r,x)
    t=brentq(lambda u:cdf(u)-1/J,0.0,1.0)
    return quad(lambda u:1-J*cdf(u),0.,t,epsabs=1e-11)[0]
def ranks():
    kvals={str(j): next(k for k in range(361,401) if expected_min(k,j)>=.9) for j in (1,J)}
    # Union-bound the lower-coverage tail simultaneously over every draw and score.
    kvals['pac']=next(k for k in range(361,401) if J*B*binom.sf(k-1,n,.9)<=.05)
    return kvals
def refit(root,dataset,kr):
    sys.path.insert(0,str(root/'pilot_impl'))
    from run_pilot import load_pool,Outcome,Rules,width_stack
    from valid_baseline import modsel_cutoffs,evaluate_modsel_trials
    a=np.load(root/'pilot_results'/f'{dataset}_eval_indices.npz')
    pool=load_pool(dataset)
    menu=np.array(pool.menus['diverse'])
    bank=pool.widths(a['features']);out=Outcome(pool,a['out'])
    rng=np.random.default_rng(9324490+(dataset=='imagenet'))
    names=['first_winner','searched_unadjusted','shared_pool_conservative','pac_all','one_score_corrected','multisplit_fixed_lac']
    rulebank={name:[[],[]] for name in names}
    def record(name,scores,cutoffs):
        widths=width_stack(bank,cutoffs,scores)
        i=int(widths.argmin())
        rulebank[name][0].append(scores[i]);rulebank[name][1].append(cutoffs[i])
    for rows in a['local_rows']:
        draws=np.array([rng.choice(rows,n,replace=False) for i in range(B)])
        vals=np.sort(pool.true_scores[draws][:,:,menu],axis=1)
        record(names[0],menu,vals[0,360,:])
        for key,k in zip(names[1:4],(361,kr['5'],kr['pac'])):
            record(key,menu,np.min(vals[:,k-1,:],axis=0))
        record(names[4],menu[:1],np.min(vals[:,kr['1']-1,:1],axis=0))
        # Reject a label if ten or more of twenty 95% fixed-LAC sets exclude it.
        # For these nested sets the rule is exactly their tenth-smallest cutoff.
        level=.95; k=int(np.ceil((n+1)*level))
        t=np.sort(vals[:,k-1,0])[9]
        record(names[5],menu[:1],np.array([t]))
    res={}
    for method,(js,ts) in rulebank.items():
        c,w=out.evaluate(Rules(np.asarray(js),np.asarray(ts)))
        res[method]=np.column_stack([c.reshape(30,-1).mean(1),w.reshape(30,-1).mean(1)])
    # ModSel conditions its choice on each proposed test label. Refit on all 700.
    cs=np.array([modsel_cutoffs(pool.true_scores[rows],menu,bank) for rows in a['local_rows']])
    hits,sizes=evaluate_modsel_trials(pool,a['out'],menu,cs)
    res['pooled_modsel']=np.column_stack([hits.mean(1).reshape(30,-1).mean(1),sizes.mean(1).reshape(30,-1).mean(1)])
    # Cross-check the independent archived run on the identical pools.
    archive=root/'pilot_results'/f'{dataset}_diverse_modsel.npz'
    if archive.exists():
        with np.load(archive) as z:np.testing.assert_allclose(res['pooled_modsel'],z['g'][:,::-1],rtol=0,atol=1e-12)
    res['public_features']=np.asarray(len(a['features']));res['outcome_rows']=np.asarray(len(a['out']))
    np.savez_compressed(HERE/f'{dataset}_prevention_inputs.npz',**res)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refit',type=Path);parser.add_argument('--dataset',nargs='+',default=['cifar','imagenet']);args=parser.parse_args()
    kr=ranks()
    (HERE/'prevention_ranks.json').write_text(json.dumps({'ranks':kr,'expected_min_at_rank':{j:[expected_min(kr[str(j)]-1,j),expected_min(kr[str(j)],j)] for j in (1,J)},'pac_lower_tail_bound':float(J*B*binom.sf(kr['pac']-1,n,.9))},indent=2))
    for dataset in args.dataset:
        if args.refit:refit(args.refit.resolve(),dataset,kr)
        rows=[]
        with np.load(HERE/f'{dataset}_prevention_inputs.npz') as a:
            for name in a.files:
                if a[name].ndim!=2:continue
                c,w=a[name].mean(0)
                rows.append(dict(dataset=dataset,method=name,coverage_pct=100*c,mean_set_size=w))
        pd.DataFrame(rows).to_csv(HERE/f'{dataset}_prevention_results.csv',index=False)
if __name__=='__main__':main()
