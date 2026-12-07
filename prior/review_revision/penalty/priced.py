"""Fit a multiplier for the original mean-width cap, then evaluate frozen selections."""
import argparse
import json
from pathlib import Path

import numpy as np

from run import METRICS, load_tables, simultaneous

TRAIN_SEED = 202612068
TRAIN_REF_SEED = 202612069
TEST_SEED = 202612070
TEST_REF_SEED = 202612071
N_TRAIN, N_TEST = 40000, 250000
N_REF = 120000
COSTS = (5, 20)
HERE = Path(__file__).resolve().parent


def bank_batches(sim, total, seed, threads):
    for off in range(0, total, 2000):
        yield sim.bank(min(total - off,2000),seed,20,threads,off)


def reference(sim, n, seed, threads):
    return np.concatenate([
        sim.width[sim.draw(min(2000,n-off),seed,threads,off)[:,2]]
        for off in range(0,n,2000)])


def fit_price(admitted_dev, flags, widths, cost, target):
    utility = admitted_dev - cost * flags
    rows = np.arange(len(widths))
    def width_at(price):
        return widths[rows,(utility-price*widths).argmax(1)].mean()
    if width_at(0) <= target:
        return 0.
    low, high = 0., 1.
    while width_at(high) > target:
        high *= 2.
        if high > 1e6:
            raise ValueError('Target width cannot be reached by this menu')
    for _ in range(30):
        mid=(low+high)*.5
        if width_at(mid) <= target:
            high=mid
        else:
            low=mid
    return high


def run(root, name, threads):
    from sampler import Simulator
    from audit import flags, parameters
    sim=Simulator(root/name)
    proxy,coverage,width_cap=load_tables(sim)
    phi,_,threshold=parameters(root,name)
    def disclosed(bank):
        ids, ranks = bank[:,:,0], bank[:,:,1]
        f = np.clip(flags(phi, ids,ranks,coverage[ids],sim.nrows)-threshold,0.,1.)
        dev_admitted = (1.-f)*(proxy[ids[:,:1]]-proxy[ids])
        return ids, f, dev_admitted, sim.width[ids]
    train=np.concatenate(list(bank_batches(sim,N_TRAIN,TRAIN_SEED,threads)))
    _,train_f,train_admitted,train_w=disclosed(train)
    cap_target=.995*reference(sim,N_TRAIN,TRAIN_REF_SEED,threads).mean()
    prices = [fit_price(train_admitted,train_f,train_w,c,cap_target) for c in COSTS]
    frozen={'benchmark':name,'price':dict(zip(COSTS,prices)),'width_training_target':cap_target,
            'train_seed':TRAIN_SEED,'training_reference_seed':TRAIN_REF_SEED,'test_seed':TEST_SEED,
            'testing_reference_seed':TEST_REF_SEED,'training_pools':N_TRAIN,'test_pools':N_TEST}
    (HERE/('prices_'+name+'.json')).write_text(json.dumps(frozen,indent=2)+'\n')
    totals=np.zeros((2,5))
    sumsq=totals.copy()
    for bank in bank_batches(sim,N_TEST,TEST_SEED,threads):
        ids, f, dev_admitted, widths=disclosed(bank)
        rows=np.arange(len(bank))
        for j,(cost,price) in enumerate(zip(COSTS,prices)):
            sel=(dev_admitted-cost*f-price*widths).argmax(1)
            p=1.-f[rows,sel]
            d=coverage[ids[:,0]]-coverage[ids[rows,sel]]
            values=np.column_stack([p,d,p*d,widths[rows,sel],p*d-cost*(1.-p)])
            totals[j]+=values.sum(0);sumsq[j]+=(values**2).sum(0)
    ref=reference(sim,N_REF,TEST_REF_SEED,threads)
    ref_ci=simultaneous(np.array([ref.mean()]),np.array([ref@ref]),[width_cap],N_REF)[0]
    result={**frozen,'width_reference':ref.mean(),'reference_ci':ref_ci.tolist(),'reference_n':N_REF,'policies':{}}
    for j,cost in enumerate(COSTS):
        mean=totals[j]/N_TEST
        ci=simultaneous(mean,sumsq[j],[1,200,200,width_cap,200+cost],N_TEST)
        row={m:{'mean':v,'ci':i.tolist()} for m,v,i in zip(METRICS,mean,ci)}
        row['conditional_loss']=mean[2]/mean[0]
        row['width_feasible']=bool(ci[3,1]<ref_ci[0])
        result['policies'][str(cost)]=row
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['cifar100','imagenet'])
    p.add_argument('--inputs',type=Path,default=HERE/'inputs')
    p.add_argument('--threads',type=int,default=3)
    a=p.parse_args()
    result=run(a.inputs.resolve(),a.name,a.threads)
    (HERE/('priced_'+a.name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(result['benchmark'],result['reference_ci'],result['price'])
    for k,r in result['policies'].items():
        print(k, 'pass raw admitted width net', *[round(r[m]['mean'],5) for m in METRICS],r['width_feasible'])
