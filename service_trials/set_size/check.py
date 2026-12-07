"""Simulate width-priced losses on previously evaluated cohorts with the released audit engine."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PRICES = [0, .01, .05, .10]
FITS = ['service', 'plain']
RECORDS = ['fresh', 'rank']
N_LISTS = 250_000
DELTA = .0001
PI = .10
DELAY = .01
RANK_FEE = .0001


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def radius(obs, support):
    n = len(obs)
    assert np.ptp(obs) <= support + 1e-9
    t = np.log(2/DELTA)
    return np.sqrt(2*obs.var(ddof=1)*t/n) + 7*support*t/(3*(n-1))


def run(root, name):
    folder = root/name
    sys.path.insert(0, str(folder))
    from panel import FeatureGame
    bank = name == 'bank'
    seed = 7263812 if bank else 7263811
    policy_file = folder/('fitted.npz' if bank else 'policies.npz')
    metadata = json.loads((folder/('SEAL.json' if bank else 'seal.json')).read_text())
    assert metadata['record' if bank else 'sources'][policy_file.name] == digest(policy_file)
    pars = {k:np.asarray(v) for k,v in metadata['pars'].items()}
    policy = np.load(policy_file, allow_pickle=False)
    outcome_file = folder/('scenario.npz' if bank else 'outcomes.npz')
    with np.load(outcome_file, allow_pickle=False) as cohort:
        risk = cohort['risk']
        width = cohort['metric_width' if bank else 'width']
    game = FeatureGame(SimpleNamespace(data=folder/'enroll.npz', k=91, n=96, N=160, B=20, design='shared', threads=3))
    allowed_pairs = game.cost[:,None] <= game.cost[None,:]
    penalty = {p: risk + p*width for p in PRICES}
    upper = {}
    for p, score in penalty.items():
        most = np.max((score[:,None]-score[None,:])[allowed_pairs])
        upper[p] = max(DELAY, most)
    assert np.all(np.isfinite(list(upper.values())))
    probs = np.arange(len(risk),dtype='i')[:,None] + np.zeros((1,70),dtype='i')
    possible_ranks = np.broadcast_to(np.arange(91,161,dtype='i'), probs.shape)
    flag_tables = {}
    for key in FITS:
        for mode in RECORDS:
            col = mode if key=='service' and bank else mode+'_'+key
            flag_tables[key,mode]=np.clip(game.flags(probs,possible_ranks,pars,policy[col],mode),0,1)
    bags = {(key,p):[] for key in FITS for p in PRICES}
    for ids, ranks in game.blocks(N_LISTS,seed):
        permitted = game.cost[ids] <= game.cost[ids[:,[0]]]
        assert np.all(permitted[:,0]) and np.all((ranks>=91)&(ranks<=160))
        losses = {p: x[ids] - x[ids[:,[0]]] for p,x in penalty.items()}
        for key in FITS:
            metrics = {p:{} for p in PRICES}
            for mode in RECORDS:
                flags = flag_tables[key,mode][ids,ranks-91]
                for p,D in losses.items():
                    value = np.where(permitted, (1-flags)*D + DELAY*flags,-np.inf)
                    worst=value.max(1)
                    assert np.all(worst>=0) and np.all(worst<=upper[p]+1e-10)
                    high_flag=np.where(value>=worst[:,None]-1e-12,flags,-np.inf).max(1)
                    metrics[p][mode]=((1-PI)*DELAY*flags[:,0]+PI*worst,
                                      1-((1-PI)*flags[:,0]+PI*high_flag))
            for p in PRICES:
                fresh,rank=metrics[p]['fresh'],metrics[p]['rank']
                bags[key,p].append(np.column_stack((fresh[0]-rank[0]-RANK_FEE,fresh[1],rank[1])))
    rows=[]
    for (key,p), chunks in bags.items():
        obs = np.concatenate(chunks,axis=0)
        assert len(obs)==N_LISTS
        gain=obs[:,0]*100
        interaction_span=200*((1-PI)*DELAY+PI*upper[p])
        mean=float(gain.mean())
        rad=float(radius(gain,interaction_span))
        rows.append(dict(fit=key, width_cost=p, gain_pp=mean, gain_lo=mean-rad, gain_hi=mean+rad,
                         fresh_delivery_lower=float(obs[:,1].mean()-radius(obs[:,1],1)),
                         rank_delivery_lower=float(obs[:,2].mean()-radius(obs[:,2],1)),
                         paired_support_pp=interaction_span))
    return dict(cohort=name, n_lists=N_LISTS, monte_carlo_seed=seed, protocol_digest=digest(Path(__file__).with_name("PROTOCOL.md")),
                data_hashes={pp.name:digest(pp) for pp in (policy_file,outcome_file,folder/'enroll.npz')},rows=rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('name',choices=['bank','imagenetv2'])
    parser.add_argument('--root',type=Path,required=True)
    loc=Path(__file__).resolve().parent
    args=parser.parse_args()
    result=run(args.root.resolve(),args.name)
    (loc/(args.name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    for row in result['rows']:
        print(result['cohort'],row,flush=True)
