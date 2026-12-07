"""Re-optimize the submitting analyst for each half of the scenario outcome cohort.

Run one parent study per process. Inputs contain the published audit tables and the
true-score grid identities of the scenario cases only. No access to the operator reserve.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
STUDIES = {"bank": (6178, 7413911), "imagenetv2": (4000, 7413912)}
N_POOLS = 100000
PRICE = .01
FEE = .0001
DELTA = .00025

def risk_table(scores):
    """Empirical probability of missing the true label at each of the five x 256 cutoffs."""
    risk = []
    assert scores.ndim == 2 and scores.shape[1] == 5
    for family in range(5):
        code = scores[:, family].astype(int) - family * 256
        assert code.min() >= 0 and code.max() < 256
        risk.append(1-np.bincount(code, minlength=256).cumsum()/len(code))
    return np.concatenate(risk)

def half_indices(tag, n):
    ids = np.arange(n)
    if tag == "imagenetv2":
        ids = np.random.default_rng(7413901).permutation(n)
    return [ids[:n//2], ids[n//2:]]

def response(flags, risk, eligible):
    loss = risk - risk[:, :1]
    payoff = np.where(eligible, (1-flags)*loss + PRICE*flags, -np.inf)
    worst = payoff.max(axis=1)
    assert np.all((0<=worst) & (worst<=1))
    ties = payoff >= worst[:, None]-1e-12
    adverse_flag = np.where(ties, flags, -np.inf).max(axis=1)
    return worst, adverse_flag

def bracket(a, span):
    n = len(a)
    x = float(a.mean())
    z = np.log(2/DELTA)
    radius = np.sqrt(2*a.var(ddof=1)*z/n) + 7*span*z/(3*(n-1))
    return dict(mean=100*x, lo=100*(x-radius), hi=100*(x+radius))

def load_policy(root, tag):
    from policy_io import read_policy
    return read_policy(root,tag)

def run(tag):
    src = HERE.parent / tag
    sys.path.insert(0, str(src))
    from panel import FeatureGame

    n, seed = STUDIES[tag]
    params, tables = load_policy(src, tag)
    scores = np.load(src/'scenario_ids.npy')
    assert scores.shape==(n,5)
    case_sets = half_indices(tag, n)
    risk = [risk_table(scores[ix]) for ix in case_sets]
    expected = np.load(src/('outcomes.npz' if tag=='imagenetv2' else 'scenario.npz'))['risk']
    assert np.max(np.abs(sum(r*len(i)/n for r,i in zip(risk,case_sets))-expected))<1.e-12
    game = FeatureGame(SimpleNamespace(data=src/'enroll.npz', N=160, n=96, k=91, B=20, design='shared', threads=2))
    raw = [[], []]
    for ids, ranks in game.blocks(N_POOLS, seed):
        flags = {mode:np.clip(game.flags(ids,ranks,params[mode],tables[mode],mode),0.,1.)
                 for mode in ('fresh','rank')}
        eligible = game.cost[ids]<=game.cost[ids[:,:1]]
        for j, lookup in enumerate(risk):
            fresh, ff = response(flags['fresh'],lookup[ids],eligible)
            rank, fr = response(flags['rank'],lookup[ids],eligible)
            raw[j].append(np.column_stack([fresh-rank,1-ff,1-fr]))
    rep = []
    for i, blocks in enumerate(raw):
        a=np.concatenate(blocks)
        assert len(a)==N_POOLS
        gross=bracket(a[:,0],2)
        rec=dict(gross_gain_pp=gross,net_gain_pp={k:v-100*FEE for k,v in gross.items()},
                 fresh_delivery_pct=bracket(a[:,1],1),rank_delivery_pct=bracket(a[:,2],1),
                 n_cases=len(case_sets[i]),n_pools=len(a))
        for key in ('fresh_delivery_pct','rank_delivery_pct'):
            rec[key]['hi']=min(100.,rec[key]['hi']);rec[key]['lo']=max(0.,rec[key]['lo'])
        rec['passes']=bool(rec['net_gain_pp']['lo']>0 and min(rec['fresh_delivery_pct']['lo'],rec['rank_delivery_pct']['lo'])>=80)
        rep.append(rec)
    out=dict(study=tag,half_results=rep,case_sha256=hashlib.sha256((src/'scenario_ids.npy').read_bytes()).hexdigest())
    (HERE/(tag+'_halves.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=1))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',choices=STUDIES)
    run(p.parse_args().study)
