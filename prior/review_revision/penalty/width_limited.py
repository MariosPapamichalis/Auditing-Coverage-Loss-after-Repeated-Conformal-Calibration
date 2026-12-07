"""Post-primary follow-up with no greater width on any list than the c=1 response."""
import argparse
import json
from pathlib import Path

import numpy as np
from run import METRICS, load_tables, simultaneous

N = 200000
SEED = 202612064
HERE = Path(__file__).resolve().parent


def run(root, benchmark, threads):
    from sampler import Simulator
    from audit import flags, parameters
    sim = Simulator(root / benchmark)
    proxy, coverage, width_cap = load_tables(sim)
    phi, _, threshold = parameters(root, benchmark)
    costs = (5, 20)
    totals = np.zeros((2, 5))
    sumsq = totals.copy()
    for off in range(0, N, 2000):
        size = min(2000, N - off)
        bank = sim.bank(size, SEED, 20, threads, off)
        ids, ranks = bank[:, :, 0], bank[:, :, 1]
        passed = 1. - np.clip(flags(phi, ids, ranks, coverage[ids], sim.nrows) - threshold, 0., 1.)
        predicted_loss = proxy[ids[:, :1]] - proxy[ids]
        ref_choice = (passed * predicted_loss - (1. - passed)).argmax(1)
        rows = np.arange(size)
        eligible = sim.width[ids] <= sim.width[ids[rows, ref_choice]][:, None]
        assert eligible.any(1).all()
        for k, cost in enumerate(costs):
            utility = passed * predicted_loss - cost * (1. - passed)
            choice = np.where(eligible, utility, -np.inf).argmax(1)
            assert eligible[rows, choice].all()
            d = coverage[ids[:, 0]] - coverage[ids[rows, choice]]
            p = passed[rows, choice]
            values = np.column_stack([p, d, p*d, sim.width[ids[rows, choice]], p*d-cost*(1.-p)])
            totals[k] += values.sum(0)
            sumsq[k] += (values**2).sum(0)
    out = {'n': N, 'seed': SEED, 'benchmark': benchmark, 'policies':{}}
    for k,cost in enumerate(costs):
        means = totals[k] / N
        # Same componentwise level as the primary family; 20 follow-up coordinates in total.
        ci = simultaneous(means, sumsq[k], [1,200,200,width_cap,200+cost], N)
        row = {name:{'mean':v,'ci':x.tolist()} for name,v,x in zip(METRICS, means, ci)}
        row['conditional_loss'] = means[2] / means[0]
        out['policies'][f'cost_{cost}'] = row
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['cifar100','imagenet'])
    parser.add_argument('--inputs', type=Path, default=HERE/'inputs')
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    result = run(args.inputs.resolve(), args.name, args.threads)
    (HERE / ('width_limited_' + args.name + '.json')).write_text(json.dumps(result, indent=2)+'\n')
    print(args.name, [(k, [round(r[key]['mean'],4) for key in METRICS],r['conditional_loss']) for k,r in result['policies'].items()])
