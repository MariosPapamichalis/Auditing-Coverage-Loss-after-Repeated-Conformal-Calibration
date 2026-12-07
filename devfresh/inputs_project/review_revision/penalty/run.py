"""Evaluate the frozen rank audit when false reports carry an explicit cost.

Use --inputs to select an alternative copy of the packaged input directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np


COSTS = (0, 1, 5, 20)
METRICS = ('pass', 'raw_loss', 'admitted_loss', 'width', 'net')
N_LISTS = 120000
N_REFERENCE = 60000
LIST_SEED = 202612061
REFERENCE_SEED = 202612062
# Each of 2 benchmarks has 6 policies times 5 coordinates and one width reference.
DELTA = .05 / (2 * (6 * 5 + 1))


def simultaneous(means, squares, spans, n):
    """Two-sided bounded empirical Bernstein, componentwise before Bonferroni."""
    variances = np.maximum(0., (squares - n * means ** 2) / (n - 1))
    z = np.log(4 / DELTA)
    radii = np.sqrt(2 * variances * z / n) + 7 * np.asarray(spans) * z / (3 * (n - 1))
    return np.column_stack((means - radii, means + radii))


def load_tables(sim):
    with (np.load(sim.run / 'bank.npz') as bank,
          np.load(sim.run / 'development_outcomes.npz') as dev,
          np.load(sim.run / 'outcomes.npz') as final):
        assert np.array_equal(bank['menu'], dev['menu'])
        assert np.array_equal(bank['menu'], final['menu'])
        samples = bank['eval_scores']
        width = bank['eval_widths']
        development = np.sort(np.vstack((bank['dev_scores'], dev['sorted_scores'])), axis=0)
        def lookup(ref):
            return np.concatenate([
                100. * np.searchsorted(ref[:, j], samples[:, j], side='right') / len(ref)
                for j in range(samples.shape[1])
            ])
        # Any 361st of 400 is one family's 40th-largest included score.
        largest_cut = np.partition(samples, -40, axis=0)[-40]
        largest_winner = min(width[samples[:, j] <= largest_cut[j], j].max() for j in range(5))
        return lookup(development), lookup(final['sorted_scores']), largest_winner


def run(args):
    from sampler import Simulator
    from audit import flags, parameters
    sim = Simulator(args.inputs / args.name)
    proxy, coverage, max_width = load_tables(sim)
    phi, pivot, threshold = parameters(args.inputs, args.name)
    labels = ['honest', 'original'] + [f'cost_{c}' for c in COSTS]
    totals = {name: np.zeros(len(METRICS)) for name in labels}
    squares = {name: np.zeros(len(METRICS)) for name in labels}
    ref_sum = 0.
    ref_squares = 0.
    for offset in range(0, N_REFERENCE, args.chunk):
        n = min(args.chunk, N_REFERENCE - offset)
        reference = sim.draw(n, REFERENCE_SEED, args.threads, offset)
        widths = sim.width[reference[:, 2]]
        ref_sum += widths.sum()
        ref_squares += widths @ widths
    for offset in range(0, N_LISTS, args.chunk):
        n = min(args.chunk, N_LISTS - offset)
        bank = sim.bank(n, LIST_SEED, 20, args.threads, offset)
        ids = bank[:, :, 0]
        ranks = bank[:, :, 1]
        passed = 1. - np.clip(flags(phi, ids, ranks, coverage[ids], sim.nrows) - threshold, 0., 1.)
        dev_loss = proxy[ids[:, :1]] - proxy[ids]
        policy = {'honest': (np.zeros(n, int), 0), 'original': ((passed * (dev_loss - pivot)).argmax(1), 0)}
        for c in COSTS:
            policy[f'cost_{c}'] = ((passed * dev_loss - c * (1. - passed)).argmax(1), c)
        rows = np.arange(n)
        for label, (choice, cost) in policy.items():
            selected = ids[rows, choice]
            pass_prob = passed[rows, choice]
            d = coverage[ids[:, 0]] - coverage[selected]
            admitted = pass_prob * d
            net = admitted - cost * (1. - pass_prob)
            observations = np.column_stack([pass_prob, d, admitted, sim.width[selected], net])
            totals[label] += observations.sum(0)
            squares[label] += (observations ** 2).sum(0)
    ref_mean = ref_sum / N_REFERENCE
    ref_ci = simultaneous(np.array([ref_mean]), np.array([ref_squares]), [max_width], N_REFERENCE)[0]
    output = {'benchmark': args.name, 'new_pools': N_LISTS, 'width_reference_pools': N_REFERENCE,
              'reference_width': ref_mean, 'reference_width_ci': ref_ci.tolist(), 'width_support_max': max_width,
              'seed': LIST_SEED, 'reference_seed': REFERENCE_SEED, 'individual_delta': DELTA, 'policies':{}}
    for label in labels:
        cost = int(label.split('_')[1]) if label.startswith('cost_') else 0
        means = totals[label] / N_LISTS
        intervals = simultaneous(means, squares[label], [1, 200, 200, max_width, 200 + cost], N_LISTS)
        row = {k: {'mean':m, 'ci': ci.tolist()} for k, m, ci in zip(METRICS, means, intervals)}
        row['conditional_loss'] = means[2] / means[0]
        row['width_feasible'] = bool(intervals[3,1] < ref_ci[0])
        if label == 'honest':
            assert means[1] == means[2] == means[4] == 0.
        output['policies'][label] = row
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['cifar100','imagenet'])
    parser.add_argument('--inputs', type=Path, default=Path(__file__).resolve().parent/'inputs')
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--chunk', type=int, default=2000)
    args = parser.parse_args()
    result = run(args)
    path = Path(__file__).with_name(args.name + '.json')
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(result['benchmark'], result['reference_width_ci'])
    for label, row in result['policies'].items():
        print(label, 'raw, admitted, pass, conditional, width, net', *[round(row[k]['mean'], 5) for k in ['raw_loss','admitted_loss','pass']], round(row['conditional_loss'], 5), round(row['width']['mean'], 5), round(row['net']['mean'], 5), row['width_feasible'])
