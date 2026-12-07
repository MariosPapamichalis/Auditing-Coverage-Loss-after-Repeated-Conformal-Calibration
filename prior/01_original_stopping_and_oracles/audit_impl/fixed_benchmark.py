"""Exact audit benchmarks for minimum selection among independent subsets of one iid pool.

Under the honest null, select the kth score of a uniformly random size-n subset from
an iid continuous sample of N. Under search, select the smallest kth score among B
independently resampled subsets of that same pool. All arrays are indexed by rank 1..N.
Analysis is by probability law, without benchmark labels or a fitted audit model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import betainc, betaincinv, betaln, gammaln
from scipy.stats import betabinom


def log_choose(a, b):
    return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def single_rank_pmf(N, n, k):
    r = np.arange(k, N - n + k + 1)
    log_mass = log_choose(r - 1, k - 1) + log_choose(N - r, n - k) - log_choose(N, n)
    mass = np.exp(log_mass)
    mass /= mass.sum()
    return r, mass


def minimum_pmf(mass, attempts):
    greater_eq = np.minimum(1., np.cumsum(mass[::-1])[::-1])
    greater = np.r_[greater_eq[1:], 0.]
    # a**B-b**B=(a-b) sum_j a**(B-1-j) b**j avoids cancellation.
    factor = sum(greater_eq ** (attempts - 1 - j) * greater ** j for j in range(attempts))
    out = mass * factor
    if not np.isclose(out.sum(), 1., atol=1e-11, rtol=0):
        raise ValueError('Minimum-rank probability mass failed to sum to one')
    return out / out.sum()


def discrete_np(null, alternative, values, fpr):
    # MLR justification: r_B(r)/r_1(r) is decreasing in r. The
    # beta-order-statistic and binomial kernels preserve monotone likelihood ratios.
    i = min(np.searchsorted(np.cumsum(null), fpr), len(null) - 1)
    base = float(np.sum(null[:i]))
    if null[i] == 0:
        fraction = 0.
    else:
        fraction = float(np.clip((fpr - base) / null[i], 0, 1))
    achieved_fpr = base + fraction * float(null[i])
    return {
        'reject_below': int(values[i]),
        'reject_at_boundary_with_probability': fraction,
        'achieved_fpr': achieved_fpr,
        'power': float(np.sum(alternative[:i]) + fraction * alternative[i]),
    }


def discrete_auc(null, alternative):
    null_greater = np.r_[np.cumsum(null[::-1])[::-1][1:], 0.]
    return float(alternative @ (null_greater + .5 * null))


def benchmark(N=700, n=400, k=361, fresh=1000, attempts=(1, 2, 5, 20, 50), fpr=.05):
    if not 1 <= k <= n <= N or not 0 < fpr < 1 or fresh < 1 or min(attempts) < 1:
        raise ValueError('Invalid design')
    rank, p0 = single_rank_pmf(N, n, k)
    h = np.arange(fresh + 1)
    # H|R is beta-binomial following U|R ~ Beta(R,N+1-R), H|U ~ Bin(fresh,U).
    log_kernel = (log_choose(fresh, h)[None, :]
                  + betaln(rank[:, None] + h, N + 1 - rank[:, None] + fresh - h)
                  - betaln(rank, N + 1 - rank)[:, None])
    kernel = np.exp(log_kernel)
    if not np.allclose(kernel.sum(1), 1., atol=5e-10, rtol=0):
        raise ValueError('Fresh-rank kernel failed normalization')
    kernel /= kernel.sum(1, keepdims=True)
    fresh0 = p0 @ kernel
    if not np.allclose(fresh0, betabinom.pmf(h, fresh, k, n + 1 - k), atol=3e-11, rtol=1e-9):
        raise ValueError('Fresh null is inconsistent with an unselected calibration sample')
    u_boundary = float(betaincinv(k, n + 1 - k, fpr))
    result = {
        'design': dict(pool=N, subset=n, order_statistic=k, independent_fresh_examples=fresh,
                       attempts=list(attempts), fpr=fpr),
        'scope': 'continuous fixed score, one underlying iid population, independent uniform subsets (overlap by chance), smallest threshold submitted, no adaptive data generation',
        'observables': {
            'pool_rank': 'R is the submitted threshold rank among all N private-pool examples; requires disclosing/accessing the full private pool.',
            'fresh_only': 'H is the number out of fresh independent labeled examples with true-label score at or below the submitted threshold.',
            'known_F_only': 'U is the exact population coverage F(T); the population score CDF is known.',
            'rank_plus_fresh': 'Power equals pool_rank. Conditional on pool rank, U and H have the same laws under honest and search.',
            'rank_plus_known_F': 'Power equals pool_rank. R is sufficient for this comparison in the joint (R,U,H) experiment.',
            'universal_ceiling': 'With exchangeable independent attempts conditional on the pool, flagging any chosen attempt implies at least one trial can be flagged. Conditional independence given the pool and shared audit randomness followed by Jensen bounds rejection probability by 1-(1-fpr)^B. Discrete rank tests can fall below this bound.',
            'known_F_upper_bound': 'The U-only optimal power bounds any audit observing only the submitted threshold and any independent fresh score sample from the same distribution, with no access to the private pool. If the pool rank is visible the appropriate upper bound is rank power.',
        },
        'rank_support': rank.tolist(),
        'rank_null_mass': p0.tolist(),
        'fresh_null_mass_by_count': fresh0.tolist(),
        'rows': []
    }
    for B in attempts:
        p = minimum_pmf(p0, B)
        pf = p @ kernel
        rank_test = discrete_np(p0, p, rank, fpr)
        fresh_test = discrete_np(fresh0, pf, h, fpr)
        u_test = float(p @ betainc(rank, N + 1 - rank, u_boundary))
        row = {
            'B': B,
            'rank_alternative_mass': p.tolist(),
            'fresh_alternative_mass_by_count': pf.tolist(),
            'best_of_B_universal_ceiling': -float(np.expm1(B * np.log1p(-fpr))),
            'mean_coverage': float(p @ rank / (N + 1)),
            'pool_rank': rank_test, 'fresh_only': fresh_test,
            'known_F_only': {'reject_below': u_boundary, 'achieved_fpr': fpr, 'power': u_test},
            'rank_plus_fresh_power': rank_test['power'],
            'rank_plus_known_F_power': rank_test['power'],
            'rank_auc': discrete_auc(p0, p),
            'fresh_auc': discrete_auc(fresh0, pf),
            'known_F_auc': float(p @ betabinom.cdf(k - 1, n, rank, N + 1 - rank)),
        }
        row['roc'] = []
        for a in sorted(set((.01, .025, fpr, .10, .20, .50, .90))):
            cutoff = betaincinv(k, n + 1 - k, a)
            row['roc'].append({'fpr': a, 'pool_rank_power': discrete_np(p0, p, rank, a)['power'],
                               'fresh_power': discrete_np(fresh0, pf, h, a)['power'],
                               'known_F_power': float(p @ betainc(rank, N + 1 - rank, cutoff))})
        if fresh_test['power'] > u_test + 2e-9 or u_test > rank_test['power'] + 2e-9:
            raise ValueError('Data-processing ordering violated')
        result['rows'].append(row)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'audit_results' / 'fixed_theory.json')
    args = parser.parse_args()
    results = benchmark()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    for s in results['rows']:
        print(s['B'], *(f'{x:.6f}' for x in (s['mean_coverage'], s['fresh_only']['power'], s['known_F_only']['power'], s['pool_rank']['power'])))
