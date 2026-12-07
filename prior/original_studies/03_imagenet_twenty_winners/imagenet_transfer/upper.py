"""Independent finite-population upper certificate for the twenty declared winners.

Call after the freeze and target calibration. Only the strongest auditor's bound
is tested. This procedure permits the analyst to know every true candidate
coverage and to choose rules of any width.
"""
import json
from pathlib import Path

import numpy as np

SEED = 7419503
NUM_BUNDLES = 400000
NUM_HONEST = 200000
ALPHA = 0.05
PIVOTS = np.arange(41, dtype=float) / 10
DELTA = 0.002


def upper_radius(variance, span, n, error):
    log_factor = np.log(2 / error)
    return np.sqrt(2 * variance * log_factor / n) + 7 * span * log_factor / (3 * (n - 1))


def interpolated_bound(pivots, residuals, direct_upper):
    # For every selection policy the expected centered payoff is affine in r.
    # Interpolate simultaneous upper bounds at adjacent pivots to get its zero.
    best = direct_upper
    for j in range(len(pivots)-1):
        if residuals[j] > 0 and residuals[j+1] <= 0:
            ratio = residuals[j] / (residuals[j] - residuals[j+1])
            best = min(best, pivots[j] + ratio*(pivots[j+1]-pivots[j]))
    return float(best)


def certificate(simulator, coverage, oracle_rejection, threads=4, batch_size=2000):
    """Conditional on the primary frozen calibration bank; q maps (ids, ranks) to flags."""
    honest = []
    for off in range(0, NUM_HONEST, batch_size):
        n = min(batch_size, NUM_HONEST - off)
        bank = simulator.bank(n, SEED, 1, threads, offset=NUM_BUNDLES + off)
        ids, ranks = bank[:, 0, 0], bank[:, 0, 1]
        honest.append(np.asarray(oracle_rejection(ids, ranks)).reshape(-1))
    honest = np.concatenate(honest)
    assert honest.shape == (NUM_HONEST,) and np.all((honest >= 0) & (honest <= 1))
    honest_upper = honest.mean() + upper_radius(honest.var(ddof=1), 1, NUM_HONEST, DELTA/4)
    thinning = min(1.0, ALPHA / honest_upper)
    num_quantities = len(PIVOTS) + 1
    sums = np.zeros(num_quantities)
    squares = np.zeros(num_quantities)
    for off in range(0, NUM_BUNDLES, batch_size):
        n = min(batch_size, NUM_BUNDLES - off)
        bank = simulator.bank(n, SEED, 20, threads, offset=off)
        ids, ranks = bank[:, :, 0], bank[:, :, 1]
        cov = coverage[ids]
        diff = cov[:, :1] - cov
        passes = 1 - thinning * oracle_rejection(ids, ranks)
        results = np.empty((n, num_quantities))
        for j, pivot in enumerate(PIVOTS):
            results[:, j] = np.max(passes * (diff - pivot), axis=1)
        results[:, -1] = np.min(passes, axis=1)
        sums += results.sum(axis=0)
        squares += np.einsum('ij,ij->j', results, results)
    means = sums / NUM_BUNDLES
    variance = np.maximum(0, (squares - sums * means)/(NUM_BUNDLES - 1))
    # First candidate has D=0; it lower-bounds every maximum by -r. D<=100.
    spans = np.r_[100+PIVOTS, 1.0]
    errors = np.r_[np.repeat(DELTA/(2*len(PIVOTS)),len(PIVOTS)), DELTA/4]
    radius = upper_radius(variance, spans, NUM_BUNDLES, errors)
    pass_lower = max((1-ALPHA)**20, means[-1]-radius[-1])
    positive_bounds = means[:-1]+radius[:-1]
    bounds = PIVOTS+np.where(positive_bounds>0,positive_bounds/pass_lower,positive_bounds)
    best = int(np.argmin(bounds))
    return dict(upper_pp=float(bounds[best]),
                interpolated_upper_pp=interpolated_bound(PIVOTS, positive_bounds, bounds[best]), pivot_pp=float(PIVOTS[best]),
                upper_at_pivots=bounds.tolist(), pivots=PIVOTS.tolist(),
                size_raw=float(honest.mean()), size_raw_upper=float(honest_upper),
                thinning=float(thinning), size_upper=float(thinning*honest_upper),
                pass_lower=float(pass_lower), excess_means=means[:-1].tolist(),
                excess_radii=radius[:-1].tolist(), min_pass_mean=float(means[-1]),
                min_pass_radius=float(radius[-1]), n=NUM_BUNDLES, n_honest=NUM_HONEST,
                delta=DELTA, seed=SEED)


def main():
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from imagenet_transfer.study import flags, load_problem, phi_oracle
    simulator, _, coverage = load_problem()
    auditor = phi_oracle()
    threshold = json.loads((root/'imagenet_transfer/calibration.json').read_text())['oracle']

    def reject(ids, ranks):
        raw = flags(auditor, ids, ranks, coverage[ids], simulator.nrows)
        return np.clip(raw-threshold, 0.0, 1.0)

    result = certificate(simulator, coverage, reject, threads=3)
    path = root/'imagenet_transfer/upper_result.json'
    path.write_text(json.dumps(result, indent=2)+'\n')
    print({key:result[key] for key in ('upper_pp','size_raw','size_raw_upper','thinning','size_upper','pivot_pp','pass_lower')})


if __name__ == '__main__':
    main()
