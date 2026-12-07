"""Finite-reservoir pool selection, and protection from a new sentinel sample.

Usage: python benchmark_pool.py PATH_TO_ARCHIVED_BENCHMARKS
The directory must contain cifar100/{bank,outcomes}.npz and imagenet/
with the same two files. The computation uses only these four inputs.
"""
import argparse
import json
from itertools import combinations, product
from math import ceil
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import betabinom, binom


def ascending_threshold(fraction, p, alpha):
    """Spend alpha honest mass in descending priority, permit boundary ties."""
    h = np.zeros_like(p)
    remaining = alpha
    for index in np.argsort(-fraction, kind="stable"):
        if remaining <= 1e-16 or fraction[index] <= 0:
            break
        mass = min(p[index], remaining)
        h[index] = mass / p[index]
        remaining -= mass
    return h


def suffix_sum(values):
    return np.r_[np.cumsum(values[::-1])[::-1], 0.]


def sentinel_statistic(sentinel_n, coverage_target, family_count, error):
    for rank in range(1, sentinel_n+1):
        if binom.sf(rank-1, sentinel_n, coverage_target) <= error/family_count:
            return rank
    return sentinel_n + 1


def safeguard(cuts_coverage, width, honest, searched, class_count, family_count, n=700):
    # Round sentinel cutoffs up to eligible thresholds. Above the largest
    # eligible cutoff deploy the full set. This preserves inclusion at ties.
    k = sentinel_statistic(n, .90, family_count, .05)
    coverage = np.r_[cuts_coverage, 1.]
    widths = np.r_[width, class_count]
    honest = np.r_[honest, 0.]
    searched = np.r_[searched, 0.]
    cdf_floor = binom.sf(k-1, n, coverage)
    cdf_floor[-1] = 1.
    def restored(mass):
        cdf_out = np.r_[np.cumsum(mass)[:-1], 1.] * cdf_floor
        guarded = np.diff(cdf_out, prepend=0.)
        return dict(probability_modified=np.dot(mass, 1-cdf_floor),
                    mean_original_coverage_pct=np.dot(100*coverage,mass),
                    mean_guarded_coverage_pct=np.dot(100*coverage,guarded),
                    mean_width_original=np.dot(widths,mass),
                    mean_width_guarded=np.dot(widths,guarded),
                    probability_guarded_coverage_below_90=guarded[coverage<.90].sum())
    return dict(sentinel_size=n, menu_protected=family_count, order=k,
                any_score_below_90_analytic_bound=family_count*binom.sf(k-1,n,.90),
                honest=restored(honest), searched=restored(searched))


def inspect(directory, class_count, attempts=20):
    with np.load(directory/'bank.npz') as f:
        assert f['menu'][0] == 'lac'
        enrolled = f['eval_scores'][:, 0]
        public_width = f['eval_widths'][:, 0]
    with np.load(directory/'outcomes.npz') as f:
        target = f['sorted_scores'][:, 0]
    eligible = len(enrolled)
    pool = 700
    k = ceil(.9*(pool+1))
    # One pool is uniformly sampled without replacement from the eligible rows.
    # The rank gap preceding the kth case is beta-binomial on 0..eligible-pool.
    order = np.argsort(enrolled,kind="stable")
    cutoff_values, first = np.unique(enrolled[order], return_index=True)
    widths = public_width[order][first]
    assert np.all(np.diff(widths) >= 0)
    coverage = np.searchsorted(target, cutoff_values, side="right") / len(target)
    order_mass = np.zeros(eligible)
    lo = k-1
    gaps = np.arange(eligible-pool+1)
    order_mass[lo+gaps] = betabinom.pmf(gaps, eligible-pool, k, pool-k+1)
    p = np.add.reduceat(order_mass,first)
    p /= p.sum()
    surv = suffix_sum(p)
    first_above = suffix_sum(p*coverage)
    q = -np.diff(surv**attempts)
    first_mass = -np.diff(first_above * surv**(attempts-1))
    loss_mass = 100 * (first_mass - coverage * q)
    # The sentinel floor may reach cutoffs that have zero calibration mass.
    sentinel = {str(j):safeguard(coverage, widths,p,q,class_count,j) for j in [1,5]}
    # Threshold types with mass below double precision at the chosen cutoff
    # can be dropped in the audit LP (weighted total measured explicitly).
    keep = p >= 1e-18
    excluded = dict(honest_mass=float(p[~keep].sum()),
                    searched_mass=float(q[~keep].sum()),
                    abs_harm_mass_pp=float(np.abs(loss_mass[~keep]).sum()))
    assert max(excluded.values()) < 1e-10,excluded
    p,q,h,coverage,width = (x[keep] for x in (p,q,loss_mass,coverage,widths))
    def calc(flags):
        assert np.dot(p,flags) < .050000001
        passing = np.dot(1-flags,q)
        return dict(audit_size=np.dot(p,flags), detection=np.dot(flags,q),
                    passing_loss_pp=np.dot(1-flags,h)/passing,
                    submitted_coverage_on_passes_pct=np.dot((1-flags)*q,100*coverage)/passing)
    def centered(r, report=False):
        flags = ascending_threshold((h-r*q)/p,p,.05)
        return calc(flags) if report else np.dot(1-flags,h-r*q)
    optimal = brentq(centered,-100.,100.)
    # Monotonic likelihood in cutoff permits lower-tail rejection for detection.
    detector = ascending_threshold(np.arange(len(p),0,-1),p,.05)
    return dict(family="lac",N=pool,k=k, eligible_count=eligible,cases_target=len(target),
                attempts=attempts,omitted_roundoff=excluded,
                no_audit=calc(np.zeros_like(p)),rank_or_seed_has_extra_power=False,
                detection_audit=calc(detector),loss_audit=centered(optimal,True),
                honest_width=np.dot(p,width),submitted_width=np.dot(q,width),
                sentinel=sentinel)


def verify_small_example():
    # Exhaust all pairs of three-row pools from five indices with tied scores.
    scores = np.array([1,2,2,3,4])
    target = np.array([0,1,2,2,2,3,5])
    per_pool = np.array([np.sort(scores[list(pool)])[1]
                         for pool in combinations(range(len(scores)),3)])
    cuts, ids, cnt = np.unique(per_pool,return_inverse=True,return_counts=True)
    p = cnt/len(ids)
    c = np.searchsorted(target,cuts,side="right")/len(target)
    s, b = suffix_sum(p),suffix_sum(p*c)
    q = -np.diff(s**2)
    h = -np.diff(b*s) - c*q
    counted = np.zeros_like(q)
    damage = np.zeros_like(h)
    for i,j in product(ids,repeat=2):
        win=min(i,j)
        counted[win] += 1/len(ids)**2
        damage[win] += (c[i]-c[win])/len(ids)**2
    np.testing.assert_allclose(q,counted,atol=1e-14)
    np.testing.assert_allclose(h,damage,atol=1e-14)

    # Exhaust all length-three sentinel blocks. The middle order statistic
    # is <= a cutoff if at least two fresh cases are at or below it.
    actual=np.zeros(len(cuts))
    for sample in product(target,repeat=3):
        actual += (np.sort(sample)[1]<=cuts)/len(target)**3
    np.testing.assert_allclose(actual,binom.sf(1,3,c),atol=1e-14)


if __name__=="__main__":
    verify_small_example()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    args=parser.parse_args()
    print(json.dumps({case:inspect(args.data/case,labels)
                      for case,labels in [('cifar100',100),('imagenet',1000)]},indent=2))
