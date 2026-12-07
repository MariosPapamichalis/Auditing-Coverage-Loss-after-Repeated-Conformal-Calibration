"""Operating points for a release audit. Higher scores indicate stronger evidence of search.

The sampling unit is a whole release bundle. Resampling keeps method, procedure,
and honest/searched outcomes paired whenever their underlying bundle is shared.
Conditioning on a fixed benchmark split treats repeated use of its cases as part
of the design. These intervals do not describe uncertainty over drawing new
benchmark cases, datasets or model checkpoints.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    tie_probability: float


def _score_vector(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0 or np.isnan(scores).any():
        raise ValueError("expected a nonempty vector of scores without NaNs")
    return scores


def fit_operating_point(null_scores, target_fpr=.05):
    """Lock a threshold and acceptance coin using only honest development releases.

    Alarm on scores greater than the threshold and on a fraction of scores tied
    at it. At an attained knot the lower boundary is used, with zero mass on
    that boundary. The fitted empirical FPR equals the requested target, up to
    floating point precision. New releases can have a different FPR.
    """
    null = _score_vector(null_scores)
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be strictly between zero and one")
    desired = target_fpr * len(null)
    idx = min(int(np.floor(desired)), len(null)-1)
    cutoff = float(np.partition(null, len(null)-1-idx)[len(null)-1-idx])
    above = np.count_nonzero(null > cutoff)
    equal = np.count_nonzero(null == cutoff)
    return OperatingPoint(cutoff, float(np.clip((desired-above)/equal, 0., 1.)))


def alarm_probabilities(scores, point):
    """Per-release alarm probabilities, integrating the tie coin exactly."""
    scores = _score_vector(scores)
    return (scores > point.threshold).astype(float) + point.tie_probability * (scores == point.threshold)


def roc_at_fpr(null_scores, search_scores, target_fpr=.05):
    """Descriptive TPR at the matched empirical FPR, interpolating tied-score ROC knots."""
    point = fit_operating_point(null_scores, target_fpr)
    return float(alarm_probabilities(search_scores, point).mean())


class _WeightedRank:
    """Weighted null thresholds and alarm means without re-sorting each draw."""

    def __init__(self, scores):
        values, inverse = np.unique(_score_vector(scores), return_inverse=True)
        self.levels = values[::-1]
        self.indices = len(values) - 1 - inverse

    def cumulative(self, weights):
        counts = np.bincount(self.indices, weights=weights, minlength=len(self.levels))
        return np.r_[0., counts.cumsum()]

    def point(self, totals, target_fpr):
        desired = target_fpr * totals[-1]
        idx = np.searchsorted(totals[1:], desired, side='right')
        tie = (desired - totals[idx]) / (totals[idx+1] - totals[idx])
        return OperatingPoint(float(self.levels[idx]), float(np.clip(tie, 0., 1.)))

    def rate(self, totals, point):
        # Negating the descending levels gives ascending order for searchsorted.
        a = np.searchsorted(-self.levels, -point.threshold, side='left')
        b = np.searchsorted(-self.levels, -point.threshold, side='right')
        return (totals[a] + point.tie_probability * (totals[b]-totals[a])) / totals[-1]


def conformal_alarm_probabilities(reference, scores, target_fpr=.05):
    """Randomized upper-tail rank against an independent honest reference bank.

    Conditional on reference and observation, the p-value is obtained by mixing
    uniformly over the tied rank block, including the observation itself.
    Under exchangeability with the bank this p-value is marginally uniform.
    """
    reference = np.sort(_score_vector(reference))
    scores = _score_vector(scores)
    lo = np.searchsorted(reference, scores, side='left')
    hi = np.searchsorted(reference, scores, side='right')
    return np.clip((target_fpr*(len(reference)+1) - (len(reference)-hi))/(hi-lo+1), 0., 1.)


HARM_TERMS = ('miss','miss_and_loss_gt2','miss_times_loss_pp','miss_times_signed_gap_pp',
              'miss_times_positive_shortfall_pp','loss_gt2','loss_pp','signed_gap_pp',
              'positive_shortfall_pp')
HARM_LABELS = ('<=0','(0,1]','(1,2]','>2')


def _harm_totals(result, w, method, keep, risks, groups):
    """Compute linear means before pooling strata or dividing by a denominator."""
    mass = w / w.sum()
    mass_miss = mass * (1-keep)
    severe,loss,gap,shortfall=risks.T
    result[0][method] = [mass_miss.sum(), *(mass_miss @ risks), *(mass @ risks)]
    # Each row stores population share, randomized alarm share, paired loss,
    # signed nominal gap, and positive nominal shortfall within this bin.
    vals=(mass,mass*keep,mass*loss,mass*gap,mass*shortfall)
    result[1][method]=np.stack([np.bincount(groups,weights=v,minlength=4) for v in vals],axis=1)


def bootstrap_stratum(reference_scores, test_scores, *, target_fpr=.05, n_boot=2000,
                      seed=77501, resample_reference=False, paired_coverages=None):
    """One benchmark stratum, complete release bundles and honest reference bank.

    reference_scores has shape [n_independent_reference_bundles, n_auditors].
    test_scores has shape [n_independent_test_bundles, n_search_budgets, n_auditors].
    Budget column zero is the one-shot null. Every auditor and budget for a
    test bundle uses the same resampling weight. Random score ties are
    integrated exactly. The held-out matched procedure recomputes a threshold
    from honest test releases for each auditor in each bootstrap replicate.
    The separately reported locked procedure uses its independent reference
    bank via the finite-sample randomized conformal tail rank. If requested,
    its bootstrap also resamples whole reference bundles
    independently of the test bundles and keeps auditors on each bundle paired.
    """
    reference = np.asarray(reference_scores, dtype=float)
    test = np.asarray(test_scores, dtype=float)
    if reference.ndim != 2 or test.ndim != 3 or min(reference.shape+test.shape) == 0:
        raise ValueError('reference must be [bundles, auditors], test [bundles, budgets, auditors]')
    if reference.shape[1] != test.shape[2] or not 0 < target_fpr < 1 or n_boot < 2:
        raise ValueError('check auditor dimension, requested FPR, and bootstrap size')
    n, budgets, methods = test.shape
    r = len(reference)
    reference_ranks = [_WeightedRank(reference[:, j]) for j in range(methods)]
    test_ranks = [[_WeightedRank(test[:, k, j]) for j in range(methods)] for k in range(budgets)]
    matched_points = [fit_operating_point(test[:, 0, j], target_fpr) for j in range(methods)]
    locked_alarms = np.stack([np.column_stack([
        conformal_alarm_probabilities(reference[:,j],test[:,k,j],target_fpr)
        for j in range(methods)]) for k in range(budgets)],axis=1)
    matched_alarms = np.stack([np.column_stack([alarm_probabilities(test[:, k, j], matched_points[j])
                                                for j in range(methods)]) for k in range(budgets)], axis=1)
    locked_draws = np.empty((n_boot, budgets, methods))
    matched_draws = np.empty_like(locked_draws)
    ref_maps = {}
    for k in range(budgets):
        for j in range(methods):
            levels=-test_ranks[k][j].levels
            ref_levels=-reference_ranks[j].levels
            ref_maps[k,j]=(np.searchsorted(ref_levels,levels,'left'),
                           np.searchsorted(ref_levels,levels,'right'))
    fixed_reference_totals=[rk.cumulative(np.ones(r)) for rk in reference_ranks]
    seeds = np.random.SeedSequence(seed).spawn(2)
    rng, ref_rng = map(np.random.default_rng, seeds)
    harm={}
    if paired_coverages is not None:
        c1,c20=np.asarray(paired_coverages,dtype=float)
        if c1.shape!=(n,) or c20.shape!=(n,) or not np.isfinite([c1,c20]).all():
            raise ValueError('paired_coverages expects two finite length-n coverage arrays')
        loss=100*(c1-c20)
        gap=100*(.90-c20)
        groups=harm_bins(loss)
        risks=np.column_stack([groups==3,loss,gap,np.maximum(gap,0)])
        points=np.empty((methods,len(HARM_TERMS)))
        bin_points=np.empty((methods,4,5))
        h_draws=np.empty((n_boot,methods,len(HARM_TERMS)))
        bin_draws=np.empty((n_boot,methods,4,5))
        for j in range(methods):
            _harm_totals((points,bin_points),np.ones(n),j,locked_alarms[:,-1,j],risks,groups)
        harm=dict(harm_points=points,harm_draws=h_draws,bin_points=bin_points,bin_draws=bin_draws)
    for i in range(n_boot):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        if resample_reference:
            wr = np.bincount(ref_rng.integers(r, size=r), minlength=r)
            ref_totals = [rk.cumulative(wr) for rk in reference_ranks]
        else:
            ref_totals = fixed_reference_totals
        for j in range(methods):
            null = test_ranks[0][j]
            totals = null.cumulative(w)
            matched = null.point(totals, target_fpr)
            ref = ref_totals[j]
            for k in range(budgets):
                ranks = test_ranks[k][j]
                cdf = totals if k == 0 else ranks.cumulative(w)
                matched_draws[i,k,j] = ranks.rate(cdf, matched)
                lo,hi=ref_maps[k,j]
                probs=np.clip((target_fpr*(r+1)-ref[lo])/(ref[hi]-ref[lo]+1),0,1)
                locked_draws[i,k,j] = np.diff(cdf)@probs/n
                if paired_coverages is not None and k==budgets-1:
                    _harm_totals((h_draws[i],bin_draws[i]),w,j,probs[ranks.indices],risks,groups)
    return dict(locked_rates=locked_alarms.mean(0), matched_rates=matched_alarms.mean(0),
                locked_draws=locked_draws, matched_draws=matched_draws,
                locked_alarms=locked_alarms, matched_alarms=matched_alarms,
                matched_points=matched_points, n_reference=r, n_test=n, **harm)


def harm_bins(paired_loss_pp):
    """Cuts on percentage points; rounding only prevents binary error at 1 or 2."""
    x = np.round(np.asarray(paired_loss_pp, dtype=float), 10)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('paired coverage loss must be a finite vector')
    return np.searchsorted([0., 1., 2.], x, side='left')


def interval(draws):
    return np.quantile(draws, [.025, .975], axis=0)


def wilson_count(count, n):
    """Two-sided 95% Wilson score interval for observed binary alarms."""
    if not n:
        return (np.nan, np.nan)
    z = 1.959963984540054
    p = count/n
    scale = 1 + z*z/n
    center = (p+z*z/(2*n))/scale
    marginal = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return max(0., center-marginal), min(1., center+marginal)


def harm_table(coverage_1, coverage_20, test_alarms_20, methods, *, n_boot=2000,
               seed=77541, target_coverage=.90):
    """Descriptive stratification by observed paired coverage loss on fresh cases.

    Rates integrate the predeclared tie coin. A single coupled tie-uniform
    draw per bundle yields a binary detection count and Wilson interval for
    that randomized audit. The paired intervals use integrated probabilities
    and resample all methods and outcomes on the same whole bundles. Thresholds
    are treated as locked. Delta columns compare the second auditor to the first.
    The observed loss used to form a bin is noisy for a finite case batch.
    """
    c1, c20 = (np.asarray(x, dtype=float) for x in (coverage_1, coverage_20))
    alarms = np.asarray(test_alarms_20, dtype=float)
    if c1.ndim != 1 or c20.shape != c1.shape or alarms.shape != (len(c1),len(methods)):
        raise ValueError('expect paired bundle coverage vectors and [bundles, auditors] alarms')
    if len(methods) < 2 or any(np.any((x<0)|(x>1)|~np.isfinite(x)) for x in (c1,c20,alarms)):
        raise ValueError('require two auditors and finite coverages/alarms in [0,1]')
    loss = 100*(c1-c20)
    gap = 100*(target_coverage-c20)
    bins = harm_bins(loss)
    rng, coin_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    coins = coin_rng.random(len(c1))[:,None] < alarms
    results = []
    for b, label in enumerate(('<=0','(0,1]','(1,2]','>2')):
        ids = np.flatnonzero(bins==b)
        n = len(ids)
        row = dict(bin=label,bundles=n,share=n/len(c1))
        if n:
            # The nominal gap is signed. Its positive part is a target shortfall.
            features = np.column_stack([loss, gap, np.maximum(0,gap), alarms,
                                        alarms[:,1]-alarms[:,0]])[ids]
            means = features.mean(0)
            boot = np.empty((n_boot,features.shape[1]))
            for start in range(0,n_boot,32):
                block = min(32,n_boot-start)
                samples = rng.integers(n,size=(block,n))
                boot[start:start+block] = features[samples].mean(1)
            lo, hi = interval(boot)
            names = ['mean_paired_loss_pp','mean_nominal_gap_pp','mean_positive_shortfall_pp',
                     *['alarm_rate_'+m for m in methods],'paired_alarm_gain_second_minus_first']
            for j,key in enumerate(names):
                row[key]=float(means[j]);row[key+'_low']=float(lo[j]);row[key+'_high']=float(hi[j])
            for j,m in enumerate(methods):
                hits = int(coins[ids,j].sum())
                low,high = wilson_count(hits,n)
                row['randomized_count_'+m]=hits
                row['wilson_low_'+m]=low;row['wilson_high_'+m]=high
        results.append(row)
    return results
