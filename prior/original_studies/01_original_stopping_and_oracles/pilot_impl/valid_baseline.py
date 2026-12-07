"""Finite-sample marginal coverage ranks for pre-specified conformal scores.

Rows within each calibration sample must be IID (or the continuous-IID
order-statistic law must otherwise hold). Samples may overlap across attempts;
scores may be arbitrarily correlated. Score choice and attempt choice must be
global, before seeing the future test point. Ties only make coverage larger
when thresholding with <=. The extended rank n+1 denotes the full set.
"""

import math
from numbers import Integral

import numpy as np
from scipy.special import betainc, betaincinv


def _positive_integer(value, name):
    if not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def cp_rank(n, coverage=0.9):
    """One-based split-conformal rank for an independently fixed score."""
    n = _positive_integer(n, "n")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between zero and one")
    return math.ceil((n + 1) * coverage)


def coverage_lower_bound(n, rank, L):
    """Lower bound on expected minimum true coverage across L candidates.

    For an ordinary calibrated threshold of rank k, its true coverage has
    CDF bounded by G = Beta(k,n+1-k).cdf. Union-bound the L lower-tail
    events and integrate [1-L*G(u)]_+ from zero to one. Integration by
    parts yields the truncated first moment implemented below. No joint
    independence among the L candidates is needed.
    """
    n = _positive_integer(n, "n")
    rank = _positive_integer(rank, "rank")
    L = _positive_integer(L, "L")
    if rank > n + 1:
        raise ValueError("rank must lie between 1 and n+1")
    if rank == n + 1:
        return 1.0
    if L == 1:
        return rank / (n + 1)
    b = n + 1 - rank
    boundary = betaincinv(rank, b, 1 / L)
    return float(L * (rank / (n + 1)) * betainc(rank + 1, b, boundary))


def rank(n, L, coverage=0.9):
    """Smallest certified one-based rank for global selection among L options.

    Use L = attempts * scores, or the count after *known, exact* duplicates
    are removed. If every candidate must be calibrated on one fixed pool,
    use L = number of scores and n = size of that pool. This guarantees
    marginal future coverage even for a selector that knows true coverage.
    """
    low = cp_rank(n, coverage)
    L = _positive_integer(L, "L")
    if L == 1:
        return low
    high = int(n) + 1
    while low < high:
        middle = (low + high) // 2
        if coverage_lower_bound(n, middle, L) >= coverage:
            high = middle
        else:
            low = middle + 1
    return low


def calibration_threshold(true_scores, one_based_rank):
    """Threshold one fixed score on original true-label scores, not test labels."""
    scores = np.asarray(true_scores)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("expected a finite, nonempty vector of true-label scores")
    k = _positive_integer(one_based_rank, "one_based_rank")
    if k == len(scores) + 1:
        return np.inf
    if k > len(scores):
        raise ValueError("rank exceeds n+1")
    return np.partition(scores, k - 1)[k - 1]


def recalibrate_selected_score(final_true_scores, selected_score, coverage=0.9):
    """Refit a previously selected score on a wholly unused final sample.

    Matrix columns are fixed score definitions and rows are independent,
    fresh examples. No labels or features of this final sample may have
    influenced the selector. This comparison consumes no additional rows
    if the final sample is reserved within the original label budget.
    """
    scores = np.asarray(final_true_scores)
    if scores.ndim != 2 or not isinstance(selected_score, Integral):
        raise ValueError("expected an example-by-score matrix and a score index")
    if not 0 <= selected_score < scores.shape[1]:
        raise ValueError("score index out of bounds")
    return calibration_threshold(scores[:, selected_score], cp_rank(len(scores), coverage))


def modsel_cp_membership(calibration_true_scores, candidate_label_scores,
                         sorted_validation_label_scores, coverage=0.9):
    """Full conformal score selection on a single canonical calibration pool.

    The n-by-J calibration matrix and the (..., J) candidate array give
    true-label and proposed-label scores, respectively. For each of J scores
    supply one *sorted* vector of all label scores across the same independent
    validation images. Its empirical CDF at t is proportional to the estimated
    mean size of a set thresholded at t. The method picks the smallest estimated
    size conditional on each test label hypothesis. It can be called on chunks.

    This is ModSel-CP (Liang, Zhu and Barber, Theorem 3.1) with a fixed
    external size objective. It is valid for exchangeable calibration/test
    observations, conditional on the independent objective. Running it on
    multiple pools and selecting a result afterwards requires extra protection.
    """
    cal = np.asarray(calibration_true_scores)
    candidates = np.asarray(candidate_label_scores)
    if cal.ndim != 2 or not cal.shape[1] or candidates.ndim < 1:
        raise ValueError("invalid calibration or candidate score dimensions")
    n, J = cal.shape
    if candidates.shape[-1] != J or len(sorted_validation_label_scores) != J:
        raise ValueError("all inputs must refer to the same score menu")
    banks = [np.asarray(vector) for vector in sorted_validation_label_scores]
    if any(bank.ndim != 1 or bank.size == 0 or bank.size != banks[0].size for bank in banks):
        raise ValueError("each validation vector must have the same positive length")
    if not np.isfinite(cal).all() or not np.isfinite(candidates).all():
        raise ValueError("expected finite calibration and candidate scores")
    k = cp_rank(n, coverage)
    shape = candidates.shape[:-1]
    if k == n + 1:
        return np.ones(shape, dtype=bool)
    if k == 1:
        low = np.full(J, -np.inf)
        high = np.min(cal, axis=0)
    else:
        endpoints = np.partition(cal, (k - 2, k - 1), axis=0)
        low, high = endpoints[k - 2:k]
    winning_count = np.full(shape, np.iinfo(np.int64).max, dtype=np.int64)
    included = np.zeros(shape, dtype=bool)
    for j, bank in enumerate(banks):
        proposed = candidates[..., j]
        augmented_kth = np.clip(proposed, low[j], high[j])
        count = np.searchsorted(bank, augmented_kth, side="right")
        wins = count < winning_count
        np.copyto(included, proposed <= high[j], where=wins)
        np.copyto(winning_count, count, where=wins)
    return included


def modsel_cutoffs(calibration_true_scores, score_ids, width_lookup, coverage=0.9):
    """Exact ModSel-CP union representation for a fixed external size objective.

    calibration_true_scores is [n, all scores]. The returned vector follows
    score_ids; predict the union of its sublevel sets. Score-ID order resolves
    ties, independent of the order of score_ids. width_lookup.mean(j,q) counts
    all external candidate labels below or at q, divided by width_lookup.n_rows.
    width_lookup.order(j,a) is the zero-based a-th pooled external label score.
    """
    cal = np.asarray(calibration_true_scores)
    ids = tuple(int(j) for j in score_ids)
    if cal.ndim != 2 or not ids or len(set(ids)) != len(ids):
        raise ValueError("expected a calibration matrix and distinct integer score IDs")
    n = len(cal)
    k = cp_rank(n, coverage)
    cutoffs = np.full(len(ids), -np.inf)
    if k == n + 1:
        cutoffs[0] = np.inf
        return cutoffs
    scores = cal[:, ids]
    if k == 1:
        low = np.full(len(ids), -np.inf)
        high = np.min(scores, axis=0)
    else:
        endpoints = np.partition(scores, (k - 2, k - 1), axis=0)
        low, high = endpoints[k - 2:k]
    banksize = width_lookup.n_rows
    widths = np.asarray([
        np.rint(np.asarray(width_lookup.mean(j, [l, h])) * banksize).astype(np.int64)
        for j, l, h in zip(ids, low, high)
    ])
    best = min(range(len(ids)), key=lambda i: (widths[i, 1], ids[i]))
    cutoffs[best] = high[best]
    # A rejected test label for score j has the fixed cost (H_j(high_j),j).
    # The least of those terminal costs is the bottleneck. Any other score
    # can change rejection to acceptance only by beating it lexicographically.
    for i, j in enumerate(ids):
        if i == best:
            continue
        allowed_count = int(widths[best, 1]) - int(j > ids[best])
        if widths[i, 0] <= allowed_count:
            # count(value <= s) <= a iff s < sorted_bank[a].
            boundary = np.float64(width_lookup.order(j, allowed_count))
            cutoffs[i] = np.nextafter(boundary, -np.inf)
    return cutoffs


def evaluate_modsel_trials(pool, outcome_rows, score_ids, cutoffs, block_size=256):
    """Score fitted unions exactly on ranked classes, returning [trials,rows].

    Returns (coverage indicators, set cardinalities). All pool scores must
    induce the same order of candidate labels for each feature vector. The
    union's size is then the maximum sublevel cardinality over scores.
    """
    rows = np.asarray(outcome_rows)
    thresholds = np.asarray(cutoffs, dtype=np.float64)
    ids = tuple(score_ids)
    if thresholds.ndim != 2 or thresholds.shape[1] != len(ids):
        raise ValueError("cutoffs must have shape [trials, scores in menu]")
    covered = np.zeros((len(thresholds), len(rows)), dtype=bool)
    sizes = np.zeros(covered.shape, dtype=np.int32)
    for i, j in enumerate(ids):
        active = np.flatnonzero(thresholds[:, i] > -np.inf)
        if not len(active):
            continue
        levels, inverse = np.unique(thresholds[active, i], return_inverse=True)
        for start in range(0, len(rows), block_size):
            end = min(start + block_size, len(rows))
            subrows = rows[start:end]
            ranked = pool.by_rank(subrows, j)
            counts = np.asarray([np.searchsorted(row, levels, side="right") for row in ranked]).T
            sizes[active, start:end] = np.maximum(sizes[active, start:end], counts[inverse])
            truth = np.asarray(pool.true_scores[subrows, j], dtype=np.float64)
            covered[active, start:end] |= truth[None, :] <= thresholds[active, i, None]
    return covered, sizes
