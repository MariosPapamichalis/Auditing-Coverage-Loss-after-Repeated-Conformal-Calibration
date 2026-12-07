"""Pilot selector for replicable conformal rules.

Fit the public grid and the public priority once on independent development
or pilot inputs. Keep both fixed as the local calibration samples change.
The same score and grid cutoff specify the same prediction-set map when the
score functions and their tie convention are fixed. Agreement and coverage
after selecting among repeated calibrations are evaluated empirically here.
"""

from typing import NamedTuple

import numpy as np


class SnappedCandidates(NamedTuple):
    cutoffs: np.ndarray
    attempts: np.ndarray
    grid_indices: np.ndarray


class SelectedRule(NamedTuple):
    score_index: int | np.ndarray
    cutoff: float | np.ndarray
    attempt_index: int | np.ndarray


def make_public_grids(pilot_scores, levels):
    """Build one ordered row per score from pilot scores [observations, scores].

    A level v uses the ceil(n_public * v)-th order statistic, counting from
    one. Each row ends in infinity so every local threshold rounds upward.
    """
    scores = np.asarray(pilot_scores, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if scores.ndim != 2 or min(scores.shape) == 0 or not np.isfinite(scores).all():
        raise ValueError("pilot_scores must be a nonempty, finite [observations, scores] matrix")
    if levels.ndim != 1 or levels.size == 0 or not np.all((levels > 0) & (levels <= 1)):
        raise ValueError("levels must be a nonempty vector of probabilities in (0, 1]")
    if np.any(levels[1:] < levels[:-1]):
        raise ValueError("levels must be nondecreasing")
    ranks = np.ceil(scores.shape[0] * levels).astype(int) - 1
    grid = np.sort(scores, axis=0)[ranks].T
    return np.column_stack((grid, np.full(scores.shape[1], np.inf)))


def snap_minimum(raw_thresholds, public_grids):
    """For each score keep its smallest upward-snapped cutoff over attempts.

    raw_thresholds has shape [..., attempts, scores], and public_grids has
    shape [scores, levels]. Ties between snapped cutoffs use the first attempt.
    """
    thresholds = np.asarray(raw_thresholds, dtype=float)
    grids = np.asarray(public_grids, dtype=float)
    if (thresholds.ndim < 2 or thresholds.shape[-2] == 0 or grids.ndim != 2
            or min(grids.shape) == 0 or thresholds.shape[-1] != grids.shape[0]):
        raise ValueError("expected thresholds [..., attempts, scores] and grids [scores, levels]")
    if np.isnan(thresholds).any() or np.isnan(grids).any():
        raise ValueError("thresholds and grids cannot contain NaN")
    if np.any(grids[:, 1:] < grids[:, :-1]) or not np.isposinf(grids[:, -1]).all():
        raise ValueError("each grid must be nondecreasing and end in +inf")
    raw_minima = thresholds.min(axis=-2)
    indices = np.stack([np.searchsorted(row, raw_minima[..., j], side="left")
                        for j, row in enumerate(grids)], axis=-1)
    cutoffs = grids[np.arange(grids.shape[0]), indices]
    attempts = np.argmax(thresholds <= cutoffs[..., None, :], axis=-2)
    return SnappedCandidates(cutoffs, attempts, indices)


def choose_from_widths(widths, public_widths, rel_tol=0.02, abs_tol=0.03):
    """Use fixed public priority among rules within max(abs_tol, rel_tol * best).

    widths has shape [..., scores] and public_widths has one value per score.
    Smaller public width gets priority. Equal public widths use column order.
    Setting both tolerances to zero gives the empirical narrowest rule.
    """
    widths = np.asarray(widths, dtype=float)
    priority = np.asarray(public_widths, dtype=float)
    if widths.ndim < 1 or priority.ndim != 1 or not priority.size or priority.size != widths.shape[-1]:
        raise ValueError("public_widths must contain one width per score")
    if np.any(widths < 0) or not np.isfinite(widths).all() or not np.isfinite(priority).all():
        raise ValueError("all widths must be finite and candidate widths nonnegative")
    if not np.isfinite([rel_tol, abs_tol]).all() or min(rel_tol, abs_tol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    best = widths.min(axis=-1, keepdims=True)
    eligible = widths <= best + np.maximum(abs_tol, rel_tol * best)
    return np.argmin(np.where(eligible, priority, np.inf), axis=-1)


def select_replicable(raw_thresholds, public_grids, width_tables, public_widths,
                      rel_tol=0.02, abs_tol=0.03):
    """Return the selected score, snapped cutoff and zero-based winning attempt.

    width_tables[j, g] is the mean set size for score j at its grid point g,
    computed on a common set of inputs. Widths must be comparable across
    scores and nondecreasing in g. No evaluation labels enter this routine.
    """
    tables = np.asarray(width_tables, dtype=float)
    if tables.shape != np.shape(public_grids) or tables.ndim != 2:
        raise ValueError("width_tables must have the same matrix shape as public_grids")
    if np.any(tables[:, 1:] < tables[:, :-1]):
        raise ValueError("widths must be nondecreasing across each grid")
    candidates = snap_minimum(raw_thresholds, public_grids)
    widths = tables[np.arange(tables.shape[0]), candidates.grid_indices]
    score = choose_from_widths(widths, public_widths, rel_tol, abs_tol)
    selected = score[..., None]
    cutoff = np.take_along_axis(candidates.cutoffs, selected, axis=-1)[..., 0]
    attempt = np.take_along_axis(candidates.attempts, selected, axis=-1)[..., 0]
    if score.ndim == 0:
        return SelectedRule(int(score), float(cutoff), int(attempt))
    return SelectedRule(score, cutoff, attempt)
