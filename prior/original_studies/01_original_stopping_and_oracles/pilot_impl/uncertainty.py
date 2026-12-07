"""Paired uncertainty for methods crossed on the same public pilots and images.

Rows must correspond to independent public-pilot/trial groups (G) or to
independent evaluation images (N). Group means average all local trials and
images for that pilot. Image means average all groups with equal weight. Both
views must describe the same grand mean. Ordering must match between methods.

The two-way approximation adds sample_var(group contrasts)/G and
sample_var(image contrasts)/N. It conditions on the fixed development and
calibration reservoirs. The pilot term includes that group's local trials. A
pilot-by-image interaction can enter both terms; with only the margins we
cannot subtract its duplicated contribution. Intervals use a normal critical
value and can be imprecise with few groups. Image clustering, correlated
pilots, and uncertainty from fitting a new model are outside this estimate.
"""

from statistics import NormalDist

import numpy as np


def _paired_contrast(group_values, image_values, z):
    estimate = float(np.mean(group_values))
    group_variance = float(np.var(group_values, ddof=1) / len(group_values))
    image_variance = float(np.var(image_values, ddof=1) / len(image_values))
    se = float(np.sqrt(group_variance + image_variance))
    return {
        "estimate": estimate,
        "se": se,
        "interval": [estimate - z * se, estimate + z * se],
        "group_variance_of_mean": group_variance,
        "image_variance_of_mean": image_variance,
    }


def paired_uncertainty(group_means_a, group_means_b, image_means_a, image_means_b,
                       *, target_coverage=None, slope_a=None, slope_b=None,
                       confidence=0.95):
    """Compute signed A-minus-B differences in size and coverage (probability).

    Each argument has two columns: mean number of labels, coverage in [0,1].
    Positive size difference means method A uses larger sets. Inputs must
    have matched pilot and image rows, and both marginal means must equally
    weight the same cells. Output uses ordinary Python scalars and lists.

    Providing a target and both slopes also computes the difference in the
    linear interpolation w + slope * (target - c). Each slope is measured in
    labels per unit probability (one percentage point = 0.01). Use a slope
    frozen before evaluation, for example from neighboring calibration ranks
    on development whose attained coverage brackets the target and operating
    points. Estimated slopes are treated as fixed in this standard error.
    Near-flat coverage, discrete jumps, extrapolation or divergent one-sided
    slopes can make the linear adjustment unreliable. The reported contrast
    describes the interpolation, with no coverage guarantee for a new rule.
    """
    group_a, group_b, image_a, image_b = (
        np.asarray(values, dtype=float) for values in
        (group_means_a, group_means_b, image_means_a, image_means_b)
    )
    if group_a.shape != group_b.shape or image_a.shape != image_b.shape:
        raise ValueError("methods must have matching group shapes and image shapes")
    for values in (group_a, group_b, image_a, image_b):
        if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
            raise ValueError("each input must have at least two rows and columns [size, coverage]")
        if not np.isfinite(values).all() or (values[:, 0] < 0).any():
            raise ValueError("all means must be finite and all mean sizes nonnegative")
        if ((values[:, 1] < -1e-9) | (values[:, 1] > 1 + 1e-9)).any():
            raise ValueError("coverage must be expressed as a probability in [0, 1]")
    for group_means, image_means in ((group_a, image_a), (group_b, image_b)):
        if not np.allclose(group_means.mean(axis=0), image_means.mean(axis=0),
                           rtol=2e-5, atol=1e-6):
            raise ValueError("group and image margins must have the same grand mean for each method")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    group_delta = group_a - group_b
    image_delta = image_a - image_b
    result = {
        "n_pilot_groups": len(group_a),
        "n_images": len(image_a),
        "confidence": float(confidence),
        "contrast_direction": "A minus B",
        "uncertainty": ("Paired two-way normal approximation conditional on fixed reservoirs. "
                        "The summed group and image variance components can double-count "
                        "their interaction."),
        "width_difference": _paired_contrast(group_delta[:, 0], image_delta[:, 0], z),
        "coverage_difference": _paired_contrast(group_delta[:, 1], image_delta[:, 1], z),
    }
    adjustment = (target_coverage, slope_a, slope_b)
    if all(value is None for value in adjustment):
        return result
    if any(value is None for value in adjustment) or not np.isfinite(adjustment).all():
        raise ValueError("standardization requires a finite target and two finite slopes")
    if not 0 <= target_coverage <= 1:
        raise ValueError("target coverage must be a probability")

    def standardized_delta(a, b):
        return (a[:, 0] - b[:, 0] + slope_a * (target_coverage - a[:, 1])
                - slope_b * (target_coverage - b[:, 1]))

    result["standardized_width_difference"] = {
        **_paired_contrast(standardized_delta(group_a, group_b),
                           standardized_delta(image_a, image_b), z),
        "target_coverage": float(target_coverage),
        "slope_a": float(slope_a),
        "slope_b": float(slope_b),
        "target_minus_observed_coverage_a": float(target_coverage - group_a[:, 1].mean()),
        "target_minus_observed_coverage_b": float(target_coverage - group_b[:, 1].mean()),
        "interpretation": ("Local linear size contrast at target coverage, treating slopes as fixed. "
                           "Use only where development supports local interpolation."),
    }
    return result
