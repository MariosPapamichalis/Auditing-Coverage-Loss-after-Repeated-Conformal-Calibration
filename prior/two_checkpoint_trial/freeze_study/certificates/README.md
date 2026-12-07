# Frozen prospective audit certificates

The protocol in the parent directory specifies the checkpoint selection, fixed outcome partitions, analysis order and comparison threshold. The files in this directory implement the protocol. Interactive development used an independently enumerated small case to test the witness integrator. Neither fit uses a final outcome label.

## Reproduction

Provide each prepared checkpoint directory with these files.

- `bank.npz` contains `dev_scores`, `dev_widths`, `eval_scores`, and `eval_widths`. Each array has five columns ordered as in the frozen protocol. Each score row concerns the true label. Public width is the mean set size at that score cutoff on the separate width sample.
- `partitions.npz` contains the indices of the public width sample in `public`.
- `development_outcomes.npz` contains an array `sorted_scores` of true-label scores by family for development outcome labels.
- `outcomes.npz` contains final-outcome true-label scores by family in `sorted_scores` and final-outcome mean set sizes in `mean_width_at_eval_cutoff`. The rows of the latter correspond to the cutoff rows in `eval_scores`. Keep this file unavailable during fitting.

With SciPy, NumPy, and an OpenMP-enabled C++ compiler, run the following separately for `cifar100` and `imagenet`.

```sh
export OPENBLAS_NUM_THREADS=1
python frozen.py fit cifar100 --threads 4 --input /path/to/dev-only/arrays
# Lock fitted.npz and frozen_audits.json. Add outcomes.npz.
python frozen.py evaluate cifar100 --threads 4 --input /path/to/full/arrays
python frozen.py lower cifar100 --threads 4 --input /path/to/full/arrays
python verify.py
```

`comparisons.json` reports the exact listwise worst-harm responses to the frozen auditors. `optimum_fresh_lower.json` reports the certificate against every admissible fresh-data auditor and separately gives the frozen lower witness's delivery statistics when it faces the fitted fresh auditor. The witness is a feasible strategy used for a lower bound. It need not be a worst response against that auditor or an optimal response against the unknown optimal fresh auditor.

## Why the intervals certify the comparison

For each 700-case pool all 20 calibration subsets are independent conditional on the pool. The first width winner is authorized. We allow only candidates with public width no greater than this first winner's width. Let the signed loss if candidate (i) is delivered be (D_i=C_1-C_i), where (C) is a coverage percentage. For a specified audit passing candidate (i) with probability (a_i), the maximum permitted loss on the list is `max_i a_i D_i` over eligible (i). This quantity is nonnegative because the first rule is an admissible option. An independent Monte Carlo upper limit for its expectation is an upper bound for every admissible attack. Auditors are fit using a smooth surrogate only to propose policies. The upper certificate evaluates a hard maximum and makes no reliance on the fit attaining a numerical optimum.

Each upper-bound audit is independently rescaled before scoring outcomes to ensure an honest false-alarm rate of at most 5% on its stated concentration event. The false-alarm budget is shared. Actual attained honest false-alarm rates can be lower. Separate honest-check pools estimate those rates. Searched withhold rates and absolute delivered coverage and mean set size describe outcome delivery when the analyst maximizes admitted signed loss. At tied admitted losses the maximizer with smallest attempt index is used to fix the reporting policy.

For the fresh-only lower certificate, let (p_e) be the honest probability of exact artifact (e=(mathrm{family},mathrm{cutoff})), and (h_e) the signed loss mass of that cell under a fixed feasible witness. Independent target labels under a known fixed population cannot alter the conditional likelihood of the calibration history given the release. They can therefore enter a fresh audit as independent randomization. A fresh auditor flags cell (e) with some probability (f_e). For any (lambda\geq 0), every admissible audit leaves loss at least

```text
sum_e min(h_e, lambda * p_e) - lambda * 0.05 .
```

This follows by introducing the honest-size constraint at price (lambda) and minimizing the remaining affine function of each flag probability. The witness uses a fresh audit frozen on development labels as a shadow. For each candidate it scores its shadow pass probability times the coverage difference from the first rule estimated from development labels, rounding the first estimate to a quarter point. Independent Gumbel keys perturb the priorities. It submits the best eligible candidate. The shadow does not change with the actual fresh-only auditor it faces.

We integrate the witness over a uniform choice of 20 out of 40 simulated candidates and a uniform first position. Conditional on any first item, consider eligible other candidates that outrank it, in descending priority. If (j) such eligible candidates precede one candidate, the probability of selecting that candidate is `choose(38-j,18)/choose(39,19)`. The first item receives the remaining probability. This integrates selection exactly. Each 40-draw pool contributes an independent vector of honest cell masses and witness cell loss masses.

For each prespecified price, the empirical minimum over flag vectors is no larger than the empirical Lagrangian at a fixed population-minimizing flag vector. A one-sided empirical Bernstein limit for that vector therefore yields a lower bound on the population optimum. Its exact identity is unnecessary. For each pool, summing the minima or maxima of the affine contribution over all individual flags gives a lower or upper value for that pool's Lagrangian. The span of the actual Lagrangian random variable is at most (200+lambda). Minimizing the sum of maximum squared distances from a common center to each pool's two endpoints gives an upper bound on the empirical variance for every fixed flag vector. The error budget covers all prespecified prices. The primary endpoint combines a lower bound on the minimum worst loss over fresh audits and an upper bound on the frozen rank audit. A Bonferroni bound over two checkpoints, rank honest-size limits, rank hard-max limits, and fresh witness limits gives at least 99% Monte Carlo confidence for this comparison conditional on the held-out populations.

The delivered coverage and size are ratios of weighted totals to the pass probability. Their descriptive intervals use numerator and denominator bounds. No uncertainty statement extrapolates to additional fitted models or a new target population.
