# Reproducing Auditing Coverage Loss after Repeated Conformal Calibration

Unzip this archive in an empty directory and run the commands below from that directory. The new experiments are under `review_revision/`. Five earlier studies retain their original code, frozen plans, result files, and local reproduction instructions in `original_studies/`. Extract each nested archive in its own directory. Some of the earlier studies use different saved predictors or search protocols on the same benchmark. Their naming and run instructions refer to the corresponding original experiment.

Use Python 3.12, NumPy, SciPy, pandas and scikit-learn. The twenty-candidate simulators also require a C++17 compiler with OpenMP and a writable temporary directory. The paper's original analyses used NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0. Timing results depend on hardware. To limit parallelism, set `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. The fast release simulators separately accept a thread count. To verify the extracted files with GNU coreutils run `sha256sum -c SHA256SUMS`.

## Experiments added in the revision

| Result | Command from the archive root |
| --- | --- |
| Finite-pool order-statistic law, sweep and enumeration checks | `python review_revision/scaling/shared_pool.py` |
| Exactly solved audit game, using rational arithmetic | `python review_revision/toy_game/verify.py` |
| Matched no-audit game on both benchmark checkpoints | `python review_revision/noaudit/noaudit.py --threads 2` |
| No-audit, ordinary binomial, empirically calibrated hit-count, and fitted release-audit comparisons | `python review_revision/baselines/fresh_audits.py`, then `python review_revision/baselines/paired_intervals.py` |
| Prevention comparisons on identical registered pools, including pooled post-selection-valid sets | `python review_revision/baselines/prevention.py` |
| Analyst choices under a flag cost and a width constraint | For each of `cifar100` and `imagenet`, run `python review_revision/penalty/run.py DATASET`, `python review_revision/penalty/width_limited.py DATASET`, then `python review_revision/penalty/priced.py DATASET`. |
| Selecting the enrolled pool and checking the independent sentinel | `python review_revision/pool/check.py`, then `python review_revision/pool/benchmark_pool.py prospective/runs` |
| Sensitivity to pool size, draw size, number of scores, retries and nominal false-alarm budget | `python review_revision/sensitivity/sensitivity.py sweep` |
| Ten independently initialized classifiers and a regression task | `python review_revision/sensitivity/sensitivity.py checkpoints`, then `python review_revision/sensitivity/sensitivity.py regression` |
| WikiText-2 next-byte loss on cached model scores | `python replay_language.py` |

These commands run offline once the listed dependencies are installed. The public, enrollment and outcome arrays are stored in their original units. No downloaded images or GPU are needed. The archive includes the numerical outputs. The pooled conformal and preventive methods' default calculation uses saved group-level fits; re-running their fitting stage from raw predictions requires the original prediction arrays. For that optional refit, change into `review_revision/baselines`, run `python raw_refit/pilot_data/cifar/prepare.py` and `python raw_refit/pilot_data/imagenet/prepare.py`, then run `python prevention.py --refit raw_refit`. This needs network access if those original predictions are absent. For a full WikiText-2 refit, including the predictive-accuracy and bits-per-byte summaries, run `python review_revision/language/language.py`. That command uses the two pinned raw text files from its cache or downloads them. The offline WikiText check regenerates all release-level entries directly from the included score tables.

## Original experiments

| Study directory | Numerical check or entry point from that directory |
| --- | --- |
| original_studies/01_original_stopping_and_oracles/ | `README.md` maps the fixed-width stopping simulations, fresh versus rank power bounds, prospective audit objectives and harm oracle to source code. |
| original_studies/02_cifar_twenty_winners/ | `python strategic_game/check_final.py` verifies the CIFAR-100 minimax comparison from its saved numerical bounds. See `REPRODUCE.md` to repeat the simulations. |
| original_studies/03_imagenet_twenty_winners/ | `python imagenet_transfer/check.py` checks the frozen prediction and the separate ImageNet minimax bounds. `imagenet_transfer/REPRODUCE.md` gives commands for complete sampling from the included scores. |
| original_studies/04_seed_replay/ | `python seed_replay/check.py` and `seed_replay/REPRODUCE.md` cover reconstruction, the controls, costs and the original paired samples. |
| ../original_rank_protection/ | `README.md` and `certificate/README.md` describe the exact-law computation and independent replay for the distinct, uniform-score rank-gated protocol. |

Some older scripts offer optional downloads to regenerate model outputs or preprocess source records. The nested packages describe which results can be checked from the archived measurements and which computations require original upstream data. Running all Monte Carlo certificates from the beginning is more expensive than reading and verifying their stored sufficient statistics. The timing comparison uses in-memory score tables and excludes inference and persistent logging.
