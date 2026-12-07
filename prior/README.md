# Reproducing *Auditing Coverage Loss after Repeated Conformal Calibration*

Run the commands below from this directory. The directory contains release-level code, fixed tables, results, proofs and design records. The four original simulation directories are under `original_studies/`. The rank-gate experiment is in `../original_rank_protection/`. The first extension of those studies is under `review_revision/`; its detailed instructions are in `PREVIOUS_STUDIES.md`. The current paper's new results are under `final_revision/`.

Use Python 3.12 with NumPy, SciPy (including HiGHS), pandas and scikit-learn. The fast simulators also require a C++17 compiler and OpenMP. The paper's reference environment uses NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0. No GPU or network access is required for the current revision. Raw refits for two optional *earlier* comparisons have separate data-download instructions in PREVIOUS_STUDIES.md. Some numerical routines use multithreaded BLAS by default. To limit CPU use and check all file hashes on Linux, run

~~~sh
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
~~~

The supplied outputs let readers check the reported bounds without refitting classifiers or repeating millions of simulated pools. Numerical LP bounds can vary slightly across solver versions. All conditional studies use the fixed tables named in their individual protocols.

## Current results

| Quantity | Entry point |
|---|---|
| Fresh and verified-rank power for selecting the minimum score cutoff | `python final_revision/pairedci/minimum_power.py` evaluates the exact finite powers. `python final_revision/mintheory/minimum.py` evaluates their asymptotic limits. |
| One-score informed audit on shared-pool ranks | `python final_revision/riskgame/rank_game.py` verifies a small enumerated game and solves the cost sensitivity in `rank_game.json`. |
| One registered pool from each image benchmark | `python final_revision/riskgame/fixed_pool.py prospective/runs` regenerates the two fixed-pool solutions. |
| Five-score worst loss per submission | `python final_revision/fivegame/verify.py` checks the subset calculation and combines the stored lower and upper certificates. Run `python final_revision/fivegame/secondary.py` to combine the separate fresh-only comparisons and check their width and size constraints. `final_revision/fivegame/README.md` gives full training and independent certification commands. |
| Selection among entire enrollment pools | `python final_revision/upgame/whole_pool.py --bins 96 --steps 320 --cost 0` verifies the small game and reports the continuous-model bounds. The README in that directory gives positive-cost and outside-option runs. `python final_revision/upgame/finite_benchmarks.py prospective/runs` evaluates both finite benchmarks. `python final_revision/upgame/development_transfer.py prospective/runs` fits the audit on development coverage. These three scripts print their results. |
| Joint choice of enrollment cases and score | `python final_revision/joint/example.py` checks the rational example. `python final_revision/joint/joint_roster.py prospective/runs` exhausts the declared choices on both benchmarks and verifies the reported bounds using rational arithmetic. The design is in `final_revision/joint/design.json`. |
| Selection-valid honest tuning on both checkpoints | `python final_revision/newdata/selection_valid.py --threads 2`, then `python final_revision/newdata/direct_check.py`. The second independent implementation checks six quantities on fresh lists. |
| Fixed diabetes population and independent-population comparison | `python final_revision/newdata/regression_exact.py` computes exact loss both ways from the frozen residual split. |
| Uncertainty intervals for the fresh-data, rank and preventive methods | `python final_revision/pairedci/intervals.py`, then `python final_revision/pairedci/format_tables.py`. See `final_revision/pairedci/README.md` for sampling units and interval construction. |

The pool-size, draw-size, score-menu and false-alarm sweeps, older stopping experiments, frozen transfer, seed replay timings, regression and language experiments remain in the archive. PREVIOUS_STUDIES.md maps those results to scripts and input tables. SHA256SUMS covers the files in this study directory.
