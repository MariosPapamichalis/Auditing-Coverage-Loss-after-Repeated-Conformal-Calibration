# Reproduce the strategic audit

Run from the extracted archive root with Python 3, NumPy, SciPy, and a C++17 compiler with OpenMP. The fixed score and width inputs are included. All computations run on CPU. The input files under prospective/runs/cifar100 are the original fixed benchmark arrays, also present in the parent paper's replication package.

For the reported bounds from the saved sufficient statistics:

~~~sh
python strategic_game/check_final.py
~~~

To regenerate the development artifacts, set OPENBLAS_NUM_THREADS=1 and create the common training list before running the two fits. The resulting frozen parameter files are included, so this stage can be skipped.

~~~sh
mkdir -p game_sample
python oracle_harm/sim.py game_sample/train200k.npy --n 200000 --seed 874534 --threads 4 --bank 20
python strategic_game/fit_score.py
python strategic_game/fit_score_upper.py
~~~

To reproduce the final experiments:

~~~sh
python game_width/run.py
python strategic_game/lower_score.py --n 2000000 --m 64 --threads 6 --bin .25 --t .035 --pivot 1.84 --lam 1.26 --seed 188687225 --delta .001 --out strategic_game/fixed_lower.json
python strategic_game/score_upper_final.py
python strategic_game/head_to_head_final.py
python strategic_game/expanded.py
python strategic_game/check_final.py
~~~

The procedure in head_to_head_final.py has three output rows. The fixed policy uses separate development labels and a fitted shadow auditor. The nested-swap policy uses the published pass probabilities and preserves the fixed policy's passing mass within every bundle. The third policy responds directly to the announced probabilities and supplies the exhibited head-to-head result. The oracle audit's parameters may use the benchmark's target coverage. The analyst receives only the probabilities returned by that auditor and does not get the target-coverage lookup. group validation for the main/expanded sampling models is available by running python game_sample/all_candidates.py.

The reported family allows at most 0.001 total error for the original width, 0.001 each for the lower strategy's signed-loss and width certificates, 0.001 for the upper certificate and honest size together, and 0.001 total for both tails of the response's signed numerator, both tails of its passing probability and its upper width. The expanded sensitivity check adds 0.001. The combined error budget is at most 0.006. Only the final independent numerical streams enter these claims. There was exploratory method and pivot selection on the same fixed benchmark population. The uncertainty quantifies simulation error conditional on that population.
