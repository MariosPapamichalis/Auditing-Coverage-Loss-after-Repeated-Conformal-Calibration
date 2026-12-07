# Count audits and preventive calibration

This directory contains paired one-release audit comparisons and a separate experiment comparing predictive coverage and set size under declared preventive procedures. Each experiment fixes the benchmark partitions and model predictions.

From this directory run the following commands with Python 3 and NumPy, SciPy and pandas. They rebuild every displayed value without external files.

~~~sh
python fresh_audits.py
python paired_intervals.py
python prevention.py
~~~

The two audit input arrays store 1,000-case fresh coverage counts, frozen fresh and rank monitor scores, and paired outcome losses for 4,000 honest/searched release pairs on each original label-error prediction table. They include the scores on the independent 2,500 honest reference draws. The script records rates at an honest-reference cutoff as well as at empirically matched 5% false alarms. The latter matches the paper's convention. The plain nominal binomial comparator tests 90% absolute coverage without using the honest reference draws. The paired interval script resamples whole pairs and refits each matched threshold.

The preventive experiment used 480 fits in 30 groups of 16 per benchmark. Each group's eight calibration-pool pairs have disjoint enrollment cases within the pair. The script's fixed seeds select the twenty attempts conditional on the saved pool indices. The small inputs contain per-group mean coverage and mean size. To refit every procedure from the original publicly available classifier outputs, download them and run

~~~sh
python raw_refit/pilot_data/cifar/prepare.py
python raw_refit/pilot_data/imagenet/prepare.py
python prevention.py --refit raw_refit
~~~

The fixed index arrays identify the public feature rows, outcome rows and registered pools. The menu definitions and common tie marks are in raw_refit/pilot_impl/scores.py. The exact finite-pool rank law, the minimum-rank CDF for twenty conditional draws, the five-score extension and the simultaneous high-probability cutoff are implemented in prevention.py. The raw refit recomputes ModSel-CP by its union-of-sublevel-sets representation. The multi-split vote fixes the LAC score. Its vote threshold follows the Markov construction in Solari and Djordjilović (2022, doi:10.1016/j.spl.2022.109395). No outcomes were used to choose a working rank. The audit inputs can also be re-extracted from the original 199-private-replay results.

~~~sh
python fresh_audits.py --extract /path/to/hidden
~~~
