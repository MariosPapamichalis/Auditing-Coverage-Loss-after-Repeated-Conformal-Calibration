# Informed choice of a complete enrollment pool

Use Python, NumPy and SciPy. The continuum computation uses the beta law for the 631st score among 700 iid observations and twenty independent enrollment pools. The finite checks use the LAC columns in the saved benchmark data. All payoffs use percentage points.

From this directory run

~~~sh
OPENBLAS_NUM_THREADS=1 python whole_pool.py --bins 96 --steps 320 --cost 0
OPENBLAS_NUM_THREADS=1 python whole_pool.py --bins 80 --steps 310 --cost 20
OPENBLAS_NUM_THREADS=1 python whole_pool.py --bins 80 --steps 310 --cost 20 --outside-option
OPENBLAS_NUM_THREADS=1 python finite_benchmarks.py ../../prospective/runs
~~~

The last argument may be any directory containing cifar100 and imagenet with bank.npz and outcomes.npz for the saved study. The output file results.json records each continuous model's checks with the compulsory-release and optional-release alternatives identified. finite_results.json records the two optimal-audit intervals, the no-audit solution and the lower-tail detection audit's exposure. The cutting-plane dual and the independently evaluated feasible auditor bound the game even before the finite optimizer converges. Small differences in the LP iterates can slightly change the numerical brackets across solver releases. The strict policy and audit bounds are obtained from feasible choices on each side, independently of a solver's stopping tolerance.

For the exploratory audit fitted from development outcomes, run OPENBLAS_NUM_THREADS=1 python development_transfer.py ../../prospective/runs. The matching procedure is given in transfer_design.md. Results are in development_results.json. On each checkpoint, the fitted audit uses the public coverage target, the development enrollment and development outcome partitions, and the final enrollment reservoir for honest percentiles. Only evaluation uses final outcome labels. The rule also needs the published cutoff on a new single-score release.
