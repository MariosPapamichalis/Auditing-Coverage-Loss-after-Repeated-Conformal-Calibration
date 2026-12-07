# Best possible rank-equipped audit on CIFAR-100 DenseNet-40

This retrospective calculation uses the same restricted evidence, enrolled and outcome reservoirs, and search policy as the primary prospective comparison. Each coverage loss is the first draw's outcome coverage minus the published draw's outcome coverage, in percentage points. The comparison is with the original low-count detector operating at 5% marginal honest false alarms, averaged over independent reference draws. A passing mean is a ratio of population expectations. The target policy may know the benchmark law and real target coverage of any candidate but may not access an individual search's hidden first attempt or its private gate replays.

The certified interval for the maximal reduction is [0.0017, 0.0137] coverage percentage points, with at least 95% joint Monte Carlo confidence. The prespecified useful gain is 0.05 points. combined_result.json records unrounded values.

## What to inspect

- paired_result.json gives the direct one-sided bound covering every level-5% randomized auditor. paired_proof.md and dual_bound.py give the proof and numerical variance envelope.
- baseline_outputs/result.json contains the comparator risk. baseline_outputs/original_bank.json records the conditional false-alarm rate for the separately reported original frozen reference bank. baseline.md gives the integrated probability at every possible count.
- hist_cert.json and hist_proof.md give the independent grouped-evidence bound on both absolute minimum passing risk and improvement. The independent units are 600,000 enrolled pools. The 128 proposals within each are dependent through their shared pool.
- witness/ contains the fitted lookup, freeze receipt, size-calibrated threshold and risk checks for an admissible auditor. The 12-million-bundle grouped calculation follows the initial four-million-bundle comparison and keeps the witness and threshold fixed. The certificate applies to the attainable gain of this concrete policy as well as giving a floor for the best possible one.
- enhanced/ grants the auditor the entire enrolled pool. Its looser upper bound on improvement uses a separate confidence family. confidence_families.md lists the scopes of the stated error budgets.
- sim_validate.py and sim_validation.json validate the simulation against the original prospective study, thread/chunk invariance, and an exactly solvable tied-score example.

## Reproduction

Use the extracted archive root as the working directory. All data required are included under prospective/runs/cifar100/. No GPU or network is needed. A C++17 compiler with OpenMP and Python with NumPy and SciPy are required for a from-scratch rerun. All fixed-law simulations use deterministic seeds.

~~~sh
export OPENBLAS_NUM_THREADS=1
python oracle_harm/baseline.py calibrate --n 4000000
python oracle_harm/baseline.py estimate --n 2000000
python oracle_harm/run_paired.py
python oracle_harm/hist_bound.py pilot --n 20000 --draws 128 --seed 58873001
python oracle_harm/hist_bound.py certify --n 600000 --draws 128 --seed 91280712 --delta .00625
~~~

To verify the endpoints from the archived sufficient statistics, run python oracle_harm/check_results.py.

For witness fitting and threshold calibration, follow witness/README.md, then run python oracle_harm/witness_group_certify.py to recompute its independent grouped evaluation. The large simulation streams are regenerated from seeds. The archive contains the resulting statistics, numerical endpoints, plans and uncertainty calculations. See enhanced/proof.md for the optional whole-pool check. The code uses /dev/shm for temporary conditional proposal banks by default; ORACLE_UPPER_BANKS can point to another temporary directory with sufficient free space.

The original prospective comparison, its choices, and all its results are preserved elsewhere in the archive. This analysis reuses the known CIFAR-100 benchmark law and is not a new checkpoint replication.
