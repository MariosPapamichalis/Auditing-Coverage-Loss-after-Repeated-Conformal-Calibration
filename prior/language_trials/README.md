# Reproduce the calibration audits

The archive includes the fixed numeric benchmark tables, the public grid and target risks, all trained auditors, the sealed specifications, and the simulation results. No prompt, completion or generated rationale text is included. The files under results preserve the original analysis. The followup directory contains a separately designed and tested numerical refinement for the two primary shared-pool results.

## Reproduce a benchmark cell

Use Python 3.11+ with NumPy and SciPy and a C++17 compiler with OpenMP (tested with g++). The C++ sampler compiles automatically. Work from the extracted directory. The following runs reproduce the primary benchmark comparisons using bundled numerical inputs.

```sh
python run_jobs.py wild shared
python run_jobs.py wild independent
python run_jobs.py reward shared
python run_jobs.py reward independent
```

Use reward_safety and wild_neural in the same commands for the two secondary analyses. Each run writes results/<benchmark>/<design>/{freeze.json,tables.npz,evaluation.json,oracle.json}. Costs and risks in JSON use fractions, except for shortlist size measured in answer slots. The CSV expresses rates in percent and differences in percentage points. The fresh optimizer is bracketed by every_fresh_lower and fitted_fresh_upper. The reported lower bound for the rank gain is every_fresh_lower minus fitted_rank_upper. The exact independent-pool minimax gain is zero. Numerical upper and lower bounds need not meet.

## Validate and rebuild intermediate inputs

```sh
sha256sum -c FREEZE.sha256
python engine/validate.py
python check_benchmark.py wild shared
python check_benchmark.py reward independent
python prepare_games.py wild wild/wild.npz games
python prepare_games.py reward reward/reward.npz games
python prepare_games.py wild wildarchive/wild_neural.npz games/neural_sensitivity
cp games/neural_sensitivity/wild.npz games/wild_neural.npz
cp games/neural_sensitivity/wild.json games/wild_neural.json
python build_report.py
```

Running prepare_games.py reads the bundled score and label arrays, constructs the prompt-hash public width reference, and rebuilds all threshold-specific error and width measurements. The released grid has 257 slots per family, including unused IDs. The compressed game input stores the threshold ID for each eligible case and score. It also stores the fixed target error, public width and target-side service metrics for each artifact. The target law is sampled with replacement for a new pool, then distinct pool positions are drawn within an attempt.

To rebuild the source scores from the pinned research archives, install duckdb, scikit-learn, SciPy and NumPy. The manifests give model and dataset attribution, hashes, licenses and case exclusions. The WildGuard classifiers in the primary analysis are lexical. The GuardReasoner sensitivity uses calibrated readouts of three published model outputs and two aggregates. RewardBench uses archived scalar rewards, and the program verifies all candidate strings before permuting their positions. These scripts require network access.

```sh
python wild/prepare_wild.py --data-dir wild
python reward/prepare_reward.py --raw-dir reward/raw --out-dir reward
python wildarchive/prepare_guard.py --reference wild/wild.npz --output-dir wildarchive
```

The primary audit, score transforms and model-preparation hashes are in FREEZE.sha256. The neural readout recipe is in wildarchive/freeze_method.md. Each results directory contains fitted-policy and game hashes. The post-primary computation uses newly generated pools and the unchanged primary audit tables. With the distributed witness, run:

```sh
python followup/run.py test wild --threads 3
python followup/run.py test reward --threads 3
```

To retrain a witness, run followup/run.py dev with the same benchmark first. Numerical optimization can differ slightly across compilers and BLAS implementations. The saved witness allows certification of the exact reported policy. File hashes cover all archived content in MANIFEST.sha256 except that manifest itself.
