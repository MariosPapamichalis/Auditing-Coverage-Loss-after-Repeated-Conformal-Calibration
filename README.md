# Auditing Coverage Loss after Repeated Conformal Calibration

Research code, processed experiment data and saved results for the accompanying paper. The experiments compare what an auditor can learn from a published prediction rule and fresh labels with what it can learn by also checking the rule's rank on the original calibration pool.

## Getting started

Work from the repository root on Linux with Python 3.12 and a C++17 compiler that supports OpenMP. The numerical reproductions use a CPU. Install the dependencies in a virtual environment. Some historical data preparation and plotting scripts use the additional packages in `requirements-optional.txt`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
sha256sum --quiet -c CHECKSUMS.sha256
python multi/verify_inputs.py
python multi/engine/validate.py
python cifar/validate.py
python scalar/check.py
```

The first numerical check recomputes the marginal risks on the five image score tables. The next two compare compiled simulation routines against direct enumeration. The last checks the scalar retry bounds. Run the checksum check on a fresh checkout. Some experiments regenerate results in place.

## Finding an experiment

| Paper result | Code, inputs and saved output |
| --- | --- |
| Original detection, strategic selection and first-draw replay | See the study index in `prior/` and the two published figures in `figures/`. |
| Unlimited retries for one score | `scalar/README.md` and `scalar/values.json` |
| Exact registered-pool calculation and joint case/score selection | `bridge/finite_bridge.py` and `flow/roster_flow.py` |
| Fresh-data controls and 41 rescalings of the rank audit | `devfresh/README.md` and `devfresh/frontier_summary.json` |
| Enrollment shift on CIFAR-100 ResNet-50 | `cifar/README.md` and `cifar/results/certified_report.json` |
| Five additional image classifiers on CIFAR-100 and ImageNet | `multi/README.md`, `multi/games/`, `multi/devgames/` and `multi/five_checkpoint_results.json` |
| Fits that limit withholding, including the matched fresh comparator | `servicefit/README.md` and `servicefit/symmetric/README.md` |
| Moderation, answer selection and withholding prices | Earlier language trials under `prior/`, the external moderation trial in `guard/README.md`, and `cost/run.py` |
| Costs and delivery on ImageNetV2 and UCI Bank Marketing | `cost_and_delivery/README.md` |
| Break-even search frequency, set-size costs and local timing | `service_trials/README.md`, including scripts, numerical inputs and measured timing records |

Run commands in a study README from the directory containing that README unless it names another working directory. To regenerate the five-classifier summary from the archived per-classifier evaluations, run `python multi/summary.py`. To reproduce the billing comparison from the supplied cohort tables:

```sh
(cd service_trials && python billing/practical.py imagenetv2 --root data)
(cd service_trials && python billing/practical.py bank --root data)
```

## Data and interpretation

The five image classifiers share cases within each dataset. The package includes the numerical score grids, outcome summaries and stored audit policies for the reported comparisons. The data are distributed within the studies that consume them. For example, `multi/provenance.json` records the sources of the original classifier predictions and `multi/fetch.py` retrieves them if rebuilding the compact tables. Study-specific documentation identifies other upstream inputs and optional preparation steps. Original images, full third-party prediction dumps and unused reserve outcomes are outside the release.

One independently simulated pool or candidate list is the sampling unit. The cost comparisons use observed outcomes, simulated release choices and assumed prices. Runtime measurements depend on the machine. Saved protocols and hashes record the files used for the experiments.

To run the cost-of-withholding analysis from the repository root, use `python cost/run.py prior/language_trials wild` or replace `wild` with `reward`. For the complete case-selection calculation, run `python flow/roster_flow.py --rosters prior/original_audit_games/final_revision/joint --data prior/original_audit_games/prospective/runs`.

## Uploading to GitHub

Extract the ZIP. From the extracted directory containing this README, commit the files using Git. For a new, empty GitHub repository:

```sh
git init -b main
git add .
git commit -m "Add conformal calibration replication package"
git remote add origin https://github.com/YOUR-ACCOUNT/YOUR-REPOSITORY.git
git push -u origin main
```
