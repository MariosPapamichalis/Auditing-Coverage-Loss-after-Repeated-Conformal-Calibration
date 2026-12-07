# Practical gains from on-demand rank verification

This package reproduces the low-search billing comparison, the cost of inspecting extra labels, and the local custodian timing benchmark in Section 5 and Appendix G. It includes both cohorts' frozen audit tables, calibration scores, outcome risk and width summaries, and the original simulation and interpolation routines. The source cost study used 4,000 ImageNetV2 outcome images and 6,178 later UCI Bank Marketing calls. The simulations reuse these empirical distributions. Reserved outcomes are outside this package.

## Reproduction

Use Linux with Python 3, NumPy, SciPy and a C++17 compiler with OpenMP. The timing benchmark uses a persistent Unix-domain socket and two allowed logical CPUs. From the extracted top-level directory run the following commands. Allow approximately 45 MB of scratch space per timing workload. Each script writes its results beside its source or into the specified output directory.

```sh
export OPENBLAS_NUM_THREADS=1
python billing/practical.py imagenetv2 --root data
python billing/practical.py bank --root data
python set_size/check.py imagenetv2 --root data
python set_size/check.py bank --root data
python timing/prepare.py imagenetv2 --archive "$PWD/data" --output timing
python timing/prepare.py bank --archive "$PWD/data" --output timing
g++ -O3 -std=c++17 -Wall -Wextra timing/timing.cpp -o timing/measure
(cd timing && ./measure imagenetv2 > imagenetv2.csv && ./measure bank > bank.csv && python summarize.py)
```

## Reading the outputs

- **Billing.** The 200,000 independent simulated lists per cohort use the primary delay-aware audits. Every list contributes an average across all twenty possible first positions. Each reported triple gives the lower bound, estimate and upper bound. Search and immediate delivery are fractions. The net saving is fresh cost minus rank cost in error percentage points per submission. Intervals have simultaneous 99% conditional Monte Carlo coverage across the two cohorts. A null upper bound for a break-even frequency means that a crossing is unresolved within the unit interval.
- **Set size.** The 250,000 new lists per cohort use a fee on every submission, a 10% search fraction and the two original pairs of fitted audits. The width price is the cost of inspecting one additional label relative to one omission. Bounds have simultaneous 99.36% conditional Monte Carlo coverage. Each fee and inspection price is a scenario.
- **Timings.** Each cohort has 12,000 distinct pools evaluated under 0% and 10% simulated search. Decision identity and returned ranks are checked outside the timed window. Each CSV records method, order, block, repeat, queries, and mean nanoseconds per submission. The summaries report microseconds. Method 0 is a cached fresh lookup, 1 queries the custodian for every rank, and 2 queries on demand. Timings reflect the original host's hardware and scheduling. Workloads and query counts reproduce deterministically. Label acquisition, secure enrollment and production transport costs are outside the benchmark.

The three PROTOCOL.md files document the decisions made before their respective new runs. Absolute speed and expected error-equivalent savings answer different questions. Conditional Monte Carlo bounds concern the observed case populations. No field operator provided a price, search frequency or deadline. SHA256SUMS records the distributed files before rerunning.
