# Does the enrolled-pool rank protect coverage?

See findings.md for the numerical conclusion. Units are coverage percentage points. A gain of 0.05 points means 0.0005 in coverage probability. Every comparison fixes the honest false-alarm budget at 0.05. A searched case can pass at a different rate for each policy.

## Scope

This uses the complementary finite rank-gated search on page 5 of the earlier report. Each of 20 attempts independently chooses one of five scores uniformly, calibrates on 400 of the same 700 enrolled cases, and qualifies with probability one quarter based on its within-pool rank. The release is the first qualifying attempt, falling back to attempt one. The signed loss compares first and submitted coverage on the same outcome reservoir. The fixed reservoir law is available to the oracle. The original separate width-screened mechanism has a different conditional law. Its numerical endpoints do not transfer. The finite optima describe achievable performance given the full law. They do not establish a trained auditor's performance at a new provider or on a shifted population.

## Calculation

For each evidence cell e, compute honest mass p(e), searched mass q(e), and signed searched loss-mass b(e)=q(e) E[D|e]. Correct pairing requires drawing the first attempt and the submitted attempt from the same enrolled pool. The two-stratum conditional calculation is detailed in opt/shared_pool_proof.md. For fresh data sum the masses over undisclosed local rank before optimizing. Independent fresh labels supply no extra information once the fixed law and released classifier are given.

With unconditional mean loss d and randomized alarm probabilities h(e), the sharp target is the minimum of (d−sum h b)/(1−sum h q), subject to sum h p ≤ .05. At candidate value z, reject the top positive values of (b−z q)/p, randomizing on the final cell. Set z to the resulting conditional mean and iterate to convergence. The problem is a finite linear-fractional program. The threshold score and a scalar root are sufficient.

Deterministic enclosures bound each conditional moment above and below, keep the unconditional d fixed, then solve two fractional programs. Enlarging the removable loss mass only lowers the optimum. The numerical bounds account for discarded tails, binning, and boundary randomization. These are double-precision computations with a 0.000001-percentage-point per-endpoint numerical margin. They are not formal interval-arithmetic proofs of floating-point library functions. The refinement program can refine only potentially influential cells while retaining conservative first-pass ranges everywhere else. The min/max aggregation ensures every refined interval lies within the previous interval. Missing-rank probability tails are bounded separately by the probability of excluded ranks. The exhaustive toy fixture compares signed-loss masses, integration and the optimizer against direct enumeration and a separate linear program.

## Reproduce

Requires a C++17 compiler with OpenMP, Python 3, NumPy, SciPy and pandas. Run from the zip root.

~~~
export OPENBLAS_NUM_THREADS=1
g++ -std=c++17 -O3 -fopenmp -shared -fPIC opt/kernel.cpp -o opt/kernel.so
g++ -std=c++17 -O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -fopenmp -shared -fPIC opt/fast.cpp -o opt/fast.so
python opt/toy_check.py
python opt/solve.py cifar --base input --block 1 --stride 1 --cut 1e-10 --threads 3 --output cifar_check.json
python opt/refine.py imagenet --base input --block 16 --stride 32 --cut 1e-9 --finish --threads 4 --output imagenet_check.json
~~~

For the independent confidence bounds, set RANK_INPUT_ROOT to the absolute path of input/, change to certificate/, and see its README. The released histogram files allow the statistical check to be repeated without resampling the pools. For the frozen policy replay build replay/sim.so per that directory's README, run its simulator with --base pointing to input/ and run check.py with ../certificate/cifar_policy.npz or ../certificate/imagenet_policy.npz. The replay uses independent seeds and 1.5 million synthetic release bundles per benchmark. The outcome labels and frozen scores are from the two real benchmarks. Sampling uncertainty for these runs is conditional on those finite reservoirs.
