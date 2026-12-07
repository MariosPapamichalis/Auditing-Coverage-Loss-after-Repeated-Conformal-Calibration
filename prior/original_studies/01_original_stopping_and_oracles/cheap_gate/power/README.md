# Evidence-specific power of the three-replay search

The study uses the same frozen five-score arrays and evaluation calibration reservoirs as the harm ablation. The original hidden/oracle procedures are unchanged. Build this sensitivity's C++ kernel and run from the extracted project root:

~~~sh
g++ -O3 -march=native -std=c++17 -shared -fPIC cheap_gate/power/oracle_posterior.cpp -o cheap_gate/power/posterior.so
sh cheap_gate/power/simulate_all.sh cifar
sh cheap_gate/power/simulate_all.sh imagenet
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cheap_gate/power/oracle_certify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cheap_gate/power/oracle_lower_exact.py
~~~

The last two commands alone reproduce the brackets from the archived Monte Carlo draws. The assurance applies simultaneously to the two datasets, two evidence conditions and both budgets within this sensitivity family. The 0.025 share for the upper certificates is divided across the four dataset-by-evidence combinations. The 0.025 share for lower certificates protects eight underlying binomial probabilities. Both B values are transformations of the same quarter-gate quantities. Different tables with their own error allocations can be read as separate families.

To average over tie handling and the analyst's three independent references, draw 63 honest reference widths on the candidate's current hypothesized enrolled pool. Let a equal and b exceed the candidate. The conditional expectation of the rank-one decision averaged over all three-element subsets is
sum(j=0,...,3) choose(a,j)choose(b,3−j)/[(j+1)choose(63,3)].
A randomly chosen subset from these i.i.d. references has the exact three-replay law. This oversample affects numerical integration, never the cost or decisions of the analyst. The deterministic upper certificate also grants the oracle the honest randomized width percentile U; integrating (1−U)^3 over the lowest 5% gives the analytical power cap in the manuscript.
