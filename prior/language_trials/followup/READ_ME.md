# Independent shared-pool certificates

This supplement runs after the primary analyses. `PROTOCOL.md` specifies the new, disjoint simulation seeds, sample sizes, fixed flag tables, and error allocation. `SOURCE.sha256` records the code used. `WITNESS.sha256` binds both learned witness files and manifests before the first new evaluation. The witness may use the fixed benchmark risk and cost, as does the primary informed analyst.

Run from the followup directory under the replication package root, with the primary `engine`, `games`, and `results` siblings present. With Python, NumPy, SciPy, a C++17 compiler and OpenMP available, train both datasets before either test, then run both tests. Three threads were used. Each invocation conditions on the original benchmark, protocol and audit tables.

```bash
OPENBLAS_NUM_THREADS=1 python run.py dev wild --threads 3
OPENBLAS_NUM_THREADS=1 python run.py dev reward --threads 3
OPENBLAS_NUM_THREADS=1 python run.py test wild --threads 3
OPENBLAS_NUM_THREADS=1 python run.py test reward --threads 3
```

## Certificate

Let h_e be the new witness's expected accepted-independent excess risk contribution from selecting public artifact e before auditing, and p_e the probability that an honest release is e. The witness draws among feasible retries with the frozen exponential probabilities. Its first-release fallback and .20 cap keep harm nonnegative and bounded. If an arbitrary fresh oracle flags e with probability f_e and flags at most 5% of honest releases, its worst-case harm is at least sum_e (1-f_e)h_e. Adding the dual penalty lambda*(sum_e p_e f_e-.05) and minimizing over unconstrained f gives sum_e min(h_e,lambda*p_e)-.05*lambda. This bound holds for the entire artifact table, even when an unlimited fresh-label audit knows the benchmark law exactly.

For each independent pool and exchangeable retry list, average over all 20 possibilities for the first release. Write c_i for the probability-weighted excess risk contributed by retry i under this rotation average. The pool contribution to the dual before subtracting .05*lambda, at an arbitrary flag table f, is sum_i [(1-f_i)c_i + f_i*lambda/20]. It lies between L=sum_i min(c_i,lambda/20) and U=sum_i max(c_i,lambda/20). Fix a table f* attaining the population dual minimum (finite artifact menu). The sample dual minimum is at most the empirical objective evaluated at f*. The sample variance of the latter pool integrand is bounded above by inf_t sum_j max((L_j-t)^2,(U_j-t)^2)/(M-1). Indeed, the usual empirical variance minimizes squared deviation over t and the displayed bound dominates the squared deviation at each t. The numerical solver can use any candidate t and stays conservative. The integrand range lies in [0,.20+lambda]. Subtracting the one-sided empirical Bernstein radius based on this upper variance bound from the empirical full-table dual minimum gives the reported valid lower endpoint. The estimate can be downward biased when artifacts are rare.

Compute the exact list-wise optimizing analyst's harm by enumerating the retries at each first position for each fixed audit table. An honest false flag is averaged over all positions. The mean and upper endpoint of each pool statistic use independent lists as sampling units. For a bounded statistic with empirical variance v, span d and error delta, the radius is sqrt(2*v*log(2/delta)/M)+7*d*log(2/delta)/(3*(M-1)). Using delta=.001 for each of five bounds on each of two benchmarks gives joint coverage of at least .99 across this supplement. This covers Monte Carlo uncertainty conditional on benchmark and scoring tables; benchmark sampling and scorer transfer are separate questions. The shared-pool certificate lower gain is the fresh-oracle lower endpoint minus the upper endpoint on harm against the frozen rank audit, provided its honest false-alarm endpoint is at most .05.
