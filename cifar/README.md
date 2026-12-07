# Post-primary CIFAR-100 enrollment and numerical precision analysis

The setup, fixed seeds, objectives and historical hashes are in PROTOCOL.md and results/seal.json. Input arrays and original public trial implementation are shipped locally. The 2,000-case pool here is the enrollment reservoir; each simulated release list draws a common pool of 700 and uses five score families and 20 attempts. The goal is to separate the practical quality of the frozen fresh fit from the information carried by the recorded rank. Reusing the fixed enrollment reservoir is an operational assumption. Target labels enter the numerical oracle certificate and evaluation. Practical coverage features depend only on the original 1,500 development outcomes.

With Python 3, NumPy, SciPy and a C++17 compiler with OpenMP:
```sh
OPENBLAS_NUM_THREADS=1 python study.py fit --threads 3
OPENBLAS_NUM_THREADS=1 python study.py evaluate --threads 3
OPENBLAS_NUM_THREADS=1 python operating_points.py
python report_bounds.py
python validate.py
```
The fit stage records the tables and numerical adversary before the evaluation stage checks them. Results can vary in the last floating-point digits with compiler or hardware. Independent probability laws are conditional on fixed benchmark tables.

## Finite-slate certificate

Let p_j be the honest probability of fresh artifact j, with j identifying a family and its exact cutoff. For a randomized, width-feasible analyst let h_j be expected excess risk times the indicator that this analyst submits j. Its chosen risk increments are between 0 and 0.20. Every fresh audit with honest flag budget alpha then leaves at least sum_j min(h_j, lambda p_j) - lambda alpha for any lambda >= 0. This follows by writing the loss as sum_j (1-a_j) h_j and adding the nonpositive budget penalty lambda (sum_j p_j a_j - alpha). Evaluation sums over each of the 20 equally likely choices of first candidate in each independent pool. For the fixed true minimizing choice of h or lambda p in each coordinate, a single-pool contribution lies between the sum of coordinatewise minima and maxima across positions (including duplicates). The plug-in minimum is no greater than the sample mean for that fixed choice. Sample variance of that sample mean's summands is at most the sum of squared maximum endpoint distances to any common center divided by n-1. Empirical Bernstein applied once to the fixed choice, with range 0.20+lambda and this variance upper bound, gives the reported lower endpoint. Evaluation requires no complexity penalty for the number of IDs. The risk cap limits only the concrete witness. The auditors' upper endpoints maximize over all feasible candidates with no such cap.

Across nine two-sided mean bounds and one lower bound at one-sided error 0.0005 each, the joint error is at most 0.0095. results/certified_report.json is the authoritative derived report. The raw sealed results/precision.json includes a preliminary negative-ratio diagnostic for frozen_rank. Its negative numerator requires a different denominator to obtain a valid lower bound; report_bounds.py handles all signs. Ratios are only interpreted for the positive refitted rank comparison. The utility outcomes in results/operating_points.json are descriptive estimates from an additional 80,000 independent pools.
