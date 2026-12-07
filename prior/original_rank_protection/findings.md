# Does the original calibration rank protect releases that pass?

Yes. On both fixed benchmark populations, the best auditor with a verified rank achieves a strictly smaller mean paired coverage loss among the searched releases it passes. The improvement is about 0.05 coverage percentage points. This result concerns the five-score, 20-attempt, quarter-rank-gated protocol. The earlier width-gated protocol is a separate experiment.

## Finite-law optima

The loss on each search is coverage of the honest first classifier minus coverage of the submitted classifier, on the same outcomes. Both auditors have a 5% honest false-alarm budget. Smaller residual loss is better. All numerical ranges below are deterministic enclosures, rounded outward, in coverage percentage points.

| Benchmark | Loss before audit | Best public release + fresh data | Best with verified enrolled rank | Gain from rank |
|---|---:|---:|---:|---:|
| CIFAR-100 | 1.15313 | [1.03384, 1.03386] | [0.98198, 0.98199] | [0.05186, 0.05187] |
| ImageNet | 1.24314 | [1.05612, 1.05613] | [1.00724, 1.00726] | [0.04887, 0.04888] |

Using 0.05 coverage percentage points as a practical yardstick, CIFAR-100 clears it and ImageNet falls strictly below it in these enclosures. The earlier threshold was set for another comparison.

The baseline is an oracle for the fixed benchmark law and can exploit all public information. The second auditor also knows where the released cutoff ranks within the 700 enrolled cases. Both can randomize alarm decisions at their threshold. The calibrated score, cutoff, and tie key identify the released classifier. Independent fresh cases add no evidence about the private attempt history once that classifier and the fixed population law are known.

## What explains the difference?

Under the specified fallback, a submitted rank that could never qualify identifies an unchanged first attempt. Its paired loss is exactly zero. The rank-aware auditor can recognize these cases and spend its alarm budget elsewhere. Among ranks that do qualify, different submitted classifiers can have the same evidence of search and different expected coverage losses. A rule optimized for detection can choose the wrong cases among those ties.

To attain the optimum, take the probability of each observable under honest and searched release and its signed loss mass under searched release. For a candidate passing loss z, order cells by (loss mass minus z times searched mass) divided by honest mass. Alarm on positive cells in this order up to the 5% budget and randomize at the boundary. At the optimum the passing loss equals z. Dropping the private rank requires pooling these masses before ranking. The first and submitted classifiers share the enrolled pool throughout this calculation.

## Independent policy replay

Independent simulations used 1.5 million release bundles per benchmark, paired across the two fitted rules. These values check whether executable policies approach the sharp bounds. Standard errors here describe simulation on fixed populations.

| Benchmark | Fresh residual | Rank residual | Paired gain (SE) | Searched releases passing, fresh / rank |
|---|---:|---:|---:|---:|
| CIFAR-100 | 1.0338 | 0.9832 | 0.0506 (0.0007) | 82.97% / 80.06% |
| ImageNet | 1.0565 | 1.0081 | 0.0484 (0.0007) | 84.02% / 80.06% |

A separate Monte Carlo certificate bounded the sharp gain simultaneously on both benchmarks at 97.6% confidence. Those intervals were [0.0467, 0.0569] points on CIFAR-100 and [0.0423, 0.0547] on ImageNet, rounded outward. The deterministic calculation above removes that source of simulation uncertainty.

On ImageNet the original lowest-rank detection cutoff produced 1.0790 points of residual loss versus 1.0674 for the fresh-data detection cutoff in the paired replay. The rank remains informative. The detection-optimal choice of which cases to flag within a tie matters for coverage.

## Scope for the manuscript

The study establishes an attainable protection gain on a fixed finite law. It does not establish nominal coverage, a gain for every private search strategy, or lower real-world operating cost. The false-alarm budget is matched on honest releases. Acceptance rates among searched releases can differ.

## Verification

Stored scores and outcome labels were read from the original replication archive. The calculation reproduced its unconditional paired losses. A separate exhaustive toy computation checked the shared-pool signed masses and both optimal auditors against a linear program. The archive includes the numerical enclosures, statistical certificates, runnable code, frozen audit policies and independent policy checks.

### Absolute coverage among passing releases

As a secondary diagnostic, I computed actual submitted-classifier coverage under the two frozen near-optimal policies. This objective was not used to select the policies.

| Benchmark | Fresh-only policy | Rank-aware policy | Change in absolute coverage (points) |
|---|---:|---:|---:|
| CIFAR-100 | 88.7539% | 88.7289% | -0.0251 |
| ImageNet | 89.8977% | 89.9391% | +0.0413 |

Changing the audit also changes which bundles pass and hence their paired first-draw baseline. A smaller relative loss can coexist with lower absolute coverage.
