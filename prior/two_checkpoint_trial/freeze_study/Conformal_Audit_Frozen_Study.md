# Frozen evaluation of conformal audit protection

**The fitted rank audit reduced worst-case loss on both new checkpoints. The frozen comparison against the best possible fresh-data audit did not clear the threshold on both.** The trial certifies a positive gain of at least 0.077 percentage points on ImageNet. CIFAR-100 is inconclusive. The threshold set before evaluation was a certified gain strictly above 0.10 points on each checkpoint.

## Trial

We froze the protocol and both fitted auditors before scoring the final outcome partitions. The checkpoints are a CIFAR-100 ResNet-50 from the SMART reproduction and a torchvision ImageNet-1K ViT-L/16 from ViGeng's prediction archive. Neither set of checkpoint outputs appeared in the earlier audit experiments. The canonical benchmark image universes overlap the earlier work. The study is a prospective analysis of archived predictions with a local timestamp and hashes. It was not filed with an external registry. [ResNet-50 source](https://huggingface.co/vimarsh/smart-repro-cifar100-resnet50) · [ViT-L/16 source](https://github.com/ViGeng/predictions-on-datasets/releases/tag/v1.0.0)

On each draw the authorized procedure takes the 369th true-label score from 400 of 700 registered cases for each of five score families, then publishes the narrowest rule. A union-tail bound gives at least 90.05% expected coverage for honest one-draw tuning under independent target sampling, including dependent scores. The informed analyst may choose among twenty within-draw winners, subject to the same public-width cap in every arm. Each eligible submission must be no wider than its own authorized first rule, on the public width sample. The analyst best-responds separately to each announced audit. A withheld rule contributes zero signed loss per submission. Both auditors have a 5% honest false-alarm budget. Independent honest-only evaluation controls each fitted rule's size with the stated Monte Carlo confidence.

## Primary result

| Checkpoint | No audit, observed worst loss | Best possible fresh-data audit, bounded worst loss | Frozen rank audit, bounded worst loss | Certified lower gain versus optimal fresh |
|---|---:|---:|---:|---:|
| CIFAR-100 ResNet-50 | 1.945 | [0.904, 1.624] | [1.207, 1.231] | −0.327, inconclusive |
| ImageNet ViT-L/16 | 1.683 | [1.114, 1.227] | [1.017, 1.039] | +0.076, positive |

Loss is in coverage points per submission. Table endpoints are rounded outwards. In full precision, the two certified lower gains are −0.326242 and +0.076863 points. The primary bounds hold simultaneously with at least 99% Monte Carlo confidence on these fixed checkpoint populations. This confidence concerns simulated pools and attempts. It does not account for population and model variation across deployments.

The lower bound for the fresh optimum lets the auditor know the complete target outcome law, observe the exact released score and cutoff, and use unlimited independent target labels. We exhibit one width-feasible selection strategy that can cause at least the displayed lower loss against every such audit. For the rank audit we evaluate the exact strongest response on each candidate list using the fixed target law, then bound the average. These opposite bounds can overlap even if the rank audit truly protects more. The ImageNet result establishes a positive gain. Its lower endpoint does not certify the preregistered material margin. The negative lower endpoint on CIFAR-100 does not establish a loss. The analysis did not retune after observing these outcomes.

## What users receive

| Checkpoint | Audit | Honest flags | Searched rules withheld | Coverage among delivered sets | Labels per delivered set | Worst loss per submission |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-100 | None | 0% | 0% | 89.80% | 1.856 | 1.945 |
| CIFAR-100 | Fitted fresh | 4.96% | 15.59% | 89.87% | 1.866 | 1.611 |
| CIFAR-100 | Fitted rank | 4.98% | 27.09% | 90.20% | 1.922 | 1.219 |
| ImageNet | None | 0% | 0% | 90.43% | 2.238 | 1.683 |
| ImageNet | Fitted fresh | 4.41% | 19.11% | 90.85% | 2.329 | 1.216 |
| ImageNet | Fitted rank | 4.54% | 24.10% | 90.94% | 2.365 | 1.028 |

The unrestricted honest rules covered 91.74% of CIFAR-100 outcomes and 92.11% of ImageNet outcomes, with mean set sizes 2.178 and 2.812. These are estimates on the fixed outcome partitions. They describe the authorized first draw before screening. The fitted-rank rule's worst loss was smaller than the fitted fresh rule's by 0.392 points on CIFAR-100 and 0.188 on ImageNet, with paired Monte Carlo intervals [0.378, 0.407] and [0.174, 0.202]. It also withheld about 11.50 and 4.99 percentage points more searched submissions. Delivered coverage is conditional on the audit passing the rule. Increasing that coverage does not imply that more users receive sets. On CIFAR-100, for instance, the rank-delivered coverage interval [89.83%, 90.58%] includes 90%.

The fitted CIFAR-100 fresh auditor's unscaled flags reached 19.4% on the honest size-calibration stream. The predeclared honest-only rescaling reduced its flag probabilities by a factor of 0.256. The rank fit required a factor of 0.836. This makes the comparison against the fresh optimum especially important on that checkpoint. The lower bound against the optimum remains valid even if the fitted fresh auditor is far from it.

## Population results

**A finite-sample condition for strict improvement.** For dependent continuous scores with full joint support, suppose every score has the same increasing function relating target coverage to public set width. A candidate at the largest attainable enrolled rank for its score cannot lower coverage relative to the first width winner. A fresh auditor must spend some honest flag probability on those harmless candidates. A rank auditor can identify them and redirect that budget. The proof gives a strictly positive relative gap for every retry budget above one and every proper calibration subsample. Its uniform lower bound can be tiny when many cases are omitted, so it does not by itself establish a material gain.

**A matching solution with dependent scores.** For a fixed menu of binary true-label scores with arbitrary dependence and common marginal coverage, the declared procedure chooses the first narrow rule that qualifies. Otherwise it gives a larger rule. The pool type counts and the multivariate hypergeometric draw law give an exact linear program for both optimal audits, including all informed best responses. In the two-score example every possible output covers at least 90%. At twenty attempts, with 18 of 30 enrolled cases and 10% disagreement between the two scores' low-score indicators, the optimum worst loss is 3.299 points with fresh data and 2.219 with rank. The same model gives gains of 0.188, 0.586, and 1.079 points at two, five, and twenty attempts. At twenty attempts, changing disagreement from 2% to 19.8% reduces the gap from 1.814 to 0.500 points in this example. Those numbers characterize this model. They do not assert monotonicity across all score dependencies.

The binary-score model also gives an exact audit-budget threshold for zero loss. The rank auditor can eliminate all harm exactly when it can flag all honest low-rule records that could appear after a damaging switch. At 29 of 30 cases in the example and 5% false alarms, the best rank audit reduces worst loss to zero, compared with 1.574 points for the best fresh audit. At 30 of 30 there is no within-pool search loss for either record.

**When a strictly positive fraction survives.** In an aligned Gaussian experiment for the vector of cutoff coverages, the sharp minimax bounds coincide in the limit as the sampled fraction tends to zero. As it tends to one with a fixed retry budget, both absolute losses tend to zero, but the rank removes a positive fraction of the remaining loss. The proof gives matching high-fraction values and quantifies how a near tie between different scores affects the approximation. This is a theorem for the Gaussian experiment with dependent scores. A joint first-order approximation for real calibration does not by itself transfer minimax values over arbitrary tests of the finite rank.

**A general condition for zero gain.** In any finite candidate game, the protection gain is bounded by the expected largest product of a candidate's absolute loss and the change in its rank distribution after conditioning on the other public candidates. If that conditional distribution stays the same given the submitted artifact, the rank gives exactly zero protection gain. This occurs when each attempt uses an independent pool. The bound also applies under the trial's pointwise width cap. It distinguishes score agreement from information about the unselected draws.

## Assessment

The prospective result supports the rank audit's direction on both checkpoints against fitted competitors and establishes the stronger oracle separation on ImageNet. It does not yet establish the planned material gain on both checkpoints. The theory identifies population settings where the protection gap can be large and settings where it vanishes. Its strongest conclusions require specific score and width relationships. The experiment tests five practical scores without imposing those theoretical relationships.
