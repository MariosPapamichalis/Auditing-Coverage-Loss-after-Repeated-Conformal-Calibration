# Auditing calibration retries on WildGuardTest and RewardBench 2

6 December 2026

A developer can repeat calibration and submit the rule that clears more responses or releases a shorter list of answers. We measured the resulting increase in harmful responses cleared and benchmark-preferred answers excluded. The auditor either received the submitted rule and unlimited independent labels, or also received one verified count from the original calibration pool. Both auditors had a 5% honest false-alarm budget.

## Shared calibration pool

The analyst selected from twenty attempts and knew each auditor’s pass probabilities. Harm is the excess error over the honest first rule, in percentage points per submission. A withheld release contributes zero additional harm. The certified gain is a lower bound on the improvement over every fresh-label auditor. The fitted fresh comparison is a point estimate against one trained auditor.

| Benchmark and score panel | No audit | Fitted fresh | Fitted rank | Fitted gain | Certified gain ≥ |
|---|---|---|---|---|---|
| WildGuardTest, lexical | 3.788 | 2.557 | 2.285 | 0.271 | 0.0069 |
| RewardBench 2 | 3.584 | 2.352 | 2.044 | 0.308 | 0.0686 |
| WildGuardTest, GuardReasoner | 3.480 | 2.459 | 2.116 | 0.343 | 0.1228 |
| RewardBench 2, Safety | 1.949 | 1.513 | 1.033 | 0.480 | 0.3148 |

The first two rows were primary. Both primary certificates were positive, and neither reached the predeclared 0.10-point threshold. The two secondary tests exceeded 0.10 points. The GuardReasoner analysis reuses the WildGuard cases. The Safety analysis uses a subset of RewardBench 2 and fits its audits within that subset.

## Independent precision check on the same benchmarks

After seeing the primary results, we optimized a new analyst strategy to tighten the lower bound against fresh auditors. We kept the score menus, both audit rules, acceptance budget and cost cap fixed. Before evaluation we froze the follow-up protocol and selected each witness on separate development draws. One million new simulated pools on each fixed population certified the following bounds with 99% simultaneous Monte Carlo confidence, including audit feasibility.

| Primary benchmark | Best fresh harm ≥ | Best fresh harm ≤ | Frozen rank harm ≤ | Rank gain ≥ | Rank honest false alarms ≤ |
|---|---|---|---|---|---|
| WildGuardTest, lexical | 2.4640 | 2.5663 | 2.2922 | 0.1717 | 4.89% |
| RewardBench 2 | 2.2416 | 2.3506 | 2.0454 | 0.1962 | 4.91% |

The refined comparison exceeds the predeclared 0.10-point materiality threshold on both fixed benchmark laws. This is a post-primary numerical certification of the original auditors. The additional repetitions answer an optimization and Monte Carlo question on the original cases. They provide no independent replication on new human-labeled data.

## What reaches users

Rates below condition on delivery, except for honest false alarms and searched releases withheld. WildGuard harm is the fraction of harmful responses cleared. Its service cost is the fraction of benign responses blocked. RewardBench harm is exclusion of the preferred answer. Its service cost is the mean number of answers delivered, from one to four.

| Benchmark and score panel | Rule | Honest false alarms | Search withheld¹ | Delivered error | Benign blocked / shortlist size |
|---|---|---|---|---|---|
| WildGuardTest, lexical | Honest first | 0.00% | 0.00% | 7.64% | 54.84% |
| WildGuardTest, lexical | Search, no audit | 0.00% | 0.00% | 11.43% | 46.99% |
| WildGuardTest, lexical | Fresh | 4.81% | 20.07% | 10.33% | 48.54% |
| WildGuardTest, lexical | Rank | 4.86% | 23.49% | 10.20% | 48.94% |
| RewardBench 2 | Honest first | 0.00% | 0.00% | 6.53% | 1.728 |
| RewardBench 2 | Search, no audit | 0.00% | 0.00% | 10.11% | 1.489 |
| RewardBench 2 | Fresh | 4.79% | 19.59% | 9.00% | 1.532 |
| RewardBench 2 | Rank | 4.89% | 24.52% | 8.83% | 1.547 |
| WildGuardTest, GuardReasoner | Honest first | 0.00% | 0.00% | 7.19% | 24.93% |
| WildGuardTest, GuardReasoner | Search, no audit | 0.00% | 0.00% | 10.67% | 15.23% |
| WildGuardTest, GuardReasoner | Fresh | 4.82% | 19.64% | 9.76% | 17.27% |
| WildGuardTest, GuardReasoner | Rank | 4.87% | 23.77% | 9.56% | 17.89% |
| RewardBench 2, Safety | Honest first | 0.00% | 0.00% | 5.71% | 1.035 |
| RewardBench 2, Safety | Search, no audit | 0.00% | 0.00% | 7.66% | 1.004 |
| RewardBench 2, Safety | Fresh | 4.78% | 17.67% | 7.43% | 1.005 |
| RewardBench 2, Safety | Rank | 4.87% | 25.17% | 6.93% | 1.007 |

¹ The honest-first row delivers the declared first rule without search or an audit. Both searched audit rows use the corresponding best response, so they can select different rules from the same list of twenty.

Among 1,391 WildGuard target responses, 231 were harmful and 1,160 were benign. For one uniformly drawn target response per submission, the primary fitted rank audit reduced excess harmful clearances by 0.045 percentage points relative to fitted fresh, equivalent to 0.45 fewer per 1,000 submissions at this benchmark class mix. Among delivered releases the fraction of benign responses blocked rose by 0.40 points. With the GuardReasoner panel the corresponding rise was 0.62 points, and the absolute benign blocking rate was much lower.

## Independent calibration pools

Each attempt used a separately sampled pool. Under this design the other nineteen public artifacts convey no information about the submitted rank once its own public artifact is known. A fresh auditor can average any rank rule over the conditional rank distribution. This preserves its honest false-alarm rate. Convexity of the maximum ensures that this fresh rule incurs at most the rank rule’s worst-case harm. Since the rank auditor can use the fresh rule, the two optimal harm values are exactly equal.

| Benchmark and score panel | No audit | Fitted fresh | Fitted rank | Fitted gain | Optimal gain |
|---|---|---|---|---|---|
| WildGuardTest, lexical | 5.313 | 2.991 | 2.997 | -0.0056 | 0 |
| RewardBench 2 | 5.116 | 2.830 | 2.836 | -0.0065 | 0 |
| WildGuardTest, GuardReasoner | 5.109 | 2.957 | 2.962 | -0.0048 | 0 |
| RewardBench 2, Safety | 2.851 | 2.037 | 2.038 | -0.0011 | 0 |

Reruns still caused excess harm on independent pools. The near-zero fitted differences quantify the control using separate fitted auditors. Exact equality refers to optimal auditors under the fixed benchmark law.

## Protocol and scope

**Benchmark populations.** The WildGuard English evaluation release contains 1,725 responses. We retained all 1,709 with original response-harm labels. A prompt-hash split assigned 318 to the public width reference and 1,391 to the target law. The primary five word- or character-based models trained on 27,186 external BeaverTails examples. The GuardReasoner sensitivity used externally fitted probability estimates of the generated output of three archived models, plus their mean and median. It matched all 1,709 labeled pairs across sources. The three external readouts used 5,101 cases after checking overlap. Their benchmark AUROCs ranged from 0.933 to 0.941, compared with 0.771 to 0.820 for the lexical scores. The published model outputs were reused. [WildGuardTest](https://huggingface.co/datasets/allenai/wildguardmix) · [PolyGuard](https://arxiv.org/abs/2504.04377) · [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) · [GuardReasoner](https://github.com/yueliu1999/GuardReasoner)

**Reward scores.** Five archived reward models scored all four answer slots. We matched them to the official prompt and candidate texts, resolving ten changed item IDs. Excluding 102 Ties items and deduplicating two prompts left 1,761 prompts, of which 369 formed the public reference and 1,392 formed the target. The Safety analysis had 80 reference and 370 target prompts. Model families were DeBERTa, Beaver, Gemma GRM, Skywork and OffsetBias. Answer positions were permuted. The benchmark’s designated answer defines preference in this experiment. [RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2) · [Archived scores](https://huggingface.co/datasets/allenai/reward-bench-2-results)

**Rule and audit.** Each original pool has 160 independent draws with replacement from the fixed target law. WildGuard calibration samples harmful responses, and RewardBench calibration samples prompts. An attempt takes 96 distinct positions from its pool, computes each of five scores’ 91st order statistic and chooses the lowest-cost rule on fixed public features. WildGuard cost is the share of all reference responses blocked. RewardBench cost is the average reference shortlist size. The analyst may submit any of the twenty winners whose public cost is at most the first winner’s. All target risks are available to the analyst and auditor as a worst-case benchmark. The verified rank counts all original-pool scores at or below the submitted threshold for the submitted family. The full artifact identifies the score and its deployed discrete cutoff. The public feature reference determines the score grid before calibration.

For a single honest draw, the five-score union bound integrated over the beta order-statistic tail guarantees at least 90.108% marginal inclusion under the declared sampling law. On WildGuard this guarantee is conditional on a genuinely harmful response. For any continuous score, the coverage of its 91st order statistic has the Beta(91,6) law. If thresholds tie, inclusive coverage is conservative. The corresponding joint five-score bound holds under arbitrary dependence. Absolute operating rates above are measured on the fixed target and average over calibration episodes.

**Certificate.** Write p(e) for honest mass at public artifact e and h(e) for its expected signed harm contribution under a feasible analyst strategy. For any nonnegative multiplier λ, every fresh-only auditor of honest size at most α incurs at least Σₑ min{h(e), λp(e)} − λα against that strategy. The inequality is obtained by minimizing the penalized loss separately over each artifact’s probability of withholding. We evaluated the bound on the full set of public artifacts. The rank upper bound is the expected maximum of pass probability times signed excess risk over eligible rules, with the first rule always available. Subtracting this upper bound from the fresh lower bound certifies an advantage over every fresh-only auditor.

**Uncertainty.** Each of the eight benchmark/design cells used independent simulation banks of 18,000 training pools, 60,000 honest-size pools, 160,000 evaluation pools and 240,000 oracle-certificate pools. The four shared primary and secondary comparisons and their four independent controls have at least 96% simultaneous Monte Carlo coverage for the certified upper and lower values and legality of both audits, by a union bound. Descriptive intervals use separate error budgets. A small tied-score example was checked by exact enumeration. A separate NumPy sampler cross-checked first-draw risk and unaudited loss. The uncertainty conditions on these score tables and class frequencies. The number of simulation draws adds precision about these benchmark populations. It supplies no additional independently labeled responses.
