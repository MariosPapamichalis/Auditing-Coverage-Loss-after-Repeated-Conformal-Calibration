# Optimal single-release tests for the five-score, first-qualified search

## Observation model

An honest attempt chooses a uniform subset of 400 cases out of a registered private pool of 700, fits all five declared scores, and publishes the score identity and calibration cutoff producing the smallest mean set size on fixed public features. Let H denote the enrolled pool, X the public release, R its verified full-pool count, and C its true coverage on an independent deployment population. Simultaneously generate 199 independent complete honest replays on H and randomize width ties. Write Z=1 when the candidate lies in the narrowest 50 of the resulting 200 widths. Exchangeability gives P(Z=1 | H)=p=1/4, including at atoms. The 199 replays and tie randomization must be drawn anew for every candidate. Shared per-pool cutoffs do not generally give the following likelihood.

A retrying analyst draws up to B candidates, returning the first with Z=1 and returning the initial candidate if all B fail. The analysis compares this submitted output with the declared one-draw release. The output contains no stopping log, original subset seed, cross-attempt metadata, or qualifying flag. The auditor can use the entire released predictor and new labeled observations, optionally also R. Checking a private precommitted seed or an immutable sequence log gives a different experiment.

## Exact separation by evidence, and its scope

Let P denote the law of an honest draw including H, the candidate, its qualifying flag and candidate-specific evidence. The submitted candidate under search has likelihood ratio relative to P given by

$$ L(Z)=l_0+(l_1-l_0) Z, \quad
   l_0=(1-p)^{B-1},\quad l_1=[1-(1-p)^B]/p. $$

When an attempt first succeeds at position k its distribution is weighted by the probability that its k−1 predecessors failed. Summing those probabilities gives l₁. A released failed candidate can only be the first when all subsequent candidates also fail, which gives l₀. Both arguments condition on H. In particular the marginal distribution of H is preserved.

For evidence E and any randomized level-α test, write η(E)=P(Z=1 | E) computed under honest execution. Conditional expectation gives the exact evidence-specific likelihood ratio l₀+(l₁−l₀)η. The Neyman–Pearson lemma yields the *attained* optimal power

$$ \beta_E(\alpha)=\alpha l_0+(l_1-l_0)
  \inf_{0\le t\le1}\{\alpha t+E[(\eta(E)-t)_+]\}. $$

Indeed a randomized test φ at the upper α quantile of η attains the right side; the upper bound is immediate from E[ηφ]≤αt+E[(η−t)₊]. For E₀=(X,fresh data) and E₁=(E₀,R), this proves the exact two optimal powers; Jensen yields β₁≥β₀. Equality is possible when the additional rank leaves the relevant rejection region unchanged. Neither a universally strict improvement nor equivalence of R and the qualifying flag is assumed. For all E, β≤αl₁ when α≤p. This last bound is tight when the actual qualifying flag is available. Conditional inference for a fixed pool uses the analogous conditional honest law. Our benchmark numerical certificates are for marginal false positives under legitimate tuning in the specified benchmark population.

The expected paired coverage loss is

$$ E[C_1-C_B]=\{1-(1-p)^B-p\}
 [E(C\mid Z=0)-E(C\mid Z=1)]. $$

It follows from the likelihood and the honest conditional means. A finite benchmark can measure C on a disjoint outcome reservoir. The theorem requires no presumption that a smaller width implies lower coverage. Average loss and the fraction of individual releases losing at least two points are distinct. A universal claim on the probability of a harmful release evading detection also needs a joint law of paired harm and the decision; unconditional optimal detection power alone describes search histories.

## Confidence bounds that cover every auditor on these benchmark reservoirs

The public feature pool, model outputs, and unordered labeled reservoirs are fixed. The auditor receives an independently drawn 1,000-row labeled sample from a disjoint fixed reservoir. Those rows are independent of the hidden original pool and search. Conditional on X (and R if allowed), every feature computed from the fresh sample is a Markov randomization common to both hypotheses. Thus for benchmark-specific optimal power we can use **exact** finite cells X=(score,cutoff), or (X,R) for the rank arm. Width and prediction sets are deterministic given those cells and fixed public data. This argument grants the oracle knowledge of the entire population law. Fresh data still matter in practice for estimating that law. A new shared unobserved domain drawn jointly for auditor and analyst could break ancillarity and requires separate theory.

**Upper bound.** For a fixed threshold t define S(t)=Σ_cells [P(cell,Z=1)−tP(cell)]₊. Then β≤αl₀+(l₁−l₀)(αt+S(t)). We simulate independent registered pools. On each pool, draw 200 exchangeable candidates and randomize equal widths. Attach Z=1 to the narrowest 50. For each individual candidate the other 199 are legitimate independent gate replays. The 200 witnesses on one pool are dependent. Groups of 160 independent pools are the units for the following concentration calculation. For each group, replace cell mass in S by group frequencies to form S_g. Convexity gives E[S_g]≥S(t), and S_g lies between 0 and p(1−t) since precisely 50/200 qualify. No binning or smoothing is used in the upper bound. Use the upper empirical Bernstein confidence limit on E[S_g], and take the universal bound αl₁ whenever tighter. We prespecified t=0.75 on CIFAR-100 and t=0.70 on ImageNet using a separate pilot. Rank-arm upper bounds use αl₁ directly.

**Achievable lower bound.** On 12,000 separate fitting pools, estimate η on the exact cells with two pseudocounts with prior mean 1/4. Define a randomized high-η event A with approximately 6.5% honest fitting mass. Independently bound u=P(A) from below and v=P(A,Z=0) from above on 64,000 validation pools, using one cluster mean per pool. A test flagging on A with probability min(1,α/u) has exact or conservative size. It proves existence of a size-α test with power at least

$$ \min(\alpha,u_{lo})\{l_0+(l_1-l_0)\max(0,1-v_{hi}/u_{lo})\}. $$

One can top up unused false alarms if desired. This establishes attainable optimal power without assuming that the learned cell ranking is optimal. The displayed test uses the population value of u, as allowed to the oracle; an independent randomized-rank calibration can be used operationally.

**Error control.** For independent values with range length s and sample variance V, we use the one-sided Maurer–Pontil bound sqrt(2V log(2/δ)/n)+7s log(2/δ)/(3(n−1)). The two fresh-data dual estimates (one per benchmark) and the two event-mass statements for each of the four arm/benchmark combinations use δ=.05/10. Union bound gives simultaneous 95% coverage over both datasets, evidence types, and both budgets, conditional on fixed benchmark reservoirs and the independent fitting banks. All 400 dual groups, and each set of 64,000 single-pool cluster means, satisfy the independence requirements. The same 200 left-one-out gates within a pool are not counted as 200 independent trials. Training and validation are independently seeded. The simulation models randomized tie breaks with 64-bit uniform keys; probability of a gate-altering tie-key collision for a given 200-draw pool is at most 1.1×10⁻¹⁵.

The initial independent exploratory study (certificate.py, 40,000 cluster pools) reports a bounded-differences bound based on E[S_emp]≥S and a maximal replacement effect [(1−t)p+t(1−p)]/n. It selected the dual thresholds for the confirmatory study. The primary quantitative certificates are from refine.py. Compile certificate.cpp as a position-independent shared library named certificate.so alongside the Python scripts, and run refine.py once per data set. Inputs are the original pilot's fixed lookup arrays and private reservoir index arrays. The result is a computational certificate under the stated model with statistical uncertainty. It is not an exact enumeration of the adaptive five-score law.

Mathematical sources: the Neyman–Pearson lemma, the positive-part representation of upper-tail integrals, and Maurer and Pontil, “Empirical Bernstein Bounds and Sample Variance Penalization,” COLT 2009, Theorem 4, https://arxiv.org/abs/0907.3740 .

### Independent final full-histogram check

Because 160-pool dual groups can give an appreciable positive plug-in bias, the final confirmatory upper check evaluates the same fixed t on an additional 96,000 independent pools per benchmark (19.2 million left-one-out candidate witnesses). A pool replacement can alter S_emp by at most [(1−t)p+t(1−p)]/96,000. To see this, write its empirical dual as a supremum over indicators of sets of exact observation cells. For any such set, each pool's signed sum divided by 200 lies between −t(1−p) and (1−t)p. McDiarmid's bound therefore gives S(t)≤S_emp+[(1−t)p+t(1−p)]sqrt(log(1/δ)/(2·96000)), even if the supremum selects cells using the realized data. The independent block-count correction is essential. The final table recomputes lower confidence limits conservatively under δ=.05/12 for the four pairs of event-mass bounds, two per-benchmark grouped dual bounds and two per-benchmark full-histogram upper bounds. The same estimates cover both budgets. The grouped bounds were weak and the final table shows the full-histogram upper (capped by αl₁). final_certificate.py and its two *_final.csv outputs constitute the confirmatory histogram analysis. The separate posterior-completion program uses a different, often sharper, oracle upper bound.

The error statement is for the specified benchmark simulation distribution. It does not include prediction checkpoint or population-sampling error; confidence over fresh audits of other deployments requires a different model.

| Data, attempts | Optimal fresh-only power, simultaneous 95% limits | Optimal with verified rank, simultaneous 95% limits |
|---|---:|---:|
| CIFAR-100, 5 | 12.80–14.34% | 15.18–15.25% |
| CIFAR-100, 20 | 16.36–18.60% | 19.82–19.94% |
| ImageNet, 5 | 12.01–13.62% | 15.14–15.25% |
| ImageNet, 20 | 15.21–17.56% | 19.76–19.94% |

The rank lower limit exceeds the fresh upper limit in all four settings in this single family of simultaneous bounds. Limits are rounded; the CSV contains full precision. Empirical powers from independent locked classifiers can be lower than these oracle lower limits because the oracle tests may use the known benchmark law. The histogram check and posterior-completion certificates use separate simulations and error budgets. Report their individual confidence levels when citing both.
