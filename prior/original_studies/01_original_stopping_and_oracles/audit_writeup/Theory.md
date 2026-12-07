# Auditing a conformal release after undeclared recalibration

## Observation model

A release declares a benchmark population, an enrolled pool of N items, one uniform n-item subset draw, a menu of scores or hyperparameters, a public size objective and the tie rule. Each eligible attempt executes the entire declared procedure, including its permitted score selection. The reference protocol draws once. The alternative independently redraws the subset B times on the same pool, runs the same procedure each time, and returns the result with lowest public mean set size. Ties use the first attempt. The auditor sees only the chosen result and its permitted evidence. The pool and objective must be registered before the draws. Supplied ranks are assumed to be independently checked. Actual search logs would change this observation model.

## 1. A bound on any one-release audit

Condition on all context shared by the attempts and the audit, denoted by H. This includes the original pool, common feature sample, fresh audit data, any independent reference simulations and, for a randomized test, a common audit coin. Eligible one-shot results are conditionally independent with the same law. A test that flags a chosen attempt can only flag if it would flag at least one of the B candidates. Writing a(H) for the one-shot probability of a flag conditional on H gives

$$P_B(\mathrm{flag})\le 1-E[(1-a(H))^B]\le 1-(1-\alpha)^B,$$

whenever the marginal honest flag rate is at most α. The second inequality follows by convexity of (1−a)^B. The argument permits arbitrary declared fitting, score tuning and rounding inside an attempt. It permits any selection among the B candidates. It requires that the reported rule and evidence for a given candidate would be the same whether that candidate came from one or B attempts. Disclosure of the attempt count is outside this bound.

The ceiling is 22.62% at five attempts and 64.15% at twenty when α=5%. This bound describes population error probabilities. A held-out ROC estimate fitted to a finite honest sample can exceed the theoretical ceiling.

## 2. A rank that accounts for legitimate tuning

Given the registered pool and the public protocol, let W be one honest attempt's reported width. Conditional on the width, the distribution of the other released metadata is the same under one draw and under selection of the smallest width with the first-index tie rule. For each mass point w, the likelihood ratio of the selected release to an honest release, conditional on the pool, is

$$L_B(w)=\frac{P(W\ge w)^B-P(W>w)^B}{P(W=w)}.$$

Indeed, the numerator is the chance that the minimum equals w. Within the candidates tied for that width, selecting by attempt index preserves the conditional law of the other metadata. Expanding the difference of powers shows L_B(w) is decreasing in width. The Neyman–Pearson test with the pool known thus flags the lowest widths, randomizing at its critical value. When the width distribution is continuous, this test attains the bound above exactly. With atoms the optimal power can be lower.

A custodian can provide a single randomized position among 199 independent, complete one-shot replays of the approved protocol on the original pool. Under honest execution, the 200 widths are exchangeable conditional on the pool. Random tie ranks give a uniform position. Flagging the smallest 10 positions gives exactly 5% conditional false alarms. This rank incorporates permissible score tuning, and a change of score inside a legitimate attempt does not require a multiplicity correction. The custodian must be able to reproduce every candidate score and the published width objective. The experiment integrates the tie coin and reports its alarm probability. A production system can draw the coin independently and return one integer. This application uses the standard exchangeability principle behind conditional Monte Carlo tests.

If widths are continuous and the labeler selects the minimum of B independently drawn attempts, the chance of a flag with 199 replays is
$$1-\binom{199}{10}/\binom{199+B}{10}.$$
This is the probability of finding at least one selected-protocol draw in the lowest ten among the 199+B widths. At B=20 this gives 62.43%. Discrete width ties account for small differences with the benchmark observations.

## 3. What width-based selection implies for coverage

Let C be the population coverage of the honest candidate's realized rule. The law for the selected release reweights the entire joint one-shot law by L_B(W), conditional on the pool. In particular,

$$E[C_1-C_B]=E[(1-L_B(W))C].$$

The outer expectation includes the registered pool. Low true coverage among unusually narrow candidates creates a positive loss; the width distribution alone does not identify its magnitude. For an audit with alarm probability h given a released rule and context (integrating independent audit randomness), the probability that the selected release escapes and has absolute coverage below c is
$$E[L_B(W)(1-h)\mathbf1_{\{C<c\}}].$$

These identities concern the selected rule's absolute coverage or its expectation. The paired loss used in the experiment compares the one-shot and selected candidates from the same twenty draws. Its distribution requires retaining that pairing. Audit power, evidence for a procedure change, and the magnitude of undercoverage are different quantities.

## 4. The simpler rank tested in the primary experiment

R counts original-pool true-label scores at or below the released threshold for the released score. For one fixed score with no ties, its one-shot cumulative distribution obeys
$$P(R\le r)=P\{\operatorname{Hypergeom}(N,r,n)\ge k\}$$
at conformal order rank k. With inclusive ties that event can only become less frequent. If any of J scores can be chosen in an attempt, a lower-tail test with size α/J for each individual score controls false alarms for their selection by a union bound. In these data the five-score correction was conservative. The primary experiment learned a stronger null by simulating honest releases through the complete declared score-selection procedure. This gives a marginal false-alarm guarantee given exchangeability with its trusted reference bank. It does not guarantee 5% conditional on each publisher pool. The replay rank in section 2 does.

For the original fixed-score example, taking minimum ranks across B subsets gives a full-pool rank mixture. Conditional on rank R and i.i.d. continuous scores, true coverage has a Beta(R,N+1−R) law. The finite audit hit count is a corresponding beta-binomial mixture. With N=700, n=400, k=361 and B=20, mean coverage is 88.0747% versus 90.0249% for a single draw. The optimal invariant test using 1,000 fresh scores has 25.45% power at a 5% false-alarm rate, compared with 31.48% if the population score distribution is known and 63.93% with the true pool rank. Once the pool rank is observed, the fixed-score model's conditional coverage and audit count distributions carry no additional information about B. The adaptive score experiments below require separate evaluation.

## Scope and prior work

All numerical power results concern the specified search objective and complete registered pool. True model distribution shift, manipulated enrollment, changing an unregistered objective, or random initialization that the legitimate protocol cannot replay can alter these conclusions. Multiple releases or genuine process logs can convey more information than a single result.

- *Replicable Conformal Prediction*: <https://arxiv.org/abs/2608.23638>
- Zeng, Liu, Jing and Wei, *Parametric Scaling Law of Tuning Bias in Conformal Prediction*: <https://proceedings.mlr.press/v267/zeng25e.html>
- Marques, *Universal distribution of the empirical coverage in split conformal prediction*: <https://arxiv.org/abs/2303.02770>
- Hemerik and Goeman, *Exact testing with random permutations*: <https://doi.org/10.1007/s11749-017-0571-1>
