# How much coverage can a strategic CIFAR-100 release lose and still pass?

On the fixed CIFAR-100 DenseNet-40 population, the minimum over admissible auditors of the maximum signed coverage loss among passing releases lies between **1.8408 and 1.9824 coverage percentage points** (outward rounding, at least 99% simultaneous Monte Carlo confidence). The auditor commits to its randomized rule before the analyst chooses a publication policy. The numerical minimax gap is **0.1416 points**. For the specific auditor furnishing the upper bound, an analyst that reads its announced alarm probabilities achieves **1.9475 points**, with a simultaneous interval of **[1.9420, 1.9530]**. Against this auditor the achievable lower and universal upper endpoints differ by **0.0404 points**. The two comparisons answer different questions.

## What is observable

The fixed population, public width table, five scoring functions, partition and legitimate tuning rule are the ones in the prospective CIFAR-100 DenseNet-40 experiment. Each bundle gets a new 700-case pool drawn from 2,000 eligible examples. Each of twenty independent 400-case subsets of that pool yields five cutoffs at order statistic 361. The declared score choice minimizes public mean set size over the five, with the original tie rule. The analyst keeps all twenty winning artifacts. A single honest release is the first such artifact. Width is the average number of labels in a prediction set on the fixed 1,000 public feature cases. The width constraint applies to all published releases before audit and requires the mean to be at most that of the original first-qualifying search (estimated 2.46455).

The auditor sees only the submitted score, cutoff, public width and verified hit count on the original pool. It may randomize and may know the entire fixed-population law. The analyst sees its own candidate list and the auditor's flag probabilities, including any announced randomization probabilities. The analyst does not see the future audit coin. The constructive analyst uses 3,500 separate development labels to estimate coverage at submitted cutoffs. The 3,500 final outcome labels are used to score the releases and to construct the oracle auditor. No final coverage lookup is used in the analyst's choice. This is a retrospective game on the same finite evaluation population. Independent draws give Monte Carlo uncertainty conditional on those images and this checkpoint.

Let $D_i=C_1-C_i$, in percentage points, with both coverages evaluated on the same outcome population. For published index $I$ and audit pass probability $a(e)$, the endpoint is $R=\mathbb E[a(e_I)D_I]/\mathbb E[a(e_I)]$. An improved release contributes a negative loss. The false-alarm budget is $\mathbb E_P[1-a]\leq0.05$ under the declared one-shot tuning law $P$. A rule below the budget can achieve exactly 5% by independently rejecting a constant fraction of its passes. This leaves every selection policy's passing mean equal, and the common multiplicative change of pass probabilities preserves the head-to-head analyst's ordering.

## What the analyst does

For candidate $i$, estimate its coverage $\hat C_i$ from the empirical true-label score CDF on the development data. Read the announced probability $a_i$ of passing that candidate. Publish the candidate maximizing
$$
a_i(\hat C_1-\hat C_i-r_s).
$$
The offset $r_s=1.72641096$ is fitted in the development-coverage game. The product criterion favors a release with substantial predicted loss that still has a chance to pass. A low pass probability can also be advantageous on a bundle with below-average attainable loss because passing means condition on audit acceptance.

Against the exhibited auditor, this rule passed **60.44%** of searched releases on three million independent bundles. Within the passes, first-draw coverage was **89.4317%** and published coverage was **87.4843%**. The published score differed from the honest first score on **57.59%** of bundles. Mean published width was **2.3208**. The simultaneous upper bound on this width was **2.3221**, below the original search's lower bound of **2.4592**.

The uniform lower certificate uses a second policy. Fit a shadow auditor using only development coverages, as in the supplied code. Round the first development coverage to the nearest quarter-point on the grid from 81 through 97, clipping at its ends. Use the same product criterion with the shadow pass probabilities and add independent Gumbel noise of scale 0.035 before selecting the largest value. This policy has mean width 2.3199 and forces at least 1.8408 points of passing loss for every allowed auditor. The construction itself works without knowing the chosen auditor. A rule-aware refinement in the code can substitute a lottery of same-score rules with smaller or equal cutoffs, no larger widths, and exactly the same expected pass probability as the initially selected candidate. Its denominator stays fixed and its numerator can only increase, since each substitute has a nested prediction set. This refinement preserves the lower guarantee. Its measured gain against the exhibited auditor was very small.

## Why the upper bound covers every selection strategy

For a fixed pass rule $a$ and pivot $r$, every publication policy satisfies
$$
\mathbb E[a_I(D_I-r)]\leq\mathbb E\max_{1\leq i\leq20}a_i(D_i-r).
$$
The right side grants the chooser the true outcome coverage of every attempt and removes the width constraint. Evaluate it for a single frozen auditor that interpolates flag probabilities within each score family using the published rule's fixed-population coverage and its verified count. At $r=1.982$, four million fresh independent bundles gave mean excess $-0.0018950$ with a one-sided allowance of 0.0020854. The mean minimum pass probability across the twenty candidates was at least 0.51699. Dividing the remaining positive excess by that lower bound gives **1.98237**. The same experiment bounded the honest false-alarm probability above by 0.049641.

For the full finite-law game there is also an exact optimization characterization. Let $w_0$ be the width cap and $W_i$ the public width. For each pivot, minimize over all honest-size-constrained $a$ and $\mu\geq0$ the expectation
$$
\mathbb E\max_i\{a(e_i)(D_i-r)-\mu(W_i-w_0)\}.
$$
Its zero gives the known-law minimax passing loss. For fixed $a$, linear programming duality for randomized selection conditional on the observable candidate list prices the mean-width constraint by $\mu$. For fixed $r$ the original centered payoff is bilinear in the analyst and auditor policies, which range over convex compact finite polytopes. Also, all policies pass with probability at least $0.95^{20}$: for each list the selected pass probability is at least the product of the twenty pass probabilities, and conditional independence followed by Jensen's inequality gives the bound. Thus the sign of the centered game determines which side of its value the pivot lies on. If knowledge of the benchmark sampling law or deployment coverages is restricted, the oracle optimization still upper-bounds the restricted analyst. The numerical upper certificate needs only one feasible auditor and takes $\mu=0$.

## Why the lower bound covers every auditor

Fix the shadow policy. At each exact evidence value $e$, let $p_e$ be honest mass, $q_e$ selected mass, and $h_e=\mathbb E[D_I\mathbf 1\{e_I=e\}]$. For every level-5% auditor and every $\lambda\geq0$,
$$
\mathbb E[a_I(D_I-r)]\geq\sum_e\min(h_e-rq_e,\lambda p_e)-0.05\lambda.
$$
This follows by adding $\lambda(\mathbb E_P[1-a]-0.05)\leq0$ to the objective and minimizing separately over $0\leq a(e)\leq1$. At $r=1.84$ and $\lambda=1.26$, the empirical right side was 0.00511249. Its one-sided sampling allowance was 0.00430312. The remaining positive 0.00080937 lower-bounds the increase over the pivot since passing probability is at most one.

The certificate uses two million independent enrolled pools. It draws 64 candidates within each pool, integrates over uniform twenty-candidate subsets and their possible first positions, and accumulates masses at the exact submitted score, cutoff and count. Within each possible first-coverage bin the candidate with the greatest perturbed priority in a subset wins. An item with $t$ lower-priority items wins a uniform subset with probability $\binom{t}{19}/\binom{64}{20}$. Conditional on that event the first position is uniform over the twenty, so the unreported first coverage can be integrated using the lower-priority items in that first-coverage bin. The supplied C++ code performs this sum. Uniform subset integration preserves the required joint law; independent pools are the sampling units.

For the population minimizer of the unpenalized cellwise choice in the displayed dual, its empirical objective dominates the empirical sum of minima. A one-sided bounded empirical Bernstein bound for that fixed population decision therefore lower-bounds its population objective even when some evidence atoms are absent from simulation. Its empirical variance is bounded by the sum of the largest squared deviations of the two per-pool envelope endpoints around any common center, divided by the number of pools minus one. The code minimizes this variance bound over the center. The upper certificate similarly averages a listwise upper envelope. These directions of comparison avoid treating an empirical best response as the population optimum. Union-bounding the width, uniform lower, uniform upper and head-to-head claims gives at least 99% simultaneous Monte Carlo confidence for the primary reported bounds.

## If all 100 score–subset outputs can be published

Allowing the analyst to override the legitimate within-subset score winner creates a larger game. The analyst can then select from 100 artifacts while the honest reference still selects one width winner. The primary lower strategy remains feasible. An additional width-constrained certificate gives the broader interval **[1.8408, 2.6449]**. For this upper bound we exposed all five scores for every subset, allowed a 2% independent pass on top of the oracle audit, and used a nonnegative width multiplier of 0.25 in the centered maximum. The code verifies that selecting the width winner from the expanded simulator recovers the primary sampler's releases. The 1.9824 upper bound applies only to the twenty legitimate winners.

## Interpretation

The twenty-winner game has a demonstrated lower and upper bound, with a remaining 0.1416-point gap. The particular audit and its response match to within 0.0404 points. The earlier 0.9205-point lower bound concerns a particular first-qualifying strategy. The present guarantee covers a broader analyst and gives a higher achievable loss. It remains a conditional benchmark finding rather than an estimate of real-world prevalence or a population guarantee for other checkpoints.
