# Upper certificate using the exact disclosed release

The endpoint is the best possible reduction in signed coverage loss among passes over EVERY rank-equipped single-release decision with at most 5% honest false alarms. Units throughout are **coverage percentage points**. This certificate compares against the exact size-5% finite-9,999-reference low-rank policy averaged over its independent reference bank. All probabilities are for the fixed CIFAR-100 DenseNet-40 benchmark law. The auxiliary simulation can use population data to establish a bound on decisions with limited evidence.

## Exact weights within a pool

Write tau=.25, s=1-(1-tau)^20, a=(1-tau)^19, b=s/tau. Conditional on each enrolled pool H, generate **128** independent honest release candidates, split into independent halves of 64. The state e_i is the candidate's five-score-menu winner, exact inclusive cutoff and original-pool verified rank. Width is a deterministic function of the winner and cutoff. If different underlying calibration rows give an identical cutoff and score, map them to the same ID.

For candidate i, integrate the probability of winning against a uniform three-element subset of *other* candidates in the same half, including tie randomization. At untied rank l (lowest width is rank 1), the probability g_i is choose(64-l,3)/choose(63,3). For a tied block use the mean over the positions in that block. This construction integrates the true three-replay gate exactly in expectation conditional on H and on the candidate and averages more replications to reduce noise. Each half has average g_i exactly tau.

Let C_i be the candidate's fixed-population coverage in percentage points. Let c0 be the average of (1-g_j)C_j/(1-tau) in the *opposite* half. Conditional on H this is an unbiased estimate of the mean coverage of a first candidate failing the gate. It is conditionally independent of candidate i and its same-half gate estimator. Define the weights
- p_i=1,
- q_i=a+(b-a)g_i,
- h_i=(s-tau) g_i (c0-C_i)/tau.

For any fixed public-cell function f, the expectations of the bank averages of p_i f(e_i), q_i f(e_i), h_i f(e_i) are respectively E_P[f], E_Q[f] and E_Q[D f], where D=C_first-C_published. The first index is displaced only when it fails and a later one qualifies, with conditional probability s-tau. Given that event and H, the first candidate has the honest failing law independently of the ultimately published qualifying candidate. This proves the third identity and permits negative D. The unconditional fresh sample is independent given the known environment, so averaging any further fresh-sample randomization conditional on e leaves all three functionals unchanged.

## Absolute lower bound on oracle passing risk

Fix a pilot-trained pivot r and nonnegative multiplier lambda. Let v_i=h_i-rq_i, with all weights on the percentage-point scale. For any feasible alarm rule phi,

    E_Q[(D-r)(1-phi)] >= E[v(1-phi)+lambda*phi] - lambda*.05.

Minimizing the right side over all public-atom decisions gives a valid dual lower bound. At the population cellwise minimizer, an independent enrolled pool gives the statistic X=mean_i[v_i(1-phi_i)+lambda*phi_i]. The empirical minimum over all cells cannot exceed the empirical mean of X for this fixed, possibly unknown population minimizer. Compute the empirical minimum by accumulating p,q,h in the *exact* cells and summing min(h_e-rq_e,lambda*p_e), then subtract lambda*.05.

For each pool j, X_j falls between the bank averages of min(v_i,lambda) and max(v_i,lambda), called l_j and u_j. For every c its unbiased empirical variance is at most sum_j max((l_j-c)^2,(u_j-c)^2)/(n-1). Minimize over c (the deterministic inequality is valid for every c, including the sample minimizer). A global bound on X's range width is 2(s-tau)100+|r|+lambda because mean_i g_i=tau and mean_i q_i=1 in every bank, and coverages lie in [0,100]. Apply the one-sided empirical Bernstein inequality of Maurer and Pontil to the n=600,000 **independent enrolled pools**. The confidence correction at error d is sqrt(2 V log(2/d)/n) + 7(range)log(2/d)/(3(n-1)). Conditional on independent pilot choices the optimizer is fixed before sampling, so no penalty for how many cells the unknown minimizer uses is required. The empirical finite-atom optimum itself is only a descriptive estimate.

Write F for the resulting lower bound on E_Q[(D-r)(1-phi)]. For all feasible auditors P_Q(pass) is between 1-beta_max and 1, where beta_max is the analytical three-private-replay ceiling (about .184921). Consequently minimum passing risk is at least r+F/(1-beta_max) for F below zero, and at least r+F otherwise.

## Direct upper bound on gain relative to the exact rank comparator

Write d(e) for the low-rank comparator's flag probability averaged over its 9,999 references. It has exactly .05 honest size. With t_i=h_i-r q_i-lambda p_i, for any level-.05 decision phi,

    E_Q[(D-r)(phi-d)] <= E[t(phi-d)] <= sum_e (t_e)_+ - sum_e t_e d(e).

The first inequality uses E_P[phi-d]<=0; the second follows by independent maximization in public atoms. The optimizing population decision psi is fixed. To upper-bound its expectation, the empirical optimum dominates its own empirical mean. Bounds b_low(R)<=d(R)<=b_high(R) from the separately budgeted honest reference calculation enclose the baseline term; aggregate all t_e at each R BEFORE taking the worst of the two products. To control sampling error apply the same one-sided inequality to the independent pool averages of t_i(psi(e_i)-d(R_i)). Each pool's lower and upper endpoints average min(0,t_i)-max(t_i b_low,t_i b_high) and max(0,t_i)-min(t_i b_low,t_i b_high), respectively. The global span is bounded by 2((s-tau)*100+abs(r)+lambda). Intersecting the confidence events for baseline and this certificate justifies inserting the reference probability bands in these deterministic envelopes; the concentration applies to the fixed true policy. Subtracting the true baseline size, including lambda d in the paired statistic, makes this more accurate than subtracting separate absolute-risk endpoints.

Let R_d be the unknown passing loss under d. The difference between this paired contrast at r and at R_d has magnitude at most beta_max*|r-R_d|, since both detection probabilities are in [0,beta_max]. Using the independently certified R_d interval supplies a worst-case bound for this correction. Finally,

    R_d - R(phi) = E_Q[(D-R_d)(phi-d)] / E_Q[1-phi].

Divide the nonnegative numerator upper bound by 1-beta_max. The returned paired bound holds for every admissible phi. Since d is itself an admissible policy, the oracle gain is at least zero without estimating another auditor.

## Reproduction and confidence budget

The saved plan fixed one pilot, one certificate and two endpoints before evaluating the certificate. The absolute and paired calculations receive .00625 failure probability each. The pairing also uses the honest-comparator confidence family. These sit within the union-bounded 95% experiment confidence allocation. Training and certification do not use the prospective learners' held-out responses.

Run from the replication root:
~~~sh
OPENBLAS_NUM_THREADS=1 python oracle_harm/hist_bound.py pilot --n 20000 --draws 128 --seed 58873001
OPENBLAS_NUM_THREADS=1 python oracle_harm/hist_bound.py certify --n 600000 --draws 128 --seed 91280712 --delta .00625
~~~
The second command can instead consume a memory-mapped bank regenerated by the independent enrolled-pool check using --bank PATH. The two produce the same candidates. Run the baseline comparison first to generate baseline_outputs/rank_flags.npz and baseline_outputs/result.json, also archived. hist_cert.json contains all quantities needed to check the final endpoints without regenerating the simulation. A numerical recomputation from seed needs one C++17 compiler and no network data or GPU. The underlying evaluation score banks are in prospective/runs/cifar100.
