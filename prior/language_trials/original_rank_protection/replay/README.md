# Direct paired holdout check of the two audit policies

Each dataset used 1,500,000 independent enrolled pools. Each 700-of-M pool is drawn uniformly without replacement, with M=2400 on CIFAR-100 and M=12000 on ImageNet. Within the shared pool, a calibration draw gives local rank R=361+BetaBinomial(300,361,40) independently of the score ID and the pool's contents. Rank randomization on its cutoff makes the chance of qualification exactly one quarter. Keep the first attempt if it qualifies or if all 19 subsequent attempts fail. Otherwise draw an independently uniform score ID and a rank distributed as R conditional on qualification. Looking up the two order statistics in the *same* enrolled pool retains the dependence between the coverage of the first and submitted rules. The collapsed two-draw simulation has the same distribution as the original first-qualifying-in-20 protocol for this joint pair.

Build and run from this directory. Set BASE to the extracted original replication archive; NumPy and SciPy are required, along with requirements of its audit_impl/releases.py. The supplied precomputed policy arrays may be copied as <dataset>_verified_policy.npz from the separate optimizer. Validation uses separate seeds and does not fit a policy.

    g++ -O3 -std=c++17 -fPIC -shared sim.cpp -o sim.so
    OPENBLAS_NUM_THREADS=1 python sim.py cifar --base "$BASE"
    OPENBLAS_NUM_THREADS=1 python sim.py imagenet --base "$BASE"
    OPENBLAS_NUM_THREADS=1 python check.py cifar ../certificate/cifar_policy.npz
    OPENBLAS_NUM_THREADS=1 python check.py imagenet ../certificate/imagenet_policy.npz

The exact honest mass and passing probability of a policy are computed by summing its probabilities against the known finite distribution of (score, global rank, enrolled rank). A conservative multiplicative shrink (1-1e-7) on alarm probabilities guards against rounding. Entries below global honest probability 1e-22 are dropped. We use exact unconditional mean paired loss ED and estimated mean(D*h) to reduce variance: residual loss = (ED-mean(D*h))/P(searched pass). Monte Carlo standard errors use the variance across independent pools, conditional on these fixed benchmark populations. The paired gain and its standard error use the difference between those two estimators.

Seeds 2027193 and 2027194 for CIFAR-100 and ImageNet respectively. The optional low_detector.py replaces the trained policies with two detection-oriented lower-tail rules that break ties by lower global or verified rank. Their downstream harm may differ even when their power is optimal for the respective evidence.
