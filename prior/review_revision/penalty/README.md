## Coverage loss per submission and the cost of a flag

This directory reproduces the analyst responses reported in the penalty sensitivity. It contains the fixed score and width tables, development and outcome CDFs, frozen audit surface, compiled-on-demand simulator source, historical primary sums, frozen design notes, and simulation outputs. The benchmark sources are CIFAR-100 DenseNet-40 outputs from Kull et al. (2019) and ImageNet ConvNeXt-Base outputs from Hekler (2025), Zenodo 10.5281/zenodo.15229730. Candidate choices integrate the subsequent independent audit coin. Independent pools are the sampling units. The prices are in paired coverage points per flagged submission, not money.

From this directory, run each command with cifar100 and imagenet as the argument in turn. Requires Python 3.10+, NumPy, a C++17 compiler, and OpenMP. Setting OPENBLAS_NUM_THREADS=1 avoids competing BLAS threads.

1. `python run.py cifar100` evaluates the original frozen conditional-loss rule, honest first, and fixed price-per-flag responses without adjusting width. It writes `cifar100.json`.
2. `python width_limited.py cifar100` restricts subsequent candidates to widths no greater than the cost-one winner on that same list. It writes `width_limited_cifar100.json`.
3. `python priced.py cifar100` fits a multiplier on mean width on a separate training stream, saves its frozen parameters, and evaluates the width-priced alternatives on fresh lists. It writes `prices_cifar100.json` and `priced_cifar100.json`.

Each stage has its own Monte Carlo family. Multiplied pass and harm probabilities are already incorporated in the admitted-loss values. The honest-first row is outside the game’s mean-width constraint and is included to identify the zero-loss comparison. The paper’s primary 3,000,000 (CIFAR-100) and 1,000,000 (ImageNet) counts and sums are separately preserved in `inputs/historical.json`. The other rows evaluate independent bundles for sensitivity. The fitted costs and width multipliers are not estimates of actual analyst preferences.
