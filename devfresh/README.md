# Development-trained fresh and rank audits

These are retrospective follow-ups on the two original checkpoint tables, with the original five within-attempt score choices, 20 attempts and mean-width constraint. They use the original study's development rank policy. The study definitions, seeds, tables, empirical Bernstein bounds and executable source are included. The outcomes are finite-population lookup tables. No raw image or model inference is required.

From this directory, using Python 3 with NumPy and SciPy and a GNU C++17 compiler with OpenMP available, run the following for each of cifar100 and imagenet:

    OPENBLAS_NUM_THREADS=1 python first_frozen_source.py inputs_project cifar100
    OPENBLAS_NUM_THREADS=1 python devfresh.py inputs_project cifar100 --projected
    OPENBLAS_NUM_THREADS=1 python service.py inputs_project cifar100

The primary recipe file was renamed from devfresh.py to first_frozen_source.py when the projected option was added. Its original bytes match the devfresh.py hash in protocol.sha256. The projected and service manifests name current files. Unpack into a writable directory to rerun. The sample streams use per-list deterministic seeds. Local compiler, BLAS, optimizer and floating-point versions can yield numerical differences.

The first recipe is the original rank fitting procedure with a constant rank. The second uses a longer, projected fresh fit after observing early stopping in the first. At deployment both estimators use only development outcomes to look up the submitted cutoff's empirical coverage for its family. The simulations read final target coverage only after sealing each audit to calculate feasible worst responses and their consequences. The service study uses the projected comparator and a scalar grid of attenuated rank policies. The development-selected severity and the secondary fixed-benchmark grid search address different questions. All error statements concern random pool draws conditional on the stored checkpoint scores. Withholding by designed search is distinct from the honest size constraint.

Each final evaluation JSON reports the analyst's worst-case loss, widths, withheld shares, honest flags, and paired loss intervals. A prompted simulation of a worst-response strategy assumes that the analyst knows target coverage. The terminal service files report both extremes across exactly indifferent choices. Width feasibility uses a minimum-width maximizing rule. The frontier is restricted to scalar severity multipliers of the fitted rank audit.

The share of original *minimax* protection attributable to rank is the ratio (fresh optimum minus rank optimum)/(unaudited optimum minus rank optimum). The included minimax intervals and no-audit intervals yield [13.0%,37.6%] on CIFAR-100 and [17.8%,38.1%] on ImageNet by monotonicity, with joint confidence at least 98.2%. This differs from the observed share for particular fitted procedures.

Run `python frontier_summary.py` after the two service simulations to derive upper bounds on the available service-constrained gain across the severity grid. This is an additional secondary summary of the prespecified simultaneous confidence intervals. The bound favors rank in exactly indifferent choices.
