# Five-checkpoint prospective image trial

The protocol and its SHA-256 were stored before opening any checkpoint's score or output table. This was a local prospective freeze. The freeze was not an externally timestamped public preregistration. The five checkpoints used a new discretized, fixed-empirical-law design. The previous two-checkpoint trial remains a distinct result.

The file five_checkpoint_results.json contains all primary decisions and delivery metrics. Source archives and their exact upstream content identities appear in provenance.json. The devgames and games directories include the complete derived data required to reproduce the experiment offline. The experimental unit is a list of 20 attempts. Use Python 3.12 with NumPy 2.x, SciPy, g++ supporting C++17 and OpenMP, and one BLAS thread.

To reproduce each checkpoint from compact tables, run the following commands from this directory. Set TAG to each tag in provenance.json. The commands recreate the audit and oracle witness under the deterministic seeds in the protocol. Run summary.py after all five evaluations.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
    python verify_inputs.py
    python engine/validate.py
    python panel.py train "$TAG"
    python followup/run.py dev "$TAG" --threads 2
    python followup/run.py test "$TAG" --threads 2
    python panel.py evaluate "$TAG"
    python summary.py

To regenerate the compact tables, fetch the public pinned archives with python fetch.py /path/to/raw, then run python prepare_panel.py "$TAG" /path/to/raw for each tag. Transformations use the upstream roster order, the predeclared split, and inclusive quantile cutoffs. The optional third argument to prepare_panel.py compares the CIFAR top-one prediction vectors with older local checkpoints when available. Outcome probabilities and average set widths in the target files are computed for each rule in the fixed finite law. Only the development features are available to the fitted flag rule. Independent target lists also supply the honest size calibration. The oracle witness and chosen-analyst responses are allowed to know the target law.

The one-sided lower bound minimizes the witness Lagrangian over the full submitted score/cutoff identity, without restricting the fresh oracle to the fitted architecture. Minimize cellwise over flag probabilities; this gives the sum over cells of min(expected witness excess risk contribution, price times honest cell mass), minus 5% of the price. The high-precision code uses an empirical Bernstein lower endpoint at the fixed population minimizer, upper-bounding its variance by the sample min/max envelope. Fixed-policy upper bounds integrate each auditor's random flag coin and enumerate all choices of the first candidate. Table endpoints and size rescaling together have at least 97% simultaneous Monte Carlo coverage over the five fixed target laws. Practical delivery metrics are descriptive. Checkpoints on the same benchmark share their cases.

The terminal records are in the five checkpoint subdirectories of followup and results. The integrity tests recompute all marginal score risks, the selection-valid inclusion bound, and an exhaustively enumerable small simulator.
