# Stability on two halves of the measured outcome cases
All four estimates use fitted audits from the complete study, without refitting or inspecting reserved labels. From this directory, after producing the original studies' frozen policies and primary scenario target tables, run in separate Python processes:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python half_check.py bank
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python half_check.py imagenetv2

The sibling folders must be named bank and imagenetv2. The code checks that the two half-sample risks recombine to the parent study's published risk for every deployed score and cutoff. It then reruns the informed analyst independently for each method and half, because changing the true risk table can change which candidate maximizes loss. MC intervals quantify list sampling conditional on the individual half-populations. This split sensitivity neither estimates a new deployment operator's preferences nor supplies a probability law for a new cohort.
