# Symmetric service-aware comparison

This analysis followed the first service-aware panel. Both comparators now apply the same fitting and development choice procedure to their respective audit records. The target trial uses a third independent set of empirical target lists. Both honest upper sizes, paired gains, withholding and delivered operating outcomes are in each checkpoint's evaluation JSON. Both the original fitted fresh and the matched service-aware fresh are evaluated on the new target lists.

To reproduce, first run the parent service-aware analysis (or use its saved tables), then execute from this directory for each original checkpoint tag:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python symmetric.py train "$TAG"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python symmetric.py test "$TAG"

The five-panel derived case tables and C++ simulator are supplied in the companion five-checkpoint-panel package. The outer servicefit and original multi directories should be adjacent, or set FIVE_PANEL to the original panel's extracted directory. Endpoint units and checksum verification are the same as in the parent README.
