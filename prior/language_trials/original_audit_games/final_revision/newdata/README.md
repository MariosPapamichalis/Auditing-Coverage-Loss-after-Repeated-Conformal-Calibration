# Selection-valid score choice and the diabetes data check

At the replication package root run

```sh
OPENBLAS_NUM_THREADS=1 python final_revision/newdata/selection_valid.py --threads 2
OPENBLAS_NUM_THREADS=1 python final_revision/newdata/regression_exact.py
```

The first command reuses the C++17/OpenMP sampler and tables under review_revision/noaudit and changes only the within-draw cutoff order. It writes the coverage guarantee, 60,000-pool evaluation per benchmark, honest-control rates and paired Monte Carlo intervals to selection_valid.json. The second command reuses the fitted ridge protocol in review_revision/sensitivity/sensitivity.py and writes its exact finite-split calculation to regression_exact.json. It needs NumPy, SciPy and scikit-learn. Neither experiment reads remote data.

An independently written NumPy simulator checks the honest mean coverage, unaudited development-based loss and harm from the response at zero flag cost. Run `python final_revision/newdata/direct_check.py` after the first command. The six checks use 3,000 independent lists per benchmark. Each agreed within 1.10 combined Monte Carlo standard errors.
