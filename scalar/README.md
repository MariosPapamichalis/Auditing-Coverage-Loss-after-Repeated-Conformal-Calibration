# Scalar audit and retry budget

Run from this directory with Python 3 and NumPy/SciPy. The code constructs feasible continuous analysts and auditors. Each reported interval uses analytic inequalities evaluated in double precision with outward decimal reporting. It is not an interval-arithmetic implementation. No simulation or benchmark case data is used.

```sh
for a in .01 .05 .10; do
  for b in 5 20 50 inf; do
    OPENBLAS_NUM_THREADS=1 python retry_cap.py --B "$b" --alpha "$a"
  done
done
OPENBLAS_NUM_THREADS=1 python check.py
```

The raw results for each policy pair are in values.json. Upper bounds at a smaller budget can also be capped by the unlimited-budget upper bound. The published finite-budget numbers use 100 training cells with 10-fold refinement. The infinite linear program uses 320 cells. The proof and the different continuous extensions used for each side are given in appendix.tex. A second 160-cell run and enumeration check appear in verification.txt.
