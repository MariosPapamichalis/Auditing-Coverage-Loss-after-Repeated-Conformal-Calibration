# Population protection bounds

- `protection.tex` gives a finite-sample strictness theorem for aligned score menus and matching limits in the Gaussian population game.
- `main.tex` is a shorter presentation for the main text.
- `normal_rank_game.py` calculates deterministic Gaussian minimax enclosures. Run with NumPy and SciPy:
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python normal_rank_game.py --output gaussian_values.json`.
  The script checks its exact finite best-response evaluation against enumeration and checks the two-attempt solution against a one-dimensional integral. Enclosures use an explicit payoff allowance for clipping and rounding and a floating-point slack of two ten-millionths. No Monte Carlo enters these limits.
- `gaussian_values.json` records the numerical enclosures at 5% honest false alarms for two, five and twenty attempts.

The finite theorem permits arbitrary fixed dependent scores with positive density and common increasing width-to-coverage ordering. The benchmark uses heterogeneous score-width behavior, so the finite theorem and Gaussian limits are explanations under stated assumptions, separate from the trial's benchmark certificates.
