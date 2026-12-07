# Sharp population audit game for dependent scores

The two-score construction in theory.tex gives matching minimax protection for i.i.d. enrollment, any retry count, calibration sample size and upper order, and any feasible pairwise disagreement. All submitted and authorized rules here have absolute population coverage at least q. The hypothesis-testing power comparison is separate.

- Run python dependent_scores.py to compute the population LPs and write dependent_grid.csv. The duplicate perfect-agreement one-score specialization is independently checked by sorting rank cells directly. Each LP evaluation uses a feasible auditor for the upper bound and the recorded mixture of analyst actions for the lower bound. The two numerical values are checked to within 10⁻⁸ in fractional units.
- Run python test_dependent_scores.py to independently enumerate all possible ordered pools and subset lists for small cases and compare against the grouped LP results. It uses exact rational population masses to form the independent LP.

For the headline row use N=30, n=18, k=17, B=20, q=.9, disagreement .10, honest size .05. Selection loss is 3.588147954 points without an audit. The optimal fresh and rank audited losses are 3.298647209 and 2.219390326, with matching calculations on both sides. The strict gain is 1.079256883 points. The model-specific 1.574-point gain at n=29 occurs because the low rank cells that can cause harm have honest mass 3.463%. The remaining budget can stay unused.
