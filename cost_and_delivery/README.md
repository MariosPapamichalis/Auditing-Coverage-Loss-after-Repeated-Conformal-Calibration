# Auditing Coverage Loss after Repeated Conformal Calibration
## Verification cost and delivery
These experiments reproduce Section 5 and Appendix G from the two fixed cohorts. The service_trials directory at the repository root contains the additional billing, set-size and timing experiments. The benchmark scenarios use explicit research prices. No measured operator price or independent live deployment sample was supplied.
| Task | Instructions / evidence |
|---|---|
| ImageNet to ImageNetV2 | imagenetv2/README.md, the locally frozen protocol, policies, partition indices, evaluation, mixtures and cached quantized inputs. |
| Chronological UCI Bank Marketing calls | bank/README.md, split and protocol hashes, matched policies, two separate risk lookups, results and break-even JSON. Raw data acquisition is optional; the results can be reproduced from the numerical inputs. |
| Case-half checks | stability/README.md. Four estimates use the same fixed audits and new simulated lists; the halves are distinct only within the end-point partitions. |
| Break-even fee and search prevalence | valuation/README.md, price_release.py, bounds.csv. The operator template is blank and the two reserves have not been evaluated. |
| Exact on-demand implementation | selective/README.md and evaluate.py. Same-coin equivalence is separate from a comparison of two billing contracts. |
| CPU timing of the count | runtime/README.md, measurements and microbenchmark source. This measures the numerical count on resident data. |

Use a Python 3 environment with NumPy and SciPy and a C++ compiler supporting OpenMP; scikit-learn, pandas and joblib are needed to refit the bank models. OpenMP and BLAS threads should be limited as described in the study instructions. The raw UCI archive and reserved outcomes are excluded. The names and partitions of public source datasets are documented in the component directories. Verify all files from the unpacked root with `sha256sum -c SHA256SUMS.txt`. The time and Monte Carlo estimates can vary slightly across compilers and hardware.
