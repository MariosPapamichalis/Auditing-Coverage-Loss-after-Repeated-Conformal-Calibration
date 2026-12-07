# Replicable conformal score selection on CIFAR-100 and ImageNet

**Verdict.** The rounded selector returned larger sets than both baselines in all four benchmark/menu combinations at matched 90% coverage. A public pilot floor closely matched ModSel-CP in set size. Its largest reduction was 0.038 labels per image on ImageNet with diverse scores. CIFAR-100 showed no reduction against ModSel-CP. These runs do not show a replicable set-size improvement across datasets.

## Mean number of labels at matched empirical 90% coverage

| Dataset | Five-score menu | Rounded | Raised rank | ModSel-CP | Pilot floor | Score-only priority | Floor artifact agreement | Floor minus ModSel, paired 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 | near | 7.238 | 4.329 | 4.262 | 4.280 | 4.312 | 74.8% | +0.018 [-0.116, +0.132] |
| CIFAR-100 | diverse | 5.219 | 3.580 | 3.550 | 3.579 | 3.566 | 55.6% | +0.029 [-0.023, +0.078] |
| ImageNet | near | 16.438 | 5.539 | 5.536 | 5.529 | 5.533 | 33.2% | -0.007 [-0.018, +0.009] |
| ImageNet | diverse | 7.042 | 3.361 | 3.343 | 3.305 | 3.355 | 54.0% | -0.038 [-0.057, -0.007] |

The primary rounded configuration was fixed on development data. The floor and score-only variants were added after the primary results and fitted on development data. To compare methods at exactly the same measured coverage, each row interpolates between two adjacent working ranks on that method’s held-out curve. This use of test labels estimates an operating characteristic. A deployer could not choose these interpolation weights from the reported test data and claim an independent 90% guarantee. The table below gives the untouched, development-locked result.

## Results with working ranks locked before evaluation

| Dataset | Menu | Rounded coverage / size | Raised rank coverage / size | ModSel-CP coverage / size | Pilot floor coverage / size |
|---|---|---:|---:|---:|---:|
| CIFAR-100 | near | 89.46% / 4.202 | 88.73% / 3.344 | 89.72% / 3.950 | 89.94% / 4.243 |
| CIFAR-100 | diverse | 89.21% / 3.433 | 87.58% / 2.850 | 89.15% / 3.279 | 89.71% / 3.483 |
| ImageNet | near | 89.40% / 6.524 | 89.59% / 5.431 | 89.80% / 5.478 | 89.45% / 5.393 |
| ImageNet | diverse | 90.00% / 7.041 | 89.31% / 3.049 | 89.21% / 2.985 | 89.80% / 3.219 |

## What explains the result

With five nearly identical RAPS settings, ImageNet’s rounded rule crossed the pilot’s 90% cutoff in 4.17% of fits at the matched operating point. In these fits the average set contained 269.4 labels. The remaining fits averaged 5.44. The pilot floor avoids this jump to the next grid point. Detailed tail measurements are in the grid_tail results.

An independent auxiliary experiment used 384 repetitions per dataset and compared the same raw selector over one versus twenty calibration attempts. Searching twenty attempts lowered coverage by 1.85–2.08 percentage points. With the attempt budget held at twenty, choosing the score as well lowered coverage an additional 0.64 points on CIFAR-100’s diverse menu and 0.03–0.09 points in the other three cells, relative to fixing a score on development data. A development-only Gaussian approximation using correlated true-label inclusion indicators predicted 0.21 points in the largest-effect cell. This experiment found little coverage loss attributable to score choice in three cells and the approximation underestimated the fourth.

## Experimental design

- Data comprise 10,000 original CIFAR-100 cross-validated probability vectors and the original labels, plus 50,000 ImageNet validation score vectors from a frozen ResNet-50 and the original labels. Source hashes were verified. Top-1 accuracies were 69.29% and 72.732%. CIFAR-100 uses released cross-validated predictions. Both conclusions concern these two fixed output pools.
- Each fit uses 700 distinct local labeled images. The search procedures draw 20 overlapping samples of 400 images from them. Each candidate uses a fixed class ranking, public row-keyed tie randomization, and global thresholds. Selection minimizes mean set size on the same separate unlabeled feature pool for all methods. Each pilot contains 400 labeled examples. The near menu uses five RAPS penalties from 0.045 to 0.055 with rank cutoff 5. The diverse menu uses LAC, temperature-2 LAC, APS, RAPS, and SAPS.
- Development uses 20 public pilot redraws with 6 disjoint local pairs per pilot. Evaluation uses 30 public pilot redraws with 8 disjoint local pairs per pilot, or 480 fits per dataset and menu. Separate evaluation outcome sets contain 2,600 CIFAR-100 images or 13,000 ImageNet images. Repetitions reuse the corresponding fixed source reservoirs. Geometry, operating ranks and mixtures were selected on development for the locked analysis.
- The rounded selector snaps each candidate’s lowest threshold to the next public quantile-grid value and selects the smallest set, prioritizing the public score ranking among candidates within 2% or 0.03 labels of the best. The floor takes the maximum of the raw threshold and a fixed public order statistic. Score-only priority uses the same near-tie rule and leaves the raw threshold continuous. Equality of the selected score and threshold certifies that the two prediction-set rules agree everywhere with the shared score randomization. This measure can miss equivalent representations. The operating rank can differ from the ordinary 90% split-conformal rank, and these empirical selectors carry no new finite-sample coverage theorem.
- The raised-rank baseline chooses the empirical narrowest option among the same twenty redraws and five scores and raises the order-statistic rank to compensate for selection. ModSel-CP uses all 700 unique local labels in one pooled calibration and chooses the score while accounting for each hypothesized test label. Its objective is the same independent feature-sample estimate of set size. This specializes the published finite-sample-valid construction. Direct label-wise enumeration verified the optimized implementation in both menus and on both datasets. Additional comparators in the primary outputs include a held-out final calibration, public-only score choice, and analytic selection-adjusted ranks.
- Approximate percentile intervals use 1,200 paired perturbations of public-pilot group means and outcome-image means. Each resample rematches both operating curves to 90%; intervals use only resamples that bracket 90% for both methods. Numbers retained for each comparison are in summary.csv and the matched JSON files. In particular, only 695 and 822 of 1,200 draws bracket for the CIFAR-100 near and diverse floor comparisons. The intervals condition on the finite calibration reservoirs, candidate menus and development choices. They do not capture between-model or between-dataset uncertainty.

## Reproducing the run

From the extracted archive root, with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0, run the following commands. The first two download and verify the published data. The floating-point scores were evaluated on CPU.

```bash
python pilot_data/cifar/prepare.py
python pilot_data/imagenet/prepare.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for dataset in cifar imagenet
do
    python pilot_impl/run_pilot.py "$dataset"
    python pilot_impl/run_modsel.py "$dataset"
    python pilot_impl/matched.py "$dataset"
    python pilot_impl/headroom.py "$dataset"
    python pilot_impl/grid_tail.py "$dataset"
    python pilot_impl/alternative_selector.py "$dataset"
    python pilot_impl/alternative_matched.py "$dataset"
done
python pilot_impl/report.py
```

Sources: Northcutt, Athalye and Mueller, [benchmark score and label release](https://github.com/cleanlab/label-errors). Liang, Zhu and Barber, [Conformal Prediction After Data-Dependent Model Selection](https://arxiv.org/abs/2408.07066).
