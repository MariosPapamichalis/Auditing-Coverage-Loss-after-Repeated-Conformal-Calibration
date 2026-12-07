"""Generate a compact pilot report and a machine-readable table from saved results."""
import csv
import json
from pathlib import Path
import sys

base=Path(__file__).resolve().parent.parent
out=base/'pilot_results'
def read(filename):
    return json.loads((out/filename).read_text())
rows=[]
locked=[]
for dataset,label in [('cifar','CIFAR-100'),('imagenet','ImageNet')]:
    for menu in ('near','diverse'):
        prefix=f'{dataset}_{menu}'
        main=read(prefix+'_matched.json')
        aux=read(prefix+'_alternative_matched.json')
        raw=read(prefix+'_primary.json')
        af=read(prefix+'_alternative.json')
        ms=read(prefix+'_modsel.json')
        h=main['table']; e=aux['table']
        delta=aux['paired_vs_modsel']['floor']
        rows.append(dict(dataset=label,menu=menu,rounded=h['replicable']['size'],
                         raised_rank=h['raised']['size'],modsel=h['modsel']['size'],floor=e['floor']['size'],
                         score_only=e['score_only']['size'],floor_agreement=e['floor']['agreement'],
                         rounded_agreement=h['replicable']['agreement'],floor_minus_modsel=delta['delta'],
                         floor_paired_lower=delta['ci'][0],floor_paired_upper=delta['ci'][1],
                         usable_bootstraps=delta['usable_bootstraps']))
        locked.append([label,menu,raw['replicable'],raw['raised'],ms,af['floor']['locked']])
with (base/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
lines=['# Replicable conformal score selection on CIFAR-100 and ImageNet','',
       '**Verdict.** The rounded selector returned larger sets than both baselines in all four benchmark/menu combinations at matched 90% coverage. A public pilot floor closely matched ModSel-CP in set size. Its largest reduction was 0.038 labels per image on ImageNet with diverse scores. CIFAR-100 showed no reduction against ModSel-CP. These runs do not show a replicable set-size improvement across datasets.','',
       '## Mean number of labels at matched empirical 90% coverage','',
       '| Dataset | Five-score menu | Rounded | Raised rank | ModSel-CP | Pilot floor | Score-only priority | Floor artifact agreement | Floor minus ModSel, paired 95% interval |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append('| {dataset} | {menu} | {rounded:.3f} | {raised_rank:.3f} | {modsel:.3f} | {floor:.3f} | {score_only:.3f} | {floor_agreement:.1%} | {floor_minus_modsel:+.3f} [{floor_paired_lower:+.3f}, {floor_paired_upper:+.3f}] |'.format(**r))
lines+=['','The primary rounded configuration was fixed on development data. The floor and score-only variants were added after the primary results and fitted on development data. To compare methods at exactly the same measured coverage, each row interpolates between two adjacent working ranks on that method’s held-out curve. This use of test labels estimates an operating characteristic. A deployer could not choose these interpolation weights from the reported test data and claim an independent 90% guarantee. The table below gives the untouched, development-locked result.','',
        '## Results with working ranks locked before evaluation','',
        '| Dataset | Menu | Rounded coverage / size | Raised rank coverage / size | ModSel-CP coverage / size | Pilot floor coverage / size |',
        '|---|---|---:|---:|---:|---:|']
for a,b,*m in locked:
    lines.append('| '+' | '.join([a,b]+[f"{v['cov']:.2%} / {v['size']:.3f}" for v in m])+' |')
lines+=['','## What explains the result','',
        'With five nearly identical RAPS settings, ImageNet’s rounded rule crossed the pilot’s 90% cutoff in 4.17% of fits at the matched operating point. In these fits the average set contained 269.4 labels. The remaining fits averaged 5.44. The pilot floor avoids this jump to the next grid point. Detailed tail measurements are in the grid_tail results.','',
        'An independent auxiliary experiment used 384 repetitions per dataset and compared the same raw selector over one versus twenty calibration attempts. Searching twenty attempts lowered coverage by 1.85–2.08 percentage points. With the attempt budget held at twenty, choosing the score as well lowered coverage an additional 0.64 points on CIFAR-100’s diverse menu and 0.03–0.09 points in the other three cells, relative to fixing a score on development data. A development-only Gaussian approximation using correlated true-label inclusion indicators predicted 0.21 points in the largest-effect cell. This experiment found little coverage loss attributable to score choice in three cells and the approximation underestimated the fourth.','',
        '## Experimental design','',
        '- Data comprise 10,000 original CIFAR-100 cross-validated probability vectors and the original labels, plus 50,000 ImageNet validation score vectors from a frozen ResNet-50 and the original labels. Source hashes were verified. Top-1 accuracies were 69.29% and 72.732%. CIFAR-100 uses released cross-validated predictions. Both conclusions concern these two fixed output pools.','- Each fit uses 700 distinct local labeled images. The search procedures draw 20 overlapping samples of 400 images from them. Each candidate uses a fixed class ranking, public row-keyed tie randomization, and global thresholds. Selection minimizes mean set size on the same separate unlabeled feature pool for all methods. Each pilot contains 400 labeled examples. The near menu uses five RAPS penalties from 0.045 to 0.055 with rank cutoff 5. The diverse menu uses LAC, temperature-2 LAC, APS, RAPS, and SAPS.','- Development uses 20 public pilot redraws with 6 disjoint local pairs per pilot. Evaluation uses 30 public pilot redraws with 8 disjoint local pairs per pilot, or 480 fits per dataset and menu. Separate evaluation outcome sets contain 2,600 CIFAR-100 images or 13,000 ImageNet images. Repetitions reuse the corresponding fixed source reservoirs. Geometry, operating ranks and mixtures were selected on development for the locked analysis.','- The rounded selector snaps each candidate’s lowest threshold to the next public quantile-grid value and selects the smallest set, prioritizing the public score ranking among candidates within 2% or 0.03 labels of the best. The floor takes the maximum of the raw threshold and a fixed public order statistic. Score-only priority uses the same near-tie rule and leaves the raw threshold continuous. Equality of the selected score and threshold certifies that the two prediction-set rules agree everywhere with the shared score randomization. This measure can miss equivalent representations. The operating rank can differ from the ordinary 90% split-conformal rank, and these empirical selectors carry no new finite-sample coverage theorem.','- The raised-rank baseline chooses the empirical narrowest option among the same twenty redraws and five scores and raises the order-statistic rank to compensate for selection. ModSel-CP uses all 700 unique local labels in one pooled calibration and chooses the score while accounting for each hypothesized test label. Its objective is the same independent feature-sample estimate of set size. This specializes the published finite-sample-valid construction. Direct label-wise enumeration verified the optimized implementation in both menus and on both datasets. Additional comparators in the primary outputs include a held-out final calibration, public-only score choice, and analytic selection-adjusted ranks.','- Approximate percentile intervals use 1,200 paired perturbations of public-pilot group means and outcome-image means. Each resample rematches both operating curves to 90%; intervals use only resamples that bracket 90% for both methods. Numbers retained for each comparison are in summary.csv and the matched JSON files. In particular, only 695 and 822 of 1,200 draws bracket for the CIFAR-100 near and diverse floor comparisons. The intervals condition on the finite calibration reservoirs, candidate menus and development choices. They do not capture between-model or between-dataset uncertainty.','',
        '## Reproducing the run','',
        'From the extracted archive root, with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0, run the following commands. The first two download and verify the published data. The floating-point scores were evaluated on CPU.','',
        '```bash','python pilot_data/cifar/prepare.py','python pilot_data/imagenet/prepare.py','export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1','for dataset in cifar imagenet','do','    python pilot_impl/run_pilot.py "$dataset"','    python pilot_impl/run_modsel.py "$dataset"','    python pilot_impl/matched.py "$dataset"','    python pilot_impl/headroom.py "$dataset"','    python pilot_impl/grid_tail.py "$dataset"','    python pilot_impl/alternative_selector.py "$dataset"','    python pilot_impl/alternative_matched.py "$dataset"','done','python pilot_impl/report.py','```','',
        'Sources: Northcutt, Athalye and Mueller, [benchmark score and label release](https://github.com/cleanlab/label-errors). Liang, Zhu and Barber, [Conformal Prediction After Data-Dependent Model Selection](https://arxiv.org/abs/2408.07066).']
(base/'README.md').write_text('\n'.join(lines)+'\n')
