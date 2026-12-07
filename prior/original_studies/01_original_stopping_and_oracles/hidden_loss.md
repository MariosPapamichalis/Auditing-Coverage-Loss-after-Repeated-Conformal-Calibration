# Reproducing the coverage and power calculations

The report is in hidden/Research_Results.md. Commands run from the extracted archive root on CPU. The code uses Python, NumPy, SciPy, pandas, scikit-learn, a C++17 compiler and, for rendering, ReportLab with DejaVu Sans fonts. Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 for reproducibility and to avoid unnecessary concurrent BLAS workers.

## From the frozen evidence

The archive includes blinded per-release scores, ground truth keys, original score lookups, 1,000-row fresh sample assignments, Monte Carlo certificate inputs, manifests, and results. Outcome tables use fresh releases whose fitted predictions were committed before evaluation. For the auxiliary known-law bounds the training and numerical-certification simulations are independently generated. A separate retrospective exact finite-population construction validates the statistical mechanism.

~~~sh
python hidden/audit/evaluate.py
python hidden/harm/evaluate_harm.py --freeze hidden/pred/commitment.json
python hidden/oracle_certify.py
python hidden/oracle_lower_exact.py
python hidden/harm/disclosure.py
python hidden/exact/certificate.py cifar
python hidden/exact/certificate.py imagenet
~~~

The primary finite-population oracle brackets are in hidden/oracle_intervals.csv. hidden/oracle_proof.md documents the proof, Monte Carlo, seeds and compilation command. hidden/harm/disclosure.csv contains the evidence-specific simultaneous lower bounds on signed mean harm among unflagged releases and on the frequency of unflagged two-point losses. hidden/harm/certificate.md gives the underlying truncated-moment proof. The additional calculations in hidden/evaluation/any_auditor_missed_loss.csv and hidden/oracle_hidden_burden.csv use different estimands or error allocations and are supplemental. The independent hidden_theory/ computation checks the evidence separation using whole-pool histograms. Its confidence family is separate.

## Generating releases and training auditors from scratch

Work in a separate copy to preserve the delivered prediction commitment. The study uses original stored classifier outputs and labels. The preparation scripts fetch and verify these model outputs. Rebuilding generated calibration arrays requires no trained-model inference.

~~~sh
python pilot_data/cifar/prepare.py
python pilot_data/imagenet/prepare.py
g++ -O3 -std=c++17 -shared -fPIC hidden/sample.cpp -o hidden/sample.so
for ds in cifar imagenet; do
    python hidden/generate.py "$ds"
    python hidden/train_candidates.py "$ds"
done
~~~

Follow hidden/audit/README.md for feature generation, training, commitment and evaluation. See hidden/oracle_proof.md for simulation from scratch of the oracle bounds. hidden/exact/certificate.py compiles its sampler and runs 50,000 independent Monte Carlo bundles per benchmark using actual random calibration subsets, with randomized analytic ROC tie rules integrated. The *_certificate.csv files also contain exact minimal missed population mass for releases below 88% or two points below the mean honest coverage; these quantities differ from paired loss against a release's own first draw. To rerender the report, run python hidden/render.py output.pdf.
