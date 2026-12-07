# Reproduce the frozen ImageNet transfer

Extract the ZIP and run from its root with Python 3, NumPy, SciPy and a C++17 compiler with OpenMP. The score tables are sufficient to regenerate all reported results on CPU. The reports give fixed-population coverage in percentage points.

The original ImageNet model outputs are by Achim Hekler, Zenodo https://doi.org/10.5281/zenodo.15229730 (CC BY 4.0). This archive includes derived score tables. The original provenance and study split documentation are under prospective/in_inputs/. The included CIFAR-100 score tables are those of the earlier DenseNet-40 strategic audit.

Read the unchanged freeze under imagenet_transfer/delivery/. Its SHA-256 digest starts with 68ed6da4. Run the numerical check from the archived summaries with:

~~~sh
python imagenet_transfer/check.py
~~~

To regenerate from the tables:

~~~sh
export OPENBLAS_NUM_THREADS=1
python imagenet_transfer/study.py calibrate
python imagenet_transfer/study.py evaluate
python imagenet_transfer/lower.py pilot
python imagenet_transfer/lower.py certificate
python imagenet_transfer/upper.py
python imagenet_transfer/lower_width_support.py
python imagenet_transfer/upper_precision.py
python imagenet_transfer/duplicate_sensitivity.py
python imagenet_transfer/cifar_alignment.py
python imagenet_transfer/check.py
~~~

The lower-certificate pilot sets numerical dual parameters only. The exact-support width intervals, duplicate-logit exclusion, follow-up two-pivot upper precision check, and alignment check on CIFAR are secondary analyses. The duplicate sensitivity uses the included 17-row score table. Rebuilding that small table from raw model logits requires the original raw-data archive and preprocessing code. No raw logits are required to run the sensitivity from the included tables.
