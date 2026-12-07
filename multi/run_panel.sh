#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
tag=$1
while ! test -s "games/$tag.npz" || ! rg -q '^ready ' "logs/$tag.prep"; do sleep 1; done
python panel.py train "$tag"
python followup/run.py dev "$tag" --threads 2
python followup/run.py test "$tag" --threads 2
python panel.py evaluate "$tag"
