#!/bin/sh
set -eu
d="$1"
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python simulate.py "$d" 3000 64 63 801320
python simulate.py "$d" 32000 64 63 801321
python simulate.py "$d" 40000 1 63 801322
python simulate.py "$d" 100000 1 63 801324
