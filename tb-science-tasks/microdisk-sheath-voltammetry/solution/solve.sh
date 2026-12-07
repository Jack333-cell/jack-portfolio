#!/bin/bash
set -euo pipefail
# single-threaded math libraries (two worker processes share the CPUs)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /root
python3 /solution/solve.py
