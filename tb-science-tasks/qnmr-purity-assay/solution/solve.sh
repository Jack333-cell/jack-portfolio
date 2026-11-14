#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p /app/output
# the analysis program is itself a deliverable: it must also handle further lots
cp "$(dirname "$0")/solve.py" /app/output/analyze.py
python3 /app/output/analyze.py /app/data /app/output/results.json
