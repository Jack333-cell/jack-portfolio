#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p /app/output
cp "$(dirname "$0")/analyze.py" /app/output/analyze.py
python3 /app/output/analyze.py /app/data /app/output/results.json
cat /app/output/results.json
