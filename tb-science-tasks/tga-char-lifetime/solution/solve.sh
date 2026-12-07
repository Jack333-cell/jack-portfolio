#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /app/output
cp "$HERE/analyze.py" /app/output/analyze.py
python3 /app/output/analyze.py /app/data /app/output/results.json
