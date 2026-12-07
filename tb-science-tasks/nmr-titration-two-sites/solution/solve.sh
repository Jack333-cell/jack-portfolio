#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p /root/results
# the analysis program is also a deliverable: it is run on further titrations
cp "$(dirname "$0")/solve.py" /root/results/analyze.py
cd /root
python3 /root/results/analyze.py /root/data /root/results/binding_sites.json
