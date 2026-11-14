#!/bin/bash
# Reference solution (two stages, both computed from /app/data only):
#   1. analyze_lines.py  - line list, calibration, assignment of the 1-0, 2-1,
#      2-0 and 3-1 bands, line-position fit and line-area intensity fit;
#      writes starting values for stage 2.
#   2. refine_global.py  - full-spectrum (whole line-profile) least-squares
#      refinement of every parameter; writes /app/results.json.
set -euo pipefail
# Single-threaded BLAS: the reference solution needs one CPU.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(mktemp -d)"
python3 "$SCRIPT_DIR/analyze_lines.py" /app/data "$WORK/linelist_results.json" "$WORK/seed.json"
python3 "$SCRIPT_DIR/refine_global.py" /app/data "$WORK/seed.json" /app/results.json
