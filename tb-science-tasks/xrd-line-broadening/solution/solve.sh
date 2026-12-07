#!/bin/bash
set -euo pipefail
cd /root
mkdir -p /root/results
python3 /solution/solve.py /root/data /root/results/ceo2_microstructure.json
