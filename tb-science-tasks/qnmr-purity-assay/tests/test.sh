#!/bin/bash
set -euo pipefail
# Verifier entry point: grades /app/output/results.json and runs /app/output/analyze.py
# on the shipped lot and on three further lots generated into /grading at image build.
mkdir -p /logs/verifier
cd /tests
if python3 -m pytest -p no:cacheprovider --ctrf /logs/verifier/ctrf.json -rA /tests/test_outputs.py; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
