#!/bin/sh
set -u
if pytest -q /tests/test_state.py /tests/test_calibration.py --json-ctrf /logs/verifier/results.json; then
    echo "1" > /logs/verifier/reward.txt
    exit 0
else
    echo "0" > /logs/verifier/reward.txt
    exit 1
fi