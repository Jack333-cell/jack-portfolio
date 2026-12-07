#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
# Fail safe: a crash anywhere below leaves a clean 0.
echo 0 > /logs/verifier/reward.txt
if timeout --kill-after=10 300 pytest --ctrf /logs/verifier/ctrf.json /tests/test_state.py -rA; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
