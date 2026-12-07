#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
# Fail safe: a crash anywhere below still leaves a clean 0.
echo 0 > /logs/verifier/reward.txt
if timeout 300 pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
