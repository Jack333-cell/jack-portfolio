#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
chmod -R go-rwx /tests 2>/dev/null || true
if pytest -q -p no:cacheprovider --ctrf /logs/verifier/ctrf.json -rA /tests/test_outputs.py; then
  echo 1 > /logs/verifier/reward.txt
fi
