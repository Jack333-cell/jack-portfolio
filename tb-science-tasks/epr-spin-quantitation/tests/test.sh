#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
# The reward depends only on the deliverable tests in test_outputs.py.
# test_checker.py and test_controls.py are author-side self-tests of the grader
# and are not part of the graded run.
if python3 -m pytest -q -rA -p no:cacheprovider --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py; then
  echo 1 > /logs/verifier/reward.txt
fi
