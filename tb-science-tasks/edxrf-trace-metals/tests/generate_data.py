"""Regenerates the shipped sequence and the three held-out sequences.

python3 generate_data.py OUT_ROOT
writes the sequence directories OUT_ROOT/shipped and OUT_ROOT/H1..H3, packs each
into OUT_ROOT/case_<name>.json (relative path -> file text, the form stored in
tests/) and writes OUT_ROOT/truth.json. Not run by the verifier.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xrfsim  # noqa: E402

CASES = {
    'shipped': (20261106, (2026, 10, 14, 8, 30),
                [('F01', 'urban', None), ('F02', 'dust', None), ('F03', 'smelter', None), ('F04', 'oil', None)]),
    'H1': (7401, (2026, 10, 21, 9, 5),
           [('P21', 'dust', None), ('P22', 'oil', None), ('P23', 'urban', None), ('P24', 'smelter', None)]),
    'H2': (7402, (2026, 10, 28, 7, 50),
           [('Q31', 'smelter', None), ('Q32', 'urban', {'As': 0.0}), ('Q33', 'dust', None), ('Q34', 'oil', None)]),
    'H3': (7403, (2026, 11, 4, 10, 15),
           [('R41', 'oil', {'As': 0.0}), ('R42', 'smelter', None), ('R43', 'dust', None), ('R44', 'urban', None)]),
}

if __name__ == '__main__':
    root = sys.argv[1]
    truth = {}
    for case, (seed, date, filters) in CASES.items():
        t, _ = xrfsim.build_sequence(os.path.join(root, case), seed, filters, run_date=date)
        truth[case] = t
        d = os.path.join(root, case); files = {}
        for base, _, names in os.walk(d):
            for n in sorted(names):
                p = os.path.join(base, n)
                with open(p, newline='') as f:
                    files[os.path.relpath(p, d)] = f.read()
        with open(os.path.join(root, 'case_%s.json' % case), 'w') as f:
            json.dump({'case': case, 'files': files}, f)
    with open(os.path.join(root, 'truth.json'), 'w') as f:
        json.dump(truth, f, indent=2)
