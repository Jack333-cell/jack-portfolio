"""Build the further grading lots into /grading at verifier-image build time (not visible to the agent).

usage: build.py OUT_ROOT EXPECTED_JSON
Each lot directory has the same files as /app/data; the true values are written to EXPECTED_JSON."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import generate_data as G  # noqa: E402

root, expected = sys.argv[1], sys.argv[2]
exp = {}
for name, kw in G.HELDOUT.items():
    kw = dict(kw)
    seed = kw.pop("seed")
    truth = G.make_lot(os.path.join(root, name), seed, **kw)
    exp[name] = {k: v for k, v in truth.items() if not k.startswith("_")}
with open(expected, "w") as fh:
    json.dump(exp, fh, indent=2)
print(json.dumps(exp))
