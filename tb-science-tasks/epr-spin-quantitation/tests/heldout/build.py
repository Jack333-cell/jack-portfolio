"""Build the graded measurement sets at verifier-image build time.

Writes /grading/<lot>/data/*.DSC|*.DTA (world-readable) and
/grading/<lot>/expected.json (root-only).  The shipped lot is a byte-for-byte
copy of /app/data, unpacked from tests/shipped_data.npz (raw bytes of each
.DSC/.DTA file), and the verifier image copies it to /app/data, so the shipped
and repeated runs are `analyze.py /app/data OUT_JSON` on exactly the files the
agent was given.  The held-out lots use their own bridge
reference power, receiver gains, scan counts and conversion times:
  H1-H3  general compositions (H2 without environment II)
  H4/H5  corners of the published concentration ranges (650/30/60, 400/100/160 uM)
  H6     extreme acquisition settings (reference power 150 or 240 mW,
         gain shifts of +-6 dB, shortest/longest conversion times), no environment II
  H7     stronger microwave saturation (P1/2 of the sample species x 0.6)
  H8     higher noise (x 1.4) and background (E', cavity signal, baseline x 2)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import generate_data as G  # noqa: E402

LOTS = {
    # name: (seed, cu_I, cu_II, tempo, options for generate_data.make_lot)
    "shipped": (20261106, 517.4, 61.3, 108.6, {}),
    "H1": (9511, 604.0, 39.8, 71.2, dict(proto_seed=7711)),
    "H2": (9512, 455.5, 0.0, 142.7, dict(proto_seed=7712)),
    "H3": (9513, 548.9, 84.6, 93.3, dict(proto_seed=7713)),
    "H4": (9514, 650.0, 30.0, 60.0, dict(proto_seed=7714)),
    "H5": (9515, 400.0, 100.0, 160.0, dict(proto_seed=7715)),
    "H6": (9516, 486.0, 0.0, 133.0, dict(proto_seed=7716, extreme=True)),
    "H7": (9517, 571.0, 72.3, 84.0, dict(proto_seed=7717, saturation=0.6)),
    "H8": (9518, 432.0, 58.0, 118.0, dict(proto_seed=7718, noise=1.4, background=2.0)),
}

root = sys.argv[1] if len(sys.argv) > 1 else "/grading"
HERE = os.path.dirname(os.path.abspath(__file__))
for name, (seed, a, b, t, opts) in LOTS.items():
    d = os.path.join(root, name)
    if name == "shipped":
        os.makedirs(os.path.join(d, "data"))
        with np.load(os.path.join(HERE, "..", "shipped_data.npz")) as z:
            for fname in z.files:
                with open(os.path.join(d, "data", fname), "wb") as f:
                    f.write(z[fname].tobytes())
        truth = dict(cu_I_uM=a, cu_II_uM=b, tempo_uM=t)
    else:
        truth = G.make_lot(os.path.join(d, "data"), seed, a, b, t, **opts)
    with open(os.path.join(d, "expected.json"), "w") as f:
        json.dump(truth, f, indent=2)
    print(name, truth)
