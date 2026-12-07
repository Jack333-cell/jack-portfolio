"""Reference global analysis: Lamm equation with monomer <-> n-mer kinetics plus a
non-participating species, fitted to raw interference scans of all cells at once.
Time-invariant (per radius) and radial-invariant (per scan) noise are removed
algebraically by double-centring the residual matrix of each cell."""
import glob
import os
import sys

import numpy as np



R_GAS = 8.314462618e7


def load_cell(data_dir, cell):
    files = sorted(glob.glob(os.path.join(data_dir, f"{cell}*.IP")))
    t, w2t, Y = [], [], []
    r = None
    for f in files:
        with open(f) as fh:
            fh.readline()
            h = fh.readline().split()
            t.append(float(h[4]))
            w2t.append(float(h[5]))
        d = np.loadtxt(f, skiprows=2)
        r = d[:, 0]
        Y.append(d[:, 1])
    return np.array(t), np.array(w2t), r, np.array(Y)


def w2_from_files(t, w2t, rpm=50000.0):
    """Reconstruct omega^2(t): constant at speed; ramp time from the w2t offset."""
    w2max = (rpm * 2 * np.pi / 60.0) ** 2
    # w2t = w2max (t - t_ramp*2/3) for a linear rpm ramp; estimate the offset
    off = np.median(t - w2t / w2max)   # = 2/3 ramp
    ramp = 1.5 * off

    def f(tt):
        x = min(1.0, max(tt, 0.0) / ramp)
        return w2max * x * x
    return f, ramp


def dcenter(E):
    return E - E.mean(0, keepdims=True) - E.mean(1, keepdims=True) + E.mean()
