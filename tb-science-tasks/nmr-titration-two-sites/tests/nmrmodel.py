"""Physics of a two-state ligand-binding HSQC titration (used by the data generator).

A residue that reports on binding site j exchanges between a free state F and a bound state B
with k_FB = koff_j [L]_free / Kd_j and k_BF = koff_j. Exchange acts during the 15N (t1) and 1H
(t2) evolution periods; the magnetization transfers between them are instantaneous and keep the
state. With cosine-modulated t1 (States) and absorptive processing, the 2D spectrum is

    S(w1, w2) = sum_k Re[1^T (i w2 - L_H)^-1]_k * Re[(i w1 - L_N)^-1 p0]_k ,

where L = [[i Om_F - R2 - k_FB, k_BF], [k_FB, i Om_B - R2 - k_BF]] in each dimension and
p0 = (p_F, p_B) are the equilibrium populations.
"""
import math

import numpy as np
from scipy.optimize import brentq


def free_ligand(Lt, Pt, Kds):
    """Free ligand concentration for independent 1:1 sites with dissociation constants Kds."""
    if Lt <= 0:
        return 0.0
    f = lambda x: x + Pt * sum(x / (x + k) for k in Kds) - Lt
    return brentq(f, 0.0, Lt, xtol=1e-15, rtol=1e-14)


def _resolvent_parts(w, Om_f, Om_b, R2, kfb, kbf):
    a = 1j * w - 1j * Om_f + R2 + kfb
    d = 1j * w - 1j * Om_b + R2 + kbf
    det = a * d - kfb * kbf
    return a, d, det


def shape_2d(wN, wH, dN_f, dN_b, dH_f, dH_b, R2N, R2H, pb, kex):
    """Absorptive 2D lineshape (unit volume) on angular-frequency grids wN (rows), wH (cols).
    Shifts are given in the same angular units as the grids."""
    pf = 1.0 - pb
    kfb, kbf = pb * kex, pf * kex
    a, d, det = _resolvent_parts(wN, dN_f, dN_b, R2N, kfb, kbf)
    vN_f = ((d * pf + kbf * pb) / det).real
    vN_b = ((kfb * pf + a * pb) / det).real
    a, d, det = _resolvent_parts(wH, dH_f, dH_b, R2H, kfb, kbf)
    rH_f = ((d + kfb) / det).real
    rH_b = ((kbf + a) / det).real
    return np.outer(vN_f, rH_f) + np.outer(vN_b, rH_b)
