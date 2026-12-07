"""Exact Bloch-McConnell simulation of a constant-time 15N CPMG experiment for
two-site exchange A <-> B with finite rectangular 180-degree pulses.

State vector (augmented, 7): [1, MxA, MyA, MzA, MxB, MyB, MzB]; the leading 1
carries the return of Mz to its equilibrium values pA, pB with rate R1.
Free precession and pulses are evaluated with matrix exponentials of the full
Liouvillian (chemical-shift offsets, B1 field, R1, R2, exchange).
"""
import numpy as np
from scipy.linalg import expm

TWO_PI = 2 * np.pi


def liouvillian(omA, omB, w1, r2, r1, kex, pb):
    """7x7 generator; omA, omB offsets (rad/s), w1 B1 nutation (rad/s) about x."""
    pa = 1.0 - pb
    kab, kba = pb * kex, pa * kex          # A->B, B->A
    L = np.zeros((7, 7))
    for s, (om, k_out, k_in_from, peq, off) in enumerate(((omA, kab, kba, pa, 1), (omB, kba, kab, pb, 4))):
        x, y, z = off, off + 1, off + 2
        # Bloch: dMx/dt = -om My ... rotation about z by offset, about x by w1
        L[x, x] = -r2 - k_out
        L[y, y] = -r2 - k_out
        L[z, z] = -r1 - k_out
        L[x, y] = -om
        L[y, x] = om
        L[y, z] = -w1
        L[z, y] = w1
        L[z, 0] = r1 * peq
    # exchange inflow
    L[4, 1] += kab; L[5, 2] += kab; L[6, 3] += kab        # A -> B
    L[1, 4] += kba; L[2, 5] += kba; L[3, 6] += kba        # B -> A
    return L


def cpmg_intensity_ratio(nu_cpmg, T, pw180, omA, dw, r2, r1, kex, pb):
    """I(nu)/I0 for the major-state signal: MxA after the CT-CPMG block divided by pA.

    Block: N = 2*nu*T 180-degree pulses (about x) with centre-to-centre spacing
    tau_cp = 1/(2 nu); each element is (tau_cp - pw)/2 free | pulse pw | (tau_cp - pw)/2 free.
    Starting state: transverse magnetisation along x with equilibrium populations.
    """
    pa = 1 - pb
    n_pulses = int(round(2 * nu_cpmg * T))
    tau = 1.0 / (2 * nu_cpmg)
    w1 = np.pi / pw180
    omB = omA + dw
    L0 = liouvillian(omA, omB, 0.0, r2, r1, kex, pb)
    Lp = liouvillian(omA, omB, w1, r2, r1, kex, pb)
    half = expm(L0 * (tau - pw180) / 2)
    P = expm(Lp * pw180)
    elem = half @ P @ half
    U = np.linalg.matrix_power(elem, n_pulses)
    m0 = np.array([1.0, pa, 0, 0, pb, 0, 0])
    m = U @ m0
    return m[1] / pa
