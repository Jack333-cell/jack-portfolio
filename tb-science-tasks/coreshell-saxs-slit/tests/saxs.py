"""Forward model for slit-smeared SAXS of polydisperse core-shell spheres with
hard-sphere interactions (Percus-Yevick, decoupling approximation).

Units: q in nm^-1, lengths in nm, SLD in 1e-6 A^-2, intensity in cm^-1.
"""
import numpy as np
from scipy.special import gammaln

SLD_TO_CM2 = 1e-6 * 1e16          # 1e-6 A^-2 -> cm^-2
NM3_TO_CM3 = 1e-21


def phi3(x):
    """3 (sin x - x cos x) / x^3, -> 1 at x = 0 (series below x = 1e-3)."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-3
    xs = x[small]
    out[small] = 1 - xs ** 2 / 10 + xs ** 4 / 280
    xl = x[~small]
    out[~small] = 3 * (np.sin(xl) - xl * np.cos(xl)) / xl ** 3
    return out


def schulz_nodes(rmean, sig_rel, n=200, span=7.0):
    """Number-weighted quadrature of the Schulz distribution (trapezoid on a fine grid)."""
    z = 1.0 / sig_rel ** 2 - 1.0
    lo = max(rmean * (1 - span * sig_rel), 1e-4)
    hi = rmean * (1 + span * sig_rel)
    r = np.linspace(lo, hi, n)
    logf = ((z + 1) * np.log(z + 1) - gammaln(z + 1) - np.log(rmean)
            + z * np.log(r / rmean) - (z + 1) * r / rmean)
    w = np.exp(logf)
    w *= np.gradient(r)
    w /= w.sum()
    return r, w


def py_sq(q, r_hs, eta):
    """Percus-Yevick hard-sphere structure factor (Kinning-Thomas form)."""
    A = 2 * r_hs * np.asarray(q, float)
    A = np.where(A < 1e-6, 1e-6, A)
    a = (1 + 2 * eta) ** 2 / (1 - eta) ** 4
    b = -6 * eta * (1 + eta / 2) ** 2 / (1 - eta) ** 4
    g = eta * a / 2
    s, c = np.sin(A), np.cos(A)
    G = (a * (s - A * c) / A ** 2
         + b * (2 * A * s + (2 - A ** 2) * c - 2) / A ** 3
         + g * (-A ** 4 * c + 4 * ((3 * A ** 2 - 6) * c + (A ** 3 - 6 * A) * s + 6)) / A ** 5)
    return 1.0 / (1 + 24 * eta * G / A)


def unsmeared(q, rmean, sig_rel, shell, phi, sld_core, sld_shell, sld_solv, nquad=200):
    """Absolute macroscopic cross-section (cm^-1) of the particles."""
    r, w = schulz_nodes(rmean, sig_rel, nquad)
    rt = r + shell
    vc = 4 / 3 * np.pi * r ** 3
    vt = 4 / 3 * np.pi * rt ** 3
    qq = np.asarray(q, float)[:, None]
    F = ((sld_core - sld_shell) * vc * phi3(qq * r) + (sld_shell - sld_solv) * vt * phi3(qq * rt))
    F = F * SLD_TO_CM2 * NM3_TO_CM3                       # cm
    mean_vt = np.sum(w * vt) * NM3_TO_CM3                  # number-average outer volume, cm^3
    n = phi / mean_vt                                      # cm^-3
    F1 = F @ w
    F2 = (F ** 2) @ w
    S = py_sq(q, rmean + shell, phi)
    return n * (F2 + F1 ** 2 * (S - 1))


def trapezoid_weights(u1, u2, nu=161):
    """Symmetric trapezoid weight on u in [-u2, u2], flat top |u| <= u1, unit area."""
    u = np.linspace(-u2, u2, nu)
    W = np.clip((u2 - np.abs(u)) / (u2 - u1), 0, 1)
    W /= np.trapz(W, u)
    return u, W


def slit_smear(func, q, u1, u2, nu=161):
    """I_s(q) = integral W(u) I(sqrt(q^2 + u^2)) du."""
    u, W = trapezoid_weights(u1, u2, nu)
    qq = np.sqrt(np.asarray(q, float)[:, None] ** 2 + u[None, :] ** 2)
    vals = func(qq.ravel()).reshape(qq.shape)
    return np.trapz(vals * W[None, :], u, axis=1)
