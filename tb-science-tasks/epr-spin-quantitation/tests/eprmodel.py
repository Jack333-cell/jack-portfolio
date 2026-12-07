"""Forward model used to generate the CW-EPR data (truth generator).

Frozen-solution X-band CW EPR, first-harmonic field-modulation detection.
* S = 1/2 species, first-order hyperfine, powder average on a uniform
  cos(theta) (and phi) grid.
* Per-orientation intensity  g1^2 / g  (Aasa & Vanngard 1975; transition
  probability averaged over B1 perpendicular to B0, times the field-swept
  Jacobian).
* Gaussian inhomogeneous lines with correlated g/A strain
  (Froncisz & Hyde 1980): sigma^2 = sres^2 + (B0*dg/g + m*dA_field)^2.
* Exact field modulation (first harmonic of y(B + Bm/2 cos wt)), applied in
  Fourier space with 2 i J1(k Bm/2).
* Inhomogeneous saturation: amplitude ∝ sqrt(P) / sqrt(1 + P/P_half).
"""
import numpy as np
from scipy.special import j1

MT_PER_MHZ = 0.0714477180  # h/(beta_e) in mT per (MHz) for g = 1  -> B = 0.0714477*nu/g
CU65_RATIO = 1.07126        # 65Cu/63Cu nuclear g ratio
CU63_AB = 0.6915


def g1sq_over_g(gvec, l):
    """gvec (3,), l (n,3) direction cosines -> g_eff, g1^2/g."""
    g2 = (l ** 2 * gvec ** 2).sum(1)
    g = np.sqrt(g2)
    g1sq = 0.5 * ((gvec ** 2).sum() - (gvec ** 4 * l ** 2).sum(1) / g2)
    return g, g1sq / g


def _grid_axial(n):
    c = (np.arange(n) + 0.5) / n
    s = np.sqrt(1 - c ** 2)
    l = np.stack([s, np.zeros_like(s), c], 1)
    w = np.full(n, 1.0 / n)
    return l, w


def _grid_rhombic(nt, nphi):
    c = (np.arange(nt) + 0.5) / nt
    ph = (np.arange(nphi) + 0.5) / nphi * (np.pi / 2)
    C, P = np.meshgrid(c, ph, indexing="ij")
    S = np.sqrt(1 - C ** 2)
    l = np.stack([(S * np.cos(P)).ravel(), (S * np.sin(P)).ravel(), C.ravel()], 1)
    w = np.full(l.shape[0], 1.0 / l.shape[0])
    return l, w


def absorption(field, nu_mhz, sp, ngrid=400, offset=0.0):
    """Normalised absorption (integral = <g1^2/g>) for one spin species.

    sp: dict with keys g (3,), A (3,) MHz, I, isotopes [(abund, scale)],
        sres (mT), sg (3,) g-strain, sA (3,) MHz A-strain (correlated).
    """
    g = np.asarray(sp["g"], float)
    A = np.asarray(sp["A"], float)
    sg = np.asarray(sp.get("sg", (0, 0, 0)), float)
    sA = np.asarray(sp.get("sA", (0, 0, 0)), float)
    if abs(g[0] - g[1]) < 1e-12 and abs(A[0] - A[1]) < 1e-12:
        l, w = _grid_axial(ngrid)
    else:
        l, w = _grid_rhombic(ngrid // 4 + 20, ngrid // 4 + 20)
    geff, tp = g1sq_over_g(g, l)
    K = np.sqrt(((A * g) ** 2 * l ** 2).sum(1)) / geff           # MHz
    dg = ((g * sg) * l ** 2).sum(1) / geff                         # g strain projected
    dK = (((A * g) ** 2) * (sA / np.where(A == 0, 1, A)) * l ** 2).sum(1) / (geff ** 2 * np.maximum(K, 1e-9))
    B0 = MT_PER_MHZ * nu_mhz / geff
    I = sp["I"]
    ms = np.arange(-I, I + 0.5, 1.0)
    y = np.zeros_like(field)
    fB = field - offset
    for ab, sc in sp["isotopes"]:
        for m in ms:
            Br = B0 - MT_PER_MHZ * m * K * sc / geff
            sB = np.sqrt(sp["sres"] ** 2 + (B0 * dg / geff + MT_PER_MHZ * m * dK * sc / geff) ** 2)
            ww = w * tp * ab / len(ms)
            # restrict evaluation to a window
            lo, hi = (Br - 6 * sB).min(), (Br + 6 * sB).max()
            sel = (fB > lo) & (fB < hi)
            if not sel.any():
                continue
            fs = fB[sel]
            acc = np.zeros(len(fs))
            step = max(1, int(3e6 // len(fs)))
            for i0 in range(0, len(Br), step):
                b, s_, w_ = Br[i0:i0 + step], sB[i0:i0 + step], ww[i0:i0 + step]
                d = (fs[None, :] - b[:, None]) / s_[:, None]
                acc += (w_[:, None] / (s_[:, None] * np.sqrt(2 * np.pi)) * np.exp(-0.5 * d * d)).sum(0)
            y[sel] += acc
    return y


def modulate(field, y, bm_pp):
    """First-harmonic field-modulation signal (Bm peak-to-peak, mT)."""
    n = len(field)
    dB = field[1] - field[0]
    npad = 1 << int(np.ceil(np.log2(4 * n)))
    yp = np.zeros(npad)
    yp[:n] = y
    k = 2 * np.pi * np.fft.rfftfreq(npad, dB)
    Y = np.fft.rfft(yp) * 2j * j1(k * bm_pp / 2)
    # sign: small-Bm limit gives +(Bm/2) dy/dB
    return np.fft.irfft(Y, npad)[:n]


def sat(P, Ph):
    return np.sqrt(P) / np.sqrt(1.0 + P / Ph)
