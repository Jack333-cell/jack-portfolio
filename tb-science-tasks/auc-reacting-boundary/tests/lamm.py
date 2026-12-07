"""Lamm equation solver for a reversibly self-associating system (monomer <-> n-mer,
finite kinetics) plus non-interacting species, in a sector-shaped cell.

Finite-volume discretisation on a uniform radial grid between meniscus m and
bottom b, Crank-Nicolson for transport, Strang-split implicit reaction step.
Units: r cm, t s, s in s (Svedberg 1e-13 s), D cm^2/s, concentrations molar.
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dgtsv

R_GAS = 8.314462618e7       # erg/(mol K)
N_A = 6.02214076e23
KB = 1.380649e-16           # erg/K


def hydro(M, vbar, rho, eta, ff0, T):
    """s (s) and D (cm^2/s) of a sphere-equivalent particle in the given solvent.
    M g/mol, vbar ml/g, rho g/ml, eta poise, T K."""
    R0 = (3.0 * M * vbar / (4.0 * np.pi * N_A)) ** (1.0 / 3.0)
    f = ff0 * 6.0 * np.pi * eta * R0
    s = M * (1.0 - vbar * rho) / (N_A * f)
    D = KB * T / f
    return s, D


def _operator_bands(r_c, r_f, dr, s, D, w2):
    """Tridiagonal (banded, 3 x N) matrix L with dc/dt = L c for one species."""
    N = r_c.size
    # face j between cell j and j+1 (j = 0..N-2); boundary faces carry zero flux
    rf = r_f[1:-1]
    a_lo = rf * (D / dr + 0.5 * s * w2 * rf)      # coefficient of c_j in flux J_j (J = r(D dc/dr - s w2 r c))
    a_hi = rf * (D / dr - 0.5 * s * w2 * rf)      # coefficient of c_{j+1}
    # J_j = a_hi*c_{j+1} - a_lo*c_j ;  dc_i/dt = (J_i - J_{i-1})/(r_i dr)
    vol = r_c * dr
    diag = np.zeros(N)
    upper = np.zeros(N)
    lower = np.zeros(N)
    diag[:-1] -= a_lo / vol[:-1]
    upper[1:] = a_hi / vol[:-1]          # row i, column i+1  (banded storage: ab[0, i+1])
    diag[1:] -= a_hi / vol[1:]
    lower[:-1] = a_lo / vol[1:]          # row i+1, column i  (banded storage: ab[2, i])
    return upper, diag, lower


def _react(A, B, n, kon, koff, h, iters=4):
    """Implicit-Euler step of A_n <-> B over time h, conserving A + n B."""
    if koff <= 0.0 or h <= 0.0:
        return A, B
    W = A + n * B
    xmax = W / n
    x = B
    for _ in range(iters):
        Ax = W - n * x
        Ax = np.where(Ax > 0.0, Ax, 0.0)
        An1 = Ax ** (n - 1)
        f = x - B - h * (kon * An1 * Ax - koff * x)
        df = 1.0 + h * (kon * n * n * An1 + koff)
        x = np.minimum(np.maximum(x - f / df, 0.0), xmax)
    return W - n * x, x


def equilibrium_split(W, n, Kd, A=None, iters=80):
    """Monomer A from total monomer-equivalent W with B = A^n / Kd^(n-1)."""
    W = np.atleast_1d(np.asarray(W, float))
    if A is None:
        A = np.minimum(W, Kd) * 0.5
    else:
        A = np.clip(A, 0.0, W)
    for _ in range(iters):
        B = A ** n / Kd ** (n - 1)
        f = A + n * B - W
        df = 1.0 + n * n * A ** (n - 1) / Kd ** (n - 1)
        A = np.clip(A - f / df, 0.0, W)
    return A, A ** n / Kd ** (n - 1)


def simulate(meniscus, bottom, w2_of_t, t_scans, W0, n, Kd, koff,
             s1, D1, sn, Dn, extra=(), N=1000, dt=5.0, react_sub=2, t_end=None,
             ks=0.0, M1w=0.0, wts=None):
    """Return dict with radius grid and, per scan time, concentration arrays
    (monomer-equivalent molar) for monomer A, oligomer B (as monomer equivalents n*B)
    and each extra species (list of (c0, s, D)).

    w2_of_t(t) gives omega^2 (rad^2/s^2) at time t (s). Kd in M (B = A^n/Kd^(n-1)),
    koff in 1/s (np.inf -> instantaneous equilibrium).

    Hydrodynamic non-ideality: s_i(c) = s_i / (1 + ks * c_tot) with c_tot the total
    protein concentration in mg/ml, (A + n B) * M1w + sum(wts[q] * X[q]), evaluated at
    each cell face from the state at the start of the step; D is concentration-independent."""
    dr = (bottom - meniscus) / N
    r_f = meniscus + dr * np.arange(N + 1)
    r_c = 0.5 * (r_f[:-1] + r_f[1:])
    A0, B0 = equilibrium_split(W0, n, Kd)
    A = np.full(N, A0[0])
    B = np.full(N, B0[0])
    X = [np.full(N, c0) for (c0, _, _) in extra]
    instant = not np.isfinite(koff)
    kon = koff / Kd ** (n - 1) if not instant else 0.0

    species = [(s1, D1), (sn, Dn)] + [(s, D) for (_, s, D) in extra]
    t_scans = np.asarray(t_scans, float)
    t_end = t_scans.max() if t_end is None else t_end
    out = np.zeros((len(species), t_scans.size, N))
    order = np.argsort(t_scans)
    k_scan = 0
    t = 0.0
    ab = np.zeros((3, N))

    # bands are linear in D and in s*w2: precompute the two parts
    Bd = np.array(_operator_bands(r_c, r_f, dr, 0.0, 1.0, 0.0))
    Bs = np.array(_operator_bands(r_c, r_f, dr, 1.0, 0.0, 1.0))

    wts = [0.0] * len(extra) if wts is None else list(wts)

    def cn_step(c, s, D, w2a, w2b, h, BsF=None):
        Bsx = Bs if BsF is None else BsF
        s = s if BsF is None else 1.0
        u, d, l = D * Bd + (s * w2b) * Bsx
        du = -0.5 * h * u[1:]
        dd = 1.0 - 0.5 * h * d
        dl = -0.5 * h * l[:-1]
        if w2a == w2b:
            u0, d0, l0 = u, d, l
        else:
            u0, d0, l0 = D * Bd + (s * w2a) * Bsx
        rhs = c + 0.5 * h * (d0 * c)
        rhs[:-1] += 0.5 * h * u0[1:] * c[1:]
        rhs[1:] += 0.5 * h * l0[:-1] * c[:-1]
        return dgtsv(dl, dd, du, rhs)[3]

    def record(tt):
        nonlocal k_scan
        while k_scan < t_scans.size and t_scans[order[k_scan]] <= tt + 1e-9:
            j = order[k_scan]
            out[0, j] = A
            out[1, j] = n * B
            for q, x in enumerate(X):
                out[2 + q, j] = x
            k_scan += 1

    record(0.0)
    while k_scan < t_scans.size:
        t_next = t_scans[order[k_scan]]
        h = min(dt, t_next - t)
        if h <= 1e-12:
            record(t)
            continue
        w2a, w2b = w2_of_t(t), w2_of_t(t + h)
        # Strang: half reaction, transport, half reaction
        if not instant:
            for _ in range(react_sub):
                A, B = _react(A, B, n, kon, koff, 0.5 * h / react_sub)
        if ks > 0.0:
            ct = (A + n * B) * M1w + sum(w * x for w, x in zip(wts, X))
            g = 1.0 / (1.0 + ks * 0.5 * (ct[:-1] + ct[1:]))       # face factor
            F = [np.array(_operator_bands(r_c, r_f, dr, sp * g, 0.0, 1.0)) for sp in (s1, sn)] + \
                [np.array(_operator_bands(r_c, r_f, dr, sp * (g if w > 0 else 1.0), 0.0, 1.0))
                 for (_, sp, _), w in zip(extra, wts)]
        else:
            F = [None] * (2 + len(extra))
        A = cn_step(A, s1, D1, w2a, w2b, h, F[0])
        B = cn_step(B, sn, Dn, w2a, w2b, h, F[1])
        if instant:
            A, B = equilibrium_split(A + n * B, n, Kd, A=A, iters=8)
        else:
            for _ in range(react_sub):
                A, B = _react(A, B, n, kon, koff, 0.5 * h / react_sub)
        X = [cn_step(x, s, D, w2a, w2b, h, F[2 + q]) for q, (x, (_, s, D)) in enumerate(zip(X, extra))]
        t += h
        record(t)
    return r_c, out


def simulate_batch(cells, w2_of_t, n, Kd, koff, s1, D1, sn, Dn, extra_sD=(),
                   N=600, dt=10.0, react_sub=2, ks=0.0, M1w=0.0, wts=None):
    """Several cells at once in one stacked tridiagonal system per time step.

    cells: list of dicts with keys meniscus, bottom, W (total monomer-equivalent
    molar conc of the reacting protein), t (scan times), extra_c0 (list of
    initial concentrations of the extra species, same order as extra_sD).
    Returns list of (r_c, out) with out shape (2 + n_extra, n_scans, N): monomer,
    oligomer (monomer equivalents), extra species.

    ks > 0: s_i(c) = s_i / (1 + ks * c_tot), c_tot = (A + n B) * M1w + sum(wts[q] * X[q])
    in mg/ml at each cell face (lagged one step); species with wts[q] == 0 (small buffer
    solutes) keep a constant s; D is concentration-independent."""
    nc = len(cells)
    ne = len(extra_sD)
    ns = 2 + ne
    sD = [(s1, D1), (sn, Dn)] + list(extra_sD)
    rcs, Bd, Bs, Dv, Sv = [], [], [], [], []
    qf, volc = [], []
    for cell in cells:
        m, b = cell["meniscus"], cell["bottom"]
        dr = (b - m) / N
        r_f = m + dr * np.arange(N + 1)
        r_c = 0.5 * (r_f[:-1] + r_f[1:])
        rcs.append(r_c)
        qf.append(0.5 * r_f[1:-1] ** 2)
        volc.append(r_c * dr)
        bd = np.array(_operator_bands(r_c, r_f, dr, 0.0, 1.0, 0.0))
        bs = np.array(_operator_bands(r_c, r_f, dr, 1.0, 0.0, 1.0))
        for (s, D) in sD:
            Bd.append(bd)
            Bs.append(bs)
            Dv.append(np.full(N, D))
            Sv.append(np.full(N, s))
    Bd = np.concatenate(Bd, axis=1)
    Bs = np.concatenate(Bs, axis=1)
    Dv = np.concatenate(Dv)
    Sv = np.concatenate(Sv)
    BdD = Bd * Dv
    BsS = Bs * Sv
    # state: (nc, ns, N)
    Y = np.zeros((nc, ns, N))
    for c, cell in enumerate(cells):
        A0, B0 = equilibrium_split(np.array([cell["W"]]), n, Kd)
        Y[c, 0] = A0[0]
        Y[c, 1] = B0[0]
        for q in range(ne):
            Y[c, 2 + q] = cell["extra_c0"][q]
    instant = not np.isfinite(koff)
    kon = koff / Kd ** (n - 1) if not instant else 0.0
    wts = [0.0] * ne if wts is None else list(wts)
    if ks > 0.0:
        qf = np.array(qf)[:, None, :]                      # (nc, 1, N-1)
        volc = np.array(volc)[:, None, :]                  # (nc, 1, N)
        svec = np.array([s1, sn] + [sp for (sp, _) in extra_sD])[None, :, None]
        nonid = np.array([1.0, 1.0] + [1.0 if w > 0 else 0.0 for w in wts])[None, :, None]
        wv = np.array([M1w, n * M1w] + wts)[None, :, None]

    def s_bands(Y):
        """s-part of the bands (per unit omega^2) with concentration-dependent s."""
        ct = (Y * wv).sum(1, keepdims=True)                # (nc, 1, N) mg/ml
        g = 1.0 / (1.0 + ks * 0.5 * (ct[:, :, :-1] + ct[:, :, 1:]))
        sf = svec * (nonid * g + (1.0 - nonid))           # (nc, ns, N-1)
        q = qf * sf
        up = np.zeros((nc, ns, N)); dg = np.zeros((nc, ns, N)); lo = np.zeros((nc, ns, N))
        dg[:, :, :-1] -= q / volc[:, :, :-1]
        up[:, :, 1:] = -q / volc[:, :, :-1]
        dg[:, :, 1:] += q / volc[:, :, 1:]
        lo[:, :, :-1] = q / volc[:, :, 1:]
        return np.array([up.reshape(-1), dg.reshape(-1), lo.reshape(-1)])

    events = sorted({float(t) for cell in cells for t in cell["t"]})
    outs = [np.zeros((ns, len(cell["t"]), N)) for cell in cells]
    idx = [{float(t): j for j, t in enumerate(cell["t"])} for cell in cells]

    def react(Y, h):
        A, B = Y[:, 0], Y[:, 1]
        if instant:
            A, B = equilibrium_split((A + n * B).ravel(), n, Kd, A=A.ravel(), iters=8)
            Y[:, 0], Y[:, 1] = A.reshape(nc, N), B.reshape(nc, N)
        else:
            for _ in range(react_sub):
                A, B = _react(A, B, n, kon, koff, h / react_sub)
            Y[:, 0], Y[:, 1] = A, B
        return Y

    def record(t):
        for c in range(nc):
            j = idx[c].get(t)
            if j is not None:
                outs[c][0, j] = Y[c, 0]
                outs[c][1, j] = n * Y[c, 1]
                for q in range(ne):
                    outs[c][2 + q, j] = Y[c, 2 + q]

    t = 0.0
    record(0.0)
    for te in events:
        while t < te - 1e-9:
            h = min(dt, te - t)
            w2a, w2b = w2_of_t(t), w2_of_t(t + h)
            if not instant:
                Y = react(Y, 0.5 * h)
            BsX = s_bands(Y) if ks > 0.0 else BsS
            ub = BdD + w2b * BsX
            ua = ub if w2a == w2b else BdD + w2a * BsX
            u, d, l = ua
            c = Y.reshape(-1)
            rhs = c + 0.5 * h * (d * c)
            rhs[:-1] += 0.5 * h * u[1:] * c[1:]
            rhs[1:] += 0.5 * h * l[:-1] * c[:-1]
            u, d, l = ub
            Y = dgtsv(-0.5 * h * l[:-1], 1.0 - 0.5 * h * d, -0.5 * h * u[1:], rhs)[3].reshape(nc, ns, N)
            Y = react(Y, 0.5 * h)
            t += h
        record(te)
    return [(rcs[c], outs[c]) for c in range(nc)]
