"""Recording generator: sCMOS SPT movies of a fluorescent probe in a hydrogel (two non-interconverting
diffusive populations), dark stack, gain map and z-stack of immobilized probe molecules."""
import json, os, sys
import numpy as np
from scipy.special import erf
from tiffio import write_tiff

NPX = 96
PIX = 0.107          # um
SIG0 = 0.0945        # um, in-focus PSF sigma
ZD = 0.31            # um, defocus depth
ZMAX = 2.5           # um half-thickness of the gel slab (reflecting)
MARGIN = 2.0         # um lateral margin around FOV (periodic box)


def illum(x, y):
    """Relative excitation/background profile across the field (Gaussian beam)."""
    cx = cy = NPX * PIX / 2
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    return np.exp(-r2 / (2 * 25.0 ** 2))


def render(x, y, z, nph, bg):
    """Expected photo-electrons per pixel; x,y,z,nph are 1-D arrays of point sources."""
    s = SIG0 * np.sqrt(1 + (z / ZD) ** 2) / PIX
    xp = x / PIX
    yp = y / PIX
    edges = np.arange(NPX + 1)
    sq = np.sqrt(2) * s[:, None]
    ex = 0.5 * (erf((edges[None, 1:] - xp[:, None]) / sq) - erf((edges[None, :-1] - xp[:, None]) / sq))
    ey = 0.5 * (erf((edges[None, 1:] - yp[:, None]) / sq) - erf((edges[None, :-1] - yp[:, None]) / sq))
    return bg + (ey * nph[:, None]).T @ ex


def camera(rng, shape):
    off = 99.0 + rng.normal(0, 2.5, shape)
    gain = 2.17 * (1 + rng.normal(0, 0.035, shape))          # ADU / e-
    rn = 1.55 * np.exp(rng.normal(0, 0.25, shape))            # e- rms
    hot = np.zeros(shape)
    nh = int(0.004 * shape[0] * shape[1])
    idx = rng.choice(shape[0] * shape[1], nh, replace=False)
    hot.flat[idx] = rng.uniform(25, 450, nh)                   # dark e- per frame
    return dict(off=off, gain=gain, rn=rn, hot=hot)


def to_adu(rng, mu, cam):
    e = rng.poisson(mu + cam['hot']) + rng.normal(0, 1, mu.shape) * cam['rn']
    adu = np.round(cam['off'] + cam['gain'] * e)
    return np.clip(adu, 0, 65535).astype(np.uint16)


def brightness(rng, p, n):
    """Photons per pulse: dextran carries 1-3 dyes (degree of labelling), each dye with a
    lognormal spread of brightness."""
    ndye = rng.choice([1, 2, 3], size=n, p=p['dye_p'])
    ph = np.zeros(n)
    for k in range(1, 4):
        sel = ndye >= k
        ph[sel] += p['N1'] * np.exp(rng.normal(0, 0.15, sel.sum()) - 0.011)
    return ph


def generate(p, seed, outdir, nfields=16, nframes=250):
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    cam = camera(rng, (NPX, NPX))
    dt, te = p['dt'], p['te']
    L = NPX * PIX + 2 * MARGIN
    V = L * L * 2 * ZMAX
    nmol = int(round(p['density'] * V))
    fast = np.arange(nmol) < int(round(p['f_fast'] * nmol))
    D = np.where(fast, p['D_fast'], p['D_slow'])
    nsub = 4
    hs = te / nsub

    def step(pos, tau):
        pos = pos + rng.normal(0, 1, pos.shape) * np.sqrt(2 * D * tau)[:, None]
        pos[:, :2] = (pos[:, :2] + MARGIN) % L - MARGIN
        z = pos[:, 2]
        z = np.where(z > ZMAX, 2 * ZMAX - z, z)
        z = np.where(z < -ZMAX, -2 * ZMAX - z, z)
        pos[:, 2] = z
        return pos

    xs = (np.arange(NPX) + 0.5) * PIX
    bgimg = p['bg'] * (0.55 + 0.45 * illum(xs[None, :], xs[:, None]))
    movies = []
    truth_pos = np.empty((nfields, nframes, nmol, 3), np.float32)
    for fi in range(nfields):
        pos = np.column_stack([rng.uniform(-MARGIN, NPX * PIX + MARGIN, nmol),
                               rng.uniform(-MARGIN, NPX * PIX + MARGIN, nmol),
                               rng.uniform(-ZMAX, ZMAX, nmol)])
        bright = brightness(rng, p, nmol)
        movie = np.empty((nframes, NPX, NPX), np.uint16)
        for k in range(nframes):
            pts = []
            pos = step(pos, hs / 2)
            for j in range(nsub):
                pts.append(pos.copy())
                pos = step(pos, hs if j < nsub - 1 else hs / 2)
            pts = np.array(pts)                      # nsub, nmol, 3
            truth_pos[fi, k] = pts.mean(0)
            ph = bright * illum(pts[..., 0], pts[..., 1]) / nsub
            P = pts.reshape(-1, 3)
            mu = render(P[:, 0], P[:, 1], P[:, 2], ph.reshape(-1), bgimg)
            movie[k] = to_adu(rng, mu, cam)
            pos = step(pos, dt - te)
        movies.append(movie)

    dark = np.array([to_adu(rng, np.zeros((NPX, NPX)), cam) for _ in range(200)])

    # z-stacks: fixed slice of the same gel, probe immobilised throughout its volume,
    # recorded at several lateral positions
    zpos = np.round(np.arange(-1.6, 1.6001, 0.1), 3)
    zstack, zlist, plist = [], [], []
    for pi in range(10):
        nzm = int(round(p['density'] * V))
        zx = rng.uniform(-MARGIN, NPX * PIX + MARGIN, nzm)
        zy = rng.uniform(-MARGIN, NPX * PIX + MARGIN, nzm)
        zz = rng.uniform(-ZMAX, ZMAX, nzm)
        zb = brightness(rng, p, nzm)
        for s_ in zpos:
            for r in range(4):
                mu = render(zx, zy, zz - s_, zb * illum(zx, zy), bgimg)
                zstack.append(to_adu(rng, mu, cam))
                zlist.append(float(s_)); plist.append(pi + 1)
    zstack = np.array(zstack)

    for fi, movie in enumerate(movies):
        meta = dict(instrument="inverted microscope, HILO illumination, 100x/1.49 oil, sCMOS",
                    field=fi + 1, pixel_size_um=PIX, frame_interval_ms=round(dt * 1e3, 4),
                    excitation="640 nm, one pulse at the start of each frame",
                    pulse_length_ms=te * 1e3, exposure_ms=round(dt * 1e3 - 0.2, 4),
                    frames=nframes, roi="96 x 96 px", temperature_C=22.0)
        write_tiff(os.path.join(outdir, 'movie_%02d.tif' % (fi + 1)), movie, json.dumps(meta))
    write_tiff(os.path.join(outdir, 'dark.tif'), dark,
               json.dumps(dict(description="shutter closed, same readout mode", frames=len(dark))))
    write_tiff(os.path.join(outdir, 'gain_map.tif'), cam['gain'].astype(np.float32),
               json.dumps(dict(description="per-pixel conversion gain, ADU per photoelectron")))
    zmeta = dict(description="fixed slice of the same gel with immobilised probe; focus stepped",
                 position=plist, z_offset_um=zlist, pulse_length_ms=te * 1e3,
                 frame_interval_ms=dt * 1e3)
    write_tiff(os.path.join(outdir, 'zstack.tif'), zstack, json.dumps(zmeta))
    truth_pos = truth_pos.reshape(nfields * nframes, nmol, 3)
    xin = (truth_pos[..., 0] > 0) & (truth_pos[..., 0] < NPX * PIX) & (truth_pos[..., 1] > 0) & (truth_pos[..., 1] < NPX * PIX)
    sl = xin & (np.abs(truth_pos[..., 2]) <= 0.5)
    f_real = float(sl[:, fast].sum() / sl.sum())
    return dict(nmol=int(nmol), fast=fast, truth_pos=truth_pos, f_real=f_real,
                truth=dict(D_fast=p['D_fast'], D_slow=p['D_slow'], f_fast=round(f_real, 5)))


LOTS = {
    'shipped': dict(D_fast=2.534, D_slow=0.418, f_fast=0.462, dt=0.008, te=0.0005, N1=205, dye_p=[0.52, 0.34, 0.14], bg=15.0, density=0.05),
    'H1': dict(D_fast=3.412, D_slow=0.552, f_fast=0.372, dt=0.006, te=0.0005, N1=215, dye_p=[0.45, 0.37, 0.18], bg=14.0, density=0.045),
    'H2': dict(D_fast=1.868, D_slow=0.311, f_fast=0.618, dt=0.010, te=0.0005, N1=195, dye_p=[0.58, 0.31, 0.11], bg=16.0, density=0.05),
    'H3': dict(D_fast=3.961, D_slow=0.497, f_fast=0.521, dt=0.005, te=0.0005, N1=210, dye_p=[0.50, 0.35, 0.15], bg=15.5, density=0.045),
}

if __name__ == '__main__':
    lot, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    import time
    t = time.time()
    r = generate(LOTS[lot], seed, out)
    np.savez_compressed(os.path.join(out, '_truth.npz'), fast=r['fast'], pos=r['truth_pos'][:, :, :])
    json.dump(r['truth'], open(os.path.join(out, '_truth.json'), 'w'))
    print(lot, seed, r['nmol'], r['fast'].mean(), r['truth'], '%.0f s' % (time.time() - t))
