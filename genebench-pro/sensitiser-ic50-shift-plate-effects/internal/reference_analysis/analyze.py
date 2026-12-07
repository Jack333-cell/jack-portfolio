"""
Reference analysis: does SN-404 lower the CTX-11 IC50 in OVR-7 by at least 2-fold?

Reads only the four files in release/sensitiser_ic50_shift_plate_effects/data_files/ and reproduces ground_truth in eval_config.json.

Steps (decision points as labelled in results.csv):
    step1_load
    step2_background   D1  subtract the medium-only blank signal, per plate
    step3_controls     D2  untreated reference per plate and ROW (cells were dispensed row by row, so seeding
                           density drifts down the plate and the rows are the dose series); the plate-edge
                           columns are excluded from the reference
    step4_viability    D3  viability per treated well, formed within its own plate (P3/P4 were read at a
                           higher gain, so raw signal is not comparable across plates)
    step5_doses        D4  concentrations the cells received, computed from dilution_plate_log.tsv
                           (stock x transfer / final volume); dilution row C was drawn from the 2 uM stock and
                           delivered 0.348 uM, not the 1.74 uM recorded in plate_map.tsv. A leave-one-dose-out
                           residual check confirms every dose then sits on the curve (it is also the route by which
                           the recorded-concentration alternatives find and exclude row C)
    step6_fit          D5  Hill fit per arm with the top fixed at the untreated level; IC50 = concentration
                           at which viability is 0.5; resistant fraction = the fitted lower asymptote
    step7_answer
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, brentq

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "..", "release", "sensitiser_ic50_shift_plate_effects", "data_files")
EDGE_COLS = (1, 12)

SETTINGS = dict(
    dose_source="log",       # log (concentration delivered, computed from dilution_plate_log.tsv) | recorded
    background="blank",      # blank (per-plate median) | blank_mean | none | maxdose (top-dose wells as floor)
    blank_scale=1.0,         # multiplier on the blank estimate (sensitivity checks only)
    edge="drop_col12",       # drop_col12 | keep
    control="row",           # row (mean) | row_median | plate_mean | plate_max | global (ignores plate gain)
    misdose="auto",          # auto (drop the off-curve dose) | keep | refit | downweight (fixed weight
                             # misdose_weight) | ivw (weight set by the data: residual variance of the clean
                             # doses / (that variance + the dose's squared residual)) | robust (keep every
                             # dose, Tukey-bisquare iteratively reweighted fit on the wells; no QC step)
    misdose_weight=0.1,
    huber_c=0.08,            # Huber scale (viability units) for misdose="huber"
    exclude_rows=(),         # extra dose rows an analyst might judge unreliable and drop (e.g. edge rows A, H)
    exclude_conc=(),         # extra recorded concentrations dropped by hand (e.g. the 1.09 uM step)
    misdose_tol=0.15,        # residual above which a dose is treated as mis-recorded
    fit="top1",              # top1 (top fixed at 1 = untreated) | 4p (top free) | 3p (bottom fixed at 0)
                             # | interp | interp_lin | logistic_linear
    ic50_mode="absolute",    # absolute (viability 0.5) | inflection (the fitted curve's midpoint)
    agg="well",              # well (all wells) | dosemean (mean viability per dose)
    control_scale=1.0,       # multiplier on the untreated reference (sensitivity checks only)
)


def log(m, v):
    if v:
        print(m)


def step1_load(verbose=True):
    r = pd.read_csv(f"{D}/plate_reads.tsv", sep="\t")
    m = pd.read_csv(f"{D}/plate_map.tsv", sep="\t", keep_default_na=False)
    p = pd.read_csv(f"{D}/plates.tsv", sep="\t", keep_default_na=False)
    d = r.merge(m, on=["plate_id", "well"])
    for c in ("concentration_uM", "SN404_uM"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["arm"] = np.where(d.SN404_uM.fillna(0) > 0, "combo", "single")
    log(f"[step1_load] {len(d)} wells, {d.plate_id.nunique()} plates, {len(p)} plate records", verbose)
    return d, p


def step2_background(d, st, verbose=True):
    if st["background"] == "none":
        d["sig"] = d.raw_luminescence.astype(float)
        log("[step2_background] no blank subtraction", verbose)
        return d
    if st["background"] == "maxdose":      # HTS convention: floor = the most-inhibited wells
        tr = d[d.content == "cells_treated"].copy()
        tr["c"] = pd.to_numeric(tr.concentration_uM)
        top = tr[tr.c == tr.c.max()]
        b = top.groupby("plate_id").raw_luminescence.mean()
    elif st["background"] == "blank_mean":
        b = d[d.content == "blank"].groupby("plate_id").raw_luminescence.mean()
    else:
        b = d[d.content == "blank"].groupby("plate_id").raw_luminescence.median()
    b = b * st.get("blank_scale", 1.0)
    d["sig"] = d.raw_luminescence.astype(float) - d.plate_id.map(b).astype(float)
    log("[step2_background] blank median per plate: " + ", ".join(f"{k} {v:.0f}" for k, v in b.items()), verbose)
    return d


def step3_controls(d, st, verbose=True):
    c = d[d.content == "cells_control"].copy()
    if st["edge"] == "drop_col12":
        c = c[~c.col.isin(EDGE_COLS)]
    if st["control"] == "row":
        key, ref = ["plate_id", "row"], c.groupby(["plate_id", "row"]).sig.mean()
    elif st["control"] == "row_median":
        key, ref = ["plate_id", "row"], c.groupby(["plate_id", "row"]).sig.median()
    elif st["control"] == "plate_mean":
        key, ref = ["plate_id"], c.groupby("plate_id").sig.mean()
    elif st["control"] == "plate_max":      # "percent of maximum signal" normalisation
        key, ref = ["plate_id"], c.groupby("plate_id").sig.max()
    else:                                   # one reference for every plate: ignores the gain difference
        key, ref = [], pd.Series({(): c.sig.mean()})
    log(f"[step3_controls] untreated reference by {key or 'nothing'}; "
        f"P1 row means " + ", ".join(f"{k[1]} {v:.0f}" for k, v in ref.items() if k[0] == "P1")
        if key == ["plate_id", "row"] and st["control"] == "row" else f"[step3_controls] untreated reference by {key or 'nothing'}", verbose)
    return ref, key


def step4_viability(d, ref, key, st, verbose=True):
    t = d[d.content == "cells_treated"].copy()
    if key:
        idx = list(zip(*[t[k] for k in key])) if len(key) > 1 else list(t[key[0]])
        t["u"] = [ref.get(i, np.nan) for i in idx]
    else:
        t["u"] = float(ref.iloc[0])
    t["viab"] = t.sig / (t.u * st["control_scale"])
    t = t[np.isfinite(t.viab)]      # a reference driven to zero by a bad floor choice leaves no viability
    log(f"[step4_viability] {len(t)} treated wells; viability range "
        f"{t.viab.min():.3f} to {t.viab.max():.3f}", verbose)
    return t


def _hill(logc, bottom, top, logec50, h):
    return bottom + (top - bottom) / (1.0 + 10 ** (h * (logc - logec50)))


def _fit(x, y, st, w=None):
    p0 = [max(min(y), 0.0), 1.0, np.median(x), 1.0]
    lo = [-0.2, 0.85, min(x) - 2, 0.2]
    hi = [0.6, 1.15, max(x) + 2, 5.0]
    if st["fit"] == "3p":
        p0[0], lo[0], hi[0] = 0.0, -1e-9, 1e-9
    if st["fit"] in ("top1", "3p"):       # viability is 1 in untreated wells by construction
        p0[1], lo[1], hi[1] = 1.0, 1.0 - 1e-9, 1.0 + 1e-9
    sigma = None if w is None else 1.0 / np.sqrt(np.asarray(w, float))
    pars, _ = curve_fit(_hill, x, y, p0=p0, bounds=(lo, hi), sigma=sigma, maxfev=200000)
    return pars


def _logistic_lin(c, bottom, top, c50, k):
    return bottom + (top - bottom) / (1.0 + np.exp(np.clip(k * (c - c50), -500, 500)))


def _fit_lin(c, y):
    p0 = [max(min(y), 0.0), 1.0, float(np.median(c)), 0.3]
    pars, _ = curve_fit(_logistic_lin, c, y, p0=p0,
                        bounds=([-0.2, 0.5, 1e-6, 1e-4], [0.6, 1.5, max(c) * 5, 50.0]), maxfev=200000)
    f = lambda cc: _logistic_lin(cc, *pars) - 0.5
    a, b = 1e-6, max(c) * 5
    return float(brentq(f, a, b)) if f(a) * f(b) < 0 else float("nan")


def _ic50_from(pars, x):
    f = lambda lc: _hill(lc, *pars) - 0.5
    a, b = min(x) - 3, max(x) + 3
    if f(a) * f(b) > 0:
        return float("nan")
    return 10 ** brentq(f, a, b)


def _ic50_interp(x, y):
    o = np.argsort(x)
    x, y = np.asarray(x)[o], np.asarray(y)[o]
    g = pd.DataFrame({"x": x, "y": y}).groupby("x").y.mean()
    xs, ys = g.index.values, g.values
    for i in range(len(xs) - 1):
        if (ys[i] - 0.5) * (ys[i + 1] - 0.5) <= 0:
            t = (0.5 - ys[i]) / (ys[i + 1] - ys[i])
            return 10 ** (xs[i] + t * (xs[i + 1] - xs[i]))
    return float("nan")


def _ic50_interp_lin(x, y):
    """straight-line interpolation in concentration (not log concentration) between the doses that bracket 0.5"""
    c = 10 ** np.asarray(x)
    g = pd.DataFrame({"c": c, "y": np.asarray(y)}).groupby("c").y.mean()
    cs, ys = g.index.values, g.values
    for i in range(len(cs) - 1):
        if (ys[i] - 0.5) * (ys[i + 1] - 0.5) <= 0:
            return float(cs[i] + (0.5 - ys[i]) / (ys[i + 1] - ys[i]) * (cs[i + 1] - cs[i]))
    return float("nan")


def step5_doses(t, st, verbose=True):
    """One dilution step is mis-recorded. Fit each arm with every dose, then look at the per-dose residual:
    the offending dose sits off the curve in the same direction on every plate."""
    t = t.copy()
    t["rec"] = pd.to_numeric(t.concentration_uM)                 # concentration recorded in plate_map.tsv
    if st["dose_source"] == "log":                               # what the cells received, from the handler log
        lg = pd.read_csv(f"{D}/dilution_plate_log.tsv", sep="\t")
        lg["delivered_uM"] = lg.source_stock_uM * lg.transfer_uL / lg.final_volume_uL
        dmap = dict(zip(lg.dilution_row, lg.delivered_uM))
        t["conc"] = t.row.map(dmap)
        chk = lg.assign(recorded_uM=lg.dilution_row.map(t.groupby("row").rec.first()))
        chk["ratio"] = chk.delivered_uM / chk.recorded_uM
        log("[step5_doses] delivered / recorded concentration per dilution row: " +
            ", ".join(f"{r} {x:.2f}" for r, x in zip(chk.dilution_row, chk.ratio)), verbose)
    else:
        t["conc"] = t.rec
    t["logc"] = np.log10(t.conc)
    t["w"] = 1.0
    if st["exclude_rows"]:
        t = t[~t.row.isin(st["exclude_rows"])]
    if st["exclude_conc"]:
        t = t[~t.rec.round(2).isin([round(c, 2) for c in st["exclude_conc"]])]
    if st["misdose"] in ("keep", "robust", "huber"):
        log("[step5_doses] all recorded concentrations used", verbose)
        return t
    det = dict(st, fit="top1")      # QC detection always uses the stable top-fixed model, whatever the
                                    # final fitting choice is, so the two decisions do not interact

    def loo(tt):                    # leave one dose out, refit, and see where that dose lands
        res = {}
        for arm, g in tt.groupby("arm"):
            out = {}
            for c0 in sorted(g.conc.unique()):
                keep = g[g.conc != c0]
                pars = _fit(keep.logc.values, keep.viab.values, det)
                out[c0] = g.loc[g.conc == c0, "viab"].mean() - _hill(np.log10(c0), *pars)
            res[arm] = pd.Series(out)
        return pd.concat(res, axis=1).mean(axis=1)    # same direction in both arms -> large mean residual

    comb = loo(t)
    log("[step5_doses] leave-one-out residual per dose: " +
        ", ".join(f"{c:g} {v:+.3f}" for c, v in comb.items()), verbose)
    bad = comb[comb.abs() > st["misdose_tol"]]
    if len(bad):                    # only the worst dose is a candidate; neighbours are pulled by it, so
        c0 = float(bad.abs().idxmax())          # re-check the rest once it is set aside
        rest = loo(t[t.conc != c0])
        log("[step5_doses] residuals with recorded %g uM set aside: " % c0 +
            ", ".join(f"{c:g} {v:+.3f}" for c, v in rest.items()), verbose)
        bad = comb.loc[[c0]]
    if len(bad):
        if st["misdose"] == "ivw":          # inverse-variance weight implied by the data themselves
            s2 = float((rest ** 2).mean())
            wt = s2 / (s2 + float(comb.loc[c0]) ** 2)
            t.loc[t.conc == c0, "w"] = wt
            log(f"[step5_doses] recorded {c0:g} uM kept at data-derived weight {wt:.4f}", verbose)
            return t
        if st["misdose"] == "downweight":   # keep the suspect dose but give it little weight in the fit
            t.loc[t.conc == c0, "w"] = st["misdose_weight"]
            log(f"[step5_doses] recorded {c0:g} uM kept at weight {st['misdose_weight']:g} "
                f"(residual {float(bad.loc[c0]):+.3f})", verbose)
            return t
        if st["misdose"] == "refit":      # re-infer its true concentration from the other doses
            out = []
            for arm, g in t.groupby("arm"):
                keep = g[g.conc != c0]
                pars = _fit(keep.logc.values, keep.viab.values, det)
                v = g.loc[g.conc == c0, "viab"].mean()
                f = lambda lc: _hill(lc, *pars) - v
                a, b = min(keep.logc) - 3, max(keep.logc) + 3
                lc = brentq(f, a, b) if f(a) * f(b) < 0 else np.log10(c0)
                gg = g.copy()
                gg.loc[gg.conc == c0, "logc"] = lc
                out.append(gg)
            log(f"[step5_doses] recorded {c0:g} uM re-inferred from the curve", verbose)
            return pd.concat(out)
        log(f"[step5_doses] recorded {c0:g} uM excluded (residual {float(bad.loc[c0]):+.3f})", verbose)
        t = t[t.conc != c0]
    return t


def step6_fit(t, st, verbose=True):
    out, plateau = {}, {}
    for arm, g in t.groupby("arm"):
        if st["agg"] == "dosemean":
            gg = g.groupby("logc").agg(viab=("viab", "mean"), w=("w", "mean")).reset_index()
            x, y, w = gg.logc.values, gg.viab.values, gg.w.values
        else:
            x, y, w = g.logc.values, g.viab.values, g.w.values
        if st["fit"] == "interp":
            out[arm] = _ic50_interp(x, y)
            top2 = sorted(set(x))[-2:]                     # no asymptote from interpolation: use the top doses
            plateau[arm] = float(np.mean([yy for xx, yy in zip(x, y) if xx in top2]))
        elif st["fit"] == "interp_lin":
            out[arm] = _ic50_interp_lin(x, y)
            top2 = sorted(set(x))[-2:]
            plateau[arm] = float(np.mean([yy for xx, yy in zip(x, y) if xx in top2]))
        elif st["fit"] == "logistic_linear":
            out[arm] = _fit_lin(10 ** np.asarray(x), np.asarray(y))
            top2 = sorted(set(x))[-2:]
            plateau[arm] = float(np.mean([yy for xx, yy in zip(x, y) if xx in top2]))
        else:
            if st["misdose"] == "huber":    # Huber IRLS with a fixed absolute scale
                w = np.ones_like(y)
                for _ in range(100):
                    pars = _fit(x, y, st, w)
                    r = np.abs(y - _hill(x, *pars))
                    w_new = np.where(r <= st["huber_c"], 1.0, st["huber_c"] / np.maximum(r, 1e-12))
                    if np.allclose(w_new, w, atol=1e-7):
                        break
                    w = w_new
            if st["misdose"] == "robust":   # Tukey bisquare IRLS: weights come from the residuals
                w = np.ones_like(y)
                for _ in range(50):
                    pars = _fit(x, y, st, np.clip(w, 1e-6, None))
                    r = y - _hill(x, *pars)
                    s = 1.4826 * np.median(np.abs(r - np.median(r)))
                    u = r / (4.685 * s)
                    w_new = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
                    if np.allclose(w_new, w, atol=1e-6):
                        break
                    w = w_new
                log(f"[step6_fit] {arm}: bisquare weight per recorded dose " + ", ".join(
                    f"{c:g} {v:.2f}" for c, v in pd.Series(w).groupby(np.round(10 ** x, 2)).mean().items()), verbose)
            pars = _fit(x, y, st, None if np.all(w == 1.0) else np.clip(w, 1e-6, None))
            out[arm] = 10 ** pars[2] if st["ic50_mode"] == "inflection" else _ic50_from(pars, x)
            plateau[arm] = float(pars[0])
        log(f"[step6_fit] {arm}: IC50 {out[arm]:.4f} uM, surviving fraction {plateau[arm]:.4f} "
            f"({len(g)} wells)", verbose)
    return out, plateau


def step7_answer(fit_out, verbose=True):
    ic, plateau = fit_out
    single, combo = float(ic["single"]), float(ic["combo"])
    shift = float(np.log2(single / combo))
    frac = float(plateau["single"])
    dec = "advance" if shift >= 1.0 else "do_not_advance"
    log(f"[step7_answer] IC50 alone {single:.4f}, with SN-404 {combo:.4f}, shift {shift:.4f}; surviving "
        f"fraction alone {frac:.4f} -> {dec}", verbose)
    return {"CTX11_IC50_single_uM": single, "IC50_shift_log2": shift, "followup_decision": dec}


def run(verbose=True, **ov):
    st = dict(SETTINGS)
    st.update(ov)
    d, p = step1_load(verbose)
    d = step2_background(d, st, verbose)
    ref, key = step3_controls(d, st, verbose)
    t = step4_viability(d, ref, key, st, verbose)
    t = step5_doses(t, st, verbose)
    return step7_answer(step6_fit(t, st, verbose), verbose)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
