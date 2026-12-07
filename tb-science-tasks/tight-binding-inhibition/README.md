# tight-binding-inhibition

## Difficulty

Characterising a potent screening hit is routine work for enzymologists in drug-discovery biochemistry groups, and it is where many published inhibition constants go wrong. The agent receives only raw plate-reader output: 120 fluorescence progress curves (6 substrate × 10 inhibitor levels × 2 replicates) and a product calibration series. Getting all six reported quantities right requires handling five coupled problems; missing any one shifts at least one constant outside tolerance. The instruction gives only the experimental facts (raw reads, calibration design, nominal enzyme, substrate-free pre-incubation, no product inhibition or inactivation). It states, as an experimental observation, that the inhibitor is slow-binding (minute-scale onset and recovery, single-step binding, rate constants unmeasured). It gives no rate law, no rate-constant definitions and no request for $k_{off}$. Turning that observation into a correct kinetic model is the agent's job. It also does not say that the substrate absorbs; that has to be read from the calibration series.

1. **Slow binding after pre-incubation.** Enzyme and inhibitor are equilibrated *without* substrate, where the inhibitor binds with $K_i$. Because $\alpha > 1$, adding substrate weakens apparent binding ($K_i^{app}$ rises with $S$), and the inhibitor comes off over minutes ($k_{off}$ = 0.002 s⁻¹, $t_{1/2}$ ≈ 6 min). Each progress curve therefore accelerates while substrate depletion decelerates it. No closed-form rate law applies. Product and bound enzyme must be integrated together, with an association rate that depends on substrate through $\alpha$ and $K_m$, starting from the substrate-free pre-incubation equilibrium rather than from zero or from equilibrium at $S_0$.
2. **Tight binding.** $K_i$ (2 nM) is below the active-enzyme concentration (8 nM), so free inhibitor ≠ total inhibitor. The binding mass balance must be kept, and hyperbolic IC50 / Cheng–Prusoff conversion is invalid.
3. **Unknown active fraction.** Only a nominal protein-based concentration (20 nM) is given; 40 % of it is active. The active-site concentration must be fitted, and $k_{cat}$ referenced to it.
4. **Primary inner-filter effect.** The substrate absorbs at the excitation wavelength (attenuation ≈ 0.54 at 160 µM). This shows up only in the calibration series, whose product slope falls with substrate level. The attenuation relaxes as substrate is consumed, so it must be corrected read by read using $S(t) = S_0 - P(t)$.
5. **Substrate depletion.** At 5–10 µM substrate a third of the substrate is consumed within 100 s, which biases linear initial rates.

Three single-read optical spikes are also present, as in real reader exports.

The traps compound. Initial rates reflect the substrate-free pre-incubation equilibrium, so the substrate dependence of inhibition is hidden and every initial-rate route returns $\alpha$ ≈ 1. That gives the wrong mechanism label ("noncompetitive" instead of "mixed"). A careful rapid-equilibrium progress-curve fit with tight binding, inner-filter correction and depletion handled (complete for a rapid-equilibrium inhibitor) still mis-estimates $k_{cat}$ (+21 %), active enzyme (−18 %) and $\alpha$ (−47 %). The rate-limiting binding step is invisible to any model that assumes equilibrium.

The data are **synthetic**, generated from the instruction's equilibrium scheme, with one-step slow binding (shared $k_{off}$) as the binding sub-model, and known parameters, so the truth is known exactly. The generator (reproduced in full below) integrates $dP/dt = k_{cat}(E_t - C)\,S/(K_m+S)$ and $dC/dt = k_{on}^{app}(S)(E_t - C)(I_t - C) - k_{off}C$ (LSODA, tolerance $10^{-10}$), where $C$ is [EI] + [ESI] and $k_{on}^{app}(S) = (k_{off}/K_i)(1 + S/\alpha K_m)/(1 + S/K_m)$. It starts from the substrate-free Morrison equilibrium, applies $F = B + c\,S(t) + G\,Q(\varepsilon S(t))\,P$ with $Q(A) = (1-10^{-A})/(A\ln 10)$, and adds heteroscedastic Gaussian noise (σ² = 4² + (0.008 F)²), seed 20261017.

| true parameter | value |
|---|---|
| $K_m$ | 20 µM |
| $k_{cat}$ | 12 s⁻¹ |
| $K_i$ | 2 nM |
| $\alpha$ | 5 (mixed) |
| active enzyme | 8 nM (nominal 20 nM) |
| $k_{off}$ (not graded) | 0.002 s⁻¹ ($k_{on}$ = 1.0 × 10⁶ M⁻¹ s⁻¹) |

<details><summary>Data generator (authoring source, not shipped to the agent)</summary>

```python
"""Synthetic fluorogenic progress-curve data for a tight-binding mixed inhibitor.

Ground truth is fixed by construction (TRUTH below). Run:
    python3 generate_data.py <out_dir> [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

TRUTH = dict(km_uM=20.0, kcat_per_s=12.0, ki_nM=2.0, alpha=5.0,
             active_enzyme_nM=8.0, koff_per_s=0.002, mechanism="mixed")
NOMINAL_ENZYME_NM = 20.0          # Bradford-based total protein, 40 % active
GAIN = 50.0                        # RFU per uM product, no inner filter
EPS_SUB = 0.00375                  # substrate absorbance per uM at lambda_ex (well path)
BASE_BG = 500.0                    # plate/buffer background, RFU
SUB_FLUOR = 0.8                    # intrinsic substrate fluorescence, RFU per uM
S_LEVELS = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0]
I_LEVELS = [0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 12.0, 18.0, 30.0]
TIMES = np.arange(0, 601, 20.0)    # 31 reads, 10 min


def q_ife(s_uM):
    """Primary inner-filter attenuation factor for substrate absorbance A."""
    a = EPS_SUB * np.asarray(s_uM, float)
    return np.where(a < 1e-9, 1.0, (1 - 10 ** (-a)) / (np.log(10) * np.maximum(a, 1e-12)))


def morrison_fraction(et, it, kiapp):
    b = et + it + kiapp
    return 1 - (b - np.sqrt(b * b - 4 * et * it)) / (2 * et)


def kon_app(s, p):
    """Effective association rate constant (nM^-1 s^-1) of I with the rapidly
    equilibrating E/ES pool; EI and ESI share k_off, so K_i^app = k_off / kon_app."""
    kon = p["koff_per_s"] / p["ki_nM"]
    return kon * (1 + s / (p["alpha"] * p["km_uM"])) / (1 + s / p["km_uM"])


def rhs(y, s0, it, p):
    """y = [P (uM), C (nM inhibitor-bound enzyme, EI + ESI)]."""
    prod, c = y
    s = max(s0 - prod, 0.0)
    et = p["active_enzyme_nM"]
    free_e = et - c
    dp = p["kcat_per_s"] * free_e * 1e-3 * s / (p["km_uM"] + s)
    dc = kon_app(s, p) * free_e * (it - c) - p["koff_per_s"] * c
    return [dp, dc]


def simulate(seed=20261017, truth=TRUTH):
    rng = np.random.default_rng(seed)
    rows = []
    well = 0
    for rep in (1, 2):
        for s0 in S_LEVELS:
            for it in I_LEVELS:
                well += 1
                # E and I pre-equilibrated without substrate: Morrison at S = 0
                c0 = truth["active_enzyme_nM"] * (1 - morrison_fraction(truth["active_enzyme_nM"], it, truth["ki_nM"]))
                sol = solve_ivp(lambda t, y: rhs(y, s0, it, truth), (0, TIMES[-1]), [0.0, c0],
                                t_eval=TIMES, method="LSODA", rtol=1e-10, atol=1e-12)
                prod = sol.y[0]
                s_t = s0 - prod
                f = BASE_BG + SUB_FLUOR * s_t + GAIN * q_ife(s_t) * prod
                sd = np.sqrt(4.0 ** 2 + (0.008 * f) ** 2)
                f = f + rng.normal(0, sd)
                wid = f"W{well:03d}"
                for t, val in zip(TIMES, f):
                    rows.append((wid, rep, s0, it, int(t), val))
    # three single-read optical spikes (bubbles / meniscus flicker)
    idx = rng.choice(len(rows), size=3, replace=False)
    for k in idx:
        w, r, s, i, t, v = rows[k]
        rows[k] = (w, r, s, i, t, v * 1.35)
    # calibration: product standards in assay buffer at each substrate level, no enzyme
    cal = []
    for s0 in S_LEVELS:
        for p in (0.0, 2.5, 5.0, 10.0, 20.0, 40.0):
            for rep in (1, 2, 3):
                f = BASE_BG + SUB_FLUOR * s0 + GAIN * q_ife(s0) * p
                f += rng.normal(0, np.sqrt(4.0 ** 2 + (0.008 * f) ** 2))
                cal.append((s0, p, rep, f))
    return rows, cal


def write(out_dir, seed=20261017):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, cal = simulate(seed)
    with open(out / "progress_curves.csv", "w") as fh:
        fh.write("well,replicate,substrate_uM,inhibitor_nM,time_s,rfu\n")
        for w, r, s, i, t, v in rows:
            fh.write(f"{w},{r},{s:g},{i:g},{t},{v:.1f}\n")
    with open(out / "product_calibration.csv", "w") as fh:
        fh.write("substrate_uM,product_uM,replicate,rfu\n")
        for s, p, r, v in cal:
            fh.write(f"{s:g},{p:g},{r},{v:.1f}\n")


if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261017)
    print(json.dumps(TRUTH))
```

</details>

## Reference solution

`solution/solve.py` fits the physics directly rather than using derived rates.

1. **Calibration.** All 108 standards are fitted jointly to $F = b_0 + b_1 S + G\,Q(\varepsilon S)\,P$, giving instrument gain, substrate intrinsic fluorescence and the substrate absorbance coefficient $\varepsilon$.
2. **Signal → product.** Each read is converted to $[P]$ by root-solving the same model with $S = S_0 - P$, so the inner-filter correction follows substrate consumption.
3. **Spike rejection.** Reads deviating > 6σ from a 5-point running median are dropped.
4. **Global kinetic fit.** All 120 wells are integrated simultaneously for $P$ and $C$ (vectorised RK4, sub-stepped to stay stable up to the rapid-equilibrium limit). Each well starts from the substrate-free tight-binding equilibrium $C(0)$ = Morrison($E_t$, $I_t$, $K_i$). The six parameters $K_m, k_{cat}, K_i, \alpha, E_t, k_{off}$ are fitted in log space by weighted least squares (soft-L1 loss) from four starting points. $k_{off}$ is bounded at 0.5 s⁻¹, which spans slow binding through effectively rapid equilibrium.
5. The mechanism label follows from $\alpha$. The fitted $k_{off}$ (0.00204 s⁻¹ vs 0.002 true) is printed as a diagnostic but not reported.

The key insight is that one kinetic model of the raw signal, started from the correct pre-incubation state, makes every bias source explicit; no intermediate quantity (initial rate, IC50, steady-state $K_i^{app}$) is ever computed.

## Verification

`tests/test_outputs.py` reads `/root/results/inhibition_constants.json`. Contract checks run first (file is a regular file opened non-blocking, valid JSON object with no duplicate member names, exactly six keys, numeric fields finite and positive, mechanism in the closed vocabulary). Correctness checks then compare each constant with the generating value — truth by construction, independent of the reference solution — and the mechanism label exactly. All 14 tests must pass for reward 1; `test.sh` writes 0 before running anything, and a per-test CTRF report goes to `/logs/verifier/ctrf.json`.

**Tolerances.** Relative error ≤ 0.10 for $K_m$, $k_{cat}$ and active enzyme; ≤ 0.25 for $K_i$; ≤ 0.30 for $\alpha$. These reflect realistic inter-laboratory reproducibility of steady-state constants (≈10 %) and the larger, well-known uncertainty of binding constants and of $\alpha$ (a ratio of two constants). They are not tuned to the oracle: the statistical spread of the correct method is far smaller (table below), so a correct analysis passes with a wide margin, while each shortcut fails on the constant it biases.

Correct-method spread over 24 independent noise realisations (seeds 1–24):

| constant | mean bias | SD | max \|error\| | tolerance |
|---|---|---|---|---|
| $K_m$ | +0.1 % | 1.3 % | 3.0 % | 10 % |
| $k_{cat}$ | +0.1 % | 0.8 % | 1.7 % | 10 % |
| $K_i$ | -0.2 % | 1.7 % | 3.9 % | 25 % |
| $\alpha$ | +0.8 % | 5.0 % | 13.4 % | 30 % |
| active enzyme | -0.1 % | 0.8 % | 1.9 % | 10 % |

24 of 24 realisations returned `mixed` with every constant in tolerance (reward 1).

Shortcut routes, run on the shipped data and scored by the verifier (all reward 0):

| route | $K_m$ | $k_{cat}$ | $K_i$ | $\alpha$ | $E_t$ | fails on |
|---|---|---|---|---|---|---|
| initial rates + IC50/Cheng–Prusoff, nominal E | 23.8 | 4.95 | 6.87 | 0.89 | 20 | all; mechanism → noncompetitive |
| same, no IFE correction | 9.87 | 3.00 | 7.12 | 0.87 | 20 | all; mechanism → noncompetitive |
| initial rates + Morrison, E fixed at 20 nM | 24.0 | 4.26 | 0.32 | 1.19 | 20 | all; mechanism → noncompetitive |
| initial rates (6 reads) + Morrison, E free | 24.3 | 12.9 | 2.81 | 0.97 | 7.71 | $K_m$, $K_i$, $\alpha$, mechanism |
| rapid-equilibrium progress-curve fit (IFE, depletion, tight binding, $E_t$ free) | 19.1 | 14.5 | 2.21 | 2.67 | 6.57 | $k_{cat}$, $E_t$, $\alpha$ |
| same, IFE at $S_0$ only | 20.4 | 16.9 | 2.16 | 2.44 | 6.21 | $k_{cat}$, $E_t$, $\alpha$ |
| rapid-equilibrium fit to reads ≥ 300 s only | 18.9 | 14.4 | 2.18 | 2.89 | 6.60 | $k_{cat}$, $E_t$, $\alpha$ |
| slow-binding fit, $C(0) = 0$ (no pre-incubation) | 19.2 | 14.4 | 2.19 | 2.67 | 6.59 | $k_{cat}$, $E_t$, $\alpha$ |
| slow-binding fit, $C(0)$ at equilibrium with $S_0$ | 19.1 | 15.1 | 2.14 | 2.86 | 6.28 | $k_{cat}$, $E_t$, $\alpha$ |

The fifth row is a complete, correct analysis for a rapid-equilibrium inhibitor; it fails here only because binding is slow. The last two rows show that recognising slow binding is not enough: the pre-incubation starting state must also be modelled.

**Robustness to modelling choice.** The instruction fixes one-step binding but does not say whether EI and ESI share a dissociation rate constant (the generator's choice), so the graded constants must not depend on it. A more general fit with independent $k_{off}$ for EI and ESI returns $K_m$ 20.11, $k_{cat}$ 12.01, $K_i$ 1.96, $\alpha$ 5.26, $E_t$ 8.01 and recovers $k_{off}^{EI}$ = 0.00209 and $k_{off}^{ESI}$ = 0.00199 s⁻¹ unprompted. It scores reward 1. Any kinetically correct slow-binding treatment that starts from the stated pre-incubation equilibrium therefore converges on the same answer.

**Frontier-model trials (previous revision, identical data and verifier).** In the revision without the slow-binding statement, both roster models scored 0 with valid rollouts. GPT-6 Sol (max) reported $k_{cat}$ 14.15, $E_t$ 7.12, $\alpha$ 2.67 after about 72 s. Claude Opus 5.5 (low) reported 14.5, 6.6 and 2.7 after about 450 s. Both corrected the calibration and labelled the mechanism mixed, but both fitted a rapid-equilibrium tight-binding model. Their values match the rapid-equilibrium row above, confirming that this is the failure mode. Review then judged rapid equilibrium a defensible reading of an instruction that was silent on binding kinetics. The slow-binding observation was therefore added: binding kinetics are now pinned, while building the model is left to the agent.

**Runs performed.** Oracle → reward 1; nop (no output) → reward 0. The oracle was also run with networking disabled (`unshare -n`, DNS resolution confirmed failing) using the exact pinned agent packages (Python 3.12, numpy 1.26.4, scipy 1.13.1, pandas 2.2.2); it completed without error in ≈65 s and produced its artifact. The verifier was run with pytest 8.4.1 / pytest-json-ctrf 0.3.5 on Python 3.11. Docker Hub was unreachable from the authoring workspace, so the Harbor `-a oracle` / `-a nop` runs must be repeated on a machine with registry access before submission.

**Data checksums (sha256).**
`progress_curves.csv` 16e45dd63cc9111c97d9507b715128f92a140eef8d4fce3878286088854bee6a
`product_calibration.csv` 66868636a149d0ff120e969fda4d261114038388b5caece069ebcaf41f20ec28
