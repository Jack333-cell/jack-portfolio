# tga-char-lifetime

## Difficulty

From raw thermogravimetry (TGA) exports of one lot of an organic material in nitrogen, the agent predicts the mass during a long hold at 250 °C (time to 95 %, mass after 24 h, limiting residue) and the residue after a 50 K/min ramp, and delivers `analyze.py`, graded on three further lots. The data are five ramps (1–20 K/min to 650 °C), two isothermal runs (dried at 110 °C, heated at 20 K/min to 275 or 295 °C, held), a blank for every programme and Curie-point runs of three magnetic alloys at every rate. Thermal-analysis laboratories make such lifetime and char-yield predictions for polymers, biomass and insulation materials, following ICTAC recommendations [1–3]. The data are built from a stated physical description of material and instrument (`tests/generate_data.py`), so the true values follow exactly from each lot's defining constants.

What makes it hard:

- **The mechanism has to be found.** The instruction states the class (at most three first-order Arrhenius reactions between solid species, char stable to 650 °C) but not the network. The material follows the Broido–Shafizadeh scheme [4]: an initiation step without mass change, then competing volatile- and char-forming steps. Two signatures show it: the residue rises as the heating rate falls (shipped lot 6.5 % at 1 K/min, 4.3 % at 20 K/min), and the isothermal curves start with an induction period. Isoconversional analysis [5], independent pseudo-components and competing steps without initiation cannot represent both; whether initiation is needed is debated [6, 7]. At 250 °C, 25 K below the lowest isotherm, char formation (lower activation energy) wins, so the 250 °C residue is 1.4–2.3 times the 1 K/min residue. A wrong model moves the predictions by 10–60 %.
- **Sample temperature.** The thermocouple is not in the sample; the lag reaches 7–10 K at 20 K/min and varies with temperature. Unrecognised lag biases kinetics and drives the scatter between laboratories [8–10]. Ignoring it shifts `t95_250C_h` by −10 to −19 % and the limiting residue by +11 to +23 %.
- **Buoyancy.** 0.07–0.09 mg at 650 °C, up to 40 % of a 5 mg sample's residue.
- **Isothermal heat-up.** Part of the induction period is used up during the approach to each hold; starting the clock at the plateau fails all three further lots.
- **Global fit.** All seven runs must be fitted together along their real sample-temperature histories; each mistake above still leaves smooth, plausible single-run fits.

| | Reference |
|---|---|
| 1 | Vyazovkin et al., ICTAC kinetics recommendations, *Thermochim. Acta* 520 (2011) 1–19, doi:10.1016/j.tca.2011.03.034 |
| 2 | Vyazovkin et al., ICTAC data collection, *Thermochim. Acta* 590 (2014) 1–23, doi:10.1016/j.tca.2014.05.036 |
| 3 | Vyazovkin et al., ICTAC multi-step kinetics, *Thermochim. Acta* 689 (2020) 178597, doi:10.1016/j.tca.2020.178597 |
| 4 | Bradbury, Sakai & Shafizadeh, *J. Appl. Polym. Sci.* 23 (1979) 3271–3280, doi:10.1002/app.1979.070231112 |
| 5 | Friedman, *J. Polym. Sci. C* 6 (1964) 183–195, doi:10.1002/polc.5070060121 |
| 6 | Várhegyi, Jakab & Antal, *Energy Fuels* 8 (1994) 1345–1352, doi:10.1021/ef00048a025 |
| 7 | Antal & Várhegyi, *Ind. Eng. Chem. Res.* 34 (1995) 703–717 |
| 8 | Narayan & Antal, *Ind. Eng. Chem. Res.* 35 (1996) 1711–1721, doi:10.1021/ie950368i |
| 9 | Antal, Várhegyi & Jakab, *Ind. Eng. Chem. Res.* 37 (1998) 1267–1275, doi:10.1021/ie970144v |
| 10 | Grønli, Antal & Várhegyi, *Ind. Eng. Chem. Res.* 38 (1999) 2238–2244, doi:10.1021/ie980601n |
| 11 | Burnham & Dinh, *J. Therm. Anal. Calorim.* 89 (2007) 479–490, doi:10.1007/s10973-006-8486-1 |
| 12 | ASTM E1582, temperature calibration of thermogravimetric analyzers (magnetic transition standards) |

## Reference solution

`solution/analyze.py` (numpy/scipy, about 9 s per lot):

1. **Temperature** [2, 12]. A logistic-step fit of each Curie run gives the thermocouple temperature at each alloy's midpoint (3 alloys × 5 rates). The lag is fitted as `a + b·x + β(c + d·x)`, `x = (T − 300)/300`, read as a first-order sample response (time constant `c + d·x`, offset `−(a + b·x)`) and integrated along every measured thermocouple trace, including the approach to the holds [6].
2. **Mass.** The blank with the same programme is subtracted. The dry mass is the mean at 175–190 °C on ramps and over the last 5 min of the 110 °C hold on isothermal runs.
3. **Kinetics** [1, 3, 4]. All seven runs are fitted together from the dry point: native → active (kᵢ), active → volatiles (k_v), active → ν char + gas (k_c), each first order and Arrhenius (ln k at 573.15 K plus E), integrated exactly per constant-temperature step (≤0.5 K or 1 min). Ash is fixed from `lot_info.txt`. Least squares from six starts, 300 points per run. Combining isothermal and ramp data gives the most reliable extrapolation [11].
4. **Predictions.** The model is integrated at exactly 250 °C (t95, 24 h mass); the limiting residue is ash + (1 − ash)·ν·k_c/(k_c + k_v) at 250 °C; the 50 K/min ramp is integrated to 600 °C.

ν and k_c trade off and are not separately determined, but the four predictions are (multistart study below). `solution/solve.sh` copies the program to `/app/output/analyze.py` and runs it on `/app/data`.

## Verification

`tests/test_outputs.py` reads `/app/output/results.json` only as a regular file inside `/app/output`, never through a symbolic link or as an answer file. It then runs `/app/output/analyze.py` on lots H1–H3, which `tests/heldout/build.py` builds into `/grading` with the verifier image (true values readable by root only). The program runs as user `runner` in a fresh private directory, with only the four stated packages, a 900 s limit and its own session; afterwards every `runner` process is killed. There are 21 tests: interpreter (1), structure (4), predictions (16).

| lot | t95 (h) | 24 h mass (%) | limit residue (%) | 50 K/min residue (%) |
|---|---|---|---|---|
| shipped | 10.59 | 81.13 | 13.42 | 3.79 |
| H1 | 5.41 | 58.93 | 22.82 | 4.45 |
| H2 | 15.02 | 89.22 | 32.73 | 8.78 |
| H3 | 9.14 | 77.82 | 28.78 | 13.64 |

The lots differ in kinetics, ash, moisture, lag and buoyancy, so hard-coded shipped answers fail 12 of 21 tests.

**Tolerances.** The reference and `tests/independent_solver.py` were run on 56 lots: 8 noise realisations of each graded lot and 24 lots with all constants drawn over the stated ranges. Each tolerance is about 2.2–2.4 times the worst of these 112 correct analyses. The residues get wider tolerances because they are small numbers set by a few micrograms of offset and buoyancy.

| quantity | tolerance | worst reference | worst independent | sd (both) |
|---|---|---|---|---|
| t95_250C_h | 3 % | 1.27 % | 1.25 % | 0.4 % |
| mass_24h_250C_percent | 2.5 % | 1.04 % | 0.82 % | 0.2 % |
| residue_limit_250C_percent | 8 % | 3.48 % | 2.97 % | 1.3 % |
| residue_50Kmin_percent | 6 % | 2.67 % | 2.59 % | 0.9 % |

**Independent solver.** It shares no code with the reference: its own pandas reader; Curie midpoints from Gaussian fits to dm/dT; per-alloy lag lines interpolated in temperature and applied statically at the measured heating rate; blanks fitted as buoyancy plus drift; dry mass by local regression; an implicit trapezoidal integrator over all runs at once; ln A at 550 K; starts from a scan of the activation energies. It passes all 21 tests.

**Identifiability** [1]. Of 16 random starts on the shipped lot, 12 reach the same minimum (rms 3.9 × 10⁻⁴ of dry mass, the noise level) with identical predictions; 4 stop at a local minimum with 8 times the rms. The other three-step networks allowed by the instruction were fitted from 10 random starts on each graded lot (`tests/controls.py`). Only a network that contains the true one fits to the noise level, and it reproduces all four predictions within 1 %; every network that changes the predictions leaves 3–29 times the rms on the same lot. So the stated class, together with the data, fixes the infinite-time residue. A fit with 0.14 percentage points rms is thus 3.5 times the noise level and rejected.

| network (three first-order steps) | fit rms (10⁻³) | worst errors (t95 / 24 h / limit / 50 K/min) | reward |
|---|---|---|---|
| reference: S → A; A → gas; A → ν char + gas | 0.24–0.56 | 0.5 / 0.2 / 0.9 / 0.7 % | 1 |
| S → ν₁ I + gas; I → gas; I → ν₂ char + gas (contains the reference) | 0.24–0.56 | −0.7 / −0.2 / −0.9 / −0.7 % | 1 |
| S → A competes with S → ν char + gas; A → gas | 1.5–3.0 | −3.4 / +3.3 / +7.4 / +1.5 % | 0 |
| S → gas competes with S → A; A → ν char + gas | 4.9–7.0 | −13 / −5.2 / −50 / −7.3 % | 0 |
| competing steps without initiation (two steps) | 21–24 | t95 −47 to −62 % | 0 |
| three independent pseudo-components | 23–25 | limit −40 to −68 % | 0 |

**Controls** (`tests/controls.py VARIANT` on the four graded lots; rms in 10⁻³ of dry mass). The worst correct analysis reaches 0.45 of a tolerance.

| variant | fit rms | reward | worst error / tolerance | failing values |
|---|---|---|---|---|
| static lag (no lag dynamics) | 0.3–0.6 | 1 | 0.2 | none (acceptable alternative) |
| no lag correction [8] | 4.4–5.6 | 0 | 6.2 | 8: t95 −19 to +4 %, limit +11 to +23 % |
| no blank subtraction | 1.8–2.5 | 0 | 7.1 | 6: 50 K/min residue +11 to +43 % |
| isothermal heat-up ignored [6] | 0.5–1.2 | 0 | 4.7 | 3: H1 limit −13 %, H2 t95 +14 %, H3 t95 +3.4 % |
| ramps only [11] | 0.3–0.7 | 0 | 1.4 | 2: shipped t95 −4 %, limit −11 % |
| competing steps, no initiation | 21–24 | 0 | 20.8 | 15: t95 −47 to −62 % |
| competing steps, autocatalytic factor (outside the stated class) | 9–11 | 0 | 15.9 | 9: t95 −33 to −48 %, limit +14 to +24 % |
| three independent pseudo-components | 23–25 | 0 | 20.4 | 16: limit −40 to −68 % |
| single autocatalytic reaction (Šesták–Berggren form; outside the class) | 11–28 | 0 | 19.8 | 15: limit −31 to −57 % |
| Friedman isoconversional [5] | — | 0 | 13.2 | 16: t95 −35 to −40 %, limit −31 to −57 % |

**Defensible alternatives and numerics.** These choices all pass on the four graded lots:

| variant | worst error (t95 / 24 h / limit / 50 K/min) | reward |
|---|---|---|
| integration steps halved (0.25 K, 0.5 min) | +0.5 / −0.2 / −0.9 / −0.7 % | 1 |
| 150 fitted points per run | +0.5 / −0.2 / −0.9 / −0.7 % | 1 |
| 600 fitted points per run | +0.5 / −0.2 / −0.9 / −0.7 % | 1 |
| dry mass at 160–180 °C / last 15 min of the hold | +0.5 / −0.2 / −0.9 / −0.7 % | 1 |
| blank subtracted unsmoothed | +0.5 / −0.2 / −0.9 / −0.7 % | 1 |

The identical rows reflect one noisy replicate, not the choice. Halving the integration steps moves the reference predictions by at most 0.1 %; a 4–5 times finer step in the true-value calculation moves the true values by under 0.0001 %.

**Frontier agents.** On the previous instruction version (class not stated), GPT-6 Sol (max) and Claude Opus 5.5 (low) both scored 0. GPT-6 Sol fitted two Avrami-type populations with an empirical temperature-dependent char yield (outside the class now stated) and missed the shipped limiting residue by +88 %. Opus 5.5 used an initiation-plus-competition scheme with an extra yield parameter, different dry-mass choices and bound-pinned yields; its fits kept systematic residuals, and it missed t95 by up to 9 % and the limit by up to 12 %. Both failures are scientific, not contract or environment problems.

**Runtime and determinism.** With the pinned interpreter on one thread, the reference takes about 9 s per lot and the independent solver 14–20 s (limit 900 s). Repeated runs give byte-identical output and the same 21/21 verdict; the verifier uses no random numbers. The oracle, independent solver, nop, hard-coded answers and four controls were also scored by the verifier itself, with the outcomes above. `tests/generate_data.py`, `tests/independent_solver.py` and `tests/controls.py` are not run by the verifier.
