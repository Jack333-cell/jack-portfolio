# auc-reacting-boundary

A sedimentation-velocity analytical ultracentrifugation (AUC) analysis task for a reversibly self-associating protein, using raw-format interference scans computationally reconstructed from a literature-informed model. The agent must find the stoichiometry, the equilibrium and dissociation rate constants, the s₂₀,w values of monomer and oligomer, the non-participating material, and each cell's loading and meniscus.

## Difficulty

The model follows the sedimentation-velocity AUC literature: Lamm-equation transport (Lamm, 1929; Claverie, Dreux & Cohen, 1975) and reaction boundaries whose apparent c(s) peaks do not give the stoichiometry (Gilbert, 1955, 1959; [Gilbert–Jenkins c(s)](https://sedfitsedphat.github.io/images/GilbertJenkins_cofs.pdf); [Dam & Schuck, 2005](https://pmc.ncbi.nlm.nih.gov/articles/PMC1366564)). The 480 raw-format Rayleigh interference scans (3 cells × 160 scans × 1381 radii) are computational reconstructions from that model, not instrument exports. The instruction gives only conventions, acquisition facts and the non-ideality law; the agent must supply what an AUC analyst does by default:

- a Lamm equation in sector geometry with a coupled reaction term and fitted meniscus (Schuck, 1998, *Biophys. J.* 75:1503; [Schuck, 2003](https://sedfitsedphat.github.io/images/ProteinSelfAssociation_AnalBiochem.pdf));
- time- and radial-invariant interference offsets ([Schuck & Demeler, 1999](https://pmc.ncbi.nlm.nih.gov/articles/PMC1300201));
- ω²t rather than elapsed time (190 s ramp) and the s₂₀,w correction for a glycerol buffer (factor 1.26);
- hydrodynamic non-ideality s = s⁰/(1 + k_s c) with an unstated k_s = 0.008 ml/mg, typical for a globular protein (Rowe, 1977, *Biopolymers* 16:2595; [Chaturvedi et al., 2018](https://www.nature.com/articles/s41467-018-06902-x)); k_s correlates with s⁰, K_d and k_off.

The data also contain 8 integer fringe jumps, one glitched scan per cell and a buffer mismatch with two components: a small solute (0.11 S) and detergent micelles (1.6 S in buffer, close to the monomer's 2.17 S), each with a different sign and size per cell. The instruction says that several components differ and redistribute at their own rates, but not how many, what they are or how they behave.

c(s) shows the classic reaction-boundary pattern: monomer at 2.35–2.47 S (−10 to −14 %), spurious 3.3–4.5 S peaks, and an oligomer peak at 5.22–5.77 S below the true 5.79 S, so it gives no clear stoichiometry.

The reference model is a monomer ⇌ tetramer equilibrium (K_d 3 µM) with finite kinetics (k_off 2×10⁻³ s⁻¹) plus 2.5 % of a non-participating 10-mer at 8.14 S (f/f₀ 1.9), which sediments only 1.4× faster than the tetramer and leaves no clear early-scan signature. Only a global fit with kinetics, non-ideality, the aggregate and the buffer signal across all three cells is unbiased (Schuck, 1998, 2003; Dam & Schuck, 2005; finite exchange: Stafford & Sherwood, 2004, *Biophys. Chem.* 108:231; Correia & Stafford, 2009, *Methods Enzymol.* 455). Shortcuts fit almost as well but give biased answers:

| shortcut | χ² (reference 3.040) | biases |
|---|---|---|
| one buffer component (everything else correct) | 3.670 | s₁ −3.5 %, s_olig +0.35 %, K_d +6.0 %, k_off ×0.50, meniscus 34 µm |
| no k_s | 3.091 | s₁ +10 %, s_olig −1.1 %, K_d −5.5 %, k_off ×2.2, loading −4.4 % |
| instantaneous equilibrium | 3.051 | s₁ +2.9 %, s_olig −0.21 %, K_d −4.0 %, k_off undetermined, meniscus 12 µm |

A single buffer component, the natural reading of a buffer mismatch, raises the residual RMS only about 10 % above the noise, yet moves K_d by 6 % and k_off by a factor of 2; a second component near the monomer's s is found only by testing for it. Leaving out k_s raises the RMS by about 1 %. A global fit started the usual way (aggregate near the oligomer, fast exchange) falls into a local minimum where a trimer beats the true tetramer (χ² 3.68 vs 3.75 on an exploration dataset); only re-testing n after the aggregate is modelled correctly reaches n = 4 (χ² 1.00; n = 3 5.44, n = 5 3.85).

## Reference solution

The fitting strategy follows direct Lamm-equation modelling of reacting systems (Schuck, 1998, 2003; Demeler & Saber, 1998; Cao & Demeler, 2005, 2008); c(s) is as in [Schuck (2000)](https://sedfitsedphat.github.io/images/BJ_SizeDistributionAnalysis.pdf).

`solution/solve.py`:

1. Reads all scans, removes integer fringe jumps and drops glitched scans (windowed roughness).
2. Runs global fits of all three cells with a finite-volume Crank–Nicolson Lamm solver (`lamm.py`) with Strang-split implicit kinetics and concentration-dependent s at every cell face. All cells and species are stacked in one tridiagonal solve, about 1.3 s per evaluation. The rotor ramp is reconstructed from the ω²t headers.
   - Interference offsets are removed by double-centring each cell's residual matrix.
   - The two buffer-component amplitudes are solved linearly per cell.
   - s, K_d, k_off, k_s, the aggregate s, D and weight fraction, the s and D of both buffer components, the loadings and the menisci are nonlinear. A quick profile over aggregate s values picks the aggregate's starting point.
3. Chooses the model by BIC: n = 2, 3, 4, 5 with the aggregate, k_s and two buffer components, then the best n without each of these (χ² 13.5 / 10.3 / **3.040** / 4.90; no aggregate 6.57; no k_s 3.091; one buffer component 3.670). It recovers k_s = 0.00804 ml/mg and the second component at 1.60 S.
4. Converts to infinite-dilution s₂₀,w.

It runs in about 65 minutes on 2 cores and passes 15/15 tests.

## Verification

`tests/test_outputs.py` compares `/app/output/results.json` with `tests/expected.json`. It reads the submission only if it is a regular file reached without symbolic links and outside the verifier's directory (a link to `expected.json`, a linked parent directory and a FIFO are all rejected). There is 1 structural test and 14 value tests, and all must pass.

| quantity | validation tolerance | worst calibration error |
|---|---|---|
| n, aggregate present | exact | — |
| s₂₀,w monomer | 1.5 % | 1.01 % |
| s₂₀,w tetramer | 0.15 % | 0.09 % |
| K_d | 1.3 % | 0.84 % |
| k_off | factor 1.25 | 0.864–1.060 |
| aggregate s₂₀,w | 0.5 % | 0.32 % |
| aggregate weight fraction | ±0.0012 | 0.0008 |
| loading per cell | 0.8 % | 0.52 % |
| meniscus per cell | 0.0005 cm | 1.8 µm |

The ω²t-transform route is the standard SEDFIT/SEDPHAT convention (Zhao et al., 2013; Schuck et al., 2015; timing and radius accuracy: Ghirlando et al., 2013, *Anal. Biochem.* 440:81; Zhao et al., 2015, *PLoS One* 10:e0126420). It treats the run as being at constant speed from an effective start time, which also slightly distorts the kinetics during the ramp. Each tolerance is about 1.5× the worst error seen over 10 independent noise realisations, each fitted by the reference pipeline and by the ω²t-transform route (20 fits), and by the independent solver below on the shipped data (the aggregate tolerances are set by the independent solver). All 20 calibration fits score 15/15 and recover k_s within 0.0077–0.0085 ml/mg. The second buffer component costs precision in K_d and k_off (the reference route averages K_d +0.59 %, k_off ×0.92), which sets those two tolerances. The tolerances are acceptance limits for the fitted quantities, derived from these computational validation runs; they are not claims about experimental uncertainty.

Independent check: `tests/independent_solver.py` is structurally different from the reference:

- method of lines on a stretched grid with a stiff BDF integrator;
- reaction fully coupled to transport;
- the ω²t time transform;
- its own jump and glitch detection;
- alternating least-squares offsets;
- non-ideality in the face fluxes of the right-hand side;
- its own starting values for both buffer components.

Scored by the verifier, it gets reward 1 (15/15) on the packaged dataset (k_s 0.00798 ml/mg, second component 1.61 S). Its simulator agrees with the reference simulator to 0.002 fringes. The reference fit and the ω²t-transform route remain inside the stated acceptance limits across the validation runs.

Shortcut runs scored by the real verifier on the shipped data:

| run | reward | failed tests |
|---|---|---|
| reference model | 1 | — |
| one buffer component | 0 | s₁, s_olig, K_d, k_off, fraction, loading 1–2, meniscus 1–2 |
| same, with the ω²t time transform | 0 | s₁, s_olig, K_d, k_off, fraction, loading 1–2, meniscus 1–2 |
| no k_s | 0 | s₁, s_olig, K_d, k_off, loading 1–2 |
| instantaneous equilibrium | 0 | s₁, s_olig, K_d, k_off, loading 1–2, meniscus 1 |

## Files

Literature basis of the model and analysis: Lamm (1929); Gilbert (1955, 1959); Claverie, Dreux & Cohen (1975); Schuck (1998, 2000, 2003); Schuck & Demeler (1999); Demeler & Saber (1998); Dam & Schuck (2005); Cao & Demeler (2005, 2008); Stafford & Sherwood (2004); Correia & Stafford (2009); Rowe (1977); Ghirlando et al. (2013); Zhao et al. (2013, 2015); Chaturvedi et al. (2018); and Schuck, Zhao, Brautigam & Ghirlando (2015) / Schuck & Zhao (2017).

The model and parameters behind `environment/data/` are informed by this literature. The scan files are computational reconstructions from that model, not instrument exports. `tests/generate_data.py` reproduces the scan generation and reference metadata; it is not run by the verifier.

```text
task.toml                 schema 1.4 (agent 18000 s, verifier 600 s)
instruction.md            conventions, acquisition facts, output contract
environment/Dockerfile    python:3.11-slim + numpy/scipy/pandas/matplotlib (pinned)
environment/data/         480 raw-format .IP interference scans; computational reconstructions from literature-informed model parameters
solution/solve.sh         → solve.py (reffit.py, fitlib.py, lamm.py)
tests/Dockerfile          verifier image (pytest 8.4.1 + pytest-json-ctrf 0.3.5)
tests/test.sh             runs pytest, writes 1/0 to /logs/verifier/reward.txt
tests/test_outputs.py     verifier (15 tests)
tests/expected.json       hidden reference values
tests/generate_data.py    computational scan generator (literature-informed parameters); not run by the verifier
tests/independent_solver.py  fairness check; not run by the verifier
```
