## Difficulty

The agent determines Mn-54, Co-60, Cs-134 and Cs-137 in liquid effluent from raw HPGe spectra (ORTEC `.Spe`) of a 1 L Marinelli beaker on the endcap, for the shipped measurement and, through its program, three held-out ones. The physics is standard gamma spectrometry (Debertin & Helmer, 1988; Gilmore, 2008; ISO 10703). The spectra are synthetic (`tests/generate_data.py`). The instruction states the geometry and summing model and gives decay schemes and peak-to-total ratios; standard practice is left to the agent:

- re-calibrating every spectrum (headers up to 1.5 keV off);
- Hypermet peaks with 5–13 % low-energy tails and a step (Phillips & Marlow, 1976), Compton continua, 511 keV beside Sr-85 514 keV;
- live time (5 % dead time in the calibration), decay before, during and after counting;
- an efficiency curve whose Co-60 and Y-88 points are reduced by summing;
- summing corrections from the decay schemes with full-energy and total efficiencies (Semkow et al., 1990): summing-out (Co-60 −8 %, Cs-134 604.7 keV −9.5 %) and summing-in, including the Cs-134 sum peak 569.3 + 604.7 = 1174.05 keV beside Co-60 1173.2 keV (24 % of that peak);
- Co-60 and Cs-137 in the shield, visible only in the background (≈10 % of the Co-60 signal).

Each slip leaves a clean fit but moves the graded activities (6 noise realisations):

| slip | Mn-54 | Co-60 | Cs-134 | Cs-137 |
|---|---|---|---|---|
| no summing correction | +6.3 % | +8.1 % | −6.9 % | +3.1 % |
| summing in the sample only | +6.2 % | +8.0 % | +3.1 % | +3.1 % |
| ε_p instead of ε_t | +5.6 % | +0.1 % | −4.6 % | +2.8 % |
| real instead of live time | +6.7 % | +5.9 % | +5.7 % | +6.2 % |
| sum peaks ignored | 0 | +8 to +14 % | 0 | 0 |
| shield not subtracted | 0 | +9.5 %, false Co-60 in H1 | 0 | +0.2 % |

The reference scatters by about 0.4 % on Cs-134 and Cs-137.

## Reference solution

`solution/analyze.py` (single file, numpy/scipy only, about 5 s per measurement):

1. Reads the spectra and re-fits the quadratic energy calibration of each from known lines (Hypermet centroid fits; peak shape as in the HYPERMET code, Phillips & Marlow 1976, [RSICC abstract](https://rsicc-docs.ornl.gov/abstract/H/HYPERMET%20A.1.html)).
2. Fits the Hypermet shape jointly over nine isolated calibration lines (FWHM² quadratic in E, tail fraction linear in ln E, tail length linear in E, one step ratio).
3. Enumerates every decay path of each scheme and, per photon, full absorption (ε_p), partial deposit (ε_t − ε_p) or escape (1 − ε_t), with ε_t = ε_p / (peak-to-total). This gives apparent peak probabilities for every line and sum energy (decay-path treatment of summing-out and summing-in: Semkow et al. 1990, [listing](https://data.zhenzhi.com/details/1/1007220807); see also [*Coincidence summing in gamma and X-ray spectrometry*, 1993](https://doi.org/10.1016/0168-9002(93)90394-W)). Decay schemes in `nuclear_data.json` follow DDEP/LNHB recommended data ([IAEA/DDEP decay data tables](https://www-nds.iaea.org/act_ddl/data/Bi-214_com.pdf)) and NNDC ENSDF.
4. Builds the efficiency curve: certificate activities decayed to the count and averaged over it, live time, divided by the summing factor; ln ε quartic in ln E over 122–1836 keV, iterated with the summing factors.
5. Fits each region as a multiplet with all lines and sum peaks; Cs-134 contributions under the Co-60 lines are fixed from the Cs-134 activity; shield peaks are subtracted using the background spectrum scaled by live time.
6. Converts to Bq/L at the sampling time, combines lines by inverse-variance weights, and reports Co-60 present above 3 standard uncertainties.

`solution/solve.sh` copies it to `/app/output/analyze.py` and runs it on `/app/data`.

## Verification

`tests/test_outputs.py` reads `/app/output/results.json` symlink-safely (regular file, no symbolic links, inside `/app/output`, not an answer file), then runs `/app/output/analyze.py` on the held-out measurements H1 (Co-60 absent, Cs-134 72 Bq/L), H2 (Co-60 2.4, Cs-134 6.5) and H3 (Co-60 0.62, Cs-134 38). These are built into `/grading` when the verifier image is built (`tests/heldout/build.py`), with expected values readable by root only. The program runs as user `runner` with the four stated packages only (`/opt/analysis-env`), in its own session, with output to verifier-owned files; afterwards the process group and every remaining `runner` process are killed. 24 tests: interpreter check, structure (4), Co-60 presence (4) and activities (15).

Tolerances are about 1.5× the worst error of the reference and of a structurally independent solver over 32 noise realisations (8 per composition: shipped, H1, H2, H3). They are acceptance limits from this computational validation, not experimental uncertainties; for the size of uncertainties in calculated summing corrections see [arXiv:1909.08051](https://arxiv.org/pdf/1909.08051).

| quantity | tolerance | worst reference | worst independent |
|---|---|---|---|
| Co-60 presence | exact | 0 errors | 0 errors |
| Mn-54 | 5.5 % | 2.45 % | 3.74 % |
| Co-60 | 12 % | 6.4 % | 8.0 % |
| Cs-134 | 2.2 % | 1.42 % | 0.76 % |
| Cs-137 | 2.6 % | 1.61 % | 1.76 % |

`tests/independent_solver.py` uses its own parser, Gaussian-centroid recalibration, per-line shape fits, Poisson maximum-likelihood peak fits, Monte Carlo summing (2×10⁷ decays per nuclide, an independent route to the same Semkow-type correction), linear peak-to-total interpolation and a cubic efficiency curve. Scored by the verifier (emulated), it gets 24/24, as does the reference. Shortcut programs scored the same way all get reward 0: no summing correction (11 failed tests), summing not applied to the calibration (11), ε_p for ε_t (10), real time (11), sum peaks ignored (Co-60 on shipped and H3), shield not subtracted (false Co-60 in H1, H3 Co-60), hard-coded shipped answers (12).
