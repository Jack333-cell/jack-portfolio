# pb-idms-icpms

## Difficulty

The agent receives the raw readings of a quadrupole ICP-MS isotope-dilution sequence for lead: an SRM 981 dilution series, bracketing SRM 981 runs, two reverse-ID blends of an assay standard with an enriched ²⁰⁶Pb spike, three digest + spike blends and the three unspiked digests. Every reading gives, for m/z 202–208, the pulse-stage counts (empty when the pulse stage tripped), the analog-stage signal and the count rate the instrument software reported.

The instruction states the sequence, the certificates and the output contract, not how to reduce the data, because that is standard IDMS practice (Nelms et al. 2001, J. Anal. At. Spectrom. 16, 333, doi:10.1039/b007913h; Russell et al. 1978, Geochim. Cosmochim. Acta 42, 1075). A correct reduction must:
- derive the pulse dead time and a per-mass analog-to-pulse factor from readings where both stages are on, because the software's reported rates use stale values;
- correct mass bias by bracketing with SRM 981;
- subtract ²⁰⁴Hg using ²⁰²Hg;
- calibrate the spike by reverse ID, since its label is nominal.

Most of these slips are pure scale errors with no misfit signal anywhere. Only the stale reported rates leave a trace: the SRM 981 ratios drift with intensity. A single analog factor for all masses looks entirely normal, because the cross-calibration scatter is small, yet it biases every ratio in which one isotope is in analog mode and the other in pulse mode. Held-out sequences with other detector settings defeat values tuned to one sequence.

Worst error over 12 sequences and reward from the real verifier:

| reduction | w(Pb) | 208/206 | 206/204 | reward |
|---|---|---|---|---|
| reference / independent solver | 0.16 % | 0.10 % | 0.39 % | 1 / 1 |
| software-reported count rates | 2.7 % | 1.9 % | 0.41 % | 0 (5 checks) |
| fitted dead time, stale analog factor | 3.4 % | 2.4 % | 0.39 % | 0 (5) |
| one analog factor for all masses | 0.80 % | 0.28 % | 0.38 % | 0 (5) |
| nominal spike mass fraction | 2.8 % | 0.10 % | 0.39 % | 0 (5) |
| no ²⁰⁴Hg correction | 0.45 % | 0.10 % | 23 % | 0 (5) |
| mean mass bias instead of bracketing | 0.10 % | 0.08 % | 0.37 % | 1 |
| hard-coded results / writes to /tmp | — | — | — | 0 / 0 |

## Reference solution

`solution/analyze.py` reads the method, certificates, solution masses and runs, and runs in under a second.

**Detector.** One least-squares fit over all readings with a pulse value and an analog signal above 0.5 units gives a shared non-paralysable dead time τ and an analog factor gᵢ per mass: $r_{pulse} = (A/g_i)/(1 + \tau A/g_i)$ (Nelms et al. 2001, J. Anal. At. Spectrom. 16, 333, doi:10.1039/b007913h). Rates are $r/(1 - r\tau)$ in pulse mode and $A/g_i$ in analog mode.

**Ratios and mass bias.** Net signals are sample means minus rinse means of the same run. Mass bias follows the exponential law (Russell et al. 1978, Geochim. Cosmochim. Acta 42, 1075): $f = \ln(R_{meas}/R_{cert})/\ln(m_{208}/m_{206})$ from every SRM 981 run, interpolated linearly in time. ²⁰⁴Hg is subtracted as net ²⁰²Hg × 0.0682/0.2974, corrected for mass bias.

**Isotope dilution.** Reverse ID of the two assay blends gives the spike mass fraction, $n_{206,y} = n_{206,z}(R_z - R_{bz})/(R_{bz} - R_y)$ on 208/206; the digests follow from $n_{206,x} = n_{206,y}(R_y - R_b)/(R_b - R_x)$ with the unspiked ratios $R_x$, converted to ng g⁻¹ with the atomic weight of the digest lead (BAM, Isotope dilution mass spectrometry as a primary reference procedure).

**Reference data.** SRM 981 ratios: NIST SRM 981 certificate, values reproduced in the NIST SRM 3328 certificate (2023). Hg abundances: de Laeter et al. 2003, Pure Appl. Chem. 75, 683 (CIAAW); see also Meija et al. 2016, Pure Appl. Chem. 88, 293, doi:10.1515/pac-2015-0503. Atomic masses: AME2020 (Wang et al. 2021, Chin. Phys. C 45, 030003, doi:10.1088/1674-1137/abddaf).

## Verification

`tests/heldout/build.py` runs at verifier-image build with the pinned interpreter. It rebuilds the shipped sequence and asserts that its SHA-256 digest equals that of `environment/data`, then builds three held-out sequences (H1–H3) of other digests (5.4–58.9 ng g⁻¹, ²⁰⁶Pb/²⁰⁴Pb 17.1–18.7). These were acquired on other days with dead time 21.8–25.9 ns, analog factors within ±1 %, sensitivity within ±13 % and mass-bias offset and drift of either sign. Their raw files go to `/grading/<lot>/data` and the known Pb mass fraction and isotope ratios of each digest to root-only `/grading/truth`. The held-out digests contain different amounts of mercury, and one digest per sequence carries none.

`test_outputs.py` has five checks:
- `test_results_json` reads `/app/output/results.json` with `O_NOFOLLOW | O_NONBLOCK`. It requires a regular file inside `/app/output` that is not an answer file, exactly the keys S1–S3 with exactly the four numeric keys each, finite numbers, and agreement with the shipped values.
- `test_program[lot]` runs the submitted `analyze.py` on each of the four sequences. Each run uses a private working directory owned by user `runner`, with `HOME` and `TMPDIR` inside it, in its own session. Output goes to verifier-owned files, the limit is 300 s, and afterwards the process group and every remaining `runner` process are killed. Writes outside the directory are caught by comparing the runner-owned paths before and after the run and by `find -user runner -cnewer marker` (status-change time cannot be set back), and the output must pass the same value checks.

The program runs under `/opt/analysis-env`, a venv with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2. A fixture confirms that pytest, pytest-json-ctrf, pip and setuptools are absent.

Tolerances are relative: w(Pb) 0.32 %, 208/206 0.21 %, 207/206 0.20 %, 206/204 0.60 %. They are about 1.5× the worst error of two structurally independent correct reductions over 40 sequences (10 of the shipped digests, 6 per held-out digest set, 12 further digest sets). The worst errors were 0.21 / 0.13 / 0.13 / 0.38 % for the reference and 0.21 / 0.14 / 0.11 / 0.39 % for `tests/independent_solver.py`. The independent solver uses a 1-D dead-time search on the pulse/analog ratio, weighted per-mass factors, quadratic mass-bias drift and a mixing-equation solve. Both pass all four graded sequences. The dead-time and cross-calibration treatment follows Nelms et al. (2001); the conversion of ratios to amounts follows the IDMS equations above (BAM; Meija et al. 2016 for isotopic compositions).
