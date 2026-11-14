# edxrf-trace-metals

## Difficulty

From one raw EDXRF sequence (29 Amptek MCA spectra: monitor ×3, three substrate blanks, 19 thin-film standards, four PM2.5 filters) the agent must report V, Co, As and Pb per filter and deliver a program that does the same on three unseen sequences. The instruction gives instrument facts, sample facts and the output contract only; detector response, pile-up, drift and use of the standards are standard practice (Jenkins, Gould and Gedcke 1995; Van Grieken and Markowicz 2002) and are not described.

The graded elements sit where EDXRF is hardest:

- **As.** As Kα lies 7 eV from Pb Lα, so As rests on As Kβ, which Br Kα overlaps. On dust filters the Fe+Fe sum peak at 12.80 keV carries 1–2× the counts of Pb Lβ.
- **Co.** Co Kα lies 130 eV from Fe Kβ at 300–3000× lower intensity, next to the Zn Kα escape peak and the tail and shelf of Fe.
- **V.** V Kα lies under Ti Kβ and Ba Lβ.

Unstated effects, each fatal alone (scored with the real verifier on all four graded sequences):

- **Non-Gaussian silicon-drift response.** The response has an exponential tail, a shelf and Si escape peaks, as in the Hypermet description (Phillips and Marlow 1976). Gaussian-only peaks fail V and Co on every sequence.
- **Count-rate-dependent resolution.** Filters run at 20–55 kcps and standards at 3–25 kcps. Peak widths fixed from the standards fail Co by +2.3 to +2.8 ng/cm² on dust filters.
- **Pile-up.** Pile-up is compound-Poisson, and each added photon shifts the sum by the calibration offset (Knoll 2010). Ignoring it gives Pb errors of +14 to +18 ng/cm² and As errors of −5 to −6 ng/cm². Modelling the sum peaks but not the 2–3 % loss of single-photon counts fails Pb by −1.6 to −2.4 %.
- **Live time.** Dead time on the filters is 15–23 %; using real time fails 7–10 checks per sequence.
- **Tube drift.** Tube output drifts by 2–4 % over the run. Ignoring the monitor fails V on oil-type filters.
- **Stale header calibration.** Using it instead of a per-spectrum gain and offset fails 10–15 checks per sequence.
- **Compound standards.** Using GaAs and CsBr as single-element templates, without separating Ga and Cs through the GaP and CsCl films, fails As and Pb on every sequence.

Tolerances are 1.5× the worst error of two structurally different correct solvers over 12 calibration sequences: V $ 0.55 + 0.008c $, Co $ 0.70 + 0.008c $, As $ 0.80 + 0.02c $ and Pb $ 1.5 + 0.008c $ ng/cm². All values are simulated; all constants are invented.

## Reference solution

`solution/analyze.py` is about 280 lines and takes about 20 s per sequence. It follows the standard least-squares route of AXIL and PyMca (Van Espen, Nullens and Adams 1977; Solé et al. 2007) and the filter workflow of US EPA Compendium Method IO-3.3 (US EPA 1999).

1. Each blank is calibrated on its Rh Rayleigh and instrument Fe/Cu lines; line energies follow the Elam, Ravel and Sieber (2002) database.
2. Every standard is fitted with a per-element response: a Gaussian with $ \sigma^2 = \sigma_n^2 + 0.421\,E $ (eV, Si Fano factor), an exponential tail, a shelf, and Si Kα/Kβ escape peaks, the Hypermet-type form (Phillips and Marlow 1976). Each spectrum gets a free gain, offset and noise width. The background is the raw substrate blank times a quadratic in energy, with the blank's variance carried in the weights.
3. Pile-up is removed exactly before every fit, by solving $ \hat S = S\,e^{\lambda(S\phi - 1)} $ in Fourier space. Here $ \lambda = R\tau $, $ \phi $ is the per-photon offset phase, and one $ \tau $ is shared by all spectra and refined on the high-rate standards. Pulses arrive as a Poisson process, so pile-up order is Poisson-distributed (Knoll 2010).
4. Single-photon counts are normalised by $ t_\text{live}\,e^{-\lambda}/(1+\lambda) $ and by the tube current, and corrected for drift interpolated linearly between monitor measurements.
5. Line patterns and sensitivities come from the thin-film standards (Jenkins, Gould and Gedcke 1995), with Ga taken from GaP and Cs from CsCl.
6. Each filter is then fitted with all 17 elements.

On the shipped sequence and the three held-out sequences the reference passes all checks. Its 12-sequence worst errors are V 0.39, Co 0.50, As 0.69 and Pb 1.97 ng/cm².

## Verification

The verifier image (`tests/Dockerfile`) has two interpreters:

- **System Python** holds only pytest 8.4.1 and pytest-json-ctrf 0.3.5.
- **`/opt/analysis-env`** holds numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2 with their own dependencies. pip and setuptools are removed from it.

`/tests` is root-only. `tests/case_shipped.json` and `tests/case_H1.json`–`case_H3.json` pack the four sequences (shipped byte-identical to `environment/data`) and are unpacked before each run, and `tests/expected.json` holds their true values and the tolerances. The held-out sequences use other seeds, sample IDs, compositions, start times and drifts. H2 and H3 each contain a filter with no As.

There are five tests.

1. **`test_results_json`** reads `/app/output/results.json` with `O_NOFOLLOW | O_NONBLOCK`. It requires a regular file whose real path lies in `/app/output` and that is not the answer key, then checks the exact key structure, finite values and every tolerance.
2. **The program tests**, four of them (shipped, H1, H2, H3), work as follows:
   - **Interpreter check.** They copy `analyze.py` to a verifier-owned path. They then check that the analysis interpreter offers exactly the four stated packages and none of pytest, pytest-json-ctrf, pip or setuptools.
   - **Isolated run.** Each sequence is copied to a fresh readable directory. The program is run as user `runner` in its own session, with cwd, `HOME` and `TMPDIR` set to a private empty directory, and with stdout/stderr going to verifier-owned files. Each run has a 900 s limit.
   - **Clean-up.** Afterwards the process group is killed, and every remaining `runner` process is SIGKILLed by a `/proc` scan.
   - **Write restriction.** `find -user runner -newer marker` over `/`, `/tmp`, `/var/tmp`, `/dev/shm` and `/run` must report nothing outside the working directory.
   - **Scoring.** The output file is read with the same symlink and regular-file checks and scored with the same tolerances.

The task's own `[verifier]` network mode is `no-network`.

The graded sequences mirror the quality-control design of US EPA IO-3.3 (US EPA 1999): thin-film calibration standards, lot blanks, and a monitor film re-measured during the run to track drift. The As-absent filters test that a correct method reports values near zero rather than spurious As from Pb Lα or the Fe+Fe sum peak.

Results with this harness, run locally in an equivalent root container:

- **Oracle and independent solver.** `solve.sh` scores reward 1, with all five tests in about 1.6 min. `tests/independent_solver.py` also scores reward 1, with all five tests in about 6 min. The independent solver is a structurally different correct method: one global detector model whose width, tail, shelf and escape terms are smooth functions of energy, fitted jointly to all standards. Pile-up is a linear self-convolution column of the de-piled spectrum, and drift is a straight-line fit to the monitor. Its 12-sequence worst errors are V 0.56, Co 0.44, As 0.79 and Pb 2.08 ng/cm².
- **Harness rejections.** Each of the following scores 0:
  - a program that copies the shipped `results.json` (fails H1–H3);
  - a program writing `/tmp/leak.txt`;
  - a symlinked `results.json`;
  - a FIFO `results.json`.
- **Shortcuts.** Every shortcut in the Difficulty section fails at least one check on every graded sequence. The pile-up-loss shortcut scores 0 through the full harness.

Tolerance rationale: every graded number allows the absolute-plus-relative error that covers 1.5× the worst error of the two correct solvers over 96 filter results. The absolute term reflects Poisson counting statistics under overlapping lines and continuum (Knoll 2010; Van Grieken and Markowicz 2002), which set the detection limit of a trace line beside a strong one. The relative term reflects sensitivity and drift calibration (Jenkins, Gould and Gedcke 1995).

`tests/generate_data.py` (with `tests/xrfsim.py`) regenerates all four cases. Neither is run by the verifier.
