# qnmr-purity-assay

## Difficulty

The agent gets raw Bruker data of a ¹H qNMR purity assay (400 MHz, DMSO-d₆): three weighed preparations of a paracetamol lot with maleic acid as internal standard, plus an inversion-recovery series. It must report the mass fractions of paracetamol, impurities J (4'-chloroacetanilide) and K (4-aminophenol) and acetic acid, and deliver `analyze.py`, which is graded on three further lots. Processing practice is left to the analyst.

Several standard-practice steps are each fatal when skipped, and none of them shows up as a misfit:

- **Incomplete relaxation.** Maleic acid T₁ (2.7–3.4 s) is within the [BIPM ISRD-01](https://www.bipm.org/organic-analysis/qnmr) range for DMSO-d₆, but TR = D1 + AQ (11–24 s) is below its recommended 10–15 × T₁, so a measured-T₁ correction is required. Without the correction 1 − exp(−TR/T₁), purity comes out 1.08 pp high on the shipped lot and 1.57 pp high on one held-out lot. T₁ has to come from the inversion-recovery series, and integrating those spectra without a local baseline moves purity by −0.07 pp, outside tolerance on the shipped lot.
- **Line-shape tails** ([Morris, reference deconvolution](https://nmr.chemistry.manchester.ac.uk/?q=node/219)). Every line has a common shim foot (2–3.5 % of the area, 7–13 Hz wide, shifted by a few Hz). Fixed integration windows truncate tails differently for each signal (−0.43 to −0.50 pp purity). The weak acetic acid and J methyls sit 26–30 Hz from the paracetamol methyl, which is 300–2000 times stronger, so their values depend on modelling that methyl's tail shape correctly.
- **¹³C satellites**, a known integral interference ([Bahadoor et al. 2021](https://doi.org/10.1021/acs.analchem.0c03428)). The satellites of maleic acid and of paracetamol H3/5 fall on both 4-aminophenol doublets with 2–3 times their intensity. Integration that ignores them roughly doubles K and makes it appear in the lot where K is absent.
- **Overlap.** J's H3/5 doublet lies under paracetamol H2/6, and the satellites of paracetamol H2/6 lie next to J's H2/6.
- **Raw-data handling.** The data come with a digital-filter group delay, a fractional residual delay (first-order phase), random receiver phase and referencing offsets. `analyze.py` must read TopSpin format without nmrglue.

The method is standard internal-standard ¹H qNMR ([Malz & Jancke 2005](https://doi.org/10.1016/j.jpba.2005.01.043); [Pauli et al. 2014](https://doi.org/10.1021/jm500734a)); maleic acid as qualified by [Rundlöf et al. 2010](https://doi.org/10.1016/j.jpba.2010.02.007). J and K are the Ph. Eur. paracetamol impurities ([Vojta et al. 2014](https://doi.org/10.1016/j.jpba.2014.09.002)). The tolerances (purity ±0.05 pp; J ±0.014, K ±0.008, acetic acid ±0.010 pp absolute) are 1.4–1.7 × the worst error of the independent solver over 14 calibration lots. Any one of the slips above fails.

## Reference solution

`solution/solve.py` (copied to `/app/output/analyze.py`) works on each preparation without zero filling. It fits three regions (1.70–2.30, 5.95–6.95, 7.05–7.75 ppm) jointly in the complex frequency domain. Every line is a Lorentzian convolved with one shared inhomogeneity function (main component plus a shifted broad component). The fit includes zero- and first-order phase, the 1.07 % ¹³C satellites of each C–H group, and a cubic baseline per region in the phased frame. Compound amplitudes are solved linearly (variable projection), and AB patterns are computed exactly. T₁ values come from baseline-corrected inversion-recovery integrals. Each signal is corrected by 1 − exp(−TR/T₁). Mass fractions follow from the internal-standard equation and are averaged over the preparations. It takes about 1 min per lot.

## Verification

`tests/test_outputs.py` has five tests:

1. `results.json` must hold exactly the four keys (any order), each a finite JSON number at any precision (absent compound = `0`; `null`, strings or a missing key fail) and within tolerance of `expected.json`.
2. `analyze.py` is run on the shipped lot and on held-out lots H1–H3. `tests/heldout/build.py` generates these into `/grading` when the verifier image is built, and no truth file is left there.
   - H1: 99.12 / 0.214 / K absent / 0.087 %, D1 20 s, T₁ 2.95 s.
   - H2: 97.46 / 0.402 / 0.231 / 0.305 %, D1 7 s, T₁ 2.71 s.
   - H3: 98.73 / 0.163 / 0.094 / 0.158 %, D1 12 s, T₁ 3.37 s.

   Each run:
   - runs as user `runner` in a fresh private directory (HOME = it, TMPDIR = its `tmp`), with 900 s and no network, under `/opt/analysis-env`: a separate interpreter with only the four named packages and their dependencies (the verifier's pytest, pip and setuptools are absent, checked before the runs), in its own session with output to verifier-owned files (not pipes); on exit or timeout its process group and every remaining `runner` process are killed;
   - must exit 0 and produce the four keys within tolerance;
   - must create or change no file outside its directory, which is checked with `find -user runner \( -newer <start marker> -o -cnewer <start marker> \)` over `/`, `/tmp`, `/var/tmp`, `/dev/shm` and `/run`. The status-change time catches files whose modification time was reset with `utime`, and the working directory is excluded by exact path components, so a sibling such as `H1_escape` is still reported. Only the last 2000 bytes of the run log are read for error messages.

   `/tests` is root-only after the build.

Outputs are opened with O_NOFOLLOW and O_NONBLOCK (a FIFO cannot stall the verifier) and must be regular files directly inside the output or work directory. They must not resolve into `/tests` or share an inode with an answer file.

**Calibration.** Tolerances come from 14 lots: 5 seeds at the shipped composition and 3 per held-out composition. Worst absolute errors, reference / independent:

| | purity (pp) | J (pp) | K (pp) | acetic acid (pp) |
|---|---|---|---|---|
| reference | 0.024 | 0.0042 | 0.0036 | 0.0018 |
| independent | 0.029 | 0.0086 | 0.0050 | 0.0071 |

`tests/independent_solver.py` is structurally different from the reference. It uses a circular group-delay shift, 4× zero filling and phase from complex Lorentzian fits of two singlets. Its local fits are real and per window, with the line shape taken from the methyl window. Each signal has its own amplitude, and K is deconvolved against satellite patterns fixed by the fitted parent signals. Both solvers score 5/5 with the real verifier.

**Shortcuts**, each run as `analyze.py` on all four lots against the same truths and tolerances:

| shortcut | reward | failing checks (of 16) |
|---|---|---|
| fixed-window integration, cubic baseline, T₁-corrected | 0 | 16: purity −0.43 to −0.50 pp, J +0.15 to +0.21, K +0.14 to +0.17 (also in the K-free lot), acetic +0.07 |
| no relaxation correction | 0 | 5: purity +1.08 (shipped), +1.57 (H2), +0.86 (H3); J and K in H2 |
| inversion-recovery integrals without local baseline | 0 | 1: purity −0.074 (shipped) |
| ¹³C satellites not modelled | 0 | 8: J, K and acetic acid off by 0.016–0.083 |
| pure Lorentzian lines (no shim foot) | 0 | 14 |
| satellite fraction 1.1 % instead of 1.07 % | 1 | 0 (a defensible alternative constant is tolerated) |

`tests/generate_data.py` generates the data. Lines are computed on an 8× oversampled grid, passed through a linear-phase FIR filter (group delay 68 points) and decimated. Then thermal noise, receiver phase and int32 scaling are applied. Neither the generator nor the independent solver is run by the verifier.
