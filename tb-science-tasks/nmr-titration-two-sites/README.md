# nmr-titration-two-sites

From raw ¹H–¹⁵N HSQC planes of a ligand titration of a crowded protein spectrum: which of 20 residues report on binding, how many independent binding sites there are, which residues report on which, and each site's K_d, k_off and the per-residue signed ¹H and ¹⁵N shift changes.

## Difficulty

A complete NMR titration analysis from 2D spectra. The data come from by `tests/generate_data.py` with `tests/nmrmodel.py`, so the truth is exact; they are not real-protein measurements.

The instruction gives the conventions that pin the answer (independent 1:1 sites sharing the free ligand, the exchange scheme, signed Δδ, equal R₂ in F and B), the acquisition facts and the output contract. The spectroscopy is left to the solver: 2D Bloch–McConnell lineshapes with exchange in both dimensions, dilution and scan normalisation, baselines, overlap and impurities, the ligand mass balance and model selection.

1. **Exchange regimes.** Site 1 (K_d 45 µM, k_off 700 s⁻¹) is in intermediate-to-fast exchange: its peaks move and broaden up to 2.6× mid-titration. Site 2 (K_d 420 µM, k_off 220 s⁻¹) is in intermediate-to-slow exchange for its large ¹⁵N shifts: peaks broaden, fade and reappear near the bound position. Peak positions do not follow the bound fraction outside fast exchange (Williamson 2013; Kovrigin 2012), so fitting tracked positions with the fast-exchange shift equation gives K_d ≈ 79 µM for site 1 and 1 500–5 000 µM for site 2, and no k_off.
2. **Shared ligand.** Both sites deplete the same free ligand, which the one-site quadratic equation ignores (Fielding 2007). Fitting each site with its own one-site ligand balance gives K_d +58 % (site 1) and +41 % (site 2) and k_off −31 % (site 2).
3. **Dilution.** Additions dilute protein and impurities by up to 11 %; ignoring this gives K_d +15 % (site 2).
4. **Crowding, overlap, crossings.** Overlap and crossings make tracking unreliable and call for fitting all planes jointly (Waudby et al. 2016). The weak reporters R11 (|Δδ_H| 0.022 ppm) and R16 (0.018 ppm) sit about 1.5 half widths from non-reporting neighbours R6 and R18. R12 moves through R13, and R3 moves past R15. Three unassigned peaks are present, one on the path of R7.
5. **Baselines and scans.** Each plane has its own quadratic baseline (the replicates differ, so difference spectra do not cancel it), and the scans are 16 or 32.
6. **A program, not one answer.** The analysis is delivered as a program that is also run on three unseen titrations of the same protein with other ligands (one, three and two sites; other reporting residues; weak reporters beside non-reporting neighbours). Judgements made by eye on the shipped spectra (which residues report, how many sites, which peak is which) must be automated.

## Reference solution

The lineshape model is the Bloch–McConnell treatment of exchange (McConnell, *J. Chem. Phys.* 28, 430–431, 1958) in both evolution periods of the HSQC (Bodenhausen and Ruben, *Chem. Phys. Lett.* 69, 185–189, 1980) with States quadrature (States et al., *J. Magn. Reson.* 48, 286–292, 1982), as in 2D lineshape analysis of titrations (Waudby et al., *Sci. Rep.* 6, 24826, 2016; Kovrigin, *J. Biomol. NMR* 53, 257–270, 2012). The binding analysis follows NMR titration practice (Fielding, *Prog. NMR Spectrosc.* 51, 219–242, 2007; Williamson, *Prog. NMR Spectrosc.* 73, 1–16, 2013), with the exact mass balance over all sites.

`solution/solve.py` (3–10 min per titration on one core; BLAS threads set to 1, since a container may report more cores than it is allotted):

1. **Ligand-free planes.** A whole-plane model (all assigned peaks plus a quadratic baseline) is fitted to the mean of the replicate reference planes by variable projection with an analytic Jacobian (Golub and Pereyra, *SIAM J. Numer. Anal.* 10, 413–432, 1973). Residual maxima become unassigned peaks.
2. **Tracking.** Every plane is fitted as a whole, each peak a 2D Lorentzian started from the previous plane. Candidates are residues displaced or broadened by more than 0.12 half widths; initial K_d and Δδ come from fast-exchange shift curves.
3. **Sites.** Candidates are clustered in log K_d into 1, 2 or 3 sites, each refined by the exact model. More sites are kept only if χ² drops by more than 100.
4. **Global fit.** The exact model is fitted to all planes on the union of candidate windows, every other peak modelled and per-plane baselines projected out.
5. **Discrete checks.** Every residue is moved to each other site (kept if χ² drops) and to none (kept if it costs less than 30). This removes R13, which only broadens where R12 crosses it.

## Verification

`tests/test_outputs.py` runs 5 tests, all of which must pass:

1. **Shipped results:** `/root/results/binding_sites.json` for `/root/data`.
2. **`analyze.py` on four titrations** (one test each): the shipped one and three held-out ones (`tests/heldout/cases.json`: H1 one site, K_d 160 µM, k_off 1 200 s⁻¹; H2 three sites, 25/200/900 µM, 350/1 500/600 s⁻¹; H3 two sites, 80/600 µM, 300/1 000 s⁻¹; 6–9 reporters each, one or two of them weak beside a non-reporting neighbour). They are generated into `/grading` when the verifier image is built, after which `/tests` is root-only. Each run is as an unprivileged user, in a fresh private directory (also `HOME` and `TMPDIR`), in its own session, without network, within 3 600 s; output goes to verifier-owned files, the process group and every process left under that user are killed, and after it exits, any file owned by that user, created or modified during the run outside the directory and still present, fails the test (a file created and deleted again during the run is not detected).

Each output must be a regular file (opened without following links or blocking) with exactly `binding_sites`, exact object keys, finite numbers and no residue listed twice; then the exact reporting set, the exact grouping, K_d within 1 %, k_off within 2 %, Δδ_H within 0.002 ppm and Δδ_N within 0.015 ppm. The truth is by construction (generating parameters, not reference output).

Residue set and grouping are tested exactly because several binding models fit a titration almost equally well (Kovrigin 2012); K_d and k_off need a global fit (Waudby et al. 2016). The thresholds are calibrated below, not taken from those papers.

**Calibration.** Two solvers were run on 20 datasets: the shipped data and the three held-out ones, plus four more noise and baseline realisations of each. `tests/independent_solver.py` shares no code with the reference. It obtains free ligand by Newton iteration, lineshapes by eigendecomposition, ligand-free peaks by joint cluster fits, and reporters by per-residue BIC against a static peak. Sites come from gaps in per-residue K_d, and the final fit is joint over all parameters. Both got the structure right in 20/20.

| quantity | reference, worst | independent, worst | tolerance |
|---|---|---|---|
| K_d | 0.34 % | 0.54 % | 1 % |
| k_off | 0.95 % | 1.04 % | 2 % |
| Δδ_H | 0.0006 ppm | 0.0006 ppm | 0.002 ppm |
| Δδ_N | 0.0064 ppm | 0.0057 ppm | 0.015 ppm |

Tolerances are 1.9–3.3× the worst error of either solver. The shift tolerances do not forgive a misassigned peak. A 2D lineshape built as the product of two 1D exchange lineshapes, instead of the coupled form, now fails (K_d site 2 +1.6 %).

**Rejected routes** on the shipped data (exact model and true grouping, only the named physics wrong):

| route | K_d site 1 | k_off site 1 | K_d site 2 | k_off site 2 |
|---|---|---|---|---|
| fast-exchange shift curves of tracked peaks | +76 % | none | +276 to +1 090 % | none |
| one-site ligand balance for each site | +57.8 % | +2.8 % | +41.0 % | −30.5 % |
| no dilution correction | +3.7 % | −3.5 % | +15.3 % | +8.0 % |

**Runs.** `solution/solve.sh` installs `solve.py` as `analyze.py` and runs it on `/root/data`; the oracle passes 5/5 in an emulated verifier (slowest titration 618 s of 3 600 s). Programs that hard-code the shipped answer (fail H1–H3), leave a file in `/tmp`, or read the verifier's files score 0; a program leaving a background process has it killed.
