# ams-radiocarbon-reduction

## Difficulty

The agent receives the raw cycle data of one AMS radiocarbon wheel: for every 30 s cycle, the ¹²C⁻ and ¹³C⁻ Faraday currents and the ¹⁴C detector counts. The wheel holds four OxII standards, four process blanks from 0.04 to 1 mg C and four unknowns: a charcoal, a marine shell, a 0.06 mg bone collagen and a near-background wood. The agent must return F¹⁴C and the conventional radiocarbon age of each unknown. The instruction names the reporting conventions and the fact that the preparation line adds a constant mass of modern carbon. It does not say how to reduce the data, because that is standard AMS practice (Donahue et al. 1990; Brown and Southon 1997).

A correct reduction must:
- normalise every ¹⁴C/¹²C ratio to δ¹³C = −25 ‰ with the square of the fractionation factor, using the δ¹³C measured on the target in the AMS, not the IRMS value of the bulk material, because combustion, graphitisation and the spectrometer itself fractionate each target differently;
- reference to OxII through its known δ¹³C and F¹⁴C, following the drift in time;
- fit the size dependence of the blanks with a constant-contamination model (Brown and Southon 1997) and remove it from each unknown by its own carbon mass;
- compute the age with the Libby mean-life of 8033 years (Stuiver and Polach 1977).

Every slip changes only the magnitude of the result, and none leaves a misfit: there is no secondary standard on the wheel, and nothing in the data reveals the half-life used. Held-out wheels with other contamination, background and fractionation defeat tuned values.

| reduction | worst error in 12 wheels | reward |
|---|---|---|
| reference / independent solver | U1 0.30 %, U3 0.82 %, ages 24–156 yr | 1 / 1 |
| half-life 5730 yr | ages +69 to +1278 yr | 0 (5 checks) |
| IRMS δ¹³C for normalisation | U1 0.95 %, U3 2.5 % | 0 (2) |
| linear (b = 1) normalisation | U2 2.3 % | 0 (5) |
| no δ¹³C normalisation | U2 4.4 % | 0 (5) |
| size-independent (largest-blank) subtraction | U3 7.9 % | 0 (3) |
| mean-blank subtraction | U3 4.6 % | 0 (5) |
| mean standard instead of drift interpolation | U1 0.31 % | 1 |
| hard-coded results / writes to /tmp | — | 0 / 0 |

## Reference solution

`solution/analyze.py` sums counts, ¹²C charge and ¹³C charge for each target in each pass. The standards' ¹³C/¹²C and δ¹³C-normalised ¹⁴C/¹²C are interpolated linearly in time. Each target's δ¹³C on the VPDB scale comes from its ¹³C/¹²C relative to OxII (δ¹³C −17.8 ‰). Its ¹⁴C/¹²C is normalised by $(0.975/(1+\delta^{13}C))^2$ and divided by the normalised standard ratio times 1.3407, the F¹⁴C of OxII (Mann 1983, Radiocarbon 25, 519; Reimer et al. 2004, Radiocarbon 46, 1299). Passes are averaged with ¹²C-charge weights, following the AMS data-conversion conventions of McNichol et al. (2001, Radiocarbon 43(2A), 313).

The blanks fix the spectrometer background $F_m$ and the added modern carbon $m_c$ through $F_{blank}(m) = F_m + m_c/(m + m_c)$, fitted by weighted least squares. The standards carry the same contamination, so all values are rescaled until a corrected OxII returns 1.3407. Each unknown of mass $m$ is then $F = [(F_{meas} - F_m)(m + m_c) - m_c]/m$ (Brown and Southon 1997, Nucl. Instrum. Methods B 123, 208; Mueller and Muzikar 2002, Radiocarbon 44(2), 591). Small targets are also fractionated more strongly in the ion source, which is why each target is normalised with its own AMS δ¹³C (Alderliesten et al. 1998, Radiocarbon 40(1), 215). Its age is $t = -8033 \ln F$ (Stuiver and Polach 1977, Radiocarbon 19, 355). The program runs in under a second.

## Verification

`tests/heldout/build.py` runs at verifier-image build with the pinned interpreter. It rebuilds the shipped wheel and asserts that its SHA-256 digest equals that of `environment/data`. It then builds three held-out wheels (H1–H3) measured on other days. Their unknowns span F¹⁴C 0.55–0.74 (U1), 0.77–0.90 (U2), 0.32–0.61 at 0.048–0.072 mg C (U3) and 0.007–0.019 (U4). The added carbon ranges 0.86–1.74 µg, the background 2.2–4.0 × 10⁻⁴ F, and the fractionation and transmission drift take either sign. Raw files go to `/grading/<lot>/data` and the known F¹⁴C and conventional age of each unknown to root-only `/grading/truth`.

`test_outputs.py` has five checks:
- `test_results_json` reads `/app/output/results.json` with `O_NOFOLLOW | O_NONBLOCK`. It requires a regular file inside `/app/output` that is not an answer file, exactly the keys U1–U4 with exactly `F14C` and `age_BP` each, finite numbers, and agreement with the shipped values.
- `test_program[lot]` runs the submitted `analyze.py` on each of the four wheels. Each run uses a private working directory owned by user `runner`, with `HOME` and `TMPDIR` inside it, in its own session. Output goes to verifier-owned files, the limit is 300 s, and afterwards the process group and every remaining `runner` process are killed. Writes outside the directory are caught by comparing runner-owned paths before and after the run and by `find -user runner -cnewer marker`. The output must pass the same value checks.

The program runs under `/opt/analysis-env`, a venv with only numpy 2.1.3, scipy 1.14.1, pandas 2.2.3 and matplotlib 3.9.2. A fixture confirms that pytest, pytest-json-ctrf, pip and setuptools are absent.

The tolerances are about 1.5× the worst error of two structurally independent correct reductions over 40 wheels (10 of the shipped samples, 6 per held-out set, 12 further sets):
- F¹⁴C: 0.60 % for U1 and U2, 2.0 % for U3, ±0.00066 absolute for U4.
- Ages: 40, 50, 160 and 400 years.

The worst errors were U1–U3 0.30 / 0.37 / 1.25 %, U4 0.00044, ages 24 / 30 / 101 / 264 yr for the reference. For `tests/independent_solver.py` they were 0.29 / 0.41 / 1.33 %, 0.00044 and 23 / 33 / 108 / 262 yr. The independent solver uses the fractionation-invariant ratio ¹⁴C/¹²C ÷ (¹³C/¹²C)² (Donahue et al. 1990, Radiocarbon 32, 135), a quadratic drift of the standards and a 1-D search for the blank model. Both pass all four graded wheels. The held-out wheels follow the reporting conventions of Stuiver and Polach (1977) and Reimer et al. (2004), the OxII values of Mann (1983) and the contamination behaviour of small targets described by Brown and Southon (1997), Alderliesten et al. (1998) and Mueller and Muzikar (2002).
