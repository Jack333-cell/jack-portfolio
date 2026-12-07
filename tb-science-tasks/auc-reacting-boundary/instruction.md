# Self-association of a recombinant protein from sedimentation velocity

A purified recombinant protein (monomer molar mass 28,350 g/mol from its sequence) is known to self-associate reversibly into a single oligomeric species. To characterise the association, a sedimentation velocity experiment was run on an analytical ultracentrifuge at 50,000 rpm and 20.0 °C with Rayleigh interference optics (655 nm), using three 12 mm double-sector cells loaded with the protein at three different concentrations. The protein was equilibrated in the cells at rest before the rotor was accelerated. The reference sectors were filled with buffer that is not exactly matched to the sample buffer: several buffer components differ between the two sectors; each redistributes in the centrifugal field during the run at its own rate and adds a signal of its own, whose size and sign differ from cell to cell. The raw scan files are in `/app/data/`.

## Data

Each file `/app/data/<c><nnnnn>.IP` is one interference scan of cell `<c>` (1, 2 or 3), scan number `<nnnnn>`. The first line is a free-text description. The second line holds, separated by spaces: data type (`I`), cell number, temperature (°C), rotor speed (rpm), elapsed time since the start of the run (s), $ \omega^2 t $ (rad²/s), wavelength (nm) and a reserved field. Each following line holds a radius (cm) and the fringe displacement at that radius.

Known values:

- partial specific volume of the protein: 0.7315 ml/g;
- buffer density 1.01640 g/ml and viscosity 1.1980 cP at 20.0 °C;
- water at 20.0 °C: density 0.998234 g/ml, viscosity 1.0020 cP;
- signal increment: 3.31 fringes per mg/ml of protein in these cells;
- the cell bottom (outer end of the solution column) is at 7.2010 cm in cell 1, 7.1985 cm in cell 2 and 7.2030 cm in cell 3.

## Definitions

Write $ A $ for the free monomer and $ B $ for the $ n $-mer. The equilibrium dissociation constant $ K_d $ (in µM) is defined by $ [B] = [A]^n / K_d^{\,n-1} $ with molar concentrations. The dissociation rate constant $ k_{\mathrm{off}} $ (in s⁻¹) is defined by $ d[B]/dt = k_{\mathrm{on}} [A]^n - k_{\mathrm{off}} [B] $. Sedimentation coefficients are reported as $ s_{20,w} $ values at infinite dilution (extrapolated to zero protein concentration), in Svedberg ($ 1\ \mathrm{S} = 10^{-13}\ \mathrm{s} $). Any material other than monomer and $ n $-mer that is present in the sample is referred to as non-participating material.

At these loadings the sedimentation of the protein is hydrodynamically non-ideal: every protein species (monomer, $ n $-mer and any non-participating material) sediments with $ s = s^0 / (1 + k_s c) $, where $ s^0 $ is its sedimentation coefficient at infinite dilution, $ c $ is the local total protein concentration in mg/ml and $ k_s $ is a single constant shared by all protein species, whose value is not known. Diffusion coefficients do not depend on concentration, and the redistributing buffer components are not affected by the protein concentration.

## Output

Write `/app/output/results.json` as a regular file (not a symbolic link) containing a single JSON object with these keys:

- `stoichiometry`: the integer $ n $;
- `s20w_monomer`: $ s_{20,w} $ of the monomer (S);
- `s20w_oligomer`: $ s_{20,w} $ of the $ n $-mer (S);
- `Kd_uM`: $ K_d $ (µM);
- `koff_per_s`: $ k_{\mathrm{off}} $ (s⁻¹);
- `nonparticipating`: an object with `present` (boolean), `s20w` ($ s_{20,w} $ in S of the non-participating material, or `null` if none is present) and `weight_fraction` (its fraction of the total protein mass in the cell, the same for all three cells, or `0` if none is present);
- `loading_mg_per_ml`: an object mapping `"1"`, `"2"` and `"3"` to the total protein concentration loaded in that cell (mg/ml);
- `meniscus_cm`: an object mapping `"1"`, `"2"` and `"3"` to the meniscus radius of that cell (cm).

All numerical values must be finite numbers. The file must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task.

- `stoichiometry` equals the true $ n $ and `nonparticipating.present` equals the truth.
- `s20w_monomer` is within 1.5 % and `s20w_oligomer` within 0.15 % of the true values.
- `Kd_uM` is within 1.3 % of the true value.
- `koff_per_s` is within a factor of 1.25 of the true value.
- `nonparticipating.s20w` is within 0.5 % and `nonparticipating.weight_fraction` within 0.0012 (absolute) of the true values.
- each `loading_mg_per_ml` value is within 0.8 % of the true value.
- each `meniscus_cm` value is within 0.0005 cm of the true value.

No internet access is needed; nothing outside `/app/data` is required. You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
