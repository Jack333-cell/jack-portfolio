Determine the core-radius distribution, the shell thickness and the volume fraction of the core–shell nanoparticles in a concentrated dispersion from the raw slit-collimated small-angle X-ray scattering (SAXS) counts in `/root/data/`.

## Data

`/root/data/saxs_counts.csv` — one row per scattering vector, columns:

- `q_nm_inv` — magnitude of the scattering vector $ q = 4\pi\sin\theta/\lambda $ (nm⁻¹), where $ 2\theta $ is the scattering angle.
- `sample_counts` — counts from the capillary filled with the nanoparticle dispersion.
- `solvent_counts` — counts from the capillary filled with the pure solvent.
- `water_counts` — counts from the capillary filled with water (calibration standard).
- `empty_counts` — counts from the empty capillary.

`/root/data/setup.json` — the X-ray wavelength $ \lambda $ (nm), the sample-to-detector distance $ L $ (mm), the beam-length profile at the detector, the exposure time (s) and the transmission of each of the four measurements, the absolute scattering cross-section of water (cm⁻¹), and the X-ray scattering length densities (SLDs) of the particle core, the particle shell and the solvent in units of 10⁻⁶ Å⁻². Treat every value in it as exact.

## Experimental facts

- **Instrument.** All four measurements used the same capillary at the same position, so the path length and the incident flux per second are identical. The counts in each $ q $ bin are proportional to exposure time × transmission × (macroscopic scattering cross-section of the capillary contents + parasitic scattering). The parasitic scattering comes from the capillary walls and the air path; it is the same in all four measurements and is attenuated by the capillary contents exactly as their own scattering is. The counts follow Poisson statistics.
- **Calibration.** The macroscopic scattering cross-section of water is independent of $ q $ in this range and equals the value given in `setup.json`. The scattering cross-section of the pure solvent is also independent of $ q $ here.
- **Collimation.** The beam is a long line at the detector, oriented perpendicular to the direction in which $ q $ is measured. Its intensity profile along its length is the symmetric trapezoid in `setup.json` (flat top to the stated top half-length, falling linearly to zero at the stated base half-length, both measured at the detector). Its width is negligible. Each recorded point is therefore the profile-weighted average of the ideal cross-section over all scattering vectors whose component along the measured direction equals `q_nm_inv` and whose component along the line comes from a point of the profile; the small-angle approximation holds throughout.
- **Particles.** Each particle is a spherical core of radius $ R $ with a concentric shell of uniform thickness $ t $; the core and shell are homogeneous with the given SLDs. The core radii follow a Schulz (gamma) number distribution with mean $ \bar{R} $ and polydispersity $ p $, defined as the standard deviation of $ R $ divided by $ \bar{R} $. The shell thickness is the same for every particle.
- **Dispersion.** The whole particles (core plus shell) occupy the volume fraction $ \phi $ of the dispersion, and the solvent fills the remaining $ 1 - \phi $. The particles interact as hard spheres. Describe the interference between particles with the decoupling approximation, using the Percus–Yevick structure factor of monodisperse hard spheres of radius $ \bar{R} + t $ at volume fraction $ \phi $.

## What to report

Write a single JSON object to `/root/results/nanoparticle_saxs.json` with exactly these four keys:

| key | type | unit | meaning |
|---|---|---|---|
| `mean_core_radius_nm` | number | nm | mean core radius $ \bar{R} $ |
| `polydispersity` | number | dimensionless | polydispersity $ p $ of the core radius |
| `shell_thickness_nm` | number | nm | shell thickness $ t $ |
| `volume_fraction` | number | dimensionless | particle volume fraction $ \phi $ |

All values must be finite, positive JSON numbers, and `volume_fraction` must be below 1. The JSON numbers may use any precision.

## Accuracy requirements

The file must satisfy all of the following requirements simultaneously; a file that misses any one of them does not satisfy the task. Relative error means $ |x_{\text{reported}}/x_{\text{true}} - 1| $.

- `mean_core_radius_nm` has relative error ≤ 0.005;
- `polydispersity` has relative error ≤ 0.01;
- `shell_thickness_nm` has relative error ≤ 0.005;
- `volume_fraction` has relative error ≤ 0.015.

The deliverable needs to handle only the shipped data; it takes no additional inputs.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
