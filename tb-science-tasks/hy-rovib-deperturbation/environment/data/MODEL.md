# Model specification for the H–Y spectra

This file defines the conventions that fix every value required in `/app/results.json`.

## What is in the spectra

1. **Two isotopologues.** H is ¹H with $m_\mathrm{H} = 1.00782503\ \mathrm{u}$. Y has two isotopes, so two isotopologues are present at unknown relative abundance (the sample is isotopically enriched, not at natural abundance):
   - isotopologue A: H–Y with $m_\mathrm{Y} = 78.9183376\ \mathrm{u}$
   - isotopologue B: H–Y with $m_\mathrm{Y} = 80.9162897\ \mathrm{u}$
2. **Bands.** The gas is in thermal equilibrium at a single temperature $T$, so bands from thermally populated vibrational levels appear besides the cold bands. `fundamental.csv` contains the $v = 1 \leftarrow 0$ band and the hot band $v = 2 \leftarrow 1$; `overtone.csv` contains the $v = 2 \leftarrow 0$ band and the hot band $v = 3 \leftarrow 1$. Bands from $v = 2$ and higher are below the noise. No other H–Y bands are present.
3. **Uncalibrated wavenumber axis.** The reported axis of both files is related to the true vacuum wavenumber by one linear map, $\nu_\mathrm{reported} = a + b\,\nu_\mathrm{true}$, with $a$ and $b$ unknown. The reference-gas lines listed in `cal_lines.csv` appear in the spectra at their mapped positions.
4. **Trace impurities.** Unidentified impurity species contribute extra absorption lines unrelated to H–Y and to the reference gas.

## Term values

Let $x = J(J+1)$. For each isotopologue, the term values of the ground electronic state, measured from that isotopologue's $(v = 0, J = 0)$ level, are

$$
E(v, J) = G(v) - G(0) + B_v\,x - D_v\,x^2 + H\,x^3
$$

with

$$
G(v) = \omega_e\left(v+\tfrac12\right) - \omega_e x_e\left(v+\tfrac12\right)^2 + \omega_e y_e\left(v+\tfrac12\right)^3,
$$

$$
B_v = B_e - \alpha_e\left(v+\tfrac12\right) + \gamma_e\left(v+\tfrac12\right)^2,\qquad D_v = D_e + \beta_e\left(v+\tfrac12\right),
$$

and $H$ independent of $v$. Born–Oppenheimer mass scaling holds exactly for these constants between the two isotopologues. A line $v', J' \leftarrow v'', J''$ lies at $E(v', J') - E(v'', J'')$.

## Line intensities

Integrated line absorbance (area under the line in absorbance × cm⁻¹):

$$
A_\mathrm{line} = K_\mathrm{band}\, f_\mathrm{iso}\, |m|\, \left(1 + C_\mathrm{band}\, m\right)^2\, \frac{\exp\!\left(-c_2 E(v'', J'')/T\right)}{Q_\mathrm{iso}(T)}
$$

where $m = J''+1$ for R lines and $m = -J''$ for P lines, $E(v'', J'')$ is the lower level's term value of that isotopologue, $Q_\mathrm{iso}(T) = \sum_{v}\sum_J (2J+1)\exp\!\left(-c_2 E(v, J)/T\right)$ is its rovibrational partition function, $K_\mathrm{band}$ and $C_\mathrm{band}$ are unknown constants of each of the four bands, shared by both isotopologues, $f_A + f_B = 1$, and $T$ is the single (rotational = vibrational = translational) temperature of the H–Y gas.

## Physical constants and bond length

CODATA 2018: $h = 6.62607015\times10^{-34}\ \mathrm{J\,s}$, $c = 299\,792\,458\ \mathrm{m\,s^{-1}}$, $u = 1.66053906660\times10^{-27}\ \mathrm{kg}$, $c_2 = 1.438776877\ \mathrm{cm\,K}$.

$r_e$ follows from isotopologue A's $B_e$ via $B_e = h / (8\pi^2 c\, \mu_A\, r_e^2)$, with $B_e$ in cm⁻¹, $c$ in cm s⁻¹ and $\mu_A$ the reduced mass of isotopologue A.
