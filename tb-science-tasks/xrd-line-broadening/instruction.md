Determine the lattice parameter, the crystallite-size distribution and the dislocation content of a nanocrystalline CeO₂ (fluorite, space group $ Fm\bar{3}m $) powder from its laboratory X-ray diffraction pattern, using the LaB₆ line-profile standard pattern recorded on the same diffractometer in the same session.

Input files (all in `/root/data/`):

- `/root/data/ceo2_nano.xy` — CeO₂ pattern. Two whitespace-separated columns: $ 2\theta $ in degrees and raw counts per step; lines starting with `#` are comments.
- `/root/data/lab6_srm660c.xy` — NIST SRM 660c LaB₆ pattern, same format, same $ 2\theta $ grid and optics.
- `/root/data/instrument.json` — instrument and specimen metadata: Cu Kα₁ and Kα₂ wavelengths and their intensity ratio, goniometer radius, the certified LaB₆ lattice parameter, the CeO₂ dislocation contrast factor $ \bar{C}_{h00} $, and notes on how each specimen was mounted. Treat every value in it as exact.

Both patterns were recorded with the same instrument and must be interpreted using the following model. Each reflection appears once for Kα₁ and once for Kα₂, each at its own Bragg angle, with the Kα₂ component scaled by the intensity ratio in `instrument.json`. The observed line is the convolution of the instrumental profile with the pure sample profile. For each wavelength component, the symmetric part of the instrumental profile is a Voigt function in $ 2\theta $ (degrees). Its Gaussian and Lorentzian full widths at half maximum follow

$$
\Gamma_G^2 = U\tan^2\theta + V\tan\theta + W, \qquad \Gamma_L = \frac{X}{\cos\theta} + Y\tan\theta
$$

with $ U, V, W, X, Y $ unknown and identical for both specimens. The LaB₆ specimen has no sample broadening at all, so its lines are the instrumental profile alone. Each line is shifted from its Bragg angle $ 2\theta_B $ by a goniometer zero error $ Z $ (degrees, common to both patterns) plus a specimen-displacement shift, in radians of $ 2\theta $:

$$
\Delta(2\theta) = -\frac{2\,\delta\cos\theta}{R}
$$

Here $ \delta $ is the height of the specimen surface above the focusing circle and $ R $ the goniometer radius. $ \delta = 0 $ for LaB₆; for CeO₂ it is unknown.

The full instrumental profile of every line, for both specimens, is this Voigt function convolved with the axial-divergence function of Finger, Cox and Jephcoat (1994). For a line centred at $ 2\theta_c $ (its Bragg angle after the zero and displacement shifts), the axial-divergence function has unit area, is non-zero only for $ 2\phi $ between $ 2\phi_{\min} $ and $ 2\theta_c $, and there is proportional to

$$
\frac{W(2\phi)}{h(2\phi)\,|\cos 2\phi|}, \qquad h(2\phi) = \sqrt{\frac{\cos^2 2\phi}{\cos^2 2\theta_c} - 1}, \qquad \cos 2\phi_{\min} = \cos 2\theta_c\,\sqrt{1 + (S_L + H_L)^2}
$$

with

$$
W = 2\min(S_L, H_L) \ \text{ for } h \le |H_L - S_L|, \qquad W = S_L + H_L - h \ \text{ for } |H_L - S_L| < h \le S_L + H_L
$$

$ S_L $ and $ H_L $ are the axial half-lengths of the irradiated specimen and of the detector window, each divided by the goniometer radius; they are unknown and identical for both specimens. Lines below 90° in $ 2\theta $ therefore have a tail towards lower angles, and lines above 90° a tail towards higher angles.

The CeO₂ microstructure must be described by the following model. The pure sample line profile of reflection $ hkl $, as a function of the reciprocal-space coordinate $ s = 2\sin\theta/\lambda $, is the Fourier transform of $ A_{hkl}(L) = A^{S}(L)\,A^{D}_{hkl}(L) $, where $ L $ is the Fourier length.

The crystallites are spheres whose diameters $ D $ follow a lognormal distribution:

$$
g(D) = \frac{1}{D\,\sigma\sqrt{2\pi}} \exp\left[-\frac{(\ln D - \mu)^2}{2\sigma^2}\right]
$$

and the size coefficient is the volume-weighted average of the sphere's common-volume function:

$$
A^{S}(L) = \frac{\int_0^\infty D^3 g(D)\,T(L/D)\,dD}{\int_0^\infty D^3 g(D)\,dD}, \qquad T(x) = 1 - \tfrac{3}{2}x + \tfrac{1}{2}x^3 \ (x \le 1), \quad T(x) = 0 \ (x > 1)
$$

The strain broadening comes from dislocations with a restrictedly random distribution (Wilkens), with Burgers vector $ b = a/\sqrt{2} $ and interplanar spacing $ d_{hkl} $:

$$
A^{D}_{hkl}(L) = \exp\left[-\frac{\pi}{2}\,\rho\,\bar{C}_{hkl}\,b^2\,\frac{L^2}{d_{hkl}^2}\,f^{*}\!\left(\frac{L}{R_e}\right)\right], \qquad \bar{C}_{hkl} = \bar{C}_{h00}\,(1 - q H^2), \qquad H^2 = \frac{h^2k^2 + k^2l^2 + l^2h^2}{(h^2+k^2+l^2)^2}
$$

Here $ \rho $ is the dislocation density, $ R_e $ the effective outer cut-off radius and $ q $ the contrast-factor anisotropy parameter. $ f^{*}(\eta) $ is Wilkens' function; for $ \eta \ge 1 $:

$$
f^{*}(\eta) = \frac{512}{90\pi\eta} - \left(\frac{11}{24} + \frac{1}{4}\ln 2\eta\right)\frac{1}{\eta^2}
$$

and for $ \eta < 1 $:

$$
f^{*}(\eta) = -\ln\eta + \frac{7}{4} - \ln 2 + \frac{512}{90\pi\eta} + \frac{2}{\pi}\left(1 - \frac{1}{4\eta^2}\right)\int_0^\eta \frac{\arcsin V}{V}\,dV - \frac{1}{\pi}\left(\frac{769}{180\eta} + \frac{41\eta}{90} + \frac{2\eta^3}{90}\right)\sqrt{1-\eta^2} - \frac{1}{\pi}\left(\frac{11}{12\eta^2} + \frac{7}{2} + \frac{\eta^2}{3}\right)\arcsin\eta + \frac{\eta^2}{6}
$$

The reflections of one $ \{hkl\} $ form that share $ h^2+k^2+l^2 $ but differ in $ H^2 $ (for example 333 and 511) each broaden with their own $ \bar{C}_{hkl} $.

Write a single JSON object, as a regular UTF-8 text file (not a symbolic link), to `/root/results/ceo2_microstructure.json` with exactly these six keys, each a finite JSON number (no strings, no extra keys):

- `lattice_parameter_angstrom` — the cubic lattice parameter $ a $ of the CeO₂ specimen, in ångström.
- `mean_diameter_nm` — the arithmetic mean diameter of the distribution, $ \exp(\mu + \sigma^2/2) $, in nanometres.
- `lognormal_sigma` — $ \sigma $, dimensionless.
- `dislocation_density_m2` — $ \rho $, in m⁻².
- `outer_cutoff_radius_nm` — $ R_e $, in nanometres.
- `contrast_q` — $ q $, dimensionless.

The single output file must satisfy every requirement above, with every value within its tolerance of the true value; all requirements must hold together. For the lattice parameter, mean diameter, $ \sigma $, $ \rho $ and $ R_e $ the tolerance is relative, $ |x - x_{\text{true}}| / x_{\text{true}} $: lattice parameter $ 3\times10^{-5} $, mean diameter $ 0.05 $, $ \sigma $ $ 0.05 $, $ \rho $ $ 0.18 $, $ R_e $ $ 0.40 $. For $ q $ it is absolute, $ |q - q_{\text{true}}| \le 0.20 $.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
