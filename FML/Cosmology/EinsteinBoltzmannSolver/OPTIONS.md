# Options: nonlinear power, tensor and isocurvature modes, precision

The options of the solver beyond the standard ΛCDM run. Every parameter is listed with its description in
[params/default.ini](params/default.ini) (`./cmb --write-defaults`).

## Nonlinear power and helium

`nonlinear = halofit` adds the Halofit P_NL(k) (Takahashi et al. 2012, as CLASS's
`halofit` without its massive-neutrino correction (Bird et al. 2012): with m_nu > 0 up to ~2% lower than
CLASS, and the run warns) as a 4th column of `matter_power*.txt` and uses it for the lensing
potential (the Weyl potential of the Limber part scaled by √(P_NL/P_L)), so the lensed spectra include nonlinear
lensing. Against CLASS: P_NL to < 1e-3 at z = 0 and 1 for k ≤ 1 h/Mpc (`python/compare_class_halofit.py`, with
`pert_k_max = 1`), C_ℓ^φφ to 0.1% up to L = 2500, lensed TT 0.3%, EE 0.6% and BB 1% for ℓ ≤ 1500 (BB near ℓ_max needs
`lensing_delta_ell` ≳ 1500). `Yp_bbn = true` takes Y_p from standard BBN for the run's ω_b and N_eff (PArthENoPE 3.0
table, the CLASS default; 2e-5 from CLASS, which uses ΔN = N_eff − 3.046 with this table).

`nonlinear = halofit_bird` adds the updated Bird massive-neutrino correction; `nonlinear = hmcode2020`
selects gravity-only HMcode-2020 with cold-matter variances, neutrinos and BAO damping. Both use the same
nonlinear output and lensing paths. HMcode-2020 supports `lcdm` and `w0wa` backgrounds (with curvature)
and rejects other models. `nonlinear = hmcode2016` selects HMcode-2016 (as CAMB `mead2016`, same backgrounds;
the general halo model in `FML/HaloModel`); its baryonic feedback is set by `hmcode2016_A` (halo concentration
amplitude, 3.13 = dark matter only) and `hmcode2016_eta0` (bloating η = η_0 − 0.3σ_8(z), 0.603), as CAMB's
`HMCode_A_baryon`, `HMCode_eta_baryon` (0.06% from CAMB 2.0.5 at A = 2.6), or with `hmcode2016_eta0_from_A = true`
η_0 = 0.98 − 0.12 A (the one-parameter model of KiDS-1000). The original Halofit option remains unchanged. See
[nonlinear methods, library API and validation](../Spectra/NONLINEAR.md) for units, limits and reference tests.

`nonlinear = react` is the halo-model reaction of ReACT (Cataneo et al. 2019; Bose et al. 2020, 2021) multiplied
by HMcode-2020 of the matched GR pseudo cosmology (LCDM background, the target's total linear P at each z). The
reaction is computed natively (no external code): the screened spherical collapse
(`SphericalCollapse/ScreenedSphericalCollapse.h`), the real and pseudo halo models (`HaloModel/HaloModelReaction.h`)
and the modified-gravity one-loop P for k* (`PerturbationTheory/MGOneLoop.h`). It supports flat `lcdm`, `fr` with
n=1, `w0wa`, normal-branch `dgp` with `dgp_lcdm_background=1`, and `coupled_quintessence` / `fading_dark_sector`
(the CDM's unscreened fifth force G(1 + 2 beta^2 f_c^2) and drag f_c (-beta dphi/dx) in the collapses and one-loop
kernels, sigma(M) and delta_c from the target's own linear growth), including massive neutrinos. The reaction is
tabulated at `react_n_z` redshifts up to `react_z_max` (default 2.5, at most 10; validated against ReACT for
z <= 2) and `react_n_k` k from 1e-5 to 100 h/Mpc, with `react_mass_loop` collapses per redshift; above
`react_z_max` the solver uses the matched pseudo with R=1 (and says so). The native reaction agrees with the
original ACTio-ReACTio code (a36dda02) to 1e-3 in R (2e-4 for f(R), 6e-4 for nDGP) except for one intentional
difference: for f(R) the third-order screening term gamma3 is the correct one (Koyama, Taruya & Hiramatsu 2009;
Bose & Koyama 2016), while ACTio-ReACTio uses 1/3 of it. `react_compat_gamma3 = true` reproduces ReACT; the
difference in R is up to ~3e-3 for |fR0| = 1e-5. Against the f(R) N-body fit of Winther et al. (2019) the
enhancement P_f(R)/P_LCDM agrees to 2-3% for k <= 1 h/Mpc (`tests/test_react_physics`). The reference tools for the
comparisons with ReACT are in `FML/tests/reference/react/tools`.

`nonlinear = ee2` uses the EuclidEmulator2 boost (Euclid Collaboration: Knabenhans et al. 2021; `FML/Emulator`) for
flat `lcdm` and `w0wa` within its parameter ranges (an error outside them), tabulated at `ee2_n_z` redshifts up to
z = 10 (linear above) on its k-range (0.0087–9.4 h/Mpc; held above, 1 below). Its N_eff is 3.046.

`nonlinear = jbd_boost` (with `model = jbd`) is the prescription of Sletmoen & Winther (2024, arXiv:2403.03786; their
`bd.py`): P_BD(k) = P_BD^lin(k) · P_GR(k)/P_GR^lin(k) with the GR (ΛCDM) universe of the same physical densities
(ω_b, ω_c), n_s and σ₈ today and h_GR = h_BD √φ_ini, compared at the same k in h/Mpc of each universe; P_GR/P_GR^lin
from `jbd_boost_gr` (`ee2` as the paper, or `hmcode2020`, `hmcode2016`, `halofit`, `halofit_bird`). In the paper it is
1% accurate against N-body simulations for ω ≥ 100, z ≤ 3, k ≤ 1 h/Mpc (2% to 5 h/Mpc). Flat, with
`bd_density_parameter_definition = 0` (hi_class's, as the paper). The GR universe is solved too: with `ee2` only for
σ₈ (k ≤ 0.5/Mpc, ~6 s), with the other methods on the k-range of the run (a second perturbation solve). Against
`bd.py` (hi_class + EuclidEmulator2; ω = 100, ω_m = 0.15, ω_b = 0.02, h = 0.7, A_s = 2e-9, n_s = 1): h_GR to 1e-7,
A_s,GR to 2e-4 and the boost to 2e-4 at z = 0–3 for 0.009 ≤ k ≤ 9 h/Mpc (`tests/test_brans_dicke`; FML's emulator
agrees with `ee2.exe` to 1e-5). For ω → ∞ it is `ee2` for ΛCDM.

`nonlinear = emantis` (with `model = fr`, `fR_n = 1`) uses the e-MANTIS emulator (Sáez-Casares, Rasera & Li 2024,
arXiv:2303.08899; `FML/Emulator/EMantis`, GPL-3.0-or-later): P_fR(k) = P_GR(k) · B(k), with P_GR the nonlinear P(k) of the GR (ΛCDM)
universe with the same parameters, i.e. the same initial conditions (`emantis_gr`: `ee2` by default, or `hmcode2020`,
`hmcode2016`, `halofit`, `halofit_bird`; a second perturbation solve), and B = P_fR/P_GR from the emulator for
Ω_b, Ω_m (with the massive neutrinos), h, n_s, A_s (at the pivot 0.05/Mpc; e-MANTIS converts it to σ₈ of ΛCDM) and
log10|fR0|. Its range: 1e-7 ≤ |fR0| ≤ 1e-4 (an error outside; fR0 = 0 gives GR), Ω_b ∈ [0.037, 0.062], Ω_m ∈
[0.155, 0.465], h ∈ [0.55, 0.85], n_s ∈ [0.72, 1.2], σ₈ ∈ [0.6083, 1.014] (an error outside, or clamped to the range with
`emantis_extrapolate_cosmo = true`), z ≤ 3 and k ≤ 9.7 h/Mpc (held above; below 0.029 h/Mpc its extrapolation, → 1).
Above z = 3 B follows linear theory from z = 3: B(z) = B(3) L(z)/L(3) with L = P_fR,lin/P_GR,lin (continuous, → 1 at
early times). B is tabulated at `emantis_n_z` scale factors in [0.25, 1] (to ~3e-4 of the emulator,
`tests/test_emantis_boost`).

`nonlinear = axionhmcode` (with `model = axion`) uses the mixed cold/ultralight-axion halo model of
[AxionHMcode](../../AxionHMcode/README.md) (Vogt et al. 2022; the Dome et al. 2024 calibration, or the basic model with
`axionhmcode_basic = true`) on the solver's P_cb and P_axion, extrapolated to 1e-5 – 1e3 h/Mpc (P_cb with the
Eisenstein & Hu shape, P_axion/P_cb held beyond the k-range: set `pert_k_max` past the axion's Jeans scale). P_NL/P_L
of the total (of P_cb when the axion is not in P_m, m < 1e-25 eV) is tabulated at `axionhmcode_n_z` redshifts up to
`axionhmcode_z_max` (~1.5 s each) and 1e-3 – 100 h/Mpc; linear outside. Flat, no massive neutrinos. The Dome
calibration covers z = 1–8, axion fractions of the matter 0.01–0.3 and m = 10^-24.5 eV; elsewhere it is an
extrapolation (`axionhmcode_allow_extrapolation = false` makes it an error; the table always starts at z = 0), and far
from the pivot mass (10⁻²⁶ eV) it can fail (the run then suggests the basic model). Check (`tests/test_axion`): the
table equals AxionHMcode's total/linear total for the same input; for m = 10⁻²² eV (CDM-like) P_NL/P_L is within ~5%
of HMcode-2020 for ΛCDM up to k = 0.6 h/Mpc.

## Density of the massive neutrinos

By default massive neutrinos become a fluid at k η = `ncdm_fluid_trigger`, as in CLASS. P_cb and P_m are then right to
0.5%, but δ_ν is too small: its sound speed is the adiabatic one, and δ_ν → 0.36 of the free-streaming solution at large
k. `ncdm_fluid_k_min = 0.2` keeps the full hierarchy for k < 0.2/Mpc and uses, above it, a fluid with the sound speed of
free-streaming neutrinos, (1 + k_fs/k)² (ρ + p) / (C Σ w ε³ |dln f₀/dln q|). δ_ν/δ_cdm relative to CLASS without the fluid
(`l_max_ncdm = 60`), three neutrinos of 0.0335 / 0.133 eV:

| k [1/Mpc] | z = 0, default | z = 0, `ncdm_fluid_k_min = 0.2` | z = 1, default | z = 1, `ncdm_fluid_k_min = 0.2` |
|---|---|---|---|---|
| 0.02 | 0.85 / 1.03 | 1.00 / 1.00 | 0.79 / 1.02 | 0.99 / 1.00 |
| 0.12 | 0.53 / 0.77 | 1.00 / 1.00 | 0.47 / 0.69 | 1.00 / 1.00 |
| 0.4 | 0.42 / 0.55 | 1.05 / 1.04 | 0.40 / 0.49 | 1.01 / 1.03 |
| 2 | 0.37 / 0.40 | 0.99 / 1.02 | 0.36 / 0.38 | 0.98 / 1.00 |

One species of 0.3 eV is harder (k_fs is larger): 14–19% too small at k = 0.2/Mpc, 12% at 0.3/Mpc (z = 0; default: 17%
and 25%); use `ncdm_fluid_k_min = 0.3` or more if that matters. At z = 19 the fluid part is still ~27% too small for 0.0335 eV (default: 57%) and 2–6% for 0.133 eV. The run time is the
same within a few percent; a mode of the full hierarchy costs ∝ k² (0.6 s at 0.07/Mpc, 7 s at 0.27/Mpc, 42 s at 0.67/Mpc),
so do not use a much larger value (or `ncdm_fluid_trigger = 1e30` with a large `pert_k_max`). Below ~0.1/Mpc the corrected
fluid is worse than the default one: do not use a much smaller value either. SimulationCode uses 0.2 by default.

## Tensor modes

`r = 0.05` (tensor-to-scalar ratio at `k_pivot`) adds gravitational waves; the tilt is
n_t = −r/8 (2 − r/8 − n_s) (CLASS's `scc`) unless `n_t_consistency = false` and `n_t = ...`. The tensor TT, EE, TE
are added to the scalar spectra, BB is the tensor one, and all are lensed together. `cells_tensor.txt` holds the
tensor contributions alone (ℓ ≤ `tensor_ell_max`, default 600). The equations are those of CLASS (Pitrou et al.
hierarchy, flat), with the friction (2 + α_M)ℋh′ and the stress divided by M*² from the theory of gravity
(Horndeski α_M, Brans–Dicke φ, f(R) 1 + f_R; GR otherwise). Massive neutrinos are evolved with the massless
hierarchy and weighted by 3 p_ncdm in the anisotropic stress (equal to ρ_ncdm while they are relativistic; CLASS's
`tensor_method = massless` approximation). About 10 s on 2 cores (`[Tensors]` timing); settings `tensor_*` in
`params/default.ini`. Flat universes only.

| Check (tests/test_tensors, python/compare_class_tensors.py) | Result |
|---|---|
| Against CLASS, r = 0.1, unlensed tensor TT, EE, BB | 0.1–0.5% for ℓ ≤ 300; EE, BB 0.5% and TT 3% for 300–600 (where tensor TT is < 10⁻³ of the scalar) |
| Lensed total BB (scalar + tensor) against CLASS | 0.1% at ℓ = 50–300, 0.7% at ℓ = 10 |
| Neutrino free streaming (modes entering in the radiation era) | amplitude × 0.8026 (Weinberg 2004: 0.8026) |
| Matter era without anisotropic stress | h = 3 j₁(kη)/(kη)/√6 to 0.2% |
| Horndeski c_M = 0.5 | subhorizon h ∝ 1/(a M*) (WKB) to 1e-3 |

## Isocurvature modes

`f_cdi`, `f_bi`, `f_nid`, `f_niv` (CDM, baryon, neutrino density, neutrino velocity)
switch on isocurvature modes with P_II = f² A_s (k/k_pivot)^(n_I − 1) (`n_cdi`, ...) and correlation
P_RI = c √(P_RR P_II) (`c_ad_cdi`, ...; CLASS's parameters and sign convention, Σc² < 1; the isocurvature modes are
uncorrelated with each other). The correlation matrix is Cholesky-factored into independent components, each a
perturbation solve with a mix of adiabatic and isocurvature initial conditions (CLASS's superhorizon series,
Bucher, Moodley & Turok 2000), and the C_ℓ, C_ℓ^φφ and P(k) are summed over components; each active mode adds one
perturbation solve and line-of-sight pass. GR only (`model = lcdm`, `w0wa`, the dark-energy models; in
`dark_scattering`, `ide` and `coupled_quintessence` the dark energy starts adiabatic in the isocurvature modes); `python/params.py` passes the
modes to CLASS (`ic = ad,cdi,...`) so `python/compare_class_spectra.py` compares them directly (`--precise` for NIV).
Example: `params/isocurvature.ini`.

`f_axi` (`n_axi`, `c_ad_axi`) is the density isocurvature of the ultralight axion of `model = axion` (axionCAMB's
axion isocurvature): the frozen field starts with δρ_ax/ρ_ax = S and the rest unperturbed. Or `ax_log10_Hinf`, the
Hubble rate of inflation in GeV, which sets it from the field fluctuation δφ = H_inf/2π: f_axi² A_s = H_inf²/(π²φ_i²)
(φ_i the initial field in reduced Planck masses), n_axi = 1 − r/8 with r = 2H_inf²/(π²A_s M_pl²), uncorrelated.
Against axionCAMB (m = 10⁻²⁵ eV, 10% of the dark matter, `ax_switch_mH = 3`): the transfer functions of the mode to
3e-3, the C_ℓ to 3e-3 in shape; axionCAMB's amplitude is larger by 1/h² (its `phiinit` is h times the field).

| Check (tests/test_isocurvature) | Result |
|---|---|
| Pure modes against CLASS (fine sampling, `l_max_scalars` = 1500), 10 ≤ ℓ ≤ 600 | CDI, NID < 5e-4 in TT and EE; NIV ~1e-3 (CLASS's NIV at ℓ = 2 is not converged) |
| f = 1, n = 1.1, c_ad = 0.3 with the adiabatic mode, `precision = fast` | TT, EE, TE < 3e-3 (CDI, NIV); NID with massive neutrinos at the adiabatic level |
| Decomposition, initial entropy, independence of x_start | exact; S_c = −1; < 1e-6 (CDI), < 1e-3 (NID, NIV) |
| CDI in `dark_scattering`/`ide` (zero coupling) and `coupled_quintessence` (β = 0) | ds = ide (identical); cq = ΛCDM to 2e-6 |

## Fast precision preset for parameter fits

`precision = fast` (in a file or on the command line) sets the
precision parameters to values tuned for CMB likelihoods: lensed TT, EE, TE to ℓ = 2500 in ~13–16 s instead of
~70 s (2 cores), with Δχ² ≈ 0.2 relative to a high-precision run for Planck-like noise (f_sky = 0.6,
33 μK·arcmin, 7′ beam; the defaults give 0.02). The main saving is a log-linear k-grid (`pert_dk_max`: the CMB
sources oscillate in k with period ~2π/r_s, so above k ≈ 0.03/Mpc a linear spacing of 0.004/Mpc is enough;
112 modes instead of 400); the rest are a coarser stored x-grid, `lmax_nu = 16`, `ode_abserr = 1e-6` and a
coarser line-of-sight grid. Explicit precision parameters override the preset. `python/precision_scan.py`
computes Δχ² of any run against a reference (see its header for the reference settings used).

| Setting (Planck 2018 ΛCDM) | Time | Δχ² (Planck noise) | Δχ² (cosmic variance) |
|---|---|---|---|
| default | 70 s | 0.02 | 5.4 |
| `precision = fast` | 13–16 s | 0.22 | 5.8 |

## Models given by expressions

`coupled_quintessence_general` (`cq_V`, `cq_A`) and `horndeski_lagrangian` (`lagrangian_K`, `lagrangian_G3`,
`lagrangian_G4`, `lagrangian_shoot`) take their functions as text in `phi` (alias `f`), `X` (Horndeski) and the
parameters `p0` … `p9`, whose values are `cqg_p0` … / `hl_p0` …. The syntax is
SymPy's `ccode` (`pow(phi, 2)`, `exp`, `log`, `sqrt`, `sinh`, `atan`, …; also `^`, `**`, `pi`, `E`), parsed once
(Background/Expression.h) and evaluated with first and second derivatives by forward automatic differentiation, so no
derivative has to be written. The expressions are fixed in a run and the parameters are ordinary model parameters:
`./mcmc` samples them (`sample_hl_p2 = …`) and the background is solved again at every point. A non-minimally
coupled field `K = X - V0 u(phi)`, `F(phi) = (Q0 + exp(phi))/(Q0 + 1)` is

```
model = horndeski_lagrangian
lagrangian_K = X - p3*(p0*phi + p1 + pow(phi, 2))
lagrangian_G4 = ((p2 + exp(phi))/(p2 + 1))/2
lagrangian_shoot = p3          # V0, adjusted for E(0) = 1
hl_attractor_ini = 1           # at rest at phi = 0 at a = hl_a_ini, started on the solution that joins that
```

**Where the solution starts.** The initial conditions are set at `hl_a_ini`, and the solution is integrated back from
there to `hl_a_back` (default 1e-9), where it and the table of the α's start. The perturbations (from `pert_x_start` =
−18, a = 1.5·10⁻⁸) and the stability check (from a = 3·10⁻⁷, or `hl_stability_a_min`) read the α's from this table and
get none before its first point: that is an error naming `hl_a_back` and `pert_x_start`, not an extrapolation. (The
α's used to be faded as a before the table, which is not the solved theory: for a kinetic-braiding model with the
table from 10⁻⁶ the full-CMB χ² was 10⁶, with the low-ℓ TT likelihood infinite; with the table from 10⁻⁹ the change of
the spectra relative to ΛCDM agrees with hi_class, given the same α's and dark-energy density, to 0.09% in TT, 0.4% in
EE and 0.8% in lensing for five models.) A solution that breaks down on the way back is no solution: the model is not
defined that early. The attractor start (`hl_attractor_ini = 1`) is not integrated back either (its decaying mode
would grow): its table starts at `hl_a_ini`, and before it, where the field is on the radiation-era solution φ′ ∝ a,
the α's continue to zero as a (with M*² − 1 and R_x), the one extrapolation that is kept. A start from rest (`hl_dphidlna_ini = 0` without
the attractor) is not continued back either (a_ini would become a turning point): its table starts at `hl_a_ini`, and
the α perturbations, singular at rest, need `hl_attractor_ini = 1` (or `hl_dphi_perturbations = 1`) in any case.
`hl_a_back = 0` (or ≥ `hl_a_ini`) starts the table at `hl_a_ini`, which then must be before the perturbations. `horndeski_table` follows the same rule: its table (horndeski_frontend.py: from a = 10⁻⁸) must start
before the perturbations.

Starting a field at rest at a = 1e-6 needs care with the perturbations: the alpha variable v = −δφ/φ′ is singular at
rest; `hl_attractor_ini = 1` starts the field at φ_ini − y with dφ/dlna = y on the radiation-era solution φ′ ∝ a,
which is the solution from rest at φ_ini once the decaying mode a_ini/a has gone (the expansion agrees to 1e-5;
starting at φ_ini instead shifts the field by y and, for a benchmark of the theory scan, H(z) by 4e-4). Where the
background field turns round (φ′ = 0) the alpha parameterization is singular (it divides by D ∝ φ′²);
`hl_dphi_perturbations = 1` (G₃ = 0 only) evolves δφ itself instead (Perturbations/PerturbedFieldEquation_ScalarTensor.h,
equations derived in `python/derive_scalar_tensor_dphi.py`).

`coupled_quintessence_general` is V = V₀u(φ) coupled to the CDM through m ∝ A(φ), β(φ) = −d ln A/dφ, with its own
classes (Background/BackgroundModel_CoupledQuintessenceGeneral.h, Perturbations/…CoupledQuintessenceGeneral.h), so
`coupled_quintessence` (the exponential case, also behind `fading_dark_sector` and the N-body codes) is unchanged; the
exponential u and A reproduce it. The field is at rest at `cqg_phi_ini` at `cqg_a_ini`. A field held until then has its
force switched off before, which the perturbations do not follow adiabatically (2% in the super-horizon time-shift
relation); by default (`cqg_held = 0`) the field is evolved from e⁻²⁵ from φ_ini − 2y on the radiation-era solution,
the same solution after a_ini (time-shift relation to 4e-4). For the benchmark in `params/coupled_quintessence_general.ini`
the full-CMB χ² changes by 0.02 between the two, but by 4 if the field is started at rest at e⁻²⁵ instead of 1e-6
(θ* moves by 1.5e-4): the start is part of the model. `cqg_today = 1` normalizes as `coupled_quintessence` (Ω_cdm and
Ω_φ today) instead of the early CDM density with V₀ shot for E(0) = 1.

## Comparing the models

Models beyond ΛCDM: `./cmb params/musigma.ini`, or `model=<name>` plus its parameters on the command line. To
compare all models with ΛCDM (H(z), C_ℓ^TT, C_ℓ^φφ, P(k); ~70 s per model on 2 cores):

```
for m in "lcdm" "musigma model=musigma mu0=0.3 Sigma0=0.1" "ndgp model=dgp dgp_lcdm_background=1" \
         "sdgp model=dgp Omega_rc=0 dgp_branch=1" "quintessence model=quintessence quint_lambda=1" \
         "jbd model=jbd bd_omega=100" "fr model=fr fR0=1e-5 pert_k_max=1" \
         "coupled_quintessence model=coupled_quintessence" "dark_scattering model=dark_scattering" \
         "cubic_galileon model=cubic_galileon" "horndeski model=horndeski hd_cK=1 hd_cB=0.6 hd_cM=0.3" \
         "ede model=ede ede_fEDE=0.12 ede_log10zc=3.56 ede_theta_i=2.83" "ide model=ide"; do
  set -- $m; name=$1; shift
  ./cmb lensing=true transfer_ells= output_dir=data/models/$name "$@" > data/models/$name.log; done
python3 python/plot_models.py                # data/models/models.png
```

## The k-range of the line of sight

The line-of-sight integration runs over the perturbation k-range unless `los_k_max` is set. When `pert_k_max` is
raised only for P(k) (f(R) above: 1/Mpc), `los_k_max = 0.3` keeps the C_ℓ cost of the default run (as in
`params/fr.ini`). Do not set it much lower than the default for the C_ℓ: the check k_max r_* > ℓ is only a minimum
(ℓ ≤ 500 needs 0.1/Mpc for 2% in TT, and 0.045/Mpc gives 47%).
