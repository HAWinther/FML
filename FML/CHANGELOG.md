# Changelog

All notable changes to FML. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The entries below are relative to upstream commit `f9f666a` (April 2026).

## [Unreleased]

### Memory of the Zel'dovich field in redshift space
- `compute_zeldovich_hybrid_bias_multipoles` (`hybridbias_zeldovich_field` with `hybridbias_rsd`) reserved Nmesh times too much
  memory for the points: ~350 GB for 256^3 particles, now 19 GB for the whole run. The results are unchanged.

### Halos on the lightcone found at mid-step
- `plc_halos_midstep = true` (new default) in `SimulationCode`: the lightcone halos are found with the particles in the middle of
  the step, not at its start, where on average half a step of growth is missing (1-3% fewer halos with >= 20 particles, 3-8%
  with >= 300, for 40 steps to z = 0). `plc_halos_midstep = false`: as before.

### Reading lightcone particles
- `GadgetReader::set_periodic_wrap(false)`: read positions outside the box as they are, e.g. lightcones with replicas. By default
  the reader moves them by one box length: particles between one and two box lengths away were read at the wrong position without
  an error. Set the fields to `{"POS", "VEL"}` for the lightcone files of `SimulationCode`, which have no IDs.

### The k-range of the bispectrum
- `bispectrum_kmin` and `bispectrum_kmax` (h/Mpc) in `SimulationCode` and `SnapshotAnalyzer`: `bispectrum_nbins` bins of equal
  width between these edges, e.g. the shells of the Quijote bispectra. Default: as before.

### Simulations in the Newtonian gauge
- `ic_newtonian_gauge = true` and `force_newtonian_gauge = true` in `SimulationCode` (use both): the initial particles are
  displaced to the Newtonian gauge and the Poisson equation is screened, -1/k^2 -> -1/(k^2 + k_s^2) (arXiv:1602.07699). The
  same positions as from displacing the output of a standard run.
- `newtonian_gauge_first = true` in `SnapshotAnalyzer`: displace the particles before the other analyses.

### `SnapshotAnalyzer`: matched halos with two mass definitions
- `halomatch_reference_mass_definition` (`fof` or `so`): the mass of the reference halos, e.g. FoF masses against M_200m. Empty: as
  `halomatch_mass_definition`.

### Time stepping: DKD and Yoshida's method for Quinn and FastPM
- `timestep_algorithm = "DKD"` or `"Yoshida"` (4th order, three forces per step, one substep back in time) in `SimulationCode`
  and `FML/NBody/TimeStepping.h`, for tests. KDK is unchanged. In PM runs Yoshida's method is less accurate than FastPM at the
  same number of forces.

### Velocity correction of PM halos
- `velocity_kick = true` in `SnapshotAnalyzer`: random velocities that give the particles in PM halos (and outside) the velocity
  dispersion of a converged simulation, from a table measured with `velocity_kick_mode = "measure"`, scaled to the cosmology.
  Works with relaxed FoF, MPI and OpenMP. Library: `FML/Analysis/VelocityKick.h`.
- `velocity_kick = true` in `SimulationCode`: the same at every output on a copy of the particles, after PGD.
- `pgd = true` in `SnapshotAnalyzer`: PGD of the particles before the analyses. Library: `FML/Analysis/PGDCorrection.h`.
- `pgd = true` in `SimulationCode`: PGD at every output on a copy of the particles (`pofk_pgd_z<z>.txt`, `gadget_pgd_z<z>`).

### `SimulationCode`: the force from one mesh (`force_one_mesh`)
- `force_one_mesh = true`: the density mesh becomes the potential and the finite differences (2, 4 or 6 points) are taken at
  the particles: one mesh and two Fourier transforms per step instead of four and four. Order 4 is the force of
  `force_gradient_kernel = discrete_4pt`: the same P(k) with FastPM, COLA and linear massive neutrinos. GR only, no force
  interlacing, NUFFT or neutrino particles. Off by default. Library: `KickParticlesFromPotential` in `NBody/NBody.h`.

### Gaussian random fields: P(k) is evaluated exactly
- `generate_gaussian_random_field_fourier` used a spline of P(k) from k = 0, which is wrong close to the fundamental mode for
  a steep P(k) (e.g. k^-2). The initial conditions change where the spline was inaccurate: P(k) by up to 0.3% with 32^3
  modes in 64 Mpc/h, ~1e-5 in 500 and 2000 Mpc/h.

### `SnapshotAnalyzer`: measurements with the velocities of a reference
- `compare_use_reference_velocities = true`: before all measurements every particle gets the velocity of its partner in the
  reference snapshot, to tell errors of the positions from those of the velocities.

### `SnapshotAnalyzer`: redshift-space multipoles without virial motions
- `bulkvelocity = true`: P0, P2, P4 with the velocity of the (relaxed) FoF halo for the particles in halos (as in the hybrid bias
  model of arXiv:2109.08699), or with the velocity field smoothed over R for all particles. Library:
  `FML/Analysis/BulkVelocities.h`.
- `hybridbias_rsd_bulkvelocity = true`: the redshift-space multipoles of the hybrid bias spectra also with these velocities
  (`hybridbias_rsd_halo<i>_z*.txt`, `hybridbias_rsd_smooth<i>_z*.txt`).

### `SnapshotAnalyzer`: galaxies in halos (HOD) and their power spectra
- `hod = true`: galaxies in the halos of `fof` or `halo_catalogue` with the occupation of Zheng et al. (2007) (`FML/HOD`),
  their P(k) in real space and P0, P2, P4 in redshift space, averaged over `hod_nrealizations` (`galaxypofk_z<z>.txt`), and
  optionally the galaxies (`galaxies_z<z>.txt`). Satellites: NFW and Gaussian velocities from the mass of the halo.
- `hod_satellites = "particles"`: satellites on random particles within the radius of the halo, with their velocities.
- `hod_number_density`: log10 Mmin, M0 and M1 shifted together until the expected number density is this.
- `hod_reference_catalogue`: masses by abundance matching with the halos of a reference simulation, ranked by the mass
  chosen with `hod_mass_definition` and `halo_so_definition`. Library: `FML/Analysis/GalaxyMocks.h`.

### `SnapshotAnalyzer`: clean SO masses of a low overdensity
- `fof_so_clean_definitions`, e.g. `{"100m"}` with `fof_so_definitions = {"200m", "100m"}`: halos inside R_100m of a more
  massive halo pick up its mass, which spoils a ranking by M_100m. They get the median M_100m of halos with the same M_200m
  (`clean_so_masses` in `FML/Analysis/Halos.h`). Halos without M_200m get no M_100m. Off by default.
- `halo_so_definition` and `halo_mass_ratio_table`: `halopofk`, `haloprofile` and `halomatch` with another SO mass than the
  first, e.g. M_100m, and its conversion with the median ratio measured in a converged run (`fof_so_mass_ratio = true`).
- `halomatch`: also the median ratio of the velocity dispersions of the matched halos (two more columns).

### `SimulationCode`: the scale-dependent kick for BullFrog and PowerFrog
- `timestep_scaledependent_kick = true` now also works with `timestep_method = BullFrog` and `PowerFrog`: the linear
  growth D(k, a) of f(R), massive neutrinos, ... is followed exactly at every k for any number of steps, and the
  velocities at the outputs are those of the growing mode (from two steps before an output). The factors of all the
  steps till the next output are computed together. FastPM is unchanged. Tested in `tests/test_models.cpp`.

### `SimulationCode`: paired simulations with fNL had the opposite fNL
- `ic_reverse_phases = true` with `ic_random_field_type = "nongaussian"` changed the sign of the whole initial field, also
  of its fNL part, which gives the partner with -fNL. Now the phases of the Gaussian field are reversed and fNL is the
  same. Pairs run before with fNL != 0 are not pairs. Gaussian IC are unchanged.
- `tests/check_nongaussian.py`: the bispectrum responds in the same way to fNL in both (ratio 0.99; it was -0.99).

### `SimulationCode`: enforced LPT trajectories with scale-dependent COLA on several tasks
- `simulation_enforce_LPT_trajectories = true` with scale-dependent COLA stopped with an error on more than one task: the
  particles were not sent to the task of their new position. This is now done for every CDM/baryon species. With 1, 2 and
  4 tasks P(k) is identical, and nothing changes on one task or with the usual COLA.

### `SimulationCode`: an empirical boost of the force on small scales
- `force_correction_filter = true`: the density of the force is multiplied by a function of k and sigma8(a) with four
  numbers, fitted to a better simulation (`ForceCorrection.h`). Off by default.

### `SnapshotAnalyzer`: halos against a reference simulation, simulations with opposite phases
- `halomatch = true`: the halos (of `fof` or `halo_catalogue`) against a reference catalogue with the same phases: counts,
  mass ratio, distance and velocity difference of mutual nearest neighbours, and the mass calibration by abundance
  matching (`FML/Analysis/HaloMatching.h`). The offset between the lattices of two codes is measured and subtracted.
- `phasepair = true`: the first- and second-order parts of displacements and velocities from two simulations with
  opposite initial fields, compared with a reference pair (`FML/Analysis/PhasePairs.h`).

### `SnapshotAnalyzer`: the Newtonian gauge
- `newtonian_gauge = true`: moves the particles from the coordinates of the simulation (N-body gauge) to those of the
  Newtonian gauge and measures P(k) before and after (`FML/Analysis/NewtonianGauge.h`). Agrees with CLASS to 0.3% for
  5e-4 < k < 2e-3 h/Mpc at z = 0, 1 and 3 (0.45% for the density at z = 0).

### SO halos: which of two halos on the same SO center is kept, `halopofk` at the SO centers
- The SO sphere of a small FoF halo next to a big one can move to the center of the big one. Both then have the same SO
  mass and the one with the lower ID was kept (`so_overlap`), also if it was the small one. Now the one with more FoF
  particles is kept (`SnapshotAnalyzer`, `SimulationCode`). Only the overlap flags change: for 1 pair in two boxes of
  80 Mpc/h with 96^3 particles (~2100 halos each).
- `SnapshotAnalyzer`: `halopofk` samples by SO mass are at the SO centers (they were at the FoF positions).
- `check_snapshot_analyzer.py`: SO masses, overlap flags, spectra and profiles by SO mass against numpy.

### `SnapshotAnalyzer`: halo power spectra, halo profiles and the shot noise of a lattice
- `halopofk = true`: P_hh and P_hm of halo samples selected by particle number or number density. `haloprofile = true`:
  stacked density, radial velocity and velocity dispersion profiles (`FML/Analysis/HaloStatistics.h`). The halos of `fof`,
  or of a catalogue (`halo_catalogue`).
- `shotnoise = true`: the shot noise of particles that started on a lattice, measured with a sublattice and estimated
  with a checkerboard (`FML/Analysis/LatticeNoise.h`).

### `SnapshotAnalyzer`: comparison with a reference snapshot (`compare`), halo counts (`fof_count_npart`)
- `compare = true`: P, P_ref, the cross spectrum, P / P_ref - 1 and 1 - r^2 of a snapshot and a reference with the same
  initial phases (`FML/Analysis/Comparison.h`). Different particle numbers and file formats are fine. The offset of each
  particle lattice is subtracted (from the IDs). `compare_particles = true`: also the rms differences of the
  displacements and velocities particle by particle.
- `fof_count_npart = {50, 100}`: the number of halos with at least that many particles.

### Accurate density of the massive neutrinos: `ncdm_fluid_k_min`
- `Cosmology`: the fluid approximation of the massive neutrinos (as CLASS, above k eta = `ncdm_fluid_trigger`) has the
  adiabatic sound speed, which makes delta_nu up to a factor 2.7 too small at large k (P_cb and P_m are right to 0.5%).
  `ncdm_fluid_k_min` > 0 keeps the full hierarchy below this k [1/Mpc] and uses a fluid with the sound speed of
  free-streaming neutrinos above it. Default 0 in the solver (no change), 0.2 in `SimulationCode`, which uses delta_nu itself
  (IC, linear neutrinos): its runs with massive neutrinos and `ic_type_of_input = "internal"` change.
- Table of the accuracy against CLASS in `EinsteinBoltzmannSolver/OPTIONS.md`; checks in `test_massive_neutrinos`.
- `SimulationCode/input/transfer_tables/lcdm_nu0.1`, `0.2` and `0.4` remade with it: delta_nu up to 2.8 times larger, delta_cb
  up to 0.2%. The regression cases with massive neutrinos change. With linear neutrinos of 0.4 eV P(k) at z = 0 changes by
  0.1 - 0.4%.
- `--write-transfers` writes `ncdm_fluid_k_min` in the header of tables with massive neutrinos, and reading tables of the
  internal solver without it gives a warning: they were made before and have to be remade (`check_internal_transfers.py`).

### Background: universes that recollapse in the future
- A closed universe with dark energy that decays (w0wa with Omega_K < 0 and wa < 0) has E^2 < 0 after its turnaround. The
  times and distances are tabulated to a = e^5 (`SimulationCode`: a = 100), so this put nan in their splines and with it at
  every a: the Einstein-Boltzmann solver and the internal transfer functions of `SimulationCode` stopped with an ODE error,
  and distances were nan. `ComponentBackground` now ends its range shortly before the turnaround (`x_max()`,
  `x_turnaround()`; `BackgroundCosmology::get_x_end()`), and `info()` of the solver prints the maximum scale factor.
  E^2 <= 0 before today (a bounce, no Big Bang) is an error. Nothing changes for other universes (bitwise).
- Checks: a_max and t(a) of the closed matter universe (cycloid) in `Background/tests/test_models`, the Einstein constraints
  in `test_w0wa`. P(k)/P_LCDM and TT for (w0, wa, Omega_K) = (-0.75, -0.9, -0.02) agree with CAMB as well as closed LCDM does.

### SimulationCode: the shot noise was not subtracted from the total matter P(k) without neutrino particles
- `pofk_*_total_z*.txt` with linear or SuperEasy massive neutrinos, or the N-body gauge source, said ShotnoiseSubtracted
  = true (`pofk_subtract_shotnoise`) but contained the noise. Now (1 - f_nu)^2 / N is subtracted, for SuperEasy the noise
  times the square of its k-dependent factor. Checked with 0.4 eV, 64^3 particles in all three cases: old - new is this, only
  the `_total_` files change, and nothing does without the subtraction.

### `w0wa`: dark-energy perturbations (default changed: PPF)
- `Cosmology`: the model `w0wa` had smooth dark energy. `w0wa_perturbations = 1` (new default): PPF (Hu 2008,
  arXiv:0801.2433; Fang, Hu & Lewis 2008, arXiv:0808.3125; f_zeta = 0, c_Gamma = 0.4 c_s as CAMB), for any w(a), also
  crossing -1; `= 2`: a fluid (an error if w reaches -1); `= 0`: smooth, the old results. `w0wa_cs2` (1): the rest-frame
  sound speed squared. Outputs `delta_de` and `q_de` (PPF) or `v_de` (fluid). w0 = -1, wa = 0 is LCDM to the last digit.
- P(k)/P_LCDM at z = 0 for k = 2e-4 to 1e-2/Mpc within 5e-5 of CAMB 2 (PPF, also crossing -1; fluid, also cs2 = 0.1), TT within
  ~3e-4. Smooth dark energy was off by tens of % at k = 2e-4 h/Mpc, 0.2 - 0.5% at 1e-3 and ~0.5% in TT at ell = 2; nothing
  changes for k > 0.05/Mpc (3e-9).
- Everything that uses the solver's `w0wa` gets it: `CosmologyFitting` and the internal transfer functions of
  `SimulationCode`, where the options are `cosmology_w0wa_perturbations` (0 for the old ones) and `cosmology_w0wa_cs2`
  (new parameters: with w0waCDM parameter files without default values need them, and `tables` made before for w0waCDM
  must be made again). The N-body gauge source includes the dark energy.
- `tests/test_w0wa` (30): CAMB, LCDM limit, constant-w fluid = `dark_scattering` with ds_xi = 0 (4e-14), the Poisson and
  momentum constraints (< 1e-6, with curvature and massive neutrinos), the N-body gauge growth, errors.

### BullFrog converged to a wrong answer with massive neutrinos and DGP-type models
- `SimulationCode`: the kick of BullFrog is built from D1 and D2 and assumes that both have the same source. With massive
  neutrinos (1 - f_nu at second order, ~1 for the large-scale D1) and a nonlinear 2LPT source (DGP, Galileons,
  Horndeski) the nonlinear P(k) converged to a wrong answer (0.4 eV: -6% at k = 0.8 h/Mpc, z = 0, for 10 to 160 steps;
  now +0.03% with 40). BullFrog gets a D2 with the source of D1. Unchanged: IC, COLA, Quinn, Tassev, FastPM, PowerFrog
  (D1 only), and BullFrog in LCDM, w0wa and f(R) without neutrinos.
- `StepFromBigBang`: the same bug in `bullfrog`, `lpt3` and `hybrid` when the growth equations have another source at
  second or third order than at first; `growth_from_LPTGrowthFactors` now solves them with `source_1`. `lpt3` refuses a
  second-order source N != 1 (its third order is that of GR). `test_sfbb sources`: 5 checks (4 fail on the old code).

### Time stepping: PowerFrog
- `timestep_method = "PowerFrog"` in `SimulationCode` and `TimestepMethod::PowerFrog` in `FML/NBody/TimeStepping.h` (List & Hahn
  2024, arXiv:2301.09655): the step of BullFrog with another kick, Zel'dovich consistent, second-order accurate and with the 2LPT
  limit at early times. Needs only D1. Not with COLA or several species.

### SO halos: small halos next to big ones
- `fof_so_grow_radius_factor` (2) in `SimulationCode` and `SnapshotAnalyzer`: the outermost crossing of the density threshold is
  searched within this times the initial radius (doubled while the density inside is above the threshold). Before, a small halo next
  to a big one often got more than the mass of the big one: n(> 1e14 Msun/h) was 76% too high for M_200m in a 512^3
  Gadget-4 snapshot. 0: as before.

### Friends-of-friends: threads and large messages
- `FoFDomain`: the linking, packing and ID write-back run with OpenMP, and the boundary particles are exchanged in pieces of
  ~256 MB, without the limit of 2 GB per message. `FML_FOF_PROFILE` in the environment prints the time and memory of each phase.

### `coupled_quintessence_general`: coupled quintessence with V and the CDM coupling given as expressions
- `Cosmology`: V = V0 u(phi) coupled to the CDM through m ~ A(phi), with u and A expressions in phi and p0 ... p9
  (`cq_V`, `cq_A`, `cqg_p0` ...; Background/Expression.h), beta(phi) = -dlnA/dphi and its derivative in the
  perturbations (delta_c' gains -beta_phi phi' delta phi, the Klein-Gordon equation +3 beta_phi rho_c delta phi / E^2).
  The field at rest at `cqg_phi_ini` at `cqg_a_ini`, evolved from e^-25 on the solution that joins that start
  (`cqg_held = 1`: held, its perturbation too); the early CDM density and V0 shot for E(0) = 1 (`cqg_today = 1`: as
  `coupled_quintessence`). Precision options `cqg_points_per_efold`, `cqg_rtol`, `cqg_atol`, `cqg_future`, `cqg_V0_guess`.
- Separate classes (Background/BackgroundModel_CoupledQuintessenceGeneral.h: GeneralCoupledDarkSector and its species;
  Perturbations/PerturbationModel_ and SpeciesPerturbation_CoupledQuintessenceGeneral.h), so `coupled_quintessence`,
  `fading_dark_sector` and the N-body codes that use CoupledDarkSector are unchanged; Einstein-Boltzmann solver only.
- `tests/test_coupled_general` (19): the exponential u and A reproduce `coupled_quintessence` (Hp to 2e-16, Phi and
  delta_cdm to 7e-10); a non-exponential potential with a field-dependent coupling: E(0) = 1, the CDM scaling, rho' and
  rho'' against finite differences, the field against a cosmic-time integration, the Einstein constraints and the
  super-horizon time-shift relation (which needs the beta_phi terms); massive neutrinos. `params/coupled_quintessence_general.ini`.
  From Kazuya's theory-scan patches, where it generalized CoupledDarkSector itself.

### `planck_camspec_lite_TTTEEE` (CamSpec-NPIPE-lite)
- `CosmologyFitting`: CamSpec-NPIPE-lite (Jense, Vina Bertran et al., arXiv:2510.09430), the foreground-marginalized
  compression of CamSpec PR4, as Cobaya's `camspec_npipe_lite`: D_ell of TT (30-2500), TE and EE (30-2000), 6413
  multipoles with their covariance; nuisance parameters A_planck, calTE, calEE only, so a call costs as much as plik_lite
  (0.03 s). `_TT`, `_TE`, `_EE`, `_TTTE` use those spectra (cut covariance). Whitened residuals for Gauss-Newton. Data:
  `python/convert_camspec_npipe_lite.py` (downloads the release file, 320 MB, and writes
  `external/planck_npipe_camspec_lite/`, not tracked). `tests/test_camspec_lite`: chi^2 = numpy's to 1e-7 for all
  spectra and the subsets, with calibrations.
- Check: LCDM Gauss-Newton fit to the lite TTTEEE likelihood with a tau prior (2 iterations, 6 min on 2 cores):
  chi^2 = 6741.9 (the paper's Table 2: 6742.75), omega_b = 0.02218 +- 0.00013, omega_cdm = 0.1199 +- 0.0011,
  100 theta_MC = 1.04076 +- 0.00025, n_s = 0.9623 +- 0.0044 (Table 3: 0.02218 +- 0.00014, 0.1199 +- 0.0012,
  1.04077 +- 0.00026, 0.9622 +- 0.0046).
- `params/mcmc_camspec_lite_desi_dovekie_lcdm.ini` and the full-CamSpec version `params/mcmc_camspec_desi_dovekie_lcdm.ini`
  (the Gauss-Newton benchmark). From Kazuya's theory-scan patches.

### `log10_hl_phi_ini`, `log10_hl_rho_frac_ini`: sampling aliases for `horndeski_lagrangian`
- `CosmologyFitting`: `hl_phi_ini = 10^log10_hl_phi_ini` and `hl_rho_frac_ini = 10^log10_hl_rho_frac_ini`, for initial
  conditions that span decades (sampled and stepped in log10); sampling both an alias and its parameter is refused.
  `tests/test_fitting`. From Kazuya's theory-scan patches.

### `horndeski_lagrangian`: a reduced Horndeski theory given by its Lagrangian, solved at every parameter point
- `Cosmology/Background/Expression.h`: text expressions in phi, X and p0 ... p9 (SymPy ccode syntax), parsed once and
  evaluated with first and second derivatives (forward automatic differentiation). String model parameters
  (`CosmologyParameters::model_functions`; parameter-file keys `lagrangian_K`, `lagrangian_G3`, `lagrangian_G4`,
  `lagrangian_shoot`).
- `horndeski_lagrangian`: K(phi, X) - G3(phi, X) box phi + G4(phi) R solved in C++ at every parameter point, with massive
  neutrinos, one parameter shot for E(0) = 1; its H(a) as a tabulated dark energy and the alphas (Rx without
  cancellation) for `PerturbationModel_Horndeski`, so `./mcmc` can sample the Lagrangian's parameters. Initial conditions
  at `hl_a_ini`: dphi/dlna, the radiation-era solution (`hl_attractor_ini`), or the scalar's density fraction
  (`hl_rho_frac_ini`, `hl_phidot_sign`); the solution is integrated back to `hl_a_back` (default 1e-9; starts from
  rest and on the attractor are not continued back: the attractor's table continues the alphas as a), where the table
  starts. Stability over [`hl_stability_a_min`,
  `hl_stability_a_max`]. `hl_dphi_perturbations = 1` (G3 = 0): the perturbations for delta phi
  (`PerturbedFieldEquation_ScalarTensor.h`, equations from `python/derive_scalar_tensor_dphi.py`), regular where the
  background field turns round. Precision options `hl_points_per_efold`, `hl_rtol`, `hl_atol`, `hl_x_end`,
  `hl_require_x_end`; `ODESolver::set_max_steps(n)` (a solution running into a singular point fails instead of taking ever
  smaller steps).
- No alphas before the table: `TabulatedHorndeskiAlphas` (also `horndeski_table`) stops with an error when the alphas are
  needed before the table's first point, naming what to change, instead of fading them as a (kept only for the
  attractor start, `hl_attractor_ini`, whose alphas do vanish as powers of a there). That extrapolation is not
  the solved theory: for the kinetic-braiding model of Calderon & Linder (arXiv:2611.07035) with the table from 1e-6 the
  full-CMB chi^2 was 1.2e6 with an infinite low-ell TT likelihood, and for another model of the scan low-ell TT changed by
  a factor 5.7. With the table from 1e-9 hi_class (mochi_class, reading the same alphas and dark-energy density) agrees
  with the change relative to LCDM to 0.09% in TT (ell <= 2000), 0.4% in EE and 0.8% in lensing for five models.
  `TabulatedHorndeskiAlphas::set_stability_x_min/_max`, `AlphaFunctions::stability_x_min/_max`.
- Ported from Kazuya's theory-scan patches (the model, its scan options, the delta phi perturbations, the table guard and
  the hi_class comparison), with the table start made a default and the error the rule for both table models.
- Tests: `Background/tests/test_expression`, `EinsteinBoltzmannSolver/tests/test_horndeski_lagrangian` (against
  horndeski_frontend.py for Brans-Dicke, K-mouflage and the cubic Galileon to 1e-5 or better, = `horndeski_table` for the
  cubic Galileon C_ell^TT to 3e-6, = `quintessence`, massive neutrinos, the delta phi perturbations, `hl_a_back` and the
  error), `test_horndeski_table` (a table starting after the perturbations is an error). `params/horndeski_lagrangian.ini`;
  OPTIONS.md "Models given by expressions".

### DESI DR2 compressed CMB likelihood: `desi_cmb`
- `CosmologyFitting`: `DESICompressedCMB` (likelihood name `desi_cmb`): theta_*, omega_b and omega_bc = (Omega_b +
  Omega_cdm) h^2 from Planck PR4 CamSpec + low ell (DESI DR2 BAO paper, Appendix A), with whitened residuals for
  `sampler = gauss_newton`. The full-precision mean (0.01041027, 0.02223208, 0.14207901) and covariance of DESI's Cobaya
  likelihood (the paper prints the mean rounded). theta_* = `Theory::theta_star()`/100; omega_bc =
  `Theory::omega_cb_star()`, (rho_b + rho_cdm) a^3 at z_* (for CDM coupled to a scalar, its density at recombination);
  `Theory::omega_cb()`.
- Check: DESI DR2 BAO + `desi_cmb`, w0wa against LCDM: Delta chi^2 = -7.8 at w0 = -0.45 +- 0.24, wa = -1.62 +- 0.69
  (Gauss-Newton best fit and covariance; DESI: -8.0, w0 = -0.43 +- 0.22, wa = -1.72 +- 0.64). LCDM: H0 = 68.38 +- 0.30,
  Omega_m = 0.3005. `tests/test_residuals`: the model vector, chi^2 of the planck2018 preset 1.9.

### Gauss-Newton best fits (`sampler = gauss_newton`)
- `FML::MCMC::GaussNewton` (MCMC/GaussNewton.h/.cpp): damped Gauss-Newton (Levenberg-Marquardt) maximum of the
  posterior for -2 ln L = |r|^2 + s (whitened residuals of the Gaussian likelihoods + the -2 ln L of the others);
  central or forward finite differences, fast parameters differenced on the cached theory, the slow points of an
  iteration spread over the MPI processes, Gaussian priors as residuals, covariance (J^T J + H_s/2)^-1 at the best fit.
  The Marquardt damping has a floor lambda/proposal^2 (a direction the data hardly constrain is damped too); the prior
  box is handled as an active set (a parameter at a bound whose step points out is held there and the step solved again
  for the others) and the step is projected onto the box component by component.
- `Likelihood::residuals` (whitened residuals) for plik_lite, CamSpec PR4 (chi2 now computed from them), BAO, the SN Ia
  likelihoods (offset at its marginalization value; Cholesky factor of C^-1 made on first use), the Planck distance
  priors and the BBN prior; `GaussianData::residuals`; `PlanckLiteLikelihood::model`.
- `./mcmc`: `sampler = gauss_newton` with `gn_max_iterations`, `gn_tol`, `gn_fd_step`, `gn_differences`, `gn_lambda`,
  `gn_write_system` (g and A of the last Jacobian to `<root>.gn.txt`).
- Tests: `MCMC/tests/test_gauss_newton` (29 checks), `CosmologyFitting/tests/test_residuals`. w0wa with DESI DR2 +
  distance priors + BBN: -2 ln L = 7.4713 in 33 evaluations (1.5 s) against Nelder-Mead's 7.4734 in 327 (15 s).
  From Kazuya's full-CMB scan (Gauss-Newton suggested for it; ported from his patches): plik_lite LCDM in 26 instead of
  117 theory evaluations; CamSpec PR4 + low ell + DESI DR2 + DES-Dovekie (15 parameters) in 65 evaluations, where
  Nelder-Mead had not converged after 25 min.

### GadgetUtils: GADGET-4 HDF5 snapshots with NTYPES < 6
- The HDF5 reader accepts the per-type header arrays (`NumPart_ThisFile`, `NumPart_Total`, `NumPart_Total_HighWord`,
  `MassTable`) with fewer than 6 elements, as GADGET-4 writes them when compiled with `NTYPES` < 6 (e.g. 2 for dark
  matter only); the missing types are zero. Before, such snapshots failed with "No NumPart_ThisFile in the header".
  Test 4 of `GadgetUtils/example/TestHDF5.cpp`.

### AMRDilatonExample: refine where the field varies (the convergence-order checks failed since the example was written)
- The full run (levels to 7 and 8) gave order 1.36 for w and 1.14-1.89 for the force (the "quick" run 1.93): the same
  results at every commit back to e36bf61d, so not a regression. The compensated profile has an underdense ring with
  w ~ 1.04 at r = 0.2, decaying to 1 over the range of the field (0.03 box); refined only within 0.2, that transition
  lay on level 4-5 cells, as large as the range, and its error did not converge and leaked into the measured region
  (r < 0.2) across the coarse/fine interface. In the interior, and at interfaces whose coarse side resolves the range
  (single-level jumps, levels 6-8), the error converges at second order.
- Refined within 0.25: order 2.00 (w) and 1.97 (force) for r = 1 and 3/2; AMR levels 4-7 = uniform level 7 (rms w error
  4.5e-4); 1 and 2 tasks identical.
- `AMRDilatonSolverCosmology::set_coarse_fine_limiter` (default on, as before) to run without the limiter.

### AMR level truncation (Barreira, Bose & Li 2015)
- `AMRMultiGridSolver::set_truncation_level(T)`: solve only on the multigrid level whose finest cells are at refinement
  level T (the truncated leaves, the external fields their volume averages; V-cycles from there, no FAS source) and
  interpolate the field linearly (with gradients) to the finer leaves. A partial solve whose unknowns are all finer than T
  is skipped when the field is that of the last truncated solve. Needs a full hierarchy (checked).
  `get_truncation_vcycle_level`, `get_residual(level)`. V-cycle bottom test robust to a stop level below the start.
- `AMRDGPSolverCosmology::set_truncation_level` (the discriminant is checked on the truncated grid),
  `AMRFofrSolverCosmology::set_truncation_level`; AMRCode `scalar_truncation_level` (any scalar field; a full hierarchy).
- Tests (`AMRDGPExample`): at the finest level identical; the field on the leaves at levels <= T equals a full solve on
  `grid.truncated(T)` with the averaged density to 1e-16; force error vs the exact solution 0.39% (full) / 0.65% (T = 6)
  / 6.9% (T = 5). AMRCode nDGP (64^3 in 128 Mpc/h, levels 6-9): DGP solves 52.6 s (full hierarchy), 31.0 s (T = 7),
  17.6 s (T = 6); P(k) changed by 0.52% (T = 7) / 1.7% (T = 6) for k < 5 h/Mpc at z = 0. T = 8 is slower (sub-step
  solves become truncated full solves); a truncated partial solve and compact hierarchies are left for later.

### AMR f(R): AMRFofrSolverCosmology (Bose et al. 2017 cell solve), f(R) in AMRCode, screened cutoff
- `MultigridSolver/AMRFofrSolver.h`: Hu-Sawicki f(R) on an AdaptiveMPIGrid, the AMR version of FofrSolverCosmology
  (same parameters, background, units and PhiF). Unknown w = |f_R| / |f_R_bar|(a); the cell update solves exactly for
  sqrt(w) (Bose, Li, Barreira et al. 2017, arXiv:1611.09375: the positive root of a cubic for n = 1, a monotone equation
  otherwise), so w > 0 on every level. On a uniform grid = FofrSolverCosmology to 1e-11.
- With the Compton wavelength below the cell size and deep wells (|f_R0| = 1e-6, a = 0.3) the V-cycles stalled (also
  with FofrSolverCosmology on a uniform grid; not changed). `AMRMultiGridSolver::set_coarsest_solve_level`: the V-cycles
  stop at a given refinement level and relax all its cells there; AMRFofrSolver stops at cells of <= 2 Compton
  wavelengths (`set_coarsest_cell_over_compton`): converges (28 V-cycles; stalled stopping at 3.7 Compton wavelengths).
- Screened cutoff (Barreira, Bose & Li 2015, arXiv:1511.08200, their proposal for chameleons):
  `AMRMultiGridSolver::solve(eq, unknown)` (a partial solve with any set of unknown leaves;
  `AMRMultiGridHierarchy::make_active_set`), `AMRFofrSolverCosmology::set_screened_cutoff(w)`: refined leaves with w below
  it in the previous solution are held fixed. F6 at a = 0.3: 3x faster, force unchanged to 2e-8 of its peak.
- AMRCode: `gravity_model = f(R)` (`fofr_fR0`, `fofr_n`, `fofr_epsilon`, `fofr_start_redshift`,
  `fofr_screened_cutoff`). F5, 64^3 in 128 Mpc/h: P_f(R)/P_LCDM at z = 0 within 0.3-0.8% of SimulationCode's exact PM
  solver (same initial amplitude) up to k ~ 2 h/Mpc, lower at z = 1 above k ~ 1 (resolved screening); +70% time. The
  cutoff in the sub-step solves only (held through the whole run it moved P(k) by up to 2%): 0.2% / 0.55% at z = 0.
- `examples/AMRFofrExample.cpp` (uniform = FofrSolverCosmology, refinement convergence against a uniform 128^3 solve,
  deep screening, screened cutoff; the same on 1, 2 and 4 tasks). Docs: book (Multigrid, AMR code), website (AMR page),
  AMRMultiGridSolver.md, AMRCode README and parameterfile.txt. Bose2017 reference: the authors corrected.
- Known: `AMRDilatonExample`'s convergence-order checks of w fail (order 1.36 < the expected ~1.9), also before
  ce24cc12 (fixed below: the test, not the solver).

### DGP multigrid: plaquette stencil for the mixed derivatives (removes the large-scale nDGP P(k) offset)
- `DGPSolverCosmology::set_cross_stencil("plaquette")` (default `"standard"`; the environment variable
  `FML_DGP_CROSS_STENCIL=plaquette` changes the default): in the nonlinear term each phi_ij^2 (i != j) is the mean of the
  squares of the four one-sided (plaquette) mixed differences, built from the same one-step operators as the compact
  phi_ii. The discrete (nabla^2 phi)^2 - (nabla_i nabla_j phi)^2 is then an exact total derivative (zero sum over the
  box) like the continuum one. With the wide stencil of ECOSMOG it has a positive mean (0.47 of its rms on a random
  field) and a k^0 part that suppresses P(k) by a constant 0.25/0.40/0.58% at z = 1/0.5/0 on the largest scales
  (r_c H0 = 1, h = 1 Mpc/h), the offset from linear theory reported for EFT-Ramses, ECOSMOG and MG-AREPO
  (Woodcock et al. 2026, arXiv:2607.24940). With the plaquette stencil it is <= 0.02% and the rest grows as k^2. Same
  27 cells; the Laplacian and the Newton derivative are unchanged.
- `AMRDGPSolverCosmology::set_cross_stencil` (same options and environment variable): `AMRMultiGridSolver` keeps the
  one-sided face differences of every cell (`set_face_difference_field`, `get_face_differences`, lagged within a
  sweep like the gradient field), and `get_plaquette_squares` gives sum_{a != b} f_ab^2 from the differences of those of
  a cell and its face neighbours (centre, 6 face and 12 edge cells; coarse/fine faces as in the Laplacian). On a
  uniform grid exactly the stencil of `DGPSolverCosmology` (box mean of the term 1e-18 of its rms; AMR and uniform
  solutions equal to 1e-9). Across refinement boundaries only approximately a total derivative (levels 3-5, random
  field: mean 0.014 of the rms vs 0.14 standard). `AMRDGPExample`: second order with both stencils.
- SimulationCode: `multigrid_dgp_cross_stencil` (`standard`, `plaquette`) for DGP, CubicGalileon and Horndeski with
  the exact solution.
- `test_multigrid`: the plaquette solve converges (0.8% rms from the standard one on a halo), unknown stencils throw,
  and the box mean of the discrete term is 1e-18 of its rms with the plaquette stencil (0.47 with the wide one); the
  same for the AMR solver on uniform and refined grids, and AMR = uniform solver on a uniform grid for both stencils.
- Docs: the book (Multigrid, DGP; MG simulations), the website (multigrid page, section 6; N-body page, DGP).

### Polyspectra: dealiased bispectrum 3-4 times faster, same results
- `compute_polyspectrum` (and the bin counts): with a padded (dealiasing) mesh, the configurations whose shells' upper
  edges sum to at most 2 pi Nmesh cannot wrap and are summed on the source mesh (the same sum up to round-off); only
  the others on the padded mesh. About 2/3 of the bispectrum configurations for linear bins up to the Nyquist frequency.
- `integrate_configurations`: with all the shells of a batch resident (the default cache), one sweep over the rows of
  the shells (each row of every shell copied to a buffer once) sums every configuration, instead of one sweep over
  three whole grids per configuration (memory bound). `ShellCache::get_bins`, `capacity`.
- SimulationCode: the bispectrum bin counts (they depend on the mesh and the bins only) are computed at the first output
  and reused at the others.
- 128^3 bispectrum, 10 bins, 1 thread: 10.5 -> 3.3 s; SimulationCode, 3 outputs: 30.6 -> 8.4 s (B and N identical in
  the output files). `test_pofk`: the batch count and byte budget checks follow the two mesh groups.

### GadgetUtils: python module libGadgetUtils (pybind11)
- `GadgetUtils/PythonWrapper`: `GadgetReader` / `GadgetWriter` for binary GADGET files and, with `USE_HDF5 = true`,
  `GadgetHDF5Reader` / `GadgetHDF5Writer` (same methods); `is_hdf5_snapshot`, `has_hdf5`, `id_bytes`, `float_bytes`.
  Particles as NumPy arrays (ids (N,), pos (N,3) in [0,1), vel (N,3)); dtypes follow the FML build. Dark matter only
  for now; other particle types (a family in the particle, a types array, OmegaFamilyOverOmegaM) are a straightforward
  extension left for later (see the README).
- Velocities: `read_gadget` returns the peculiar velocity a dx/dt in km/s (sqrt(a) times the file's sqrt(a) dx/dt);
  `write_gadget_single` stores vel * vel_norm, so vel_norm = 1/sqrt(a) writes peculiar velocities back unchanged.
- IDs that do not fit the build's ID type are refused; `get_header` before a read is an error. `make test`: round trip
  (binary, and HDF5 if built with it). Python module by Daniela Saadeh (PR #13).

### AMRCode and AMRMultiGridSolver: 2.7 -> 1.0 kB per particle (symmetron 4.8 -> 1.15 kB), same results
- `AMRMultiGridHierarchy`: the levels, faces, relaxed cells, transfers and cached partial-solve sets of
  `AMRMultiGridSolver`, which depend only on the leaves. Solvers on the same leaves share one
  (`AMRMultiGridSolver(std::shared_ptr<const AMRMultiGridHierarchy>)`) and only hold their fields; AMRCode's potential,
  scalar-field and CDM-potential solvers do. `AMRMultiGridSolver(grid)` still builds its own.
- Compact levels (`AMRMultiGridHierarchy(grid, coarsest_level, true)`, used by AMRCode): the levels between the base
  level and the finest store only the cells near the refined regions instead of a copy of the base grid each (cells
  first stored on a level take their values from the leaves). Built one level at a time, so at most two full levels
  exist. `set_subtract_mean_residual` and `set_gradient_field` (DGP) need a full hierarchy (the default; checked).
- Storage: faces in 5 instead of 20 bytes, 32 bit cell lists, one gradient buffer for all levels instead of one array
  per level, no FAS source or `f0` on level 0.
- `AdaptiveMPIGridTransfer`: 32 bit indices and level differences instead of weights (9 instead of 24 bytes per pair,
  the same weights); `filtered` (the pattern for a subset of the leaves; `restrict_average` then leaves the coarse
  leaves without fine leaves unchanged). `AdaptiveMPIGrid::subset` (kept cells with the ghost pattern restricted to
  them). `memory_bytes()` on both.
- `memory_usage()` on the hierarchy and the solver; AMRCode's log gives the solver memory per particle by part.
- Lower peaks (measured with an instrumented run: the peak was set by temporaries on top of the live data): AMRCode
  frees the old solvers before refining (when the grid changes; `refine_on_particle_count(..., before_adapt)`) and
  before the outputs (`AMRNBodySimulation::release_solvers`, rebuilt at the next force computation); the grid
  (`build_ghost_pattern`, `subset`) and the per-leaf forces keep no spare capacity; the P(k) copies only the
  positions (and masses) and frees the copy before the FFT; the V-cycle temporaries are one set of buffers for all
  the levels instead of one per level held through the recursion. 64^3 LCDM 333 -> 257 MB, symmetron 362 -> 298 MB.
- `TestPartialSolve`: a shared hierarchy, and a compact against a full hierarchy over full and partial solves after a
  new initial guess (identical; caught a bug in development).
- P(k) and snapshots are byte-identical to before (32^3 and 64^3 LCDM, symmetron and dilaton runs on 1 and 2 tasks).
  64^3 in 128 Mpc/h, levels 6-12, one task: peak memory LCDM 731 -> 257 MB, symmetron 1259 -> 298 MB; run time LCDM
  102 -> 94 s, symmetron 140 -> 103 s (solves 25% faster, solver setup 10% slower).

### MCMC: MultiNest-style ellipsoidal bounds in nested sampling
- `NestedOptions::method = "ellipsoid"`: new points drawn uniformly from a union of ellipsoids bounding each cluster's
  live points (Feroz & Hobson 2008; 2-means splitting, expected-volume floor, `enlargement`, `aggressive_split`,
  exact overlaps, the whole cube while it is smaller), rebuilt every `update_every` dead points and stored in the
  checkpoint (format 3). Clustering, local evidences, simulated errors, MPI/thread independence and exact resume as for
  slice sampling. `evidence_tolerance`: MultiNest's stopping rule. `NestedResult::n_ellipsoids`.
- `./mcmc`: `nested_method`, `nested_evidence_tolerance`, `nested_enlargement`, `nested_update_every`,
  `nested_aggressive_split`.
- `tests/test_nested_ellipsoid.cpp`: the evidence and moment checks of mcmc_nested_sampler_20261208.patch (5D
  Gaussian, two modes, 11D correlated Gaussian as a BACCO fit), calibration over seeds, threads and resume. The 11D case
  needs 100× fewer likelihood evaluations than slice sampling; DESI BAO + BBN ln Z agrees with slice sampling.
- Merged instead of the patch's separate `NestedSampler` class, which would have replaced the clustered, MPI and
  checkpointed sampler used by `./mcmc`.

### MCMC: speed blocks, dragging, measured speeds, monitoring, covmats by name, evaluate mode, clustered nested sampling
- Speed blocks: `SampledParameter::speed_block` (any number of speeds; `fast` is block 1), `SamplerOptions::oversample`
  per block; each block's update moves the faster parameters along their regression; per-block scales.
- `measure_speeds` (`measure_block_speeds`): oversampling (t_slow/t_block)^0.4 from timed evaluations (Planck
  plik_lite + A_planck: 50 fast updates per step). `drag` (Neal 2005): dragging of the faster parameters along each
  slow proposal; 2.6 times the slow ESS per slow evaluation when the fast parameters depend nonlinearly on the slow
  ones, no gain for a linear dependence.
- Monitoring: `<root>.progress`, `callback(SamplerProgress)` (can stop the run), stuck-chain detection (`max_tries`,
  default max(1000, 40 d)), exceptions in a chain stop every MPI process with their message.
- Covmats matched by name and aliases (`CovmatMatch`; `./mcmc` reads CosmoMC/Cobaya/Planck names) with validation.
- Checkpoint format 3 (blocks, dragging, measured oversampling); formats 1 and 2 still resume. Two-speed runs give
  the same numbers as before.
- Nested sampling: clustering of the live points as PolyChord (per-cluster volumes and whitening, new points ∝ X_c,
  simulated errors with Dirichlet splits), local evidences of the modes (`cluster_logZ`, errors, `posterior_cluster`).
  Two 0.3/0.7 modes: split every time; ln Z error calibrated (2D: 0.135 vs reported 0.151; without clustering 0.180 vs
  0.143); local ln Z unbiased in 2D and 5D.
- `./mcmc`: `sampler = evaluate` (each likelihood's chi^2 and time, the theory time, speeds and the oversampling to
  use), `mcmc_drag`, `mcmc_drag_steps`, `mcmc_measure_speeds`, `mcmc_oversample_power`, `mcmc_max_tries`,
  `mcmc_progress`, `nested_clustering`; covmat report.
- Tests: `test_sampler` 96 checks (+12: covmats, monitoring, blocks, speeds, dragging, resume); `test_nested` 48
  (+6: clustering, local evidences, resume across a split). `test_sampler` now also passes on 2 MPI processes (the
  call counts are summed over processes). Plan items 1.4, 1.7, 1.9, 2.2a and 3.3 done.

### MCMC: affine-invariant ensemble sampler as emcee (MCMC/EnsembleSampler.h)
- `run_ensemble`: red-blue walker updates in parallel over MPI processes and OpenMP threads; moves Stretch, Walk,
  DE, DESnooker, KDE in weighted mixtures; emcee's autocorrelation-time stopping rule (`integrated_autocorr_time`,
  steps > 50 tau and tau stable to 1%), automatic burn-in 3 tau; bitwise reproducible for any number of
  processes/threads; exact resume. Output: all walkers after the burn-in as one GetDist chain.
- `./mcmc`: `sampler = ensemble`, `ensemble_walkers`, `ensemble_moves` (e.g. `de:0.8,snooker:0.2`),
  `ensemble_check_every`, `ensemble_tau_factor`, `ensemble_burn_in`, `ensemble_thin`.
- Tests (`test_ensemble`, 44 checks): tau of AR(1); every move on a skewed Gamma target; affine invariance (bitwise);
  6 decades of scale; prior bound; stopping rule; reproducibility; resume; MPI 1-4 bitwise identical.
- DESI DR2 BAO + BBN: H0 = 68.58 +- 0.60 with stretch (216k evaluations) and with DE + snooker (80k), as Sampler.

### MCMC: nested sampling (MCMC/NestedSampler.h)
- `run_nested`: Bayesian evidence and weighted posterior for a `Posterior` (flat or truncated-Gaussian priors via
  `prior_transform`). PolyChord-like: slice sampling along whitened directions of the live points; `batch` points
  replaced per iteration over MPI processes and OpenMP threads, with the varying number of live points in the
  volume bookkeeping; ln Z error from simulated shrinkage; information H; precision criterion as PolyChord.
  Reproducible for any number of processes/threads at fixed batch; checkpoint/resume (exact). No clustering or
  fast/slow yet.
- Output: `<root>_1.txt` (weighted posterior, -ln P as `Sampler`), `<root>.evidence.txt`, `.summary.txt`, `.covmat`.
- `./mcmc`: `sampler = nested`, `nested_live`, `nested_repeats`, `nested_precision`, `nested_batch`.
- Tests: `MCMC/tests/test_nested` (42 checks): exact ln Z for correlated Gaussians, Gaussian priors, two modes and
  a failing likelihood; error calibration over seeds (chi2/n = 1.00 over 200 seeds); exact resume; MPI 1-4.
- DESI DR2 BAO + BBN: ln Z(LCDM) = -13.63 +- 0.30, posterior as Sampler's. w0waCDM (w0 in [-2,0], wa in [-3,2]): ln Z = -14.61 +- 0.27,
  ln B(w0wa/LCDM) = -0.98 +- 0.40.

### MCMC: importance reweighting and chain files (MCMC/Importance.h, MCMC/Chains.h)
- `Chains.h`: `read_chains` (GetDist `<root>_*.txt` + `.paramnames` + `.ranges`, GetDist's `skip`/`thin` with
  multiplicities), `write_chains`, `write_chain_summary`; `WeightedChains` with weighted mean, standard deviation,
  covariance, quantiles and Kish effective samples.
- `Importance.h`: `importance_reweight` (new posterior; weights from the stored -ln P) and `importance_add` (extra
  likelihood term), new or replaced derived parameters, rows over MPI processes and OpenMP threads (identical
  results for 1-4 processes), `importance_report` with the effective samples left.
- `./mcmc`: `importance_chains = root` (sampler = importance), `importance_skip`, `importance_thin`,
  `importance_keep_derived`. DESI DR2 BAO chains + BBN by reweighting: H0 = 68.56 +- 0.60, 24% of the ESS left.
- `Sampler` writes `.paramnames`/`.ranges` at the start, so an interrupted run can be read.
- Tests: `MCMC/tests/test_importance` (54 checks). Plan items 3.1, 3.2 and 3.6 done.

### MCMC: stopping on confidence limits and ESS, random-direction proposal, Hessian initial proposal
- `SamplerOptions::Rminus1_cl_stop`/`Rminus1_cl_level` (Cobaya's tail criterion: spread over the chains of the
  bounds of the central interval, in units of sigma) and `min_ess` (smallest bulk/tail ESS from `Diagnostics.h`;
  the stopping rule for a single chain, which before always ran to `max_steps`). Both off by default;
  `Sampler::Rminus1_cl()`, `Sampler::min_ess()`.
- `SamplerOptions::proposal = ProposalKind::RandomDirection`: the CosmoMC/Cobaya proposal (cycling random orthonormal
  basis, exponential/2D-Gaussian length mixture), tuned to 35% acceptance (`target_acceptance`). Gaussian stays the
  default: with our adapted scale it was not more efficient in tests (README).
- `SamplerOptions::hessian_covmat`: initial proposal from the inverse Hessian at the best fit (MontePython's inverse
  Fisher matrix), written to `<root>.hessian.covmat`; `Sampler::hessian_best_fit()`.
- Checkpoint format version 2 (adds the random-direction basis); version 1 checkpoints still resume.
- `./mcmc` (CosmologyFitting): `mcmc_Rminus1_cl`, `mcmc_Rminus1_cl_level`, `mcmc_min_ess`, `mcmc_proposal`,
  `mcmc_target_acceptance`, `mcmc_hessian_covmat`.
- `MCMC/Plan.md`: the capabilities still to add, from a comparison with Cobaya, MontePython 3 and emcee.
- Tests (`test_sampler`, 67 checks): the tail statistic recomputed from the samples, stopping on it and on ESS
  (also one chain), random-direction moments, fast/slow and exact resume, the Hessian covariance and best fit.
  Identical results with 1–4 MPI processes.

### FieldLevel: MAMS / MCLMC on the bias-marginalized posterior
- `FF::sample_bias_marginalized_mclmc` (`MarginalizedBias.h`): `run_mclmc` on (white field, spectrum parameters) with
  the biases integrated out; field unpreconditioned, parameters in units of a given scale, bounds by reflection,
  distributed hooks of the model. Tests: short MAMS and MCLMC runs on slabs and pencils, 1/2/4 ranks.
- `example/fixed_ic`: mode `mclmc` (MAMS by default, `mams=0` for MCLMC) and `start=f32:FILE:k` (a snapshot of an
  earlier chain). On the 1000 Mpc/h fixed-IC mock (d = 262145) MAMS with L = 4 sqrt(d) converged at about 4 times
  the ESS per CPU-hour of collapsed Gibbs; with L = sqrt(d) it did not mix (README, `docs/MARGINALIZED_BIAS.md`).

### ReACT and HMcode-2020: redshifts of the tables in parallel; nDGP crash fixed
- `nonlinear = react` with `model = dgp` crashed: the nDGP fifth force kept functions of a spherical-collapse model that
  was destroyed after the setup. The model is now owned by the fifth force (`PowerSpectrumReACT.cpp`).
- The reaction table and the HMcode-2020 P_NL/P_L table compute their redshifts in parallel (OpenMP, one redshift per
  thread); an exception in a thread is rethrown after the loop. The P(k) callbacks given to `HMcode2020` must be thread
  safe (`HMcode2020.h`).
- Test (`test_react_physics`): nDGP through the solver, and P_NL with all threads equal to P_NL with one thread.

### MCMC: microcanonical samplers MCLMC and MAMS (MCMC/MCLMC.h)
- Header-only `run_mclmc` with the potential, recorder and `HMCExecution` hooks of `run_hmc`: isokinetic dynamics with
  the minimal-norm (McLachlan) integrator. `MCLMCAdjustment::Unadjusted` is MCLMC (Robnik et al. 2023; Robnik & Seljak
  2024): partial velocity refresh after each step, step size tuned to a target energy-error variance per dimension
  (the mean, not a typical value: the end of warmup rescales the step for the heavy tail). `MCLMCAdjustment::Metropolis`
  is MAMS (Robnik, Cohn-Gordon & Seljak 2025): full refresh per trajectory, accept/reject on the energy error, dual
  averaging to acceptance 0.9. L defaults to sqrt(d) and is adapted to sqrt(sum Var z) at the end of warmup.
  Fixed preconditioner (operator block + diagonal parameters), reflection at parameter bounds.
- The unadjusted sampler can be biased in slow directions although the per-dimension energy error is small: in a
  262144-dimensional field-level problem (FieldLevel, bias-marginalized cubic model) EEVPD 1e-5 and 1e-6 biased the
  amplitude by ~30%, while MAMS and a 4x smaller fixed step agreed with a Gibbs sampler. The README says so.
- Tests (`MCMC/tests/test_mclmc.cpp`, 44 checks): moments of a 60-dimensional Gaussian (variances over 5 decades) with
  operator and diagonal preconditioners and without, a reflected half-normal parameter, the tuned EEVPD, the adapted L,
  reproducibility and argument checks. No MPI test yet; no checkpoint/restart.
- Documentation: `MCMC/README.md`, manual section "Microcanonical samplers" (chapter 38), website inference page.

### TreePMCode: partner softening for CDM and baryons
- CDM and baryons start from the same lattice, so every baryon starts on top of its CDM partner. With a force that
  resolves the spacing (softening 1/30) the pair was a harmonic oscillator ~160 times faster than the fluid's restoring
  force: each baryon locked onto its partner. LCDM, 256^3 of each species in 512 Mpc/h: P_b / P_c = 1.000 from z = 3 on
  (linear 0.974-0.99), and the total CDM+baryon P(k) 2.6% above a one-fluid run at z = 0 (the baryons caught up early).
  With a fifth force on the CDM (coupled quintessence, FDS) the split it builds up was lost, and on the plane wave with
  40 fixed steps the run became unstable.
- New parameter `softening_bc` (default 0.5 mean spacings, Plummer-equivalent): the softening of the force between a
  particle and its partner (ID +- N); all other pairs keep `softening`. Implemented as a correction to the tree force
  (the difference of the two softened pair forces; the partner is among the sources within the cutoff). Softening all
  CDM-baryon pairs instead was tried and rejected: it suppressed the baryons at k ~ 1 / spacing (the total 3-4% low at
  k = 0.2 h/Mpc for 64^3 in 512 Mpc/h) and made the species differ in LCDM.
- Validation: plane wave with softening 1/30 and coupled quintessence beta = 0.3: D_b / D_c = 0.7814 (linear 0.7848;
  without the fix unstable, 0.19-0.45); LCDM species together to 1e-16. 64^3 in 512 Mpc/h: P_b / P_c within 0.2% of
  linear for LCDM at z = 3-0 and for FDS c' = 0.1 at z = 3 and 1 (1% weaker split at z = 0), total = one-fluid to
  < 0.4%. 256^3: P_b / P_c = linear to 1e-3 (k < 0.25 h/Mpc), total = one-fluid to 1e-4. New test
  `test_two_fluid_resolved` (`testtreepm twofluid`). README section "CDM and baryons: the partner softening".
- README: set `OMP_NUM_THREADS=1` with one MPI task per core (the code is built with OpenMP).

### TransferProviders: no extrapolation in time
- A query of a tabulated transfer provider (FML tables, CAMB, CLASS) at a scale factor outside the tables is now an
  error with both range policies (`TransferProvider::check_scale_factor`); `SourceExtrapolation` extrapolates in k only.
  It used to return the value at the end of the tables, so one-fluid initial conditions at a z_ini before the tables
  silently got the amplitude of the earliest table (TreePMCode from z = 49 with tables to z = 39: P(k) 55% too large).
  Two-species initial conditions already checked this.
- SimulationCode, the two places that read the tables outside their range on purpose: the diagnostic column D1_Tk(a,k)
  of `gravitymodel_*.txt` is NaN outside the tables (the growth factors start deep in the radiation era; it used to
  repeat the end values), and the massive-neutrino growth D1mnu(k, a) and the neutrino source of the growth ODE clamp
  the scale factor to the tables explicitly (the growth can start before the tables while the neutrinos are
  relativistic, and an ODE step can end just after them), with the same values as before.
- `tests/regression/cases.py`: `BASE` has the `ic_axion_*` parameters, which `all_parameters_must_be_in_file = true`
  requires with `ic_type_of_input = internal` or `tables` (`check_initial_conditions.py` and
  `check_internal_transfers.py` failed at their first such case).

### Documentation
- SimulationCode `SPECIES.md`: the baryon-CDM split with COLA and a fifth force on the CDM (FDS c' = 0.1, 2x grid:
  56% of the linear split at z = 0; the CDM+baryon P(k) not affected). AMRCode README: the tables must reach zini; the
  large-scale coupled-quintessence split may be partly discreteness (untested). TransferProviders and
  InitialConditions READMEs: the range policies.
- The book: chapters 15 (range policies), 23 (TreePMCode partner softening, validation, OpenMP) and 24 (two species
  and the force grid). The website: TreePMCode page (new section "CDM and baryons: the partner softening") and the
  SimulationCode page (two species, tables only extrapolated in k).
- DEVELOPMENT_BACKLOG.md: items 62 (AMRCode split: discreteness?) and 63 (PM/COLA split with a fifth force).

### SimulationCode: SuperEasy massive neutrinos
- New `force_supereasy_massive_neutrinos` (default false): massive neutrinos from the SuperEasy linear response of
  Chen, Upadhye & Wong 2021 (arXiv:2011.12504, eq. 3.20), delta_m = (1 - f_nu) / (1 - f_nu sum_i w_i k_FS,i^2 /
  (k + k_FS,i)^2) delta_cb, in the force and in the growth factors (as their eq. 4.1). No transfer functions: works
  with `ic_type_of_input = powerspectrum`. Several masses with appendix A (`SIMCODE::NEUTRINOS::SuperEasyResponse`,
  src/Neutrinos.h).
- Only one massive neutrino option: it is an error together with `force_linear_massive_neutrinos`,
  `particle_neutrinos` or `force_nbody_gauge`.
- `test_models`: the response against eq. 3.19, the matrix solution of appendix A, k_FS and the limits, and the growth
  factors without transfer functions. `tests/check_supereasy_neutrinos.py`: 0.4 eV from z = 19, P_cb(z = 0) within
  0.44% and P_m(z = 0) within 0.98% of `force_linear_massive_neutrinos` (the neutrino effect on P_cb: up to 10%), on
  1 and 2 MPI tasks; the conflicting options are refused.

### FieldLevel: fewer FFTs in the Eulerian bias operators
- `EulerianBias`: each input is transformed once and each output once. delta, its Laplacian and the K_ij share one
  r2c (as do the D_ij X of O_td); the reverse pass sums all filtered terms in Fourier space before one c2r. The
  band masks and kernels are tabulated per Fourier mode at construction. K_22 = -K_00 - K_11 and D_22 = -D_00 - D_11
  (the diagonal kernels n_i^2/n^2 - 1/3 sum to zero), saving one transform each way.
- New `EulerianBias::evaluate_fourier(grid, w)` and `pullback_fourier(cotangent, w, grid)` take and return the
  matter field in Fourier space; `DistributedEulerianLPTModelT` uses them, removing a c2r/r2c pair in each direction.
  The real-space `evaluate`/`pullback` are unchanged in meaning.
- Operator-mesh FFTs per gradient: quadratic 34 -> 14, cubic 58 -> 26. Gradient time on a 1 Gpc/h box (product
  mesh 96, density mesh 192, 8 MPI tasks): cubic 1.17 -> 0.99 s, quadratic 1.04 -> 0.92 s; with product mesh 192
  and density mesh 384 (cubic): 5.60 -> 4.67 s on 16 tasks, 3.52 -> 2.96 s on 32. Of that, the Fourier hand-off and
  K_22/D_22 give about 1% at product 96 and 3% at 192; the rest is the one-transform-per-input change. Values and gradients
  agree with the previous code to 12 significant digits (rounding only; order 2 is no longer bit-identical to
  upstream). Eulerian bias, marginalized bias, Eulerian LPT, compact Eulerian LPT, metric and fixed-IC tests pass
  at 1, 2 and 4 ranks.

### FieldLevel: cubic Eulerian bias; bias prior on amplitude-scaled coefficients
- `EulerianBias<Grid, Order>` (`EulerianBias.h`; `QuadraticBias` = order 2, `CubicBias` = order 3). Order 3 adds
  delta^3, delta K^2, tr K^3 = K_ij K_jk K_ki and the time-derivative operator O_td = 8/21 K_ij D_ij[delta^2 - 3/2 K^2]
  (D_ij = d_i d_j / d^2 - delta_ij / 3 without band cut; Mirbabayi, Schmidt & Zaldarriaga 2015), all mean-subtracted
  and built from the band-filtered evolved delta, with their reverse (adjoint) pass. Products of three band-limited
  fields reach 3 Lambda; the existing requirements (Lambda <= k_N / 2, likelihood cutoff <= matter cutoff) keep the
  aliased modes outside the likelihood.
- `DistributedEulerianLPTModelT<Grid, BiasOrder = 2>` (`NBias` = 4 or 8 bias parameters, names `b_delta3`,
  `b_delta_K2`, `b_K3`, `b_td`) and `BiasMarginalizedPosterior<Grid, BiasOrder = 2>` (all `NBias` coefficients
  integrated out); `PosteriorFieldMetric`, `fixed_noise_posterior` and `sample_bias_marginalized` take the order too.
  Order 2 is the default and unchanged (bit-identical results). `EulerianCheckpoint.h` remains order 2 only.
- `BiasMarginalizedPosterior::set_bias_scaling(powers, index)`: the Gaussian bias prior is put on
  c_a = theta[index]^powers[a] b_a (e.g. sigma8-scaled coefficients: powers 1, 2, 2, 1, and 3 for the cubic
  operators), which removes the prior volume theta^-sum(powers) that priors on b_a put on the amplitude. An exact
  reparametrization of the bias columns, with gradients.
- `test_eulerian_bias`: order 3 against order 2 for the quadratic columns, cubic columns against analytic wave-pair
  sums (2e-13), O_td = 0 for a plane wave, Richardson-extrapolated finite differences of all 8 columns (1e-9),
  linearity and the mean-subtraction transpose of the reverse pass; serial, slabs and pencils (104 / 302 / 400
  checks at 1 / 2 / 4 ranks).
- Motivation: on a 1 Gpc/h HOD mock with known initial conditions (b1 = 2.3, z = 1, kmax = 0.1 h/Mpc, free phases),
  quadratic bias gives a convex sigma8 log-likelihood (the posterior is pushed to the prior edges); with cubic bias
  it is concave (fixed-sigma8 thermodynamic integration against a model mock).

### SimulationCode: N-GenIC / 2LPTic `Nsample` for the initial conditions
- `ic_ngenic_nsample` (default 0: all modes): as `Nsample` of N-GenIC / 2LPTic, the random numbers of all the modes of
  the `ic_nmesh` grid are drawn but only the modes with all |k_i| <= Nsample/2 are kept (a cube in k-space, their
  `SphereMode = 0`). With `ic_nmesh` = their `Nmesh`, `ic_random_field_backend = "ngenic"`, `ic_random_generator =
  "GSL"` and the same seed this gives their initial conditions also when `Nmesh > Nsample`.

### Domains: the default particle domain and the decomposition of grids
- `FML::domain` is renamed `FML::default_particle_domain` (with `set_default_particle_domain` /
  `get_default_particle_domain`): the default domain of particle sets and particle methods. The old names
  (`FML::domain`, `FML::set_domain`, `FML::get_domain`) are removed. Grids have their own decomposition: `decomposition()` on `FFTWGrid` (the uniform slabs),
  `PencilGrid` / `CPencilGrid` (`get_domain()` keeps the pencil geometry), `MPIGrid`, `MPIMultiGrid` and
  `AdaptiveMPIGrid`; `FML::GRID::particle_domain_of(grid)` is `grid.decomposition()`. `make_grid` takes the decomposition
  explicitly (no default). `PencilDomain::particle_domain()` is removed.
- A `Domain` has one representation per partition: `P0 x 1` pencils are stored as the `SlabDomain` with the same edges;
  `Domain::pencils()` views a Slab as `P0 x 1` pencils (`pencil_px()`, `pencil_py()` work for both);
  `FML::same_partition(a, b)`.
- Particles and grids on different partitions: P(k) of particles (`compute_power_spectrum` with the domain of the
  particles, the multipoles of `MPIParticles`) and `KickDriftKickNBodyStep` deposit and kick locally on the same
  partition and otherwise with the deposit / interpolation for any domain (`particles_to_fourier_grid_any_domain`, new,
  and `KickParticlesAnyDomain`, new), e.g. for particles on a Peano-Hilbert domain; the same results to round-off
  (`tests/test_coupling_any_domain`).
- FoF: one implementation, `FoFDomain.h` (any box domain); `FriendsOfFriends(part, ...)` calls it with the default
  particle domain. The original slab implementation in `FoF.h` (~820 lines) is removed (the same catalogue and FoF IDs,
  the same speed). The buffer-edge warning is printed also when `FoF_verbose` is false, as the slab version did.
- `MPIPeriodicDelaunay`: one mode, on the domain of the particles (`DomainBuffer`); the default constructor uses the
  default particle domain (resolved in `create`). The slab mode (~300 lines, `get_dx_buffer()`) is removed (the same
  Voronoi volumes to 1e-13, the same speed).
- `FML::xmin_domain` / `FML::xmax_domain` are removed: they only described slabs, and the default particle domain is
  now the only record of the decomposition (`get_default_particle_domain()` no longer gathers them; it returns
  `default_particle_domain`). The local region of a task on a Slab or Pencil domain is `Domain::box(task)` (new, with
  `is_box()`); ownership tests use `domain.contains(FML::ThisTask, pos)`. Code that assigned `xmin_domain` /
  `xmax_domain` calls `set_default_particle_domain(FML::Domain::slab(x_min, x_max))` instead. The library (GlassIC,
  SphericalOverdensity, the void finders, SPH, PhaseSpaceHaloFinder, the GADGET and RAMSES readers, DTFE, sheet
  interpolation, `ANALYSIS::redistribute_particles`, `append_periodic_slab_ghosts`, the SimulationCode lightcone) uses
  the domain; several slab / pencil branches merge into one.
- Tests: `test_grid_decomposition` (new), `test_coupling_any_domain` (new), normalisation and `box()` checks in
  `test_domain`.

### SimulationCode: the short-range force is removed (TreePMCode replaces it)
- `force_short_range` (PM + P3M/TreePM at a common time step, N-body and COLA, backlog item 47) is removed with its
  settings, the GravityModel hooks (`GeffOverG_highk`, `short_range_comoving_range`, `short_range_screening_active`,
  `compute_force_for_step`, `kick_short_range`), the tests and drivers (`test_short_range_force`,
  `test_gravity_short_range`, `test_short_range_simulation`, `benchmark_short_range_dynamics`, the `short_range*.py`
  regressions) and the docs (`SHORT_RANGE.md`, `COLA_SHORT_RANGE.md`, `SHORT_RANGE_RESULTS.md`, `DYNAMICS.md`).
  TreePM simulations are `TreePMCode/`. A parameter file with `force_short_range = true` stops with a message saying
  so (`false` is accepted and ignored). Without it the code is unchanged: the regression cases give identical results.
- Kept in the library: the clustered-force experiment and the frozen reference runs of the removed implementation
  (`ShortRangeGravity/tests/`). `scripts/fds_vs_lcdm_simulations.py` loses `--short-range`. Book (chapters 22-25)
  and website updated.

### ShortRangeGravity: relative opening criterion and the quadrupole trace in the octree
- `Octree.h`: `TreeOptions::criterion = Opening::relative` (GADGET-2's relative criterion: a node's force times
  (l/r)^2 at most `relative_tolerance` times the target's previous |acceleration|, passed to `compute(targets,
  &reference)`; nodes crossing the cutoff need their whole force below it; geometric without a reference). Accepted
  nodes add the trace of their quadrupole (the short-range potential is not harmonic: without it the monopole biases
  the force low by order (l/r_s)^2). Test `relative_opening` in `test_short_range` (error percentiles and bias on a halo).

### TreePMCode: the SimulationCode TreePM reference
- `ic_gadget_file` (start from a GADGET file), `nsteps_between_outputs`, `pofk_assignment`, `opening_criterion` /
  `relative_tolerance`; `parameterfile_simcode_reference.txt`. Against `ShortRangeGravity/tests/simcode_reference`:
  the frozen reference does not deconvolve the CIC window (SimulationCode's default `force_deconvolve_window = false`),
  which TreePMCode reproduces to 0.3% with `deconvolve = false`; with the window deconvolved both codes are independent
  of the split and agree (TreePMCode 1024 steps vs SimulationCode with `force_deconvolve_window = true`: 0.11% for
  k <= 1 h/Mpc at z = 0). See TreePMCode/README.md.

### TreePMCode: a GADGET-like TreePM N-body code
- New `TreePMCode/` (`treepm`), separate from AMRCode: particles on a Peano-Hilbert domain (rebuilt every step), the
  Gaussian force split of ShortRangeGravity (PM long range on a slab grid, monopole octree or cell list short range
  with cubic-spline softening), the models, IC and outputs as AMRCode (LCDM, CQ/FDS, covariant dark scattering, CDM and
  baryons as two sets of particles). `timestep_method = fixed` (common KDK steps) or `gadget` (GADGET-2: PM step from
  MaxRMSDisplacementFac / MaxSizeTimestep, individual short-range steps sqrt(2 eta eps / |a|) in power-of-two bins,
  forces of the active particles only). Tests: blob force, Zel'dovich plane wave, two fluids, GADGET steps.

### Interpolation: grids to particles on any domain
- `DistributedDeposit.h`: `interpolate_from_partitioned_mesh` and `interpolate_grids_to_particles_any_domain`, the
  inverse of the any-domain deposit (each task gathers the cells its particles' stencils touch, in passes of
  x-slices). Same as `interpolate_grid_to_particle_positions` for slab particles; tests in `test_distributed_deposit`.

### ShortRangeGravity: ghosts on a Peano-Hilbert domain
- `SlabGhosts.h`: `exchange_peano_hilbert_ghosts`, and `exchange_domain_ghosts` for a PeanoHilbert domain (coarse
  cells at least the cutoff wide, the ranks owning each). Test against the replicated direct sum in `test_short_range`.

### AMRCode: RAMSES coarse steps
- `timestep_method = ramses` (`courant_factor`, `max_da_over_a`): adaptive coarse steps as RAMSES' newdt_fine (Courant
  and free-fall time per level, da/a per step); `fixed` (default) unchanged.

### AMRCode: covariantised dark scattering
- `gravity_model = CovariantDarkScattering` (`ds_w`, `cds_alpha`), as SimulationCode's: wCDM background and the CDM drag
  alpha a^3 / (Omega_c0 E) (one fluid: f_c times it; `particle_baryons`: the CDM only), the dark energy at rest.
  Transfer tables checked for the model and its parameters. Tests in `testamrnbody cq` and `twofluid`.

### AMRCode: the Fading Dark Sector / coupled quintessence
- `gravity_model = FadingDarkSector` (`fds_c`, `fds_cprime`) and `CoupledQuintessence` (`cq_lambda`, `cq_beta`): FML's
  coupled-quintessence background (`Cosmology/Background`), the one-fluid G_eff/G and varying CDM mass in the Poisson
  source, and the CDM velocity term (friction, integrated exactly in the kicks), as SimulationCode. No field solve.
  `ic_growth = model | LCDM` for the input P(k). `LCDM` in `AMRNBody.h` is now `Cosmology` (alias kept).
- Test `testamrnbody cq` (in `make run`); AMRCode and its tests now link Spline, ODESolver and NumericalMethods.

### AMRCode: CDM and baryons as two sets of particles
- `particle_baryons = true`: CDM and baryon particles (`AMRParticle::species`) with IC from the CDM and baryon transfer
  functions (`transfer_source = tables | camb | class`, `transfer_file`, `baryon_lattice = same | offset`), as
  SimulationCode's `particle_baryons`. Species-weighted density and refinement (`SpeciesWeights` in
  `assign_mass_to_leaves`, `count_particles_in_leaves`, `refine_on_particle_count`); per-fluid kick factors
  (`Fluid::CB | CDM | Baryon` in `Cosmology`). Coupled quintessence / FDS: the CDM fifth force from a second Poisson
  solve of the CDM density and the CDM friction; the baryons gravity only.
- `transfer_file` also for one set of particles; `OmegaR` parameter (default from the tables). P(k) of CDM, baryons
  and CDM+baryons; GADGET files per species.
- Test `testamrnbody twofluid` (in `make run`). One-species output unchanged (bitwise).

### NBody: the `discrete_4pt` Green's function is the 5-point Laplacian stencil
- `force_greens_function_kernel = discrete_4pt` was -1/D4^2 with the 4-point gradient D4, which vanishes at the
  Nyquist frequency: the potential of the modes near it was up to ~6000 times too large and simulations with this
  kernel blew up (P(k) -99% at z = 0 in backlog item 59; -81% at k = 0.1 h/Mpc in a 64^3, 250 Mpc/h test). It is now
  the standard 4th-order stencil, D^2 = -(15 - 16 cos(k dx) + cos(2k dx)) / (6 dx^2), the 4th-order counterpart of
  the 3-point stencil of `discrete_2pt`; it vanishes only at k = 0 and k^2|G| <= 1.85. In the 64^3 test P(k) is now
  within 0.1% of the continuous kernel to k = 0.3 h/Mpc (`discrete_2pt`: +8.5%). The finite-difference force with
  stencil order 4 uses the same Green's function (still equal to the Fourier force to 1e-15). `test_nbody` checks the
  stencil, its bound at the Nyquist frequency and the plane-wave force sin(kx) D4/L5.

### SimulationCode: regression test of the PM settings
- `tests/check_pm_settings.py` (1-3 minutes) runs the quick 64^3 cases of the PM settings study (backlog item 59):
  the baseline, the two recommended force settings (2x CIC grid; TSC + interlacing 2 + deconvolution on the 1x grid),
  the NUFFT, FastPM stepping on a 2x grid, the discrete_4pt Laplacian and the lattice-calibrated early force, each
  against a converged run of the code (3x grid, PCS + interlacing 2, 100 log steps, no COLA). It checks the converged
  P(k) against stored values, the error of each setting against the stored error (0.5%) and the ordering found in the
  study. The pre-fix discrete_4pt Laplacian fails it. See `tests/README.md`.

### FriendsOfFriends: relaxed FoF settings calibrated for coarse PM/COLA runs
- `RelaxedFoFParameters::smooth_bin_edges(first, last, per_doubling)`: bin edges first 2^(k/per_doubling). The
  defaults give 18 bins with the end points of FastPM's 6. The step in the linking length at each of the 6 bin edges
  gives a +-10-30% sawtooth in dn/dM at 1-2 Mpc/h particle separation; the 18 bins reduce it to ~+-5% at the same
  cost.
- `RelaxedFoFParameters::pm_calibrated(Delta)`: the settings fitted to Gadget-4 FoF b = 0.2 halos for COLA with a 2x
  CIC force grid and 40 steps at mean separations Delta = 0.98 and 1.95 Mpc/h: 18 bins, no velocity cut, l6 = 0.20,
  l1(z) = l1 + 0.04/(1+z) with l1 = 0.22 (1 Mpc/h) to 0.20 (2 Mpc/h). This gives 2-3% in the counts above 20
  particles and the matched masses at z = 0-1. The FastPM defaults (fitted at 0.3 Mpc/h) are off by -10 to +18%
  there.
- Documented in `RelaxedFoF.md` (new section) and at the `fof_relaxed_*` parameters (`Analysis/Halos.h`). Tested in
  `tests/test_relaxed_fof.cpp`.

### Documentation: PGD fitting formulae, FoF halo IDs, redshift-space velocities
- `PGD/PotentialGradientDecent.h`: the paper's fitting formulae (FastPM, 0.3-1 Mpc/h) do not apply to COLA runs. At
  1 Mpc/h they give a 2-4 times too large alpha, and at 2 Mpc/h a negative k_s. The header now gives the values
  calibrated against Gadget-4 and EuclidEmulator2, and notes that halos should be found before PGD.
- `FriendsOfFriends/FoF.h`: the FoF ID stored in the particles is the group's `id`. It is numbered before the
  nmin cut, so it is not the index in the returned list.
- `SimulationCode/VELOCITY_DISPERSION.md` (new): PM/COLA halos at 1-2 Mpc/h have 0.37-0.72 of the virial velocity
  dispersion, so P0 in redshift space is 8-17% too high at k = 0.3 h/Mpc. A PGD-like velocity kick does not fix
  this. Raising the halo dispersion to c sigma_Evrard(M) does, with c(a) = 1.1 - 0.3a at both resolutions. With
  relaxed FoF halos at z = 0 this gives P0 and P2 within 1-2% of Gadget-4 up to k_Ny/2. The limits are 2 Mpc/h at
  z >= 0.5 and k > 1 h/Mpc at z = 1. The note gives the measurements and how to implement it (not implemented yet).

### FieldLevel: analytic bias marginalization and a free-IC sampler comparison
- `MarginalizedBias.h`: `BiasMarginalizedPosterior` integrates the four Eulerian bias coefficients out exactly
  (unbounded Gaussian priors, fixed noise), with gradients through the new
  `DistributedEulerianLPTModelT::pullback_columns`, exact conditional bias draws and the HMC driver
  `sample_bias_marginalized`. `FixedNoiseLinearBiasLikelihood` exposes `gram()` and `reference()`.
  Test `test_marginalized_bias` (finite differences, Gaussian identities, slab/pencil MPI).
- `validation/galaxy/reparametrization`: joint vs (b_delta*sigma8, sigma8) vs bias-marginalized HMC on the
  joint-pilot target. All gates fail: chains lock into separate posterior modes. Marginalization improves
  within-mode mixing (b1*sigma8 single-chain ESS ~10x on two of four datasets); the reparametrization does not.

### FieldLevel: one LPT implementation, separable assignment sums, survey/catalog fixes
- The serial `Model` is a single-rank front end over the distributed linear/LPT models (`SerialModel.h`;
  `Framework.h` = `FrameworkCore.h` + distributed models + `Model`). Its former FieldLevelBAO-engine backend is
  the test-only independent reference `tests/ReferenceModel.h`. Nested `Model::Layout`, `Reconstruction`
  and `LinearConditional` are namespace-scope `FieldLayout`, `Reconstruction`, `LinearConditional` (aliases
  kept). Shared `DETAIL::DistributedExecution` replaces four copies of the Execution controls/HMC code.
- LPT deposition and reverse use separable tensor-product sums: a 2LPT posterior evaluation is 4.2x faster
  than before the audit (64^3/128^3: 2.23 -> 0.53 s); results change at round-off, and LPT, Eulerian and
  serial-Model checkpoint identities are versioned.
- Survey observations round-trip-check Hermitian symmetry on the first prediction only
  (`validate_every_prediction(true)` for every call). `PeriodicCatalog` adds `weighted_rows`;
  `number_density` counts positive-weight rows.

### FieldLevel: audit fixes (faster assignment, posterior metric, checkpoint pruning)
- Particle assignment (`DistributedAssignment.h`, used by LPT and PM) accumulates owned mesh nodes densely and
  exchanges only nodes owned by other ranks; slab/serial ownership is a key-range test. The LPT model deposits
  and reverses whole z-rows (`add.row`, `row()`), with register accumulators and one exp/sqrt per kernel tap.
  Outputs are bitwise unchanged on 1, 2 and 4 ranks; a 2LPT posterior evaluation is 3.4-3.7x faster
  (64^3 particles, 128^3 mesh: 2.30 -> 0.62 s).
- `map(posterior, white, p, MAPOptions)` uses the posterior's field metric. It previously failed to compile for
  `DistributedEulerianLPTModelT` and ignored the posterior noise policy.
- The linear, LPT and serial models' field metric (HMC mass, MAP preconditioner) uses the posterior's actual
  Gaussian noise (fixed, indexed or volume-rescaled) instead of the last scalar. Default policy unchanged;
  checkpoints of non-default policies on these models get a new identity.
- Checkpoint saves delete superseded generations except the one just replaced
  (`CheckpointOptions::keep_previous_generations` keeps all). Previously every generation was kept.
- New `tests/test_metric_noise_policy.cpp`; pruning checks in `test_framework_checkpoint_mpi.cpp`.

### StepFromBigBang: initial conditions by stepping from the Big Bang (new module)
- `FML/StepFromBigBang` (header only): particles start on the lattice with the Zel'dovich displacement and velocity
  at a ~ 0 and are moved to the initial redshift with steps that are exact for the LPT growing mode for any step size.
  The steps use only the force identity of the growing mode (G = sum c_n D^n Psi_n, c_n = n(2n+1)/3 in EdS), so they
  follow the growing mode of the particle system with the force used, not continuous LPT, and there is no aliasing.
  Schemes:
  - `bullfrog`: 2LPT-exact, one force per step.
  - `lpt3` (new): 3LPT-exact including the transverse term in the first step (forces at s1 = 7/54 D1 and
    s2 = 7/18 D1 in EdS, a 4x4 root solve in general), two forces per step; the first step needs a third at its end for the
    velocity (3 forces for one step, 2n for n > 1).
  - `hybrid`: scale-dependent FastPM steps, then BullFrog at a reference k.
- The third-order force splits as F3[Psi1^3] = 6 Psi3a + 21/5 Psi3b + 7 Psi3c and 2 F2[Psi1, Psi2] = 9/5 Psi3b
  (measured with the exact particle force; it is the split implied by the D3b equation of `LPTGrowthFactors`). This
  makes `lpt3` work for any GR-like growth history, including a start in the radiation era.
- `Forces.h`: exact NUFFT, sheet-interpolation and PM force callbacks, the growth model of a `Background`, and the
  one-call `generate_particles_from_big_bang`.
- `make_force_sheet`: the density from sheet interpolation of x − q (`particles_to_fourier_grid_sheet`), then the
  force by NUFFT or by a mass-assignment kernel. With NUFFT for both it equals the exact force to 1.6e-6 and gives
  the same steps. With PCS and deconvolution it is within 5e-4 (one step: 0.0518 against 0.0509 exact).
  `make_start_particles` now shifts q with the lattice.
- `interlacing_order` in `make_force_pm` and `make_force_sheet`: the force averaged over copies of the particles shifted
  by fractions of a cell (`generate_interlacing_shifts`, as SimulationCode's `force_interlacing_order`). Sheet with
  PCS on a 2x grid goes from 5.2e-4 to 2.1e-4 (one step 0.0512). Plain PM barely changes: its near-lattice error is
  the lattice's discreteness, not aliasing.
- Steps from the Big Bang against nLPT initial conditions (LCDM, z = 18, the particle spacing of List, Hahn & Rampf
  2023): one BullFrog step beats 2LPT and 3LPT over the full band (0.13 against 0.34 / 0.32 of the beyond-Zel'dovich
  displacement), one `lpt3` step beats 3LPT by 3x on large scales and 5-7x over the full band. `test_sfbb dump` takes
  `PK_LCDM="L,z"` for an Eisenstein-Hu LCDM field. In the book, the README and on the website.
- Fixed: `make_force_pm` with `deconvolve` divided out only the assignment window, not the interpolation window.
  PCS on a 1x grid is now within 1.3e-3 of the exact force (4.4e-4 with `interlacing_order = 2`; one step 0.0517
  against 0.0509 exact), as good as the sheet. On a grid finer than the particles the deconvolution amplifies the
  lattice's discreteness at the grid Nyquist frequency (force 50% too large near the lattice); documented.
- Fixed: `make_force_pm` and `make_force_sheet` interpolated the force without `communicate_boundaries()`, so the
  ghost slices at the periodic boundary were stale. The sheet force with PCS seemed 5-7% off and plain PM 9-17%.
- Tests (64^3, exact force; errors in the beyond-Zel'dovich displacement against 64 BullFrog steps, smooth field,
  sigma = 0.3):
  - `lpt3` 2.4e-2, 3.3e-3, 1.3e-3 against BullFrog 2.9e-2, 1.1e-2, 3.7e-3 at 2, 4, 8 forces, in EdS and for LCDM
    with radiation from z = 1e6;
  - linear-exact in LCDM;
  - the scale-dependent steps are linear-exact per k in a toy f(R) model.
- Found on the way:
  - In the radiation era the first BullFrog step must treat the start as the Zel'dovich state (D1' is small, so the
    growing mode's second-order velocity is not negligible); otherwise the convergence is first order.
  - A PM force near the lattice differs from the exact force by 5-17% rms (0.5-3.4x the beyond-Zel'dovich
    displacement over a step), so the IC phase should use the exact or the sheet force.
- Not yet wired into SimulationCode.

### SimulationCode: scale-independent COLA with massive neutrinos relativistic at the start
- The frame kick of scale-independent COLA used `source_factor_1LPT(a, 0)`, which is 1 at k = 0 (neutrinos fully
  clustering), while the frame's growth factor D1(a) at k = 0 is grown with `large_scale_neutrino_source_factor(a)`
  (0.80 at z = 1500, 0.92 at z = 1000 for 0.1 eV: relativistic neutrinos do not cluster). The kick removed 8-20% more
  acceleration than the drift added, and the runs did not converge: -3% in P(k, z = 18) at all k from z = 1000 with
  10, 40 or 200 steps (plain FastPM and scale-dependent COLA: exact), a blow-up from z = 1e7. The kick now uses the
  large-scale factor; 40 steps from z = 1000 agree with FastPM. Unchanged from z <~ 200 (the factor is 1 there;
  regression suite bit-identical).
- A warning when scale-independent COLA is used with neutrinos that are relativistic at zini: the k = 0 growth of the
  frame differs from that of the modes in the box by 5-10% then, so it needs many steps (one step from z = 1000:
  +5% to +14% in P(k)). Use scale-dependent COLA (the default) or start later.

### SimulationCode: 2LPT/3LPT initial conditions with the model's growth factors, and dealiasing
- The 2LPT and 3LPT displacements and velocities of the initial conditions used the Einstein-de Sitter growth factors
  (D2 = -3/7 D1^2, ...), while the time stepping and the COLA frame use the model's D2(k, zini). The potentials are now
  multiplied by D_n(k, zini) / D_n^EdS (new `NBODY::LPTInitialConditionsOptions` argument of
  `NBodyInitialConditions` and `generate_species_from_delta_cb`), also for the 2LPT field stored for COLA. This matters
  for early starts: one scale-dependent COLA step from z = 1e7 to z = 18 (0.1 eV neutrinos) had error 0.375 in the
  beyond-Zel'dovich displacement relative to 64 FastPM steps; it is now 0.236, that of 2LPT at z = 18. For starts at
  z ~ 20 the outputs change by ~1e-4 relative (the factor is 1.008).
- New `ic_LPT_dealiasing` (default false): the 2LPT/3LPT sources are computed on a 3N/2 or 2N mesh
  (`LPT::Dealiasing::Padding`), which reduces the error above to 0.138 (and 2LPT at z = 18 from 0.236 to 0.139).
- Initial conditions reconstructed from a snapshot keep the Einstein-de Sitter 2LPT.

### Cosmology: massive-neutrino perturbations with an exact quadrature of their metric source
- The metric sources of the massive-neutrino distribution (the initial conditions and the Phi' and Psi terms of the
  right hand side) are scaled so that their momentum quadrature, sum_i w_i q_i^2 eps_i (-dlnf0_i), is the exact
  3 (I_rho + I_p) (`SpeciesPerturbation_MassiveNeutrinos::source_scale`). With the default 8 Gauss-Laguerre momenta the
  sum was off by ~1e-5: the constraint equations saw a delta rho that did not follow the continuity equation, and the
  mismatch stayed in delta_cdm as a k-independent offset (2e-5 at the start, growing to ~1e-6 of the late-time value).
  The synchronous-gauge densities at early times and small k, ~(k tau)^2, were this offset: tables from z = 1e7 had
  d_cb flat at 2e-5 and d_ncdm negative for k < 1e-3 h/Mpc until a ~ 1e-4 (0.1 eV). Now they follow the super-horizon
  growth (d ~ a^2, d_ncdm/d_cb = 4/3) from a ~ 1e-5 at k = 1e-4 h/Mpc, as in LCDM (floor ~3e-9 before). The transfer
  functions at late times change by <= 2.4e-5, the EBS regression values of the massive-neutrino models by up to
  4e-5 (1e-4 for TE near a zero; reference updated for those two models). A converged SimulationCode run from z = 1e7
  with such tables now agrees with a start at z = 50 (-0.68% / +0.09% at k = 0.008 / 0.03 h/Mpc against -0.66% /
  +0.07%; with tables from z = 2000 it was +0.25% / +0.8%). Test: the initial delta_nu is 3 (1 + w) N_0 to 1e-16.
- `ScaleDependentKick` uses `get_f_1LPT` again: the NaN that led to the finite difference came from the synchronizing
  step not being recognized in a test build, not from the growth rate (backlog item 61).

### SimulationCode: FastPM with a scale-dependent kick (experimental)
- `timestep_scaledependent_kick = true` (FastPM): the density of the force of each kick is multiplied by a factor R(k)
  so that every linear mode follows its own growth D(k, a) exactly for any step size (Zel'dovich-consistent at every k;
  the drift is unchanged and the velocities between the kicks are effective ones, physical at the outputs). R(k) comes
  from D(k, a) and the right hand side of the model's growth equation (G_eff/G(a, k) and source_factor_1LPT), so it
  works for any G_eff(k, a), massive neutrinos and interacting dark energy (`src/ScaleDependentKick.h`). f(R) with
  |fR0| = 1e-5 (linear, z = 49 to 0): one step within 0.015% for k <= 0.4 h/Mpc against -1.1% (k = 0.1) to -5.8%
  (k = 0.7) for 5 plain FastPM steps; 0.1 eV neutrinos from z = 1e7: exact with one step (plain FastPM, 10 steps: -2 to
  -7%). Nothing changes without scale-dependent growth or with the option off (regression suite bit-identical). Not
  with velocity friction, the N-body gauge, COLA, baryons or neutrinos as separate particles, or a short-range force.

### SimulationCode: massive neutrinos that are relativistic at the start
Found by starting linear runs with massive neutrinos at z = 1e3 - 1e7 (1000 Mpc/h, 128^3, 0.1 eV linear neutrinos,
P_cb at z = 18 against the internal Einstein-Boltzmann solver):
- The growth factors took their initial growth rate from the transfer tables at the start and at k = 1e-4 h/Mpc. At
  early times and large scales the tables hold the synchronous-gauge super-horizon mode, and the internal solver's not
  even that before a ~ 1e-3 (rate ~ 0 or negative): D1 decreased at first, BullFrog refused to start at z >= 1e5 and
  a converged run from z = 1000 was -9% at k = 0.008 h/Mpc (LCDM: -0.7%). Now, while the neutrinos are relativistic at
  the start (<E/m> > 3), they are radiation as massless neutrinos in LCDM: the growth starts from the radiation-matter
  growing mode, and before the tables begin they do not cluster (source factors 1 - f_nu(a), no linear neutrinos in the
  force). Converged runs from z = 1000 and 1e7 now agree with LCDM and with a start at z = 50 (-0.65% at 0.008 h/Mpc).
- Back-scaled initial conditions only need the tables from where <E/m> falls below 3, so a start at z = 1e7 can use
  tables from z ~ 2000 (the internal solver's tables started at z = 1e7 are wrong at k < 1e-3 h/Mpc up to a ~ 0.01).
- Unchanged for runs where the neutrinos are not relativistic at the start (the regression suite is bit-identical).

### Interpolation: interlacing with rank-1 lattices of shifts (any order below 64)
- `generate_interlacing_shifts` has every order 3 <= M < 64 in 2D and 3D that the half-cell and sub-lattice schemes
  do not have (3, 5, 6, 7, 9, 10, ...): the rank-1 lattice s_j = (j g / M mod 1) dx with a tabulated generator
  (`rank1_interlacing_generator`, chosen for the smallest aliased power in the worst direction). Alias n is then
  cancelled unless n.g = 0 mod M, which also removes the even images (n = (2,0,0), ...) that no half-cell scheme
  can. Density error of PCS for k < k_Ny/2 (deconvolved): 1.1e-4 with 2, 4 or 8 grids, 6.5e-6 with 64, 6.4e-7 with
  7 and 5.4e-8 with 13 grids. The existing orders keep their shifts (all regression cases bit-identical).
- The comments of `generate_interlacing_shifts` and of `force_interlacing_order` now say which aliases each order
  cancels and which it leaves (the all-even n survive every half-cell scheme, 8 included).
- SimulationCode: `force_interlacing_order` and `force_early_interlacing_order` accept 1 to 63 (above that powers of
  2 and cubes); the early order is now checked when the parameters are read. New regression case
  `interlaced_force_rank1` (7 grids).
- Tests: `test_grid_tools` checks A(n) of every rank-1 order and the density error of orders 3, 7, 13 and 16;
  `test_interlacing_offset` also compares orders 3, 7 and 13 with explicit shifts.

### SimulationCode: force interlacing with sheet interpolation
- `force_interlacing_order > 1` is now allowed with `force_density_method = sheet`: the sheet tracers are assigned with
  `force_density_assignment_method`, so interlacing removes their aliasing as for the particles. Used for the one-step
  BullFrog start from z = 1e7 (sheet, PCS, interlacing 2, deconvolution).

### SimulationCode: starting at high redshift (forward initial conditions, massive neutrinos)
Found by starting linear runs at z = 1000 (8000 Mpc/h, 128^3) and comparing P_cb(k, z = 0) with the internal
Einstein-Boltzmann solver (SPECIES.md, "Starting at high redshift"):
- FastPM and BullFrog with massive neutrinos: the force of the linear mode in their kick factors (Gf) used OmegaM, while
  the growth history they are built from uses rho_m(a) with the neutrino energy density and the neutrino source factor
  of the large-scale growth. The two differ while the neutrinos are relativistic, and the steps did not converge to the
  dynamics (+9% in P(k, z = 0) from z = 1000, the same with 400 steps). Gf now uses `Cosmology::Omega_m_a3(a)` times
  `GravityModel::large_scale_neutrino_source_factor(a)`: -0.07% / +0.16% at k = 0.001 / 0.01 h/Mpc, as without
  neutrinos.
- The growth-factor ODE with massive neutrinos failed (`ODESolver::solve` ... failure) for transfer tables starting at
  z ~ 2000: the power-law extrapolation of the transfer functions above k_max (`TabulatedTransferProvider`) had a pole
  when the neutrino transfer function crossed zero at k_max - 0.1 dex. The slope is now limited to [-4, 2].
- `LPTGrowthFactors`: a start that cannot be moved into the radiation era (massive neutrinos, a/a_eq ~ 1.7) used the
  EdS rate dlnD1/dlna = 1; it now uses the exact rate (3y/2)/(1 + 3y/2) of D1 = 1 + 3y/2 for y < 10 (and the series of
  the growing modes for y < 0.9 instead of 0.5).
- Linear massive neutrinos with back-scaled initial conditions: delta_nu = delta_cb(zini) D(k,z)/D(k,zini)
  T_nu(z)/T_cb(z) (the code's linear CDM+baryons, as in the growth equations used for the back-scaling) instead of
  delta_cb(zini) T_nu(z)/T_cb(zini). Forward initial conditions are unchanged. The code warns when the neutrinos are
  relativistic at zini without `force_neutrino_energy_density` (-12% at k = 1e-3 h/Mpc from z = 1000 without it, -0.07%
  with it).
- `force_nbody_gauge` with back-scaled initial conditions is refused for all inputs (it was only for camb): the source
  added the growth from radiation and GR on top of the back-scaling (+137% at k = 1e-3 h/Mpc from z = 1000).
- BullFrog with the N-body gauge source or linear neutrinos stopped on an assertion (its first force is in the middle of
  the first step); the initial density field is now stored from the particles before the first step.
- A warning for steps with dlog(a) > 0.25 at z > 50 with the N-body gauge source (100 steps linear in a from z = 1000:
  +8% to +24%).
- Regression: all cases without massive neutrinos are bit-identical; the six neutrino cases change by up to 1e-3 in P(k) (the Gf and growth
  initial-rate fixes; the neutrino growth at k = 10 h/Mpc, beyond the tables, changes where it is ~1e-8).

### SimulationCode: the lattice-calibrated Green's function (experimental)
- `force_lattice_greens_function = true` multiplies the Green's function by (1 - E)/(T - E), with T(k) the linear
  response of the PM force for particles on the initial lattice, computed in closed form from the assignment, kernels,
  deconvolution, grid factor, lattice offset and interlacing (`FML/NBody/LatticeGreensFunction.h`,
  `ForceOptions::lattice_greens`). The linear force is then exact while the particles are close to the lattice: in a
  linear test (sigma8 = 0.01, 20 FastPM steps z = 19 -> 0) P/P_lin - 1 at k_Ny/2 is +0.02% for plain PCS on a 1x grid
  (-84% without, -0.08% with interlacing + deconvolution at twice the cost), +0.07% for CIC with the lattice offset by
  half a cell, +0.4% for CIC on a 2x grid (-18% without). No extra run time; for force grids finer than the particle
  grid the factor is tabulated on the particle modes of the local slab (at most 1/m^2 of the force grid in single
  precision). Options: `force_lattice_greens_until_redshift`, `force_lattice_greens_taper_kmin`,
  `force_lattice_greens_cap`. CIC with a lattice copy on the grid nodes is refused (its response is not linear).
- `ic_lattice_offset = quarter_force_cell`: with force interlacing (order 2) neither copy of the lattice is then on the
  nodes.
- Nonlinearly (64^3 particles, 100 steps, against 128^3) it does not beat the best standard forces when used
  throughout (1x PCS: -1.3% at k = 0.1 h/Mpc vs -0.6% for interlacing + deconvolution; 2x CIC overshoots by +2% at
  k = 0.2 h/Mpc); it is meant for early times (`force_lattice_greens_until_redshift` ~ 10). Experimental, off by default.
- Runs without the option are bit-identical (the regression cases).

### SimulationCode: NGP is not allowed for the force
- `force_density_assignment_method` and `force_early_density_assignment_method` no longer accept NGP. The NGP force
  only changes when a particle crosses a cell boundary, so for particles near the initial lattice it is either zero or
  jumps by order one: in a linear test (one step at sigma8 = 0.01) P(k) was off by -40% (no force) or by a factor
  ~10^3 for every lattice placement and grid size, also with a nearest-node NGP. NGP is still available for the
  analysis (P(k), density grids, images). EVOLUTION.md explains it; the regression cases are bit-identical.

### SimulationCode: force deconvolution with the NUFFT and sheet_nufft densities
- `force_deconvolve_window` divided the force by W(k)^2 also when the density or the interpolation is exact (a NUFFT),
  which over-corrects: with `force_density_method = sheet_nufft` (PCS) or `nufft` with assignment interpolation the
  linear growth at k_Ny/2 was +25% too large in one step, and with `nufft` (exact interpolation) the deconvolution was
  applied although there is no window at all. The force is now divided by W(k)^p with p the number of windows in it:
  one for an `assignment` or `sheet` density and one for `assignment` interpolation (`ForceOptions::deconvolve_window_power`,
  set every step from the force settings). With the fix: sheet_nufft PCS +0.36% (sheet PCS: +0.32%), nufft density +
  PCS interpolation +0.35%, nufft +0.000%. Runs with an assignment density are unchanged (the regression cases are
  bit-identical); `force_early_method = nufft` was not affected (it turns the deconvolution off).

### SimulationCode: force interlacing and the NUFFT force with several particle species
- Force interlacing, the NUFFT force (`force_density_method` / `force_interpolation_method = nufft`) and the
  early-time force (`force_early_method`) now work with CDM and baryon particles (`particle_baryons`) and with
  neutrino particles (`particle_neutrinos`). The density is that of all the species (weighted; the neutrinos with
  their delta-f weights) and each species is kicked with the force at its positions, with its own step (and the
  relativistic factor for the neutrinos). With interlacing all the species are shifted together. The COLA correction
  for species with their own friction and the delta-f weight update now follow every kick path
  (`kick_species_extras`). Not with coupled quintessence and two species (the fifth force of the CDM uses plain
  assignment); the sheet densities are still one species only.
- `FML/NUFFT`: `particle_weights` uses the delta-f weights of particles that have them (as `particles_to_grid`).
- The NUFFT kick transforms the force grids once and evaluates them for every species.
- `SPECIES.md`: why the neutrino particles are Quinn only and without COLA; the error messages say it too.
- Validation (`SPECIES.md`): P_cb with CDM and baryon particles relative to one species with the same force agrees
  in the same way for CIC, interlacing and NUFFT (+0.07% at k = 0.03, +1.1-1.6% at k = 0.4 h/Mpc); P_nu / P_cb is the
  same with the three forces to 0.03% at k = 0.03. Five new regression cases; the existing cases are bit-identical.

### ReACT: one collapse per redshift for coupled dark matter (8 s -> 0.9 s)
- `HaloModelReaction::Cosmology::fifth_force_mass_independent`: with an unscreened fifth force delta_c and Delta_vir
  do not depend on the halo, so one collapse per redshift instead of one per mass (react_mass_loop = 30). Set for
  coupled_quintessence and fading_dark_sector: the same P_NL bitwise, and the reaction costs ~1.5 s on top of the
  HMcode-2020 pseudo (~3 s) instead of ~9 s (precision = fast, pert_k_max = 1, 2 threads; the Boltzmann solve ~32 s).
  `tests/test_halomodel_reaction` checks that both give the same halo model.

### Build: no objects reused from other folders through VPATH
- The solver's `./cmb` and CosmologyFitting's `./mcmc` put their objects in `build/`: both folders are also source
  folders (FML_MODULES) of other programs, whose make found and reused the objects there through VPATH, with other
  flags (MPI) or headers that had changed since (make does not see those dependencies). This crashed `./mcmc` with
  "free(): invalid pointer" when ./cmb had been built in the solver's folder before a pull. `LINK_EXE` now stops with
  an error naming such objects; SnapshotAnalyzer finds only PencilGrid.cpp in PencilDomain. After pulling, run
  `make clean` once in Cosmology/EinsteinBoltzmannSolver and CosmologyFitting.

### MCMC: faster mixing of the slow parameters with many fast ones
- `Sampler`: the slow update now draws only the slow coordinates (L z with z_fast = 0; the fast parameters follow
  their regression on the slow ones), as CosmoMC/Cobaya, so its step size is set by the number of slow parameters
  instead of all of them. With CamSpec + DESI full shape (6 slow, 27 fast) the effective sample size of the
  cosmological parameters is 7-9 times larger (a Gaussian with the posterior covariance of those chains: tau ESS
  830 against 90 in 16000 steps); `test_sampler` checks it (2 slow + 24 fast: ESS 2600 against 280). Runs without
  fast parameters are unchanged. Restart, rather than resume, runs made before this change.

### Emulator/EMantis: licence and citations
- `Emulator/EMantis` is a modified version of e-MANTIS and so GPL-3.0-or-later: added `COPYING` (the GPL-3.0 text from
  e-MANTIS 1.4.0), the GPL notice and modification statement in `EMantis.h`, SPDX lines in every source and script of
  the folder, and a Licence section in its README (what this means for the code that includes `EMantis.h`:
  PowerSpectrum.cpp, SimulationCode's f(R) model). Full references (journal, volume, DOI) for the two e-MANTIS papers
  in `EMantis.h`, the README and REFERENCES.md; corrected the year (2024) where the P(k) paper was cited as 2023.

### Emulator/Bacco: the baccoemu emulators in C++
- `Emulator/Bacco/Bacco.h` (header only, `FML::EMULATOR::BACCO`): a port of the prediction part of baccoemu 2.3.0
  (Angulo, Zennaro, Arico, Pellejero Ibanez, Burger; MIT licence, kept in `Emulator/Bacco/LICENSE`):
  `MatterPowerSpectrum` (sigma8/sigma12/A_s, linear P(k) of cold and total matter, no-wiggle and BAO-smeared P(k),
  nonlinear boost and P_nl with neutrinos and w0-wa, models Angulo2021 and Arico2023; baryonic boost Arico2021 or
  Burger2025), `MatterBispectrum` (baryonic boost of B(k), Burger2025), `LbiasExpansion` (the 15 spectra of the
  2nd order Lagrangian bias expansion, nonlinear and LPT, galaxy auto and cross spectra; Zennaro et al. 2021),
  `LbiasExpansionRSD` (the same in redshift space, multipoles 0/2/4, galaxy multipoles and P(k, mu) with fingers of
  god and noise; Pellejero Ibanez et al. 2023) and the coevolution relations (`COEVOLUTION::`). The ReLU networks
  use `NeuralNetwork`; the CosmoPower-activation networks of Burger et al. have their own small evaluator; scipy's
  not-a-knot cubic spline and baccoemu's `pkmulti` are reproduced. Same range checks and k rules as the Python package.
- The networks are not distributed with FML: `get_data.sh` downloads them from bacco.dipc.org (`--matter` for only
  the matter emulators, `BACCO_URL` for a mirror), checks pinned SHA-256 sums and converts them with `export_bacco.py`
  into `data/` (git-ignored; binary float32 networks: 9 MB for the matter emulators, 89 MB for the bias expansion).
  Without the data the constructors throw `MissingDataError` saying how to get it; `data_available()` checks for it; `tests/test_bacco.cpp` checks 251 cases against the
  Python package (`make_bacco_reference.py`, networks evaluated in float64): agreement ~1e-15, including the parameter
  named by each range error (baccoemu's own float32 evaluation moves its results by up to ~1.5e-6).

### Emulator/EMantis: the e-MANTIS emulators in C++
- `Emulator/EMantis/EMantis.h` (header only, `FML::EMULATOR::EMANTIS`): a port of the prediction part of e-MANTIS
  1.4.0 (I. Saez-Casares et al., GPL-3.0-or-later; arXiv:2303.08899, arXiv:2410.05226): `NonLinearMGBoostEmulator`
  (nonlinear P_f(R)/P_LCDM, Hu-Sawicki n = 1), `NonLinearBoostEmulator` (wCDM P_nl/P_lin), `HMFEmulator` (dn/dlnM for
  fR and wCDM, 200c/500c/1000c/FoF b = 0.2, with and without the resolution correction, with its std),
  `Sigma8Emulator` (A_s -> sigma8) and the generic `GPEmulator` (Matern/RBF Gaussian processes with PCA, binned or
  B-spline outputs, linear interpolation between scale factor nodes). Same range checks, extrapolation options and
  clamping as the Python package.
- `export_emantis.py` writes the trained emulators to `data/*.txt` (15 MB, plain text, GP weights precomputed);
  `tests/test_emantis.cpp` checks every emulator file against the Python package (`make_emantis_reference.py`):
  agreement ~1e-10 (~1e-8 when A_s is converted to sigma8, the floating point reproducibility of the GP sums).
- SimulationCode: the nonlinear prediction in the P(k) outputs for f(R) (n = 1) uses the e-MANTIS boost instead of
  the fitting function of Winther et al. 2019: it depends on the cosmology (sigma8_lcdm from A_s with e-MANTIS'
  sigma8 emulator; parameters outside the range clamped and reported), no prediction for |fR0| outside 1e-7 - 1e-4 or
  at z > 3 (the P(k) files then repeat linear theory instead of the EuclidEmulator2 boost alone), constant above
  k = 9.7 h/Mpc.
- Einstein-Boltzmann solver: `nonlinear = emantis` for `model = fr` (fR_n = 1): P_fR = P_GR B with P_GR the nonlinear
  P(k) of the GR universe with the same parameters (`emantis_gr`: ee2 by default, hmcode2020, hmcode2016, halofit,
  halofit_bird) and B the e-MANTIS boost, tabulated at `emantis_n_z` scale factors; out-of-range parameters are an
  error unless `emantis_extrapolate_cosmo = true` (clamped); above z = 3 B follows the linear P_fR/P_GR from z = 3.
  `tests/test_emantis_boost.cpp`. `params/default.ini` regenerated (`./cmb --write-defaults`; it was missing some
  recent parameters and models).

### Native Delaunay triangulation; DTFE, ZOBOV, watershed and ORIGAMI halos without CGAL (native is the default)
- `Triangulation/Predicates.h`, `Delaunay.h`, `PeriodicVoronoi.h` (`FML::DELAUNAY`, header only; developed in
  `Experimental/Delaunay`, moved to `Triangulation`, documentation in `Triangulation/DELAUNAY.md`, tests in
  `Triangulation/tests`): Shewchuk's adaptive exact predicates, Bowyer-Watson insertion
  in Hilbert order with symbolic perturbation (as CGAL), 2D and 3D (`Delaunay<D>`), and `PeriodicVoronoi<D>`: the
  periodic Voronoi tessellation of points on any MPI tasks in any distribution, with certified ghosts (box then
  circumsphere searches; a search returns only the 8 points nearest the centre, so a clump in an empty box does not
  bring in every point) and deterministic geometry, bitwise identical for any number of tasks. Cells (volume,
  centroid), faces (area, centroid, normal, periodic shift, tasks) or, with `Options::compute_faces = false`, cells and
  per-cell neighbours only (`cell_neighbors`, much less memory). `update()` follows moving points (vertices moved in
  place or removed and inserted again, or retriangulated; bitwise equal to a new build), `cover(lo, hi)` makes the
  triangulation exact over a box for point location (`Delaunay::locate`). Edges identical to CGAL's periodic
  triangulations; 1.5-4x faster. Tests: `test_delaunay` (69 checks), `test_delaunay_mpi` (69 checks on 1-4 tasks),
  `compare_cgal`, `compare_library`.
- `Triangulation/VoronoiTessellation.h`: `PeriodicVoronoiTessellation<NDIM>`, the native tessellation for the library
  (Voronoi volumes, neighbours, values of the neighbours on other tasks, 48-bit positions, zero-area faces kept).
- `Triangulation/Watershed.h`: the watershed (`WatershedOnGraph`) on the neighbour graph of either tessellation, moved
  out of `PeriodicDelaunay.h` with the shared types; `WatershedGeneral` for both, `WatershedDensityNative`.
  `PeriodicDelaunay.h`: `CGALTessellationGraph<T, VD>` adapter. CGAL results unchanged (last bit of the basin
  circumcentres).
- The tessellation is an option, FML's own by default (CGAL's needs `USE_CGAL=true`):
  `ZobovOptions::tessellation` (`ZobovTessellation`), `OrigamiHaloOptions::tessellation` (`OrigamiTessellation`),
  `DTFE(DTFETessellation)` / `DTFE(domain, DTFETessellation)`; Analysis and SnapshotAnalyzer `zobov_tessellation`,
  `dtfe_tessellation` (`"native"` or `"cgal"`). With the native tessellation the particles can be on any task and
  there is no buffer or guard points to choose; the DTFE makes the triangulation exact over the grid cells each task
  fills. ZOBOV, the DTFE and SnapshotAnalyzer's `zobov_voids` and `dtfe` no longer need CGAL; the CGAL paths give
  the same results as before.
- Validation: on a 128^3 COLA snapshot (200 Mpc/h, z = 0) the native tessellation gives the same ZOBOV voids (8129),
  ORIGAMI halos (5148, every particle in the same halo) and DTFE grids (to 1e-10) as CGAL on 1, 2 and 4 tasks,
  1.2-3x faster; peak memory 0.88 against 1.10 GB per task on 4 tasks (2.66 against 2.06 GB on one task).
  `tests/test_watershed_native` (2D/3D), `tests/test_origami_halos`, `tests/test_dtfe_native`: independent of how
  the particles are spread over the tasks and identical to CGAL. SnapshotAnalyzer's check runs ZOBOV and the DTFE
  always, and with CGAL compares the two tessellations.
- `ORIGAMIHalos` accepts particles with a non-constexpr `get_ndim`. `Triangulation/README.md`.
- `USE_CGAL` is false by default in every Makefile (also the Triangulation and VoidFinders examples, which now run on
  FML's own tessellation).

### CosmologyFitting: DESI DR1 full shape, Planck PR4 CamSpec, Planck low-ell, ACT DR6 lensing, DES-Dovekie, Fading Dark Sector
- `planck_lowl_TT` (Commander) and `planck_lowl_EE` (SimAll), Planck 2018's low-ell likelihoods, and
  `planck_camspec_npipe_TTTEEE` (also `_TT`, `_TE`, `_EE`, `_TTTE`), the high-ell CamSpec PR4 (NPIPE) likelihood
  with its power-law foreground residuals and calibrations (PlanckLikelihoods.h), ported from Cobaya's native
  versions and equal to them (ln L to 1e-14; CamSpec chi^2 to 1e-8 relative). Data: `python/fetch_planck_data.py`.
- `act_dr6_lensing_actplanck`, `act_dr6_lensing` (+ `_extended`): ACT DR6 (+ Planck PR4) lensing as
  act_dr6_lenslike 1.2.1 with its CMB-dependent corrections, precomputed as matrices by
  `python/convert_act_dr6_lensing.py`; equal to act_dr6_lenslike to 1e-14. Theory raises the perturbation k_max
  when the CMB spectra are needed beyond ell ~ 2700.
- `desi_dr1_fs` (and `desi_dr1_fs_<SAMPLE>`): DESI's DR1 full-shape power-spectrum likelihood (DESIFullShape.h) as
  DESI's Cobaya likelihood with velocileptors' REPT (varyDz_nu: loops scaled by D^4, linear terms and f(k) at each
  redshift), DESI's physical bias basis and the analytic marginalization of the counterterms and stochastic terms
  (`desi_fs_solve = marg | best`); equal to DESI's code path to 1e-7 for the same inputs.
  `python/convert_desi_dr1_fullshape.py`, `params/mcmc_lcdm_desi_fs_bbn.ini`. Theory: `pk_theta` (P_thetatheta of the
  CDM + baryons, `PowerSpectrum::get_matter_power_spectrum_theta_cb_extrapolated`), `pk_k_max`, and `cached()` for
  likelihood products kept with a theory. `PeakAverageBAOFilter` (from the ShapeFit likelihood) is reusable.
- PerturbationTheory: `EPTRedshiftSpace::table_at_mu_scaled` and `multipole_components_scaled` (velocileptors'
  ept_fullresum_varyDz_nu_fftw), equal to velocileptors to 1e-8.
- `desdovekie`: the DES-Dovekie supernovae (DES-SN5YR recalibrated, Popovic et al. 2025), as Cobaya's
  `sn.desdovekie` (`python/fetch_sn_data.py desdovekie`); `SNIaLikelihood` takes an inverse covariance.
- `params/mcmc_fds_cmb_desi_dovekie.ini`: the Fading Dark Sector (`model = fading_dark_sector`, `fds_c`,
  `fds_cprime`) with CamSpec PR4 + low-ell + ACT DR6 + Planck PR4 lensing, DESI DR2 BAO and DES-Dovekie (Obied, Vafa & Wu 2026).
- `nonlinear = react` for `coupled_quintessence` and `fading_dark_sector`: the unscreened fifth force G(1 + 2 beta^2
  f_c^2) and drag f_c (-beta dphi/dx) of the CDM (CDM + baryons as one fluid) in the spherical collapses
  (`SphericalCollapseModel::frictionofx`) and the one-loop kernels (`MGKernelModel::friction`, `Omega_source_of_a`),
  the target's Omega_cb(x) and linear growth for the real halos (`HaloModelReaction::Cosmology::OmegaCBofx`, `muofx`,
  `frictionofx`, `target_linear`). `tests/test_react_fds`: LCDM limit, collapse-model growth = Boltzmann growth to 2e-3.
- `SimulationCode/scripts/fds_vs_lcdm_simulations.py`: FDS vs LCDM N-body runs (paired phases, same A_s and z_eq) and
  their comparison with `nonlinear = react` (`setup`, `run_all.sh`, `analyse`).
- `tests/check_fds_kernels` (with `python/fds_kernels_dchi2.py`): the one-loop P_cb and P_thetatheta of the Fading Dark
  Sector with exact-time two-fluid kernels against EdS kernels; the difference changes the DESI DR1 full-shape chi^2 by
  0.01 (0.001 after refitting the linear nuisance parameters), so EdS kernels suffice for the FDS fits.
- `./mcmc`: an empty `sample_x=` or `gauss_x=` on the command line removes that entry of the file.

### NBody: force grid finer than the particle grid
- Warning in `ForceOptions.h`/`ForceOptions.md` and the book (sec. on the force grid and the lattice): with
  Nmesh = m Npart_1D the lattice of `NBodyInitialConditions` sits on grid nodes, and CIC with the default continuous
  gradient gives spurious forces while the displacements are small (linear growth off by factors 0.5-3.8 in a
  low-amplitude test); `DISCRETE_TWO_POINT_GRADIENT` fixes it (within 1%). `NBody/example` (Nmesh = 2 Npart_1D) now
  uses the two-point gradient (`force_gradient_kernel`), which brings its large scales in line with a TSC run.

### QuickStart
- `QuickStart/example`: three short programs that do a real calculation and check it, run in CI with 1 and 4 MPI tasks:
  the power spectrum of a random catalogue against the shot noise, a particle-mesh simulation of a scale-free spectrum
  in Einstein-de Sitter (largest scales against linear theory) in about 60 lines, and the same power spectrum with the
  particles on slabs, pencils and a Peano-Hilbert curve (equal to rounding). Shown on the website in place of the old
  untested example; the README example uses the current `MPIParticles::create` API.

### AMRCode: N-GenIC random generator
- `random_generator = GSL` (new default: gsl_rng_ranlxd1, as N-GenIC/2LPTic/L-PICOLA and SimulationCode's
  `ic_random_generator = GSL`) or `MT19937` (std::mt19937, the previous behaviour). The same seed now gives different
  initial conditions than before unless `random_generator = MT19937`.

### CosmologyFitting: Brans-Dicke fits
- `Theory::lensing_Sigma(z)`: Sigma = G_light/G_* of the Weyl potential (quasi-static; Brans-Dicke g/phi, mu-Sigma, cubic
  Galileon, f(R)), used by `kids1000_cosebis` for the lensing kernel; equal to the full perturbations to 2e-7.
- Sampling aliases `log10_bd_omega`, `inv_bd_omega` (= 1/omega, 0 = GR) with bd_omega derived;
  `params/mcmc_jbd_planck_boss_pantheonplus.ini` (Joudaki et al. 2022: Planck + Pantheon+ + BOSS DR12, omega, G_eff/G
  today and m_nu free).

### CosmologyFitting: KiDS-1000 cosmic shear (COSEBIs)
- Likelihood `kids1000_cosebis` (Asgari et al. 2021): E_n, n = 1..5, of the 15 bin pairs with the release's covariance and
  SOM n(z) (`external/kids1000/`, from the KiDS data release with `python/convert_kids1000.py`; the delta_z covariance
  recovered from the release's chain), the CosmoSIS treatment of the photo-z shifts, NLA intrinsic alignments
  (`kids_A_IA`) and the shifts `kids_dz1..5` with their correlated Gaussian prior; theory from
  `WeakLensing/CosmicShear.h`. Against the KiDS chain: chi^2 = 82.19 vs 82.25 at the maximum posterior, |Delta chi^2|
  <= 0.14 at posterior draws. `params/mcmc_kids1000_lcdm.ini`.
- `Theory::pk_nl(z)`, `growth_D(z)`, `chi_mpch(z)` (`TheoryOptions::pk_nl_z`; `Likelihood::pk_nl_redshifts`).
- HMcode-2016 baryonic feedback: `hmcode2016_A`, `hmcode2016_eta0` (CAMB HMCode_A_baryon, HMCode_eta_baryon; 0.06%
  from CAMB at A = 2.6) and `hmcode2016_eta0_from_A` (KiDS' eta0 = 0.98 - 0.12 A); `HaloModelOptions::hmcode2016_A`,
  `hmcode2016_eta0`.
- `WeakLensing::NLA`: C1 rho_crit = 5e-14 rho_crit = 0.013877 (CosmoSIS and CCL; was 0.0134).

### WeakLensing: tomographic cosmic shear (`CosmicShear.h`)
- `shear_spectra`: Limber C_ell of shear and NLA intrinsic alignments (GG, GI, II) for tomographic n(z), with
  photo-z shifts n(z - delta_z), multiplicative bias (1 + m_i)(1 + m_j), an optional Sigma(z) on the lensing kernel
  (modified gravity) and the optional spin factor (ell+2)!/(ell-2)!/(ell+1/2)^4. Against QUADPACK 1e-5, CCL 3e-4.
- `shear_correlation`, `shear_correlation_binned`, `hankel`: flat-sky xi_+-(theta) (6e-8 against QUADPACK).
- `LogCOSEBIs`: logarithmic COSEBIs of Schneider, Eifler & Krause (2010) as KiDS-1000: T_+-n (in an orthonormal
  polynomial basis instead of SEK10's 40-digit monomials; = SEK10 in 60 digits to 1e-14), N_n and roots, W_n(ell)
  tabulated once (asymptotic J_0 + Filon), E_n from C_ell, E_n and B_n from xi_+-. Test `tests/test_cosmic_shear`.

### CosmologyFitting: BOSS DR12 and eBOSS DR16 BAO + RSD, f sigma_8
- Likelihoods `boss_dr12` (BOSS DR12 consensus BAO + full shape: D_M, H, f sigma_8 at z = 0.38, 0.51, 0.61),
  `boss_dr12_bao`, `eboss_dr16_lrg` and `eboss_dr16_qso` (data from Cobaya's bao_data in `external/bao/`).
  `BAOLikelihood` reads `bao_Hz_rs` and `f_sigma8` and scales by `rs_fid`.
- `PowerSpectrum::get_fsigma8(x)`, `get_sigma8_cb(x)`: CAMB's f sigma_8 = sigma_8,vd^2/sigma_8 of the CDM + baryons
  with f(k) = dln Delta_cb/dln a (scale-dependent growth included). `Theory::fsigma8(z)`, `sigma8_cb(z)` at the
  redshifts the likelihoods ask for (`TheoryOptions::growth_z`); without CMB likelihoods only P(k) is computed
  (`TheoryOptions::cmb = false`). Against CAMB 4e-5 (3e-4 with precision = fast); Brans-Dicke omega = 1e7 = LCDM.
- `desi_dr1_shapefit`: DESI DR1 full shape in the ShapeFit compression + BAO (DESI 2024 V; q_iso, q_ap, df, dm of six
  samples, q_par, q_per of Lyman-alpha), as DESI's Cobaya likelihood desi_shapefit_bao_all, with cosmoprimo's
  peakaverage BAO filter ported and the DESI fiducial computed in FML. `Theory::sigma8_theta(z)`, `pk_cb(z)` (linear
  P_cb on cosmoprimo's grid; `TheoryOptions::pk_z`). Against DESI's likelihood (cosmoprimo 1.0.0, CAMB 2.0.5): q to
  1e-6, df to 3e-4, dm to 7e-4, chi^2 to 0.04.

### SimulationCode: halos on the lightcone
- `plc_halos` (and `plc_halos_nmin_per_halo`, `plc_halos_linking_length`, `plc_halos_buffer_mpch`,
  `plc_halos_shell_only`): friends-of-friends at every lightcone step on the particles near the shell of the step;
  each halo is recorded once where its center of mass crosses the lightcone (moving with the mean velocity of its
  particles, in every replica), in `lightcone_<name>/halos_lightcone.txt`. The same catalogue as FoF on all the
  particles (also on 1 and 2 tasks); against FoF on the particle lightcone the halo counts per shell agree to 2% and
  the masses are 1% lower (median). Test `tests/check_lightcone.py halos`. Cost in a 192^3, 1 Gpc/h, z < 1 octant run:
  16 s of 132 s.

### Fading Dark Sector (Obied, Vafa & Wu, arXiv:2611.17422)
- V_DE = V0 exp(-c phi), m_DM = m0 exp(-c' phi): FML's coupled quintessence with lambda = c, beta = c' (same
  equations and conventions, phi in reduced Planck masses). Added as a named model on top of that code:
  - EBS: registry entry `fading_dark_sector` (`fds_c`, default -0.85; `fds_cprime`, default 0.05, the paper's best
    fit) in the background and perturbation presets; `params/fading_dark_sector.ini`.
  - SimulationCode: `cosmology_model = FadingDarkSector` (`cosmology_fds_c`, `cosmology_fds_cprime`) and
    `gravity_model = FadingDarkSector` (GravityModel_CoupledQuintessence under that name; CoupledQuintessence also
    accepts the FDS cosmology).
- Tests: `fading_dark_sector` = `coupled_quintessence` with lambda = c, beta = c' (Background/tests/test_models: max
  difference 0; EBS outputs byte-identical; SimulationCode outputs bit-identical, COLA + Quinn and FastPM). New regression
  cases `fading_dark_sector_cola`, `fading_dark_sector_fastpm` (need references). The EBS CDM growth z = 54 -> 0 at k
  = 0.1/Mpc, FDS/LCDM, agrees with an independent sub-horizon two-fluid integration of the paper's equations (A24-A25)
  to 1e-6.

### Dilaton cell solve: safeguarded Newton
- `DilatonSolverCosmology::solve_cell_affine` (uniform and AMR solvers) bisects when a Newton step does not halve the
  previous one. A far bisection followed by Newton steps of ~+1 used to exhaust the iterations ~150 e-folds from the
  root, so the AMR multigrid stopped converging in later steps of the C4 run (and depended on the number of tasks).
  `AMRDilatonSolver.h`: a cell without a root in the bracket keeps its value. Test in `AMRDilatonExample.cpp`; the
  checksums and test_multigrid are unchanged; a 64^3 C4 run converges in every solve to z = 1.

### AMR multigrid: exact injection of the coarse-grid correction
- `AMRMultiGridSolver::prolong_correction`: the cells that exist on both levels get the coarse value instead of
  f + (f_c - Rf), which is the same in exact arithmetic but gives exactly 0 when a cell changes by more than 16 orders of
  magnitude on the coarse level. This made the first dilaton solve in AMRCode fail with NaN in dense haloes resolved
  below the finest level (models C4 and D4). Other solves are unchanged (identical outputs of the AMR examples and of a
  dilaton N-body run). `AMRDilatonSolver.h`: no NaN in the equation for w <= 0. Test in `AMRDilatonExample.cpp`.

### Hybrid bias spectra in redshift space
- `compute_cross_power_spectrum_multipoles_fourier` (ComputePowerSpectrum.h): cross multipoles of two grids; the auto
  multipoles use the same code (identical results).
- `ComputePowerSpectra/HybridBiasRedshiftSpace.h`: the redshift-space multipoles of the 15 hybrid bias spectra from
  particles with velocities (`compute_hybrid_bias_multipoles`) and of the Zel'dovich field (control variate).
- Predictions: the exact Zel'dovich P_ab(k, nu) and multipoles in redshift space (`zeldovich_hybrid_bias_pkmu`,
  `zeldovich_hybrid_bias_multipoles`; the real-space function shares the code, identical output) and the one-loop
  LPT prediction (`HybridBiasOneLoopRSD.h`) including the nabla^2 delta spectra (`LPTRedshiftSpace::operator_components`;
  `LPTRedshiftSpace` itself gives identical output). Docs in `ComputePowerSpectra/HYBRID_BIAS_RSD.md`, tests in
  `tests/test_hybridbias_rsd.cpp`.
- SimulationCode: `hybridbias_rsd` (and `hybridbias_rsd_ellmax`) writes `hybridbias_rsd_z<z>.txt` and, with the
  Zel'dovich field / Zel'dovich / one-loop switches, the redshift-space Zel'dovich field, prediction, control variate
  and one-loop prediction (also in `hybridbias_zeldovich_field_only` mode). SnapshotAnalyzer (`FML::ANALYSIS`
  `HybridBias.h`): the same `hybridbias_rsd` options; it reproduces the in-run multipoles to 1e-5 - 4e-4.
- Documentation: the book (sections on the redshift-space hybrid bias and on the AMR dilaton solver and AMRCode's
  dilaton), the website (AMR, SimulationCode, SnapshotAnalyzer, correlation-function pages), PARAMETERS.md,
  ANALYSIS.md and the READMEs.

### AMRCode: dilaton gravity
- `gravity_model = Dilaton` (`dilaton_A2`, `dilaton_beta0`, `dilaton_r`, `dilaton_xi`, `dilaton_start_redshift`,
  `dilaton_epsilon`): the field `w = phi / phi_bar` is solved on the AMR leaves like the symmetron (full and partial
  solves) from `dilaton_start_redshift` (default 4) on. P_Dilaton / P_LCDM agrees with SimulationCode's exact solver to
  0.5% up to k = 1 h/Mpc (64^3 in 128 Mpc/h, A2 = 1e5 and 5e5) and is lower where AMR resolves screened halos.
- `MultigridSolver/AMRDilatonSolver.h`: `AMRDilatonSolverCosmology<NDIM>`, the AMR version of `DilatonSolverCosmology`
  (the cell solve in ln w); example and tests `examples/AMRDilatonExample.cpp` (`make amrdilaton`): second order
  against a radial reference, equal to the uniform solver to 5e-14 on a uniform grid, the same on 1-4 tasks.
- `AMRMultiGridSolver`: `set_custom_update` (a custom Gauss-Seidel update, as `MultiGridSolver`) and
  `set_coarse_fine_limiter` (minmod-limited coarse gradient in the coarse/fine ghosts: non-negative neighbour weights).
  Off by default; the other AMR examples give identical output.
- `DilatonSolverCosmology::solve_cell_affine`: the cell solve for any Laplacian affine in the cell value (`solve_cell`
  calls it; test_multigrid output unchanged).
- AMRCode: the scalar field (symmetron or dilaton) is first solved at a full solve (starting on a partial sub-step
  could add its force to stale forces of the coarser leaves); the symmetron runs are unchanged.

### AMRCode: symmetron gravity and less memory
- `gravity_model = Symmetron`: the symmetron field is solved on the AMR leaves with the same multigrid as the
  potential (full and partial solves, so at every sub-step) and its fifth force added. P_Symmetron / P_LCDM agrees
  with SimulationCode's exact solver on large scales (1.023 against 1.019 at k = 0.3 h/Mpc, 64^3 in 128 Mpc/h) and is
  lower where AMR resolves screened halos.
- Memory: the old multigrid solver is freed before the new one is built at a regrid, and the solver's face table
  uses 32 bit indices (`AMRMultiGridSolver`): 2.7 instead of 5.8 kB per particle (LCDM).
- Parameter files can `include =` another, unknown keys give a warning; `output_images` writes a PNG of the particles.

### Images of fields at the outputs (SimulationCode and SnapshotAnalyzer)
- `images = true` writes PNG pictures (and with `images_npy` the values as .npy) of a slab of fields projected along an
  axis, `image_<field>_z<z>.png` in the snapshot folder, with FML/Visualization (no dependencies). Fields: `density`,
  `velocity_divergence` (-div v / (a H) = f delta in linear theory), `baryons_minus_cdm`, `neutrinos` (particles, or
  linear on top of delta_cb) and `fifth_force` (|F_5th| / |F_Newton| with the model's own screening method or exact
  solver, whose state for the next step is kept). Settings `images_*` (grid, pixels, axis, slab, assignment, colour
  map) in `FML/Analysis/Images.h`, shared with the SnapshotAnalyzer (density and velocity divergence of snapshots).
  New `GravityModel::fifth_force_density_for_output`. Tests: `SimulationCode/tests/check_images.py` (nightly; theta =
  f delta on large scales to 2-4%, neutrinos, f(R) screening in dense regions, unchanged P(k), errors, slabs and
  pencils), the velocity divergence of a known field (`Analysis/tests`), the SnapshotAnalyzer images.
- `FML/Visualization`: the projection of a grid uses FML's cell positions i / Nmesh (it took (i + 1/2) / Nmesh, half a
  cell off the assignment); pixel (ix, iy) is the cell at (ix, iy) / Nmesh.
- `bispectrum_shell_overlap_weights` is `always_optional` (runs with `all_parameters_must_be_in_file = true` and
  `bispectrum = true` needed it in the parameter file).

### Polyspectra: optional shell overlap weights
- `PolyspectrumBinning::shell_overlap_weights` (off by default; `polyspectrum_shell_overlap_weights_default` sets it
  for new binnings): each Fourier cell is weighted by the exact fraction of its volume inside the shell instead of 0/1
  from its centre ("shell anti-aliasing" as in CONCEPT, whose closed-form cell/ball overlap is ported in
  `ComputePowerSpectra/ShellOverlap.h`). The bin-count N123 then follows the continuum triangle count (equilateral
  bins one cell wide: within 1% from k = 3 k_f instead of 10-30% scatter) and a measurement belongs to its nominal k.
  The triangle-closure check and the bin-count round-off cut allow for the cells that stick out of a shell. Exposed as
  `bispectrum_shell_overlap_weights` in SimulationCode and SnapshotAnalyzer. Tests: exact overlaps, weights summing
  to 1 over the bins, N123 and B of a random field against brute-force weighted sums, slabs vs pencils.

### New module: Visualization
- `Visualization/`: pictures of grids and particles from C++ with no dependencies. `project_grid` projects a slab of
  an FFTWGrid or PencilGrid (any axis, periodic slab, sum or mean), `project_particles` the particles (NGP or CIC,
  mass weighted), the same image on every task. Colour maps (magma, inferno, viridis, plasma, cividis, coolwarm,
  grey, cubehelix, reversed with `_r`), linear, log and symmetric colour scales (fixed limits or percentiles), a PNG
  writer with its own deflate, and .npy output. Example and tests (the PNGs are read back with Python's zlib).

### The examples run without the TestData submodule
- `ExampleData/ExampleData.h`: synthetic input for the examples (a toy clustered box with halos, voids and
  velocities; galaxies in redshift space; a survey patch with randoms; a RAMSES snapshot writer). The examples of
  ComputePowerSpectra, FriendsOfFriends, TidalTensor, Triangulation, GadgetUtils, KDTree, PairCounting, RamsesUtils,
  Survey and the reconstruction example use it instead of files from `TestData`, which is removed (it was a git
  submodule; the GadgetUtils and RamsesUtils examples write a snapshot and read it back). The power spectrum example
  had no velocities before (uninitialized for the multipoles).

### Interpolation review (part 3a): fixes and speedups
- A particle more than round-off (1e-3 cells) outside the local domain of the grid (e.g. no `communicate_particles`
  after moving the particles) now stops `particles_to_grid` and the interpolation with a clear message, on slabs and
  pencils and in all builds. Before, it was moved to the edge of the domain and its kernel cut off: lost mass or force
  without notice. The check costs nothing for the particles inside.
- `particles_to_grid` with no particles (`NumPartTot = 0`) stops with a message (filled the grid with inf).
- The exchange of the extra slices after the assignment (and in the NUFFT spreading) is sent in chunks: it failed for
  slices of more than 2 GB (Nmesh >= 16384 in double). Shared helper `FML::COMMUNICATION::sendrecv_bytes_chunked`.
- `convolve_grid_with_kernel` did not compile (`coord_from_index`), and ORDER 1 ignored the kernel; fixed and tested
  (`tests/test_interpolation`).
- Threaded assignment without atomics in more cases: on thin slabs (fewer than 4 (2 ORDER + 2) slices per task, e.g.
  Nmesh 512 on 32 tasks) the chunks are made along y instead of falling back to atomic adds (2-3 times faster for
  TSC-PQS). On pencils (always atomic before, also with one thread) the chunks are made along an axis the task has all
  of: one thread 2-4 times faster for CIC-PQS, deterministic with threads. Unchanged where the chunks along x worked.
- The scalar interpolation computes the kernel weights once per axis (as the vector one): faster for
  CIC-PQS (1.6-2.5 times). Identical results (up to the compiler's fused multiply-adds).
- `convolution_fourier_space` documents that it is not de-aliased (and how to de-alias).

### Density assignment from particles on any domain (as GADGET's PM)
- `Interpolation/DistributedDeposit.h`: `particles_to_grid_any_domain(part, NumPart, NumPartTot, grid, "CIC")` (and for
  `MPIParticles`) gives the overdensity field of `particles_to_grid` (NGP-PQS, mass / delta-f weights, assignment
  offsets for interlacing) on an `FFTWGrid` or `PencilGrid` for particles on any task, e.g. a `PeanoHilbertDomain`,
  without moving them. Each task deposits into a dense patch over the periodic bounding box of its particles' cells
  and sends the part in each task's box of the grid there (all-zero blocks skipped; Springel 2005). The patch is
  bounded (`DepositOptions::max_patch_cells`): a larger bounding box is done in passes. Deterministic with OpenMP.
  `deposit_to_partitioned_mesh` does the same for any box partition (`MeshPartition`) with a callback per cell.
  Test: `tests/test_distributed_deposit` (equal to the slab deposit to 1e-15 relative, on slabs and every pencil
  process grid, 1-4 tasks).

### Multigrid on adaptively refined grids
- `MultigridSolver/AMRMultiGridSolver.h`: FAS multigrid for (non-linear) PDEs `L(f) = 0` on an `AdaptiveMPIGrid`
  (any dimension, MPI, periodic or Dirichlet). The levels are the grid truncated at every refinement level and
  uniform grids below the base grid; only the finest cells of each level are relaxed (multi-level adaptive
  technique). Flux-conservative Laplacian with gradient-corrected coarse/fine ghosts (second order). Example and
  tests: `examples/AMRPoissonExample.cpp` (`make amrpoisson`); notes in `AMRMultiGridSolver.md`.
- `MultigridSolver/AMRDGPSolver.h`: `AMRDGPSolverCosmology<3>`, the DGP (normal branch) fifth-force equation on an
  `AdaptiveMPIGrid` (the equation, parameters, units and returned potential of `DGPSolverCosmology`; equal to it on a
  uniform grid). Tested against the exact solution for a spherical compensated overdensity (second order; example
  `examples/AMRDGPExample.cpp`, `make amrdgp`). For it `AMRMultiGridSolver` got `get_hessian` (mixed derivatives from
  the gradient field), `get_laplacian_components`, `set_gradient_field` and `set_subtract_mean_residual`.
- `AdaptiveMPIGrid::truncated<U>(level)`: the grid with every leaf finer than `level` replaced by its ancestor (full
  coarser grids below `levelmin`). `AdaptiveMPIGridTransfer<NDIM>`: restriction (volume average) and gather between
  a grid and a coarsening of it. `find_leaf_by_key`; `alltoallv_sparse` is public. Tag counters are shared by all
  grids. Tests for truncation and transfer in `example/Test.cpp`.
- `AdaptiveMPIGrid`: the ghost-pattern build skips leaves whose neighbourhood is local (an O(1) test against an
  aligned box inside the task's part of the curve), and `truncated` copies the pattern when nothing is truncated:
  construction of a 2M-leaf 3D grid 10.7 s -> 0.2 s, AMR solver setup 14.9 s -> 2.9 s (one core). Same ghost sets.

### Pencils throughout FML: the generic grid interface, complex grids, the codes on pencils
- `FFTWGrid/GridInterface.h`: the interface generic grid code is written against, so it runs on `FFTWGrid` (slabs) and
  `PencilGrid` (pencils) alike: `make_grid<Grid>(Nmesh, left, right, domain)` / `make_grid_like`, `get_local_range`,
  `has_dc_mode`, `particle_domain_of`, `CellOwners`. Generic functions take the grid as a template argument
  (`template <int N, template <int> class Grid = FFTWGrid>`) with an FFTWGrid fast path; existing calls are unchanged.
  `PencilDomain/README.md` describes the pencils, how to run the codes on them and how to write code for both.
- `GhostedCells<T, N>`: per-cell data of any type with ghost layers from the neighbouring tasks (corners included);
  `copy_fourier_modes`: owner-routed mode copies between grids of any size, decomposition and type;
  `PencilGrid::dump_to_file` / `load_from_file` / `storage_bytes`.
- Complex grids: `CFFTWGrid<N>` (complex-to-complex FFTW-MPI slabs) and `CPencilGrid<N>` (complex pencils), with the
  interface of `FFTWGrid` / `PencilGrid` (`fftw_forward` normalized by 1/Nmesh^N, `fftw_backward`).
- On any grid / domain: particle assignment and interpolation (a separable kernel stencil), power spectra,
  polyspectra, multipoles, hybrid bias spectra and linear-field files, connected four-point, random fields, NUFFT,
  PGD, smoothing, Hessian, LPT and the particles from it (IDs = lattice index, independent of the decomposition),
  multigrid solvers, short-range gravity ghosts, voxel / spherical voids, voxel morphology, SPH, DTFE and periodic
  Delaunay (`MPIPeriodicDelaunay(domain)`, `DTFE(domain)`), cosmic web, FoF (`FoFDomain.h`), spherical overdensity,
  the phase-space halo finder, glass ICs, sheet interpolation, the FieldLevel distributed assignment, the Survey
  meshes (`-DFML_SURVEY_PENCIL_MESH`) and the GADGET / HDF5 / RAMSES readers.
- The EdS arbitrary-order LPT natively on pencils (uniform pencil work grids, owner-routed embedding and cropping, the
  Hermitian planes exchanged between the owners of mirrored modes); slabs unchanged.
- The Fourier RSD reconstruction on any grid (`RSDReconstructionFourierMethod<N, T, PencilGrid>`); the grid always
  has the extra cells of the CIC interpolation (also for NGP assignment). Flat-sky shear maps on any 2D grid.
- WaveDarkMatter on the complex grids: `SolverT<Grid>` (`Solver` = slabs, `SolverT<CPencilGrid<3>>`); `ComplexGrid`
  removed. Checkpoints version 2 (x-y box shards, independent of the decomposition; version 1 is still read).
- `SimulationCode` and `SnapshotAnalyzer`: `make USE_PENCIL_GRID=true` (pencils from `FML_PENCILS="px py"` or as
  square as possible); every model, output and analysis works on both. The objects rebuild when the flag changes.
- `MPIParticles` with a PeanoHilbert domain without a warning; `create_particle_grid` throws `std::invalid_argument`
  for domains other than Slab and Pencil.
- Faster: the 27-cell multigrid stencil from per-axis offsets (DGP on a non-power-of-two mesh: 20% faster than
  before), and the generic assignment / interpolation (a 96^3 COLA run on pencils from 1.8 to 1.2 times the slab time).
- Verified: slab results bit-identical to before (N-body regression, SnapshotAnalyzer, wave solver, EdS LPT,
  reconstruction); pencils match slabs to round-off on every process grid (`tests/test_*_pencil`, `test_*_domain`,
  `test_complex_grids`, the wave and weak-lensing tests built for both) on 1 - 6 tasks.

### PencilGrid: faster transposes, FML's planner flag, a benchmark
- The transposes pack each task's block with cache-blocked copies and exchange contiguous buffers with
  `MPI_Alltoallv` (with one task in the row / column the block is copied directly), instead of `MPI_Alltoallw` with
  nested strided datatypes (copied one complex number at a time: 80% of the transform). The work array is kept
  (shared by the grids of a layout) and the grid itself receives the blocks, so no allocation per transform.
- The plans use FML's planner flag (`set_fftw_planner_flag`, as FFTWGrid) instead of always `FFTW_ESTIMATE`.
- `PencilDomain/tests/benchmark_pencil_grid`: forward + inverse FFT against FFTWGrid. At Nmesh = 64 - 256 PencilGrid
  on slabs went from 1.6 - 3.8 times FFTWGrid's time to 0.9 - 1.3 on 2 tasks (1 - 1.9 on 1 task). The tests pass on
  1 - 6 tasks.

### The Peano-Hilbert domain, DistributedGrid3D and AdaptiveMPIGrid use FML's communicator
- `PeanoHilbertDomain::build(keys, bits, histogram_bits)` and `DistributedGrid3D::exchange_halo()` /
  `fetch_remote_cells(cells)` no longer take a communicator (it defaulted to `MPI_COMM_WORLD`; the module was
  standalone): they are collective over `FML::communicator`, so the owner ranks are FML's tasks, as `MPIParticles` and
  the rest of `Domain` assume. The `int comm` stand-in without MPI and `communicator_rank` / `communicator_size`
  (`HilbertCurve.h`) are removed. The example, the module test and `test_domain` updated; tested on 1 - 4 tasks and
  without MPI.
- `AdaptiveMPIGrid` (and its example): `FML::communicator` instead of `MPI_COMM_WORLD` in all its MPI calls (it
  already took the rank and the number of tasks from FML); its test and example run on 1 - 4 tasks.
- `AdaptiveMPIGrid<3>::get_domain()`: the partition of the curve as an `FML::Domain` (a `PeanoHilbertDomain` with the
  same keys and 21 bits), and `MPIParticles::set_domain(domain)`: change the domain and move the particles to their
  new owners (collective). So particles follow the grid through load balancing:
  `grid.load_balance(); particles.set_domain(grid.get_domain());`. Tested in the AdaptiveMPIGrid test on 1 - 6 tasks
  (refinement and load balancing around a particle cluster): the domain owns every local leaf and agrees with
  `owner_of_key`, and after `set_domain` every particle is in a local leaf and none is lost.
- `AdaptiveMPIGrid<3>(levelmin, levelmax, periodic, domain)`: start on a given `PeanoHilbertDomain` (its boundaries
  on cells at levelmin; any bits <= 21) instead of equal parts of the curve. Tested with the load-balanced domain of
  the particles; the default constructor gives the same grid as before (the same global hashes).

### PencilGrid<N> with the interface of FFTWGrid; PencilDomain is only the pencils
- `PencilGrid<N>` (N = 2, 3) rewritten to look like `FFTWGrid<N>` (the aim: one grid class that takes a `Domain`):
  `PencilGrid<N>(Nmesh, n_extra_left, n_extra_right[, PencilDomain])`, range loops over indices
  (`get_real_range`, `get_real_range_of_rows`, `get_fourier_range`), `get_coord_from_index` / `get_index_real`,
  `get_real` / `set_real` / `add_real` (and `_from_index`) and the Fourier versions, positions in [0,1), wave-vectors
  2 pi n, the forward transform normalized by 1/Nmesh^N (it was the backward one), coordinates in axis order in both
  spaces, the free `fftw_r2c` / `fftw_c2r`, `communicate_boundaries` and `add_contribution_from_extra_cells` (the
  extra cells in x and, in 3D, y), `nan_in_grids`, `info`. The cell structs, the duplicate getters, the physical
  units and the 1D (all-gather) path are gone.
- The grid layout (mesh, box size, communicators, FFT workspace, cell and mode ranges) moved from `PencilDomain` into
  `PencilGrid`: `PencilDomain` is the process grid and the edges, like `SlabDomain` (the edges of a grid's domain
  must lie on its cells; the default pencils put them on cells as evenly as possible, so any Nmesh works).
  `PencilIndexRange`, `PencilWorkspace` and the `FML::GRID::PencilDomain` alias are removed.
- Tested on 1 - 6 tasks (also with OpenMP and bounds checks): the Fourier transform equals `FFTWGrid`'s, the round
  trip, the layout and indices, the extra cells with the corners and their contribution back, copies, the particle
  domain; 2D and 3D, every process grid, uneven pencils, odd meshes.

### MPIParticles: creation by the domain, cleanup, versioned dump files
- `create(part, n, nallocate, Input, keep = {})` (pointer or vector): `Input::Replicated` (every task has the same
  particles: each keeps those it owns), `Input::Distributed` (different particles anywhere: sent to their owners in
  batches) or `Input::Local` (already this task's: taken as given); `keep` is an optional filter (e.g. a particle
  type). Ownership is the domain's (the given one, else the global one), so it works for every domain type.
  `create_particle_grid(N, buffer_factor)` (the domain gives the range; Slab only for now). Every call site updated
  (library, examples, SimulationCode tests, BUILDING.md).
- The old `create(part, n, nallocate, xmin, xmax, all_tasks_have_the_same_particles)`, `create(vector, nallocate,
  selection)` and `create_particle_grid(N, buffer_factor, xmin, xmax)` are kept, marked `[[deprecated]]`: thin
  wrappers (the ranges give the particles' Slab domain, as before) tested to give the same as the new ones.
- The domain is an optional (empty until the particles are created or loaded); the grid-creation state
  (`Npart_1D`, `Local_Npart_1D`, `Local_p_start`, `buffer_factor`) are local variables; `get_capacity()`.
- `dump_to_file` / `load_from_file`: a new format (only a test used it): a header (`MPIParticlesFileHeader`: magic
  string, version, number of tasks and the task, NDIM, `sizeof(T)`, the counts) and the domain (`Domain::write` /
  `Domain::read`, every type), then the particles in chunks as before. Files of another particle type, number of
  tasks or an older version are refused; with a domain given to the constructor the file's must match.
- `SimulationCode/tests/test_cola_frame.cpp`: every task keeps its own copy of the test particle (`Input::Local`; the
  old call gave every task the range [0,1)).
- Tested: the particle tests and the domain tests (every domain type through `Input::Distributed`,
  `Input::Replicated` and dump/load) on 1 - 6 tasks; the core, NBody, reconstruction, streamed-kick and Analysis
  tests on 1, 2 and 4; the SimulationCode short-range and COLA-frame tests and the short-range (COLA) regression
  scripts with MPI.

### One Peano-Hilbert key class; PeanoHilbertDomain and PencilDomain
- `HilbertCurve<NDIM>` (Skilling's transpose algorithm, NDIM = 2-6) moved from `AdaptiveMPIGrid/` to
  `PeanoHilbertDomain/HilbertCurve.h`: FML's one key implementation. The Peano-Hilbert module's own 3D key code is
  replaced by it (the keys are identical: checked on 10^6 random cells at 1 - 21 bits), and `Global/Domain.h` uses it.
- `Global/Domain.h` holds the three domain classes and `Domain`, one of them (a `std::variant`; `get<T>()`, the
  ownership lookups a switch on the type, no virtual calls): `SlabDomain`, `PencilDomain` (pencil edges; made from a
  mesh also the layout of a pencil grid: cells and Fourier modes per rank, the Cartesian/row/column communicators and
  the FFT workspace, shared by its copies; implementation in Global.cpp) and `PeanoHilbertDomain` (key ranges, `build`
  load-balanced from particle keys; the former `Decomposition` of `PeanoHilbertDecomposition/`). Global.h includes
  Domain.h at its end (the FFTW types are declared there). The old names `FML::GRID::PencilDomain` and
  `FML::DOMAIN_DECOMPOSITION::PEANO_HILBERT::PeanoHilbertDomain` are aliases.
- `PeanoHilbertDecomposition/` is now `PeanoHilbertDomain/`: `HilbertCurve.h` (the keys, also the 3D helpers
  `key_from_position` etc.) and `DistributedGrid3D.h`; `PeanoHilbertDecomposition.h` removed. Its example and tests link
  Global.o and use FML's MPI setup.
- `PencilDecomposition/` is now `PencilDomain/` with `PencilGrid.h/.cpp` only (`PencilDecomposition.h/.cpp` removed).
  The ownership of positions is that of the pencil edges, the edges of each rank's cells; `particle_domain()` gives the
  `Domain` for `MPIParticles` (a Slab when the process grid has one column); tested against the cell ownership at
  random periodic positions (`coord0_of_x`, `coord1_of_y` removed). The MPI datatypes are `const`, not `constexpr`
  (Open MPI does not compile them), and the example relies on FML's automatic MPI/FFTW setup (it initialized MPI
  twice).
- `AdaptiveMPIGrid/example/Makefile`: `FML_INCLUDE` defaults to the repository it is in (it was `~/local/FML`, so
  `make examples` failed elsewhere).

### Domain: the particle decomposition as an object (Slab, Pencil, Peano-Hilbert)
- `Global/Domain.h`: which task owns a point of [0,1)^NDIM: inline `owner()`, `owner_near(task, ...)` (a Slab's
  neighbours first) and `contains()` for Slab (any per-task ranges, empty slabs allowed), Pencil (px x py process
  grid in (x, y), rank ix * py + iy as PencilDomain, NDIM >= 2) and PeanoHilbert (key ranges of `HilbertCurve<3>`,
  NDIM = 3; also from a load-balanced `PeanoHilbertDomain`). Comparisons in the position's own
  type (long double positions are not rounded). The global `FML::domain` (Global.h) is a Slab whose ranges are
  `FML::xmin_domain`, `FML::xmax_domain` (`FML::get_domain()`, collective); `FML::set_domain`,
  `slab_domain_from_local_range`, `pencil_domain(px, py)`. Pencil and PeanoHilbert are a preparation for supporting
  them in more of FML: choosing one gives a warning.
- `MPIParticles`: a new constructor taking a domain (otherwise the global one, taken when the particles are created,
  as before). `communicate_particles` is one loop for every domain (`contains`, `owner_near`; the boundary convention
  on the coordinates the domain uses), as are `create(vector, ...)` and `move_from`; `create(..., xmin, xmax, ...)`,
  `create_particle_grid`, `dump_to_file` and `load_from_file` assert a Slab. `get_domain()`; `get_x_min_per_task`,
  `get_x_max_per_task` (unused) removed.
- Tested (`tests/test_domain.cpp`, 1 - 6 tasks): owner() of every type against brute force (the module's
  Peano-Hilbert keys), owner_near = owner, communication with uniform and uneven slabs, pencils (2D, 3D, uneven
  grids) and Peano-Hilbert (uniform, load-balanced) keeps every particle and puts it on its owner. With the default
  Slab nothing changes: the SimulationCode regression outputs are bit-identical (all 65 cases, 2 tasks) and the CI
  passes.

### Einstein-Boltzmann solver: symmetron, dilaton and (m(a), beta(a)) models
- `symmetron` (`sym_assb`, `sym_beta`, `sym_L_mpch`, `sym_N`, `sym_M`), `dilaton` (`dil_A2`, `dil_beta0`, `dil_r`,
  `dil_xi`) and `mbeta` (`mb_beta0`, `mb_n_beta`, `mb_m0`, `mb_n_m`): the LCDM background with the quasi-static
  mu(k, a) of `QuasiStaticGravity_Symmetron.h`, `_Dilaton.h`, `_MBeta.h` (the force of SimulationCode's gravity
  models of the same names) in the mu-Sigma equations, through the new generic `PerturbationModel_QuasiStatic.h`
  (any QuasiStaticGravity on LCDM). Example files `params/symmetron.ini`, `dilaton.ini`, `mbeta.ini`.
- Validated (`tests/test_quasistatic_models.cpp`): the growth of delta_cdm from z = 49 to 0 relative to LCDM at k =
  0.05 - 2.5 /Mpc agrees with the quasi-static growth equation solved independently with the same mu(k, a) to 2e-4
  (and so does `fr`).

### K-mouflage (as Hi-COLA)
- `SimulationCode/input/horndeski/kmouflage.json`: K-mouflage (K = -1 + X + K0 X^2, A = exp(beta phi); n = 2,
  K0 = 1, beta = 0.2) in the Jordan frame, as Hi-COLA (Sen Gupta, Fiorini & Baker 2024): the reduced Horndeski theory
  G4 = 1/(2 A^2), K_J = lam^2 K(A^2 X / lam^2) / A^4 - 6 beta^2 X / A^2, written in the field 1/A^2 (rational, fast
  for sympy), started on its radiation-era attractor, lam shot for H0. The Newtonian force is rescaled by A^2 and the
  fifth force is linear (G3X = 0: no Vainshtein term; the kinetic screening is not modelled, as in Hi-COLA). Through
  the generic Horndeski route: `cosmology_model = gravity_model = Horndeski`, IC and CMB from `horndeski_table`.
- The frontend's `dphidlna_ini` can use `a` (= a_ini).
- Validated: the table's H(a), A^2 and G_eff = A^2 (1 + 2 beta^2 / K_X) agree with an independent Einstein-frame
  integration mapped to the Jordan frame to 2e-7 (`tests/check_horndeski_frontend.py`); the solver's full
  perturbations have the table's G_eff on small scales to 1e-6 (`test_horndeski_table`); the simulation's growth
  agrees with the solver's transfer functions to 4e-5. Regression case `horndeski_kmouflage_cola`, transfer table
  `input/transfer_tables/horndeski_kmouflage.txt`.

### Einstein-Boltzmann solver: reduced Horndeski from its Lagrangian (horndeski_table)
- `horndeski_table` (`model_file`, `hd_stability_check`): the background (`BackgroundModel_HorndeskiTable.h`) and the
  alpha-parameterization perturbations (`PerturbationModel_HorndeskiTable.h`, full, stability checked) of the table
  of `SimulationCode/scripts/horndeski_frontend.py`, which now also derives M*^2, alpha_K, alpha_B, alpha_M, their
  derivatives and the matter term Rx from K, G3, G4 (Bellini & Sawicki 2014, simplified symbolically). New string
  parameter `model_file` (CosmologyParameters, BackgroundParameters, the .ini files); the table's Omega_m and Omega_r
  are checked against the run. `params/horndeski_table.ini`.
- The frontend: tables from a = 1e-8 to 3 by default (the solver's range); Omega_r as FML computes it; the initial
  field velocity of `initial = early` can be an expression (the tracker: `xi / E**2`); the cubic Galileon example
  starts on its tracker.
- Validated (`tests/test_horndeski_table.cpp`): the cubic Galileon from its Lagrangian reproduces `cubic_galileon`
  (H 2e-7, growth and Psi 1e-6; P(k) 2e-5 and C_ell^TT 3e-6 with `cmb`); Brans-Dicke's full solution has the
  frontend's quasi-static G_eff on small scales to 1e-6; a table made for another Omega_m is refused.
- SimulationCode: `cosmology_model = Horndeski` (`cosmology_horndeski_filename`; the IC of `ic_type_of_input =
  internal` from `horndeski_table`); `gravity_model_horndeski_filename` defaults to that table. The cubic Galileon run
  through it gives the P(k) of the CubicGalileon models to 1e-5 (IC included). Regression cases now use it, with the
  transfer table `input/transfer_tables/horndeski_cubic_galileon.txt`.
- The dark energy of an H table (`make_tabulated_E`) has an analytic d2rhodx2 from its spline (the default finite
  difference with step 1e-3 mixed spline intervals: 8e-5 relative errors).

### SimulationCode: generic reduced Horndeski (as Hi-COLA)
- `scripts/horndeski_frontend.py`: from K(phi, X), G3(phi, X), G4(phi) (sympy expressions in a JSON file; examples
  in `input/horndeski`) it derives the background equations from the minisuperspace action, solves them (from today
  with dphi/dlna from the Friedmann constraint, or from early times shooting a parameter for E(a = 1) = 1) and writes
  H(z) (for `cosmology_model = Tabulated`) and the quasi-static force (Kimura, Kobayashi & Yamamoto 2012): the
  Newtonian force rescaled by 1/(2 G4) and a fifth force of the DGP form with r_c(a), beta(a). The coefficients are
  simplified symbolically with the background equations, so their GR parts cancel exactly.
- `FML/Cosmology/Perturbations/QuasiStaticGravity_Horndeski.h` (the theory from the table: mu, Sigma, the 2LPT source,
  the Vainshtein screening) and `gravity_model = Horndeski` (`gravity_model_horndeski_filename`, `_exact_solution`,
  `_smoothing_filter`, `_smoothing_scale_over_boxsize`): linear, screening approximation or DGP's multigrid solver.
  `GravityModelScreened::newtonian_factor` rescales the Newtonian part of the force (1 for the other models).
- Validated (`tests/check_horndeski_frontend.py`): the cubic Galileon's G_eff and r_c, Brans-Dicke's G_eff =
  (4 + 2 omega) / ((3 + 2 omega) phi) and Sigma = 1/phi (to 1e-12), the Brans-Dicke attractor; with the cubic Galileon
  tables the model gives the P(k) of `gravity_model = CubicGalileon` to 4e-6 (linear, screening, multigrid).
- Regression cases `horndeski_cubic_galileon_cola`, `horndeski_cubic_galileon_exact_multigrid`,
  `horndeski_brans_dicke`.

### SimulationCode: density smoothing for the cubic Galileon's screening
- `gravity_model_cubic_galileon_smoothing_filter` and `_smoothing_scale_over_boxsize`, as for DGP (default: none).

### SimulationCode: interacting dark energy
- `cosmology_model = IDE` (`cosmology_ide_w`, `cosmology_ide_xi`, `cosmology_ide_cs2`): the background and IC of FML's
  `ide`, the energy exchange Q = xi H rho_DE along the dark-matter 4-velocity, perturbed (as in the solver) by the
  local expansion of the dark matter. On sub-horizon scales a CDM particle gains xi/3 rho_DE times the change of its
  volume and keeps its momentum: the particles carry their own masses, updated before the force of every step from
  the number density on the particle grid (`src/SimulationIDE.h`; `ParticleWithMass` has a volume field, the default
  particle type is now 120 bytes in 3D). The linear mass growth m1(a) enters the source of D1
  (`GravityModel::ide_mass_growth`, iterated with the growth), so the COLA frame follows the particles. The mean CDM
  mass is `cdm_mass_factor(a)` (the Poisson normalization, the species weights).
- Validated (xi = -0.1, w = -0.9, 32^3 particles in 1000 Mpc/h, 1e-4 times the power, against the solver's transfer
  functions): the extra growth over xi = 0 from z = 49 to 0 (+10.3% for delta_cb; uniform mass changes would give
  +2.4%) agrees to 6e-4 for k < 0.02 h/Mpc (CDM and baryon particles: CDM 7e-4, baryons 1e-4), 8e-3 too small for
  k < 0.05 h/Mpc (the volume is smoothed on the particle grid); COLA as Quinn. In the nonlinear regime the CDM in
  voids runs out (the masses stop at zero).
- Not with massive neutrinos; with `particle_baryons` only with the displacement relative mode, not with BullFrog.
- Regression cases `ide_cola`, `ide_baryons_quinn` (table `input/transfer_tables/ide.txt`).

### SimulationCode: the cubic Galileon
- `FML/Cosmology/Perturbations/QuasiStaticGravity_CubicGalileon.h`: the quasi-static cubic Galileon on its tracker,
  derived from the scalar field equation: the DGP brane-bending equation with r_c(a)^2 = E^2 / (2 Omega_phi(a)
  Omega_phi0) and beta(a) = (1 - 2 dlnH/dlna - Omega_phi(a)) / (3 Omega_phi(a)); mu = Sigma = 1 + 1/(3 beta) (1.77
  today; the quasi-static limit of the Einstein-Boltzmann solver's equations), the 2LPT source and the Vainshtein factor of the spherical top-hat.
- `cosmology_model = CubicGalileon` (the tracker background, no parameters) and `gravity_model = CubicGalileon`
  (needs it): linear, the screening approximation (also the stronger force in underdense regions) or the exact
  equation with DGP's multigrid solver (`gravity_model_cubic_galileon_exact_solution`). In deep voids (delta < -0.6
  today) the equation has no real solution: `DGPSolverCosmology::set_allow_negative_discriminant` sets the
  discriminant to zero there (and counts the cells) instead of stopping, as Barreira et al. 2013 (arXiv:1306.3219).
- Validated: linear growth from z = 49 to 0 over the same background with GR, +2.03% in the simulations (linear,
  screening and multigrid alike) vs +2.07% from the quasi-static growth equation; nonlinear P(k)/P_GR at z = 0 (256
  Mpc/h, 64^3): 1.04-1.065 for k = 0.03-1.5 h/Mpc with the exact equation, 1.03-1.06 with the screening approximation
  (1.04-1.21 without screening). `test_galileon` checks mu, Sigma and the 2LPT source against the solver's equations.
- Regression cases `cubic_galileon_cola`, `cubic_galileon_exact_multigrid`.

### Covariantised dark Thomson-like scattering
- Einstein-Boltzmann solver: `covariant_dark_scattering` (`cds_alpha`, `ds_w`, `ds_cs2`), the interaction
  Q^mu = alpha_bar (u_DE^mu - u_c^mu) (Beltran Jimenez et al. 2020): the dark-scattering equations with the rate
  Gamma_c = alpha H0 a^4 / Omega_c0, Gamma_DE = Gamma_c rho_c / ((1 + w) rho_DE) (`DarkScatteringRate::Covariant` in
  `SpeciesPerturbation_DarkScattering`; wCDM background). Tests (`test_dark_scattering.cpp`): alpha = 0 is wCDM, the
  Einstein constraints hold, the growth follows the two-fluid growth equations with the drag (to 1e-6), suppression.
- SimulationCode: `cosmology_model = CovariantDarkScattering` (`cosmology_ds_w`, `cosmology_cds_alpha`,
  `cosmology_ds_cs2`): the dark-matter drag alpha a^3 / (Omega_c0 E) per ln a
  (`BACKGROUND::covariant_dark_scattering_cdm_drag`), with one set of CDM+baryon particles and `particle_baryons`.
- Validated (alpha = 1, w = -0.98, as arXiv:2510.12551): the simulations follow the growth of the N-body equations to
  1e-3 (separate CDM and baryons; one set of particles overestimates the CDM+baryon suppression by 2.4e-3 with this
  strong drag) and the solver for k > ~0.05 h/Mpc. On larger scales the solver's dark energy moves with the dark
  matter (v_DE / v_c = 0.43 at k = 0.0075 h/Mpc), which the N-body equations neglect (as the N-body work on these
  models): CDM suppression -9.1% (N-body) vs -6.2% (solver) at k = 0.008 h/Mpc.
- Regression cases `covariant_dark_scattering_cola`, `covariant_dark_scattering_baryons_fastpm` (table
  `input/transfer_tables/covariant_dark_scattering.txt`).

### Corrections to the validation of dark scattering with baryon particles and of coupled quintessence
- The "linear theory" column of SimulationCode's P(k) files is P(k, zini) times the growth of the code's gravity model
  (`linear_pofk_cb`), not the solver's P(k) at the output, so the comparisons with it in the two entries below were
  against the code's own one-fluid growth. Against the solver's transfer functions directly: coupled quintessence
  agrees to 4-7e-4 at k = 0.02-0.03 h/Mpc (larger in the largest-scale bin and towards the particle Nyquist
  frequency); dark scattering (w = -0.9, xi = 50) agrees per species for k > ~0.07 h/Mpc but the solver has less
  suppression on larger scales (its dark energy moves with the dark matter; CDM -4.9% instead of -6.2% at k = 0.008
  h/Mpc). MODELS.md and SPECIES.md are corrected.

### SimulationCode: coupled quintessence
- `cosmology_model = CoupledQuintessence` (`cosmology_cq_lambda`, `cosmology_cq_beta`): the background and IC of FML's
  `coupled_quintessence`, with the varying CDM mass (rho_c a^3 ~ exp(-beta phi)) in the Poisson normalization
  (`Cosmology::clustering_mass_factor`; exactly 1 for the other models).
- `gravity_model = CoupledQuintessence` (needs that cosmology, as JBD): the CDM feels G (1 + 2 beta^2) from the CDM
  and the velocity term +beta phi' v. One set of CDM+baryon particles: a momentum-weighted fluid (G_eff/G = 1 + 2 beta^2
  f_c^2, friction f_c (-beta phi')). With `particle_baryons = true`: the PM force is gravity alone, the CDM gets the
  fifth force of the CDM density in a second kick (`kick_cdm_fifth_force`, no extra memory), its own friction and
  steps; delta_cb, the species P(k), shot noise, IC and halo masses use the time-dependent CDM fraction
  (`cb_weight`). Not with massive neutrinos; with particle_baryons not with BullFrog or the short-range force.
- `GravityModel`: the velocity friction is the gravity model's (`velocity_friction`, `velocity_friction_cdm`,
  `velocity_friction_integral`; by default the cosmology's, i.e. dark scattering), plus `GeffOverG_gravity` and
  `has_cdm_fifth_force` / `cdm_fifth_force_coupling` for a force of the CDM on the CDM alone.
- `src/SpeciesTimeStepping.h`: the two-fluid growth with species couplings and a varying CDM fraction (dark
  scattering unchanged, bit-identical).
- Validated against the Einstein-Boltzmann solver (lambda = 0.5, beta = 0.15, relative to beta = 0): one-fluid growth
  to 1e-4; simulations (Quinn, FastPM, COLA + Quinn/FastPM) to 7-9e-4 for the CDM, baryons and CDM+baryons (the
  resolution), delta_b/delta_c at z = 0 to 3e-4. Regression cases `coupled_quintessence_cola`,
  `coupled_quintessence_baryons_cola`, `_fastpm` (table `input/transfer_tables/coupled_quintessence.txt`); the
  existing cases are bit-identical.

### SimulationCode: dark scattering with CDM and baryon particles
- `cosmology_model = DarkScattering` with `particle_baryons = true`: the CDM particles feel the full drag
  (`Cosmology::velocity_friction_cdm`), the baryon particles none. Both take the steps of the CDM+baryon fluid with
  their own kick, drift and velocity factors (`src/SpeciesTimeStepping.h`): Quinn/Tassev from the species' friction,
  FastPM from the two-fluid linear growth (D_c, D_b sourced by delta_cb). With COLA the CDM+baryon frame plus the
  term (velocity factor of the species - that of the frame) v_LPT per kick. Not with BullFrog or neutrino particles.
- `FML/NBody/TimeStepping.h`: `restep(steps)` (the coefficients of another species at the same scale factors) and
  an optional `force_growth` (FastPM with several species). The one-species steps are unchanged.
- Validated (1e-4 times the power, relative to wCDM): CDM / baryons / CDM+baryons follow the two-fluid growth to
  <= 6e-4 with Quinn (200 steps), FastPM (10), COLA + Quinn (10) and COLA + FastPM (10); the CDM+baryon growth agrees
  with the Einstein-Boltzmann solver to 7e-4 (2x force grid; finer grids damp the CDM-baryon difference on the same
  lattice, see SPECIES.md). Test: `tests/test_timestepping.cpp` (the exact EdS two-species growing mode with FastPM at
  any step size, second-order convergence of Quinn, restep). Regression cases `dark_scattering_baryons_cola` and
  `_fastpm` (table `input/transfer_tables/dark_scattering.txt`); the existing cases are bit-identical.
- `tests/make_transfer_tables.py` writes the axion IC defaults (it failed with all_parameters_must_be_in_file).

### SnapshotAnalyzer: hybrid bias spectra
- `hybridbias = true` (`hybridbias_*`): the 15 cross spectra P_ab(k) of the Lagrangian bias operators
  (1, delta_L, delta_L^2, s^2, nabla^2 delta_L) advected with the particles of a snapshot; `hybridbias_z<z>.txt` with
  SimulationCode's columns plus Plinear(k), the linear field of this realization in the same bins. The linear field
  comes from either
  - an initial-conditions snapshot of the same particles (`hybridbias_ic_snapshot`): the lattice and its offset are
    found from the positions, the displacement Psi = x - q gives delta_L = -div Psi with a 2LPT correction
    (`hybridbias_ic_lpt_correction = "2lpt"`), and the particles are matched to the lattice by ID (any ID scheme);
  - or a linear field file (`hybridbias_linear_field_source = "file"`), with the lattice index from the particle IDs
    (`id - hybridbias_id_offset`, SimulationCode's convention) or, if also given, from the IC snapshot.
  It is scaled to the snapshot with D(z)/D(z_L) of the analysis cosmology (or `hybridbias_growth_ratio`).
- SimulationCode: `hybridbias_output_linear_field = true` writes the linear field of the IC
  (`hybridbias_linear_field_<name>.dat`, format in `FML/ComputePowerSpectra/HybridBiasLinearFieldIO.h`, also
  writable from numpy).
- Shared code: `FML/Analysis/HybridBias.h`.
- Validated against SimulationCode's in-run spectra (64^3 in 256 Mpc/h, z = 20 to 0): from the linear field file
  equal to 2e-5 of sqrt(P_aa P_bb) (float32 positions), from the IC snapshot to < 0.3% for most pairs and 0.8% for
  delta^2 delta^2 and s^2 s^2 with the 2LPT correction (up to 18% without it), identical on 1, 2 and 4 tasks; with
  the same radiation content (`cosmology_Omega_r`), else D(z)/D(z_L) is 0.4% high from z = 20.
- Tests: `Analysis/tests` (growth ratio in EdS and LCDM, the file round trip, the field of a Zel'dovich lattice, ID
  matching, errors); `SnapshotAnalyzer/tests` (both sources agree, Plinear, independent of the number of tasks).
- Fixed: the cosmic-web/Minkowski particle front-end test compared floats exactly and could fail with threads.

### SnapshotAnalyzer: cosmic web and Minkowski functionals
- `cosmicweb = true` (`cosmicweb_*`): T-web classification of the Gaussian-smoothed density; `cosmicweb_z<z>.txt`
  with the volume and mass fractions of voids, sheets, filaments and knots for each eigenvalue threshold.
- `minkowski = true` (`minkowski_*`): Minkowski functionals V0-V3 of the excursion sets of the smoothed density
  contrast (thresholds in nu = delta / sigma_0 or delta; FML/Morphology, Crofton estimator) with the Gaussian random
  field predictions for the sigma_0 and sigma_1 of the same field and the Euler characteristic; `minkowski_z<z>.txt`.
- Shared code: `FML/Analysis/CosmicWeb.h`, `Minkowski.h` and `DensityGrid.h` (density contrast grid, Gaussian
  smoothing). The SnapshotAnalyzer Lua reader also reads lists of numbers (`std::vector<double>`).
- Tests: `Analysis/tests` on a Gaussian random field: T-web fractions at lambda_th = 0 of (0.08, 0.42, 0.42, 0.08)
  (Doroshkevich 1970) and Minkowski functionals equal to the predictions (~1% for V0, V1, 5% V2, 8% V3 of their
  amplitude), sigma_1/sigma_0 of smoothed white noise; `SnapshotAnalyzer/tests`: independent of the number of tasks,
  the knots are the blobs (their mass fraction), the excursion sets of the blobs have Euler characteristic 3.

### SnapshotAnalyzer: bispectrum
- `bispectrum = true` and the `bispectrum_*` parameters (SimulationCode's names; defaults nmesh 128, nbins 16, CIC,
  interlacing): `bispectrum_z<z>.txt` with SimulationCode's columns. Shared code: `FML/Analysis/PowerSpectrum.h`
  (`BispectrumSettings`, `measure_bispectrum`, `write_bispectrum`). On a SimulationCode snapshot it equals
  SimulationCode's bispectrum to the float32 precision of the Gadget positions (~2e-6).
- Tests: `Analysis/tests` (equals `compute_bispectrum`, k in h/Mpc, the file, settings checks) and
  `SnapshotAnalyzer/tests` (independent of the number of tasks and read mode, symmetric, B > 0 on large scales).

### FriendsOfFriends: relaxed FoF
- `FriendsOfFriends/RelaxedFoF.h`: `FML::FOF::RelaxedFriendsOfFriends`, the relaxed FoF of Dai, Feng, Seljak & Singh
  2019 (arXiv:1908.05276) as in FastPM (`libfastpm/rfof.c`): FoF passes with a linking length per halo-size bin
  (longer for small halos; eqs. 2.2-2.5) and rejection of fake halos by their 3D velocity dispersion (eqs. 2.1, 2.6).
  FastPM's fitted parameters are the defaults; `paper` mode adds the shrinking linking length of Algorithm 1. The
  particles are not reordered. See `FriendsOfFriends/RelaxedFoF.md` (also: with the default parameters r0(z) <= 0,
  i.e. every halo rejected, for z > 2.2).
- `FriendsOfFriends`: an optional `mean_particle_separation` (the linking length of a subset in units of the
  separation of the whole simulation); tasks without particles are now allowed (before: an error); `FoF_verbose`.
- SimulationCode: `fof_relaxed = true` and the `fof_relaxed_*` parameters; the halo catalogue then has the pass,
  bin, linking length and sigma_v / V_std of each halo (text columns, HDF5 group `RelaxedFoF`).
- SnapshotAnalyzer and FML/Analysis (`HaloSettings`, `find_halos`): the same `fof_relaxed*` parameters, defaults and
  catalogue columns; the redshift, E(z) and units come from the AnalysisContext. Tests: `Analysis/tests` (the
  catalogue equals RelaxedFriendsOfFriends, a hot clump is rejected) and `SnapshotAnalyzer/tests` (both modes on
  1/2/4 tasks; with scipy the halos of the independent implementation).
- Tests (`FriendsOfFriends/tests`, 1/2/4 MPI tasks): the halos equal those of an independent scipy implementation
  (`make_rfof_reference.py`) for both modes at three redshifts; standard FoF; subsets with empty tasks.

### Emulator/NeuralNetwork: neural-network emulators (train and evaluate in C++)
- `Emulator/NeuralNetwork/NeuralNetwork.h` (header only): `FML::EMULATOR::NEURALNETWORK::NeuralNetwork` (fully
  connected, 9 activations, input/output standardization, `evaluate`, `jacobian`, text `save`/`load`) and `train()`
  with the recipe of the Sesame pipeline's Emulator.py (PyTorch Lightning): Adam with L2 weight decay, gradient-norm
  clipping, ReduceLROnPlateau, early stopping and stochastic weight averaging, with the same defaults except two:
  standardized data and Glorot initialization (Emulator.py's N(0, 1e-3^2) starts on a ~50-epoch plateau, also in
  PyTorch, where its schedule and early stopping end the training). Also `read_csv_columns`.
- `export_lightning_emulator.py`: a trained Emulator.py checkpoint to the FML format.
- Tests against PyTorch (outputs, losses, gradients, clipped Adam steps to ~1e-15; ReduceLROnPlateau; an exported
  checkpoint) and finite differences; an example emulating a linear P(k) in (Omega_m, sigma8, n_s).

### LatinHyperCube: Latin hypercube sampling
- `LatinHyperCube/LatinHyperCube.h` (header only): `FML::SAMPLING::LatinHyperCube`, after
  `scipy.stats.qmc.LatinHypercube` (scipy 1.18): strength 1 and orthogonal-array strength 2 (n = p^2, p prime),
  `scramble`, the `random_cd` (centered-discrepancy swaps, O(n d) per proposal) and `lloyd` optimizations, `random`,
  `integers`, `reset`, `fast_forward`; also `scale` and `centered_discrepancy` (equal to scipy's documented value).
- Portable seeds (the same points with every standard library, not numpy's). Lloyd uses Monte Carlo centroids of the
  Voronoi cells clipped to the cube instead of Qhull vertex means. Tests in `LatinHyperCube/tests`, example in
  `LatinHyperCube/example`.

### ReACT: native halo-model reaction; the external backend removed
- `nonlinear = react` now computes the halo-model reaction natively: `SphericalCollapse/ScreenedSphericalCollapse.h`
  (spherical collapse with a screened fifth force: Hu-Sawicki f(R) thin shell, nDGP Vainshtein, the most probable
  environment), `HaloModel/HaloModelReaction.h` (real and pseudo one-halo terms, E, k*, massive neutrinos;
  `ReactionTable` for the solver) and `PerturbationTheory/MGOneLoop.h` (one-loop P with kernels evolved in time with
  mu, gamma2, gamma3, for k*). No external code, no `USE_REACT`, no SUNDIALS; `react_z_max` may now be up to 10.
- Against ACTio-ReACTio (a36dda02): delta_c to 8e-5, the one-halo terms to 2e-3, R to 2e-4 (f(R)) and 6e-4 (nDGP),
  1e-3 (CPL with neutrinos) for z <= 2 (`tests/test_screened_collapse`, `tests/test_halomodel_reaction`,
  `PerturbationTheory/tests/test_mg_oneloop`). Solver: `EinsteinBoltzmannSolver/tests/test_react_physics` (f(R) N-body
  fit, limits, w0wa and neutrinos against HMcode-2020).
- Intentional difference: the f(R) third-order screening term gamma3 is the correct one (Koyama, Taruya & Hiramatsu
  2009 eq. 3.6; Bose & Koyama 2016 eqs. 2.14, 2.34; checked against the exact expansion of the field perturbation);
  ACTio-ReACTio's (BeyondLCDM.cpp) is 1/3 of it. R differs by up to ~3e-3 for |fR0| = 1e-5. New option
  `react_compat_gamma3 = true` (and `mg_hu_sawicki(..., react_gamma3 = true)`) reproduces ReACT.
- Also avoided: ACTio-ReACTio's bracket of the initial overdensity in the modified-gravity collapse (delta_c pinned at
  the bracket edge at high z, 5% low at z = 2.3).
- Removed: `FML/ReACT` (the wrapper of the external backend, its builder and tests), `USE_REACT`, `REACT_LIB`. The
  reference values and the tools that regenerate them with the original code are in `tests/reference/react`.

### Documentation: SimulationCode and Einstein–Boltzmann solver READMEs
- `SimulationCode/README.md` is now an overview (features, building, running, output, a map of the documentation);
  the details moved, unchanged, to `MODELS.md`, `INITIAL_CONDITIONS.md`, `EVOLUTION.md`, `SPECIES.md`, `ANALYSIS.md`
  and `DEVELOPING.md`. The "see README" pointers in the parameter descriptions, warnings and `parameterfile.lua` now
  name the right file (`PARAMETERS.md` regenerated).
- `Cosmology/EinsteinBoltzmannSolver/README.md` likewise, with the details in `OPTIONS.md` (nonlinear spectra, tensor
  and isocurvature modes, precision) and `DEVELOPING.md` (code layout, models, validation, the report).

### Cosmology: one copy of the Eisenstein & Hu fits
- `Cosmology/Spectra/EisensteinHu.h` (header only): the Eisenstein & Hu (1998) transfer functions with and without
  the baryon wiggles and the power spectrum shapes k^n_s T^2 (k in h/Mpc). Replaces the four copies of the no-wiggle
  fit in `Cosmology/Spectra/PowerSpectrumTwoPoint.cpp`, `HaloModel/HMcode2020.cpp`, `FieldLevel/FieldLevelBAO.h` and
  `PerturbationTheory/tests/test_perturbation.cpp` (results equal to 2e-15); `PerturbationTheory/NoWiggle.h` uses it.

### PerturbationTheory: wiggle/no-wiggle splits of the linear P(k)
- `PerturbationTheory/NoWiggle.h`: the no-wiggle P(k) by the discrete sine transform method (Hamann et al. 2010,
  Wallisch 2018; a port of velocileptors' pnw_dst, with a bump detection that does not depend on the sampling of P),
  by a Gaussian smoothing of P / P_ref in ln k (Eisenstein & Hu no-wiggle reference by default) and by a
  Savitzky-Golay filter; the Eisenstein & Hu (1998) transfer functions with and without wiggles.
- `EPTRedshiftSpace` now defaults to the DST no-wiggle spectrum (`Options::nowiggle`; the Savitzky-Golay one of
  velocileptors' REPT leaves ~2% wiggles at k ~ 0.1 - 0.3 h/Mpc and changes the multipoles by up to 3%).
  `PerturbationTheory/tests/test_nowiggle`.

### PerturbationTheory: IR-resummed one-loop EPT in redshift space (velocileptors)
- `PerturbationTheory/EPTRedshiftSpace.h`: P(k, mu) and the multipoles P_0, P_2, P_4 of biased tracers in one-loop
  Eulerian PT with IR resummation (wiggle/no-wiggle split, the wiggles damped by exp(-k^2 Sigma^2 (1 + f(2 + f) mu^2)
  / 2)), Eulerian bias to cubic order, counterterms, stochastic terms, Alcock-Paczynski and bias-independent 19-column
  tables. A port of velocileptors' REPT (MIT) and of the EPT velocity-moment tables behind it (`EPTVelocityMoments`).
  The no-wiggle spectrum is user-supplied or velocileptors' Savitzky-Golay filter (cutoff applied once).
- Reproduces velocileptors (its internal grid) to ~1e-8. That grid is not converged (0.2-0.5% at k = 0.3-0.5 h/Mpc
  in the real-space P), so the default grid is 1e-5 - 1e3 h/Mpc with N = 6000: 6e-5 against the direct one-loop SPT
  of OneLoop.h for k <= 0.5. `PerturbationTheory/tests/test_rept`.

### PerturbationTheory: one-loop LPT of biased tracers in redshift space (velocileptors)
- `PerturbationTheory/LPTRedshiftSpace.h`: P(k, mu) and the multipoles P_0, P_2, P_4 of biased tracers in one-loop
  Lagrangian perturbation theory with resummed displacements (Chen, Vlah, Castorina & White 2021): bias up to cubic
  order, EFT counterterms, stochastic terms, Alcock-Paczynski, an optional IR split. A port of velocileptors'
  LPT_RSD (MIT); `LagrangianQFunctions.h` (its q-functions) and `FFTLog/SphericalBesselTransform.h` (its FFTLog).
  Bias-independent multipole tables, so a fit of the bias/nuisance parameters only combines columns.
- Reproduces velocileptors (its settings) to 7e-9. Those settings are not converged (jn = nmax = 5: P_2 off by up to
  4% at k = 0.2 h/Mpc; ngauss = 3: P_4 to ~1%), so the defaults are jn = nmax = 10, ngauss = 4, N = 1024. Checked
  against a direct integration of the redshift-space Zel'dovich P(k, mu) (0.02-0.12%), the real-space CLEFT of
  HybridBiasOneLoop.h at f = 0 (2e-4) and the Kaiser limit. Odd N (1-10% errors) and log10_kmax > 1 are rejected.
  `PerturbationTheory/tests/test_lptrsd`.

### SimulationCode: a nonlinear P(k) prediction for f(R)
- `FML/Emulator/FofrFittingFunction.h`: the fitting functions of Winther et al. 2019 (arXiv:1903.08798) for
  P_f(R)/P_LCDM in Hu-Sawicky f(R) with n = 1, nonlinear (`nonlinear_boost`, 1e-7 <= |fR0| <= 1e-4, z <= 3,
  k <= 10 h/Mpc) and linear (`linear_boost`), ported from github.com/HAWinther/FofrFittingFunction (identical to C/fit.c
  on 4e5 points; the linear one follows Python/fit_lin.py: C/fit_lin.c used the integer abs, which set k = 1 for all
  effective k < 2). Tests in `tests/test_emulator`.
- SimulationCode: `GravityModel::nonlinear_boost_over_GR` (f(R) with n = 1 uses the fit) and
  `NBodySimulation::nonlinear_over_linear_prediction`. The P_NL column of the P(k) outputs for f(R) (n = 1) is now
  P_linear,GR x EuclidEmulator2 boost x the f(R) boost (was the f(R) linear P(k) times the LCDM EuclidEmulator2 boost);
  a GR gravity model is set up for the linear GR growth unless `ic_use_gravity_model_GR` already gives one. GR and the
  other models are unchanged. A 128^3, 256 Mpc/h COLA run (screening approximation, |fR0| = 1e-5, same IC as GR) has
  P_f(R)/P_GR within ~2% of the fit for k < 1.5 h/Mpc at z = 0 (COLA at this resolution is a bit low).

### HaloModel: one module for the halo models (HMcode-2016, HMcode-2020, shared building blocks)
- HMcode-2020 moved from `Cosmology/Spectra/HMcode.h` to `FML/HaloModel/HMcode2020.h`
  (`FML::COSMOLOGY::HALOMODEL::HMcode2020`); `Cosmology/Spectra/HMcode.h` forwards to it (`FML::COSMOLOGY::HMcode`)
  for now. The solver links `HMcode2020.o` and `HaloModelTools.o` (Cosmology.mk, SimulationCode CMake).
- New `HaloModel/HaloModelTools.h`: the building blocks the three halo models shared as copies (`LinearVariance` for
  sigma(R), dln sigma/dln R and sigma_v; top-hat window; NFW profile and transform, now with a series for k r_v < 0.01
  instead of 1; `ShethTormen` with the exact normalisation; Bullock concentrations; the Mead 2017 and HMcode-2016
  fits; the HMcode transition). HMcode2020, HaloModel and AxionHMcode use them. HMcode-2020 total P(k) changes by
  < 2e-14 (its one-halo term by 3e-8 at k = 1e-3 h/Mpc), AxionHMcode by < 6e-16.
- `HaloModel` rewritten: input `HaloModelCosmology` (collapse model, Omega_m, f_nu, P_m(x, k), P_cb(x, k)) from
  `cosmology_from_pofk_file`/`_spline` or `cosmology_from_background` (new `HaloModelBackground.h`); options in
  `HaloModelOptions` with `Prescription::Standard` or `HMcode2016` (was the `hmcode` flag); results through accessors
  (`pofk`, `pofk_onehalo`, `dndlogM`, `bias_of_M`, `concentration`, ...) and `state()`. Customisation functions get a
  `const HaloModel &` (were member lambdas taking `HaloModel *`). HMcode-2016 no longer overwrites the user's
  `hmcode_*` parameters; the global `_ACCURACY_BOOST` is the option `accuracy_boost`.
- Massive neutrinos in HaloModel (f_nu was never set before): cold-matter variance for the peak heights, mass
  function and concentrations, total matter for the two-halo term, sigma8 and sigma_v of the fits. HMcode-2016 as
  CAMB `mead2016`; the Standard model multiplies the one-halo term by (1 - f_nu)^2.
- HMcode-2016 additions as in CAMB: the Dolag correction (A (D(10)/D_LCDM(10))^1.5, so w0wa and other expansion
  histories) and alpha clamped to [0.5, 2]. Against CAMB 2.0.5 `mead2016` with identical linear spectra
  (new `test_hmcode2016`): 0.060% (LCDM), 0.030% (m_nu = 0.3 eV), 0.050% (w0wa, Omega_K = 0.02), z = 0-2,
  k = 0.01-10 h/Mpc. LCDM P(k) unchanged (< 3e-11); n(M) changes by 2.4e-4 (Sheth-Tormen A = 0.216149 instead of
  0.2162; P(k) is normalised and does not depend on A).
- `nonlinear = hmcode2016` in the Einstein-Boltzmann solver: new `HaloModel/HMcode2016.h` with the interface of
  HMcode2020 (table and one-redshift spectrum) on top of HaloModel. The solver now also links Halomodel.o,
  SphericalCollapse*.o, Math.o and FileUtils.o (Cosmology.mk).
- `HaloModel/PythonWrapper`: pybind11 instead of SWIG (`bindings.cpp`; `numpy.i`, `InterfaceFile.i` and `Wrapper.cpp`
  removed); `HaloModelWrapper.py` keeps its interface.

### Symmetron: the generalised (N, M) potential
- `gravity_model_symmetron_N` and `_M` (even integers, M > N >= 2; fiducial (2, 4), the original symmetron):
  V = H0^2 phi_*^2 / (xi^2 (M - N)) [-(phi/phi_*)^N / N + (phi/phi_*)^M / M], beta(phi) = beta (phi/phi_*)^(N-1)
  (Brax, Davis, Li, Winther & Zhao 2012, arXiv:1206.3568, Sec. III A). L is the range in vacuum (xi = H0 L / c).
- In the shared theory (`QuasiStaticGravity_Symmetron`: background field, mass, mu, Phi_crit = phi/(2 beta(a) M_pl)),
  the multigrid solver (`SymmetronSolverCosmology`, eq. 68; returns forcenorm (phi/phi_*)^N) and SimulationCode. Both
  take (N, M) as optional last arguments (default (2, 4)).
- (2, 4) gives the same P(k) to the last digit as before (regression case `symmetron_exact_multigrid`).
- Tests: the background field is the minimum of V_eff and m^2 its curvature for (2,4), (2,6), (4,6), (4,8)
  (`test_quasi_static`); a uniform density and linear theory with the multigrid solver for (2,4), (2,6), (4,6)
  (`test_multigrid`). 64^3 particles in 200 Mpc/h, a_ssb = 0.5, beta = 1, L = 4 Mpc/h, exact solution at z = 0:
  P/P_GR - 1 at k = 1 h/Mpc is +3.4% for (2, 4), +10.5% for (2, 6) and 0.0% for (4, 6) (paper: larger M strengthens,
  larger N weakens the fifth force).

### SimulationCode: the dilaton gravity model
- `gravity_model = "Dilaton"`: the generalised environment-dependent dilaton of Brax, Davis, Li, Winther & Zhao 2012
  (arXiv:1206.3568) with parameters `gravity_model_dilaton_A2`, `_beta0`, `_r` (r <= 3/2; 3/2 is the original dilaton,
  beta = beta0 a^s) and `_xi` (range 2998 xi Mpc/h today). Linear, screening (potential screening with
  Phi_crit = 1/(2 A2), the chameleon estimate with phi(a)/M_pl = beta(a)/A2) and exact (multigrid) fifth force.
- Theory in `Cosmology/Perturbations/QuasiStaticGravity_Dilaton.h` (beta(a), m(a), mu(k,a), the screening).
- `MultigridSolver/DilatonSolver.h`: solves for w = phi/phi_bar with the standard Laplacian; the Gauss-Seidel update
  solves the equation in a cell exactly in ln w (strictly monotone, bracketed by the local minima of the effective
  potential for the extreme densities). The paper's form (u = ln phi with D[e^u Du]) did not converge at high
  redshift. At z ~ 30 the field still varies by e^(+-40) between the empty and full cells of the particle lattice, so
  use `multigrid_start_redshift` (~3-5; beta(a) << 1 before): the example parameterfile sets 4 for the dilaton.
- 64^3 particles, 128^3 force grid, 200 Mpc/h, A2 = 5e5, beta0 = 0.5, r = 1, xi = 1e-3: P(k)/P_GR - 1 at z = 0 is
  +19% at k = 1.9 h/Mpc for the linear fifth force, and within 1% of GR for both the screening approximation and the
  exact solution (which agree to < 1% at all k). 8-22 V-cycles per step below z = 4.
- Tests: `tests/test_multigrid.cpp` (uniform density = the minimum of the effective potential for r = 1 and 3/2,
  linear theory, the exact discrete solution for the paper's nonlinear sine profile, a screened halo, the warm start);
  regression case `dilaton_exact_multigrid`. New parameter check `check::at_most`.

### ReACT: optional official halo-model reaction engine (superseded: see the native reaction above)
- `FML/ReACT` interfaces to pinned ACTio-ReACTio v2, including massive neutrinos, with explicit [z][k]
  spectrum inputs, unit/order checks, serialized backend calls and immutable reaction tables. The optional
  private-backend builder includes SUNDIALS 4.1.0; ordinary builds do not require either dependency.
- `nonlinear=react` combines reactions with an HMcode-2020 GR pseudo spectrum matched to the target linear
  power at every redshift. Supports flat LCDM, Hu-Sawicki n=1, LCDM-background nDGP and smooth CPL models.
  At z>react_z_max (at most 2.5), it explicitly uses the matched pseudo with R=1; this is a high-z approximation.
- Reference fixtures compare the C++ interface with the official Python wrapper for GR, f(R), nDGP and
  CPL with neutrinos; separate tests cover input validation and interpolation. See `ReACT/README.md`.

### Nonlinear spectra: Bird neutrinos and HMcode-2020
- `nonlinear = halofit_bird` adds the updated Takahashi-compatible Bird neutrino corrections; the existing
  `halofit` option is unchanged. The massless-neutrino limit reproduces it exactly.
- `nonlinear = hmcode2020` adds gravity-only HMcode-2020 for LCDM and smooth w0wa backgrounds, including curvature,
  cold-matter variances, massive neutrinos, growth-history-dependent collapse, concentration corrections and BAO
  damping. Both new methods feed nonlinear matter outputs and the Limber lensing potential.
- `Cosmology/Spectra/HMcode.h` exposes total/cold linear-spectrum callbacks, configurable tables and single-redshift
  halo terms. The older `HaloModel` module keeps its HMcode-2016 prescription. Baryonic feedback and nonlinear
  modified-gravity reactions are not included.
- Identical-linear-input reference checks against CAMB 1.5.4 and CLASS: maximum differences 0.075% (HMcode-2020)
  and 0.051% (Bird) over k=0.01--10 h/Mpc at z=0,1,2. Documentation and reproducible fixtures in
  `Cosmology/Spectra/NONLINEAR.md` and `EinsteinBoltzmannSolver/tests/reference/nonlinear2020`.

### SimulationCode: dead code
- `OnionSlices::init()` (never called) and the unused `npix` member removed; the members it set are
  default-initialised. The always-false mass / velocity / v_r columns of the ascii lightcone output removed (the
  output is unchanged).

### Massive neutrino particles: thermal velocities from the background's species
- The Fermi-Dirac momentum sampler and occupation number move from SimulationCode to the library
  (`BACKGROUND::FermiDiracMomentumSampler`, `fermi_dirac_occupation` in `Cosmology/Background/Species.h`).
- `NeutrinoParticles` takes the thermal velocity scale c / M_today (M_today = m c^2 / (k_B T_nu0)) from each
  `MassiveNeutrinoSpecies` of the background instead of a separate T_nu0 and the masses; `init()` no longer takes the
  temperature. The regression is bitwise identical.

### SimulationCode: checks of the parameter values in fields(); the gravity model parameters printed from the reader
- A field of `fields()` can take a check as its last argument (`check::positive()`, `non_negative()`, `at_least(x)`,
  `in_range(a, b)`, `in_open_range(a, b)`, `list_of(n)`; `src/ParameterFields.h`), applied when the parameter is in use.
  The single-parameter checks of `validate()` and of the gravity models (grid sizes and bin counts, ellmax,
  hybrid-bias operators and scales, interlacing order, NUFFT epsilon, sheet refinement, f_R0 > 0, the mbeta and BZ
  lists, multigrid_coarse_factor) moved there. Errors read `<name> must be > 0 (it is 0)`.
- The visitors of `fields()` (the schema, the simulation reader and `SettingsReader`) share `FieldVisitor`, so each
  implements one `field()`.
- The gravity model's parameters in use are printed by `GravityModel::info()` from the reader instead of hand-written
  lines in each model.
- The warning for the old name `ic_type_of_input = transferinfofile` is printed with the other warnings.

### SimulationCode: the gravity model parameters listed once (GravityModelSettings)
- The `gravity_model_*` and `multigrid_*` parameters are the `fields()` of `GravityModelSettings`
  (`src/GravityModelSettings.h`), as the cosmology parameters are those of `Cosmology::Settings`: the parameter table and
  the reading come from it, and the gravity models take their values from `settings` instead of `param.get`.
  PARAMETERS.md and the regression outputs are unchanged.
- `SettingsReader` (`src/ParameterFields.h`) reads both; the parameters of another model or under a condition that does
  not hold get the default of the table.

### SimulationCode: a default .ini of the internal solver
- `SimulationCode/internal_solver_default.ini`: the settings of the internal Einstein-Boltzmann solver that are the
  user's in SimulationCode (recombination, reionization, the background range, the precision of the perturbations)
  with their defaults and descriptions, for `ic_input_filename` with `ic_type_of_input = internal` (as it is it gives
  the same results as no file). Generated from the solver's parameter table with
  `./nbody --write-solver-defaults internal_solver_default.ini`; CI checks that it is up to date.
- `ParameterFile::describe` gives every solver parameter with its section, value and description.

### SimulationCode: the transfer tables of the internal solver in one file; the old CAMB tables are removed
- `./nbody --write-transfers parameterfile.lua file` runs the internal Einstein-Boltzmann solver for the parameterfile
  (with `ic_type_of_input = internal`) and writes its tables to one self-describing text file
  (`FML/TransferProviders/TransferTablesFile.h`: a header with the cosmology, the primordial spectrum, the gauge, the
  solver settings and the column names, then one row per (a, k) with every species, and the N-body gauge source in the
  N-body gauge). New `ic_type_of_input = tables` reads it and checks the cosmology, the primordial spectrum, the gauge
  and the redshift range against the simulation. A run from the file gives the results of `internal` (particles and
  P(k) identical in the test) without running the solver.
- The tests use `input/transfer_tables` (LCDM with 0, 0.1, 0.2 and 0.4 eV and in the N-body gauge, for zini = 20; made by
  `tests/make_transfer_tables.py`) instead of the CAMB tables `input/camb_data_*`, the transfer info files and the
  CLASS-made `input/nbody_gauge_lcdm` (30 MB), which are removed. The regression reference changes (the solver instead
  of CAMB/CLASS; 3 degenerate neutrino species for 0.2 eV, where the CAMB tables had one).
- `tests/test_camb.cpp` tests the CAMB reader with synthetic CAMB files it writes (values at and between the nodes,
  the weights, the growth rate, the extrapolation, the infofile variants and the column layouts) and the tables file
  (round trip, metadata, errors). `check_internal_transfers.py` checks `--write-transfers` and `tables` end to end.

### SimulationCode: the N-body gauge from the internal Einstein-Boltzmann solver
- With `ic_type_of_input = internal` and `force_nbody_gauge = true` the solver gives the N-body gauge transfer
  functions and the source delta_extra(k, a) (no CLASS script or table; LCDM, w0waCDM, quintessence and EDE with GR).
  The source is computed from the comoving Poisson equation as a sum of small terms with smoothed time derivatives.
  The linear growth z = 49 -> 0 with it reproduces the solver's N-body gauge delta_cb to < 1e-5 (LCDM, with and without
  massive neutrinos; up to 3.4% without the source with 0.2 eV) and 1e-3 at k = 2e-4 h/Mpc for w0wa.
- `force_nbody_gauge_filename` is only needed with `ic_type_of_input = camb` (the tables of
  `scripts/make_nbody_gauge_transfer.py`).

### SimulationCode: `gravity_model = Geff` is removed
- It is covered by `gravity_model = mu` with `gravity_model_mu_parametrization = "table"` and a file with rows
  `a mu` (G_eff/G = mu(a); splined in log a, the closest value outside the table, and mu(a,k) with rows `a k mu`).
  Replace `gravity_model = "Geff"` and `gravity_model_geff_geffofa_filename = "file"` by `gravity_model = "mu"`,
  `gravity_model_mu_parametrization = "table"` and `gravity_model_mu_filename = "file"`.

### SimulationCode: the settings of the internal Einstein-Boltzmann solver in the parameter file
- New `ic_internal_solver_parameters = {"name=value", ...}` (with `ic_type_of_input = internal`): settings of the solver
  (recombination, reionization, precision, ...; the names of `Cosmology/EinsteinBoltzmannSolver/params/default.ini`),
  applied after those of the optional .ini file `ic_input_filename`. The log lists them.
- The solver parameters that the simulation sets (the cosmology, `model` and its parameters, the primordial spectrum,
  `preset`, `alpha_s`, the k-grid `pert_k_min`/`pert_k_max`/`pert_n_k`/`pert_dk_max`) are now an error in the .ini file
  and in `ic_internal_solver_parameters`; they were silently replaced. The README lists which parameters are whose.
- `ParameterFile::read` takes the name of the overrides for its error messages, and `ParameterFile::entries` gives the
  (name, value, location) of every parameter set without applying them.

### SimulationCode: one particle type by default (USE_MINIMAL_PARTICLES for the smallest type per run)
- The simulation is compiled for `ParticleFiducial` (= `ParticleWithMass<ParticleCOLAScaleDep>`: COLA, q, mass;
  112 bytes per particle in 3D), which runs every configuration: one `RunSimulation` object instead of 7 (a full
  build in 1.5 instead of ~5 minutes). `make USE_MINIMAL_PARTICLES=true` keeps the old choice of the smallest type.
  The results are identical (the regression is bitwise the same with both; checked nightly).
- `ParticleWithMass` masses are 1 unless set, and per-particle masses are only written to GADGET files with the
  mass-encoded relative mode (`NBodySimulation::particles_have_masses`).

### Initial conditions: the generic parts of SimulationCode's InitialConditions.h move to the library
- `FML::NBODY::generate_species_from_delta_cb` (NBody/NBody.h): the particles of one species from the CDM+baryon
  field (transfer ratio, lattice offset, ID offset, shared COLA frame, mass contrast), next to `NBodyInitialConditions`.
- `FML::RANDOM::GAUSSIAN::whiten_and_set_power_spectrum` and `reverse_phases` (RandomFields/GaussianRandomField.h):
  fixed-amplitude fields and the partner of a paired simulation.
- SimulationCode: `src/InitialConditions.h` and `src/InitialPowerSpectrum.h` are merged into `src/ICFromParameters.h`
  (the linear input and the initial density field from the `ic_*` parameters).

### SimulationCode / TransferProviders: the `USE_INTERNAL_COSMOLOGY` build option is removed
- SimulationCode and the TransferProviders test always compile and link FML's Einstein-Boltzmann solver, so
  `ic_type_of_input = internal` (and `source = internal` in `make_transfer_provider`) works in every build. A program
  that includes `TransferProviders/MakeTransferProvider.h` links the solver with
  `Cosmology/EinsteinBoltzmannSolver/Cosmology.mk`. `nbody --features` no longer lists `internal_cosmology`.

### MultigridSolver / MPIMultiGrid: N and the number of tasks no longer have to be powers of 2
- A level is halved while N is even (and, with MPI, while N / 2 is divisible by the number of tasks so every task has
  the same number of slices on every level): N = m 2^L has up to L + 1 levels with m cells per dim on the coarsest
  (96 -> 48 -> 24 -> 12 -> 6 -> 3). Powers of 2 give the same levels as before. `MPIMultiGrid::max_levels(N)` gives the
  number; a warning is printed when the coarsest level is large (> 16 cells per dim, slow convergence).
- An odd coarsest level is swept without OpenMP threads (its colours do not alternate across the periodic boundary).

### Cosmology: the background and perturbation modules move into Cosmology/; the old model classes are removed
- `Background/` is now `Cosmology/Background/` and `Perturbations/` is now `Cosmology/Perturbations/` (namespaces
  `FML::COSMOLOGY::BACKGROUND` and `FML::COSMOLOGY::PERTURBATIONS` unchanged; includes `<FML/Cosmology/Background/...>`,
  `<FML/Cosmology/Perturbations/...>`), with their tests in `tests/` of each folder (header-only, no longer linking the
  Einstein-Boltzmann solver).
- Removed the solver's old model classes, no longer used since the solver runs on the two modules: `Cosmology/Models/`,
  the old `Species`/`SpeciesPerturbations` (`Cosmology/Background/Species.h`, replaced by the module's), `Gravity.h`,
  `Model.h/.cpp` (the `Model`, its build functions and the solver's registry) and `MassiveNeutrinos.h/.cpp`
  (`CosmologyParameters::OmegaNcdm` uses `BACKGROUND::FermiDiracIntegrals`), and the explicit-`Model` path of
  `BackgroundCosmology` (`species()`, `gravity()`, `get_model()`; `rho_of` etc. take a `BACKGROUND::Component`). The
  module tests that compared with the old classes compare with their values stored in `tests/data/solver_*.txt`.
- One model registry: `Cosmology/Perturbations/Presets.h` (built on the background registry, whose entries now list
  only the background parameters; every parameter has a description). The solver's parameter files, validation,
  `--write-defaults` and `params_used.ini` use it, so all its models are selectable (also
  `quintessence_inverse_power_law`, `quintessence_pngb`, `quintessence_hilltop`, `ede_zc`) with all their parameters
  (`quint_phi_ini`, `quint_dphidlna_ini`, `bd_GeffG_today`, `bd_density_parameter_definition`, ...).

### SimulationCode: `ic_type_of_input = camb` (was `transferinfofile`)
- The CAMB transfer-file input is now `ic_type_of_input = "camb"`, next to `class` and `internal_transfer` (the source
  names of `make_transfer_provider`). The old name `transferinfofile` still works and prints a warning. The parameter
  files, examples, tests and scripts in the repository use `camb`.
- `InitialConditions::LinearInputType::TransferInfoFile` is renamed `LinearInputType::Provider` (the IC table sampled
  from a `TransferProvider`, used for camb, class and internal_transfer).

### TransferProviders: one module for CAMB, CLASS and the internal solver; SimulationCode uses it
- New `TransferProviders/`: `make_transfer_provider` makes a `TransferProvider` from CAMB transfer files
  (`CAMBFileTransferProvider`: columns by header name or position, no `CAMBUtils` dependency), native CLASS output in
  the synchronous or Newtonian gauge (`CLASSTransferProvider`, Newtonian converted to CDM-synchronous) or FML's
  Einstein-Boltzmann solver (`source = internal`, now with one massive neutrino species). Shared tables, interpolation
  in (log a, log k), Lagrange growth rates and extrapolation in `TabulatedTransferProvider`. Tested against CLASS 3.4.1
  and CAMB (`TransferProviders/tests`).
- SimulationCode reads its transfer functions through it (`src/TransferInput.cpp`) instead of `LinearTransferData`:
  one provider shared by the gravity model, the IC and the outputs. New `ic_type_of_input = class` with
  `ic_input_gauge`; `ic_type_of_input_fileformat` is removed (the columns are detected). Outputs of runs with transfer
  tables change by up to 3e-4 in P(k) (interpolation in log a instead of z); the species' linear P(k) in the outputs
  now also uses the transfers with `internal_transfer`.
- `InternalTransferProvider` supports one massive neutrino species (`MassiveNeutrino`, `TotalMatter` with it).
- Removed: `CAMBUtils/` (`CAMBReader.h`, `LinearTransferData` and its example), `InitialConditions/CAMBTransferProvider.h`
  and `InitialConditions/InternalTransferLoader.{h,cpp}`. `tests/test_camb.cpp` (the CAMB reader against CAMB, the
  same reference values) and `tests/test_transfers.cpp` (LinearInput, SpeciesIC and the table conventions) now test
  `CAMBFileTransferProvider`; `tests/test_camb_odr.cpp` is gone.

### Global: library reductions instead of hand-written MPI_Allreduce
- New `FML::MinArrayOverTasks` / `FML::MaxArrayOverTasks` (chunked, like `SumArrayOverTasks`, which now shares their
  implementation). 45 hand-written `MPI_Allreduce` calls (min/max/sum of single values and arrays) in Global.cpp,
  MemoryLogging, KDTree, FoF, VoxelVoidFinder, FourierResampling, SmoothingFourier, PeriodicDelaunay,
  EnvironmentClustering, VoxelMorphology, SurveyMesh, GaussianRandomField, SpatialStatistics, ControlVariates,
  PowerSpectrumBinning, PolyspectrumWorkspace, SlabGhosts, MCMC, Performance, examples and tests now call
  `FML::Min/Max/SumOverTasks` and `FML::Sum/Min/MaxArrayOverTasks`. Same MPI operations, results unchanged.
- `Global.h` includes `MemoryLogging.h` after the reductions (MemoryLogging uses them); `MemoryLogging.h` must be
  included after `Global.h` (compile-time check).

### `get_extra_slices` replaces `get_extra_slices_needed_for_density_assignment`
- `FML::INTERPOLATION::get_extra_slices(density_assignment_method)` returns the extra slices {left, right} an
  FFTWGrid needs for a density assignment / interpolation method (NGP, CIC, TSC, PCS, PQS), as before.
  `get_extra_slices_needed_for_density_assignment` is kept as a `[[deprecated]]` wrapper; all uses in the library,
  examples, tests and SimulationCode use the new name.

### SimulationCode: the PM density and force grids are kept from step to step
- The density grid and the force grids of a step (also with force interlacing) are members of the simulation and
  reused at the next step instead of being allocated again (each new grid makes the operating system map and zero
  its memory again: page faults on about four full grids per step). They are freed before the analysis at each
  output. 128^3 particles, 256^3 force mesh, 20 COLA steps, 2 threads: time stepping 35.7 s -> 28.7 s (force 19.1 s
  -> 15.1 s). P(k) identical for the standard, interlaced, finite-difference and f(R) forces.
- FFTWGrid's constructor no longer fills the grid with zeros a second time (resize already zeroes it).

### OpenMP over grid rows instead of slices
- `FFTWGrid::get_local_nrows()`, `get_real_range_of_rows(begin, end)` and `get_fourier_range_of_rows(begin, end)`:
  rows are the lines of cells along the last dimension (Local_nx Nmesh^(N-2) per task, stored one after the other).
- The OpenMP grid loops (87, in FFTWGrid, LPT, NBody, Smoothing, ComputePowerSpectra, HybridBias, Interpolation,
  SheetInterpolation, RandomFields, TidalTensor, NUFFT, MPIGrid conversion, the multigrid f(R)/DGP/symmetron
  solvers and SimulationCode) are parallelized over rows instead of x-slices: a task with fewer slices than threads
  (many MPI tasks, e.g. Nmesh 1024 on 32 tasks = 32 slices with 48 threads) no longer leaves threads idle or
  unevenly loaded. Each thread still gets one contiguous block of memory (static schedule), so cache use is
  unchanged: 256^3, 256 slices: same speed; 3 slices of 1024^2 on 2 threads 1.40x and 1 slice 1.94x faster.
  The N = 3 fast paths of the force and the P(k) binning use `collapse(2)` over (slice, row). Same results (each
  cell is computed as before; reductions only change in summation order).
- `LoopIteratorReal` counts the column instead of a division per cell (5.7x faster on a loop that only reads the
  grid; small in real loops).

### FFTW planner flag and wisdom (plans) in SimulationCode and the library
- SimulationCode parameters `simulation_fftw_planner` (estimate, measure, patient, exhaustive; default estimate as
  before) and `simulation_fftw_wisdom_file` (plans to read at the start; default none). With a planner other than
  estimate the plans made are written to `fftw_wisdom_[simulation_name].txt` in the output folder after the first
  step, after each output and at the end (only when new plans were made), so a later run can read them and skip the
  planning. Both parameters are optional also with `all_parameters_must_be_in_file = true`.
- 128^3 particles, 256^3 force mesh, 20 COLA steps, 2 threads: estimate 38.6 s; measure 59.1 s (planning); measure
  or estimate with the wisdom from that run 30.5 / 29.9 s (FFTW uses wisdom for estimate too). P(k) identical. With
  2 MPI tasks and patient: 30.1 s planning -> 1.4 s with the wisdom.
- Library (Global): `FML::GRID::fftw_planner_flag_from_name` / `fftw_planner_flag_name`,
  `load_fftw_wisdom` / `save_fftw_wisdom` (collective, return success on all tasks, written via a temporary file)
  and `get_number_of_fftw_plans_made`. `FFTWGrid::load_wisdom` / `save_wisdom` use them and now warn when the file
  cannot be read or written (before: silently ignored). Tests in `tests/test_grids.cpp` (mode `wisdom`).

### Cleanup: deprecated legacy pair counter, removed `HybridBiasModifiedGravity.h`
- `PAIRCOUNTS::GeneralPairCounter` (and its knobs `ncells_to_rmax`, `ngrid_min_size`) is marked `[[deprecated]]`: it is
  no longer used in FML (the correlation-function routines use the `detail::CellList` engine). Kept for now.
- `ComputePowerSpectra/HybridBiasModifiedGravity.h` removed: unused, superseded by `HybridBiasOneLoopMG.h` (same f(R)
  m^2(a) and linear growth).

### Tests: shared test helpers (`FML/tests/TestHelpers.h`)
- `FML::TESTS::check` (collective), `check_local`, `check_close`, `check_rel`, `summary`, `near`, `throws`, `throws_with`,
  `num`, `quietly` and minimal particle types replace the private `check()` functions and failure counters of 59 test
  programs and the three identical module `TestHelpers.h` files used by 28 more (EinsteinBoltzmannSolver, MCMC,
  CosmologyFitting; their `check(label, ok)` argument order is now `check(ok, label)` everywhere). Each test keeps its previous
  collective or per-task semantics; every test ends with `return FML::TESTS::summary("name")`. Failures on tasks
  other than 0 are now printed. The same numbers of checks pass as before (4193 library, 1634 module, 47 SimulationCode
  test lines on 1/2/4 tasks). New `tests/test_testhelpers.cpp` also checks that failing checks give a nonzero exit code.

### COLASolver renamed to SimulationCode
- The folder `COLASolver/` is now `SimulationCode/` and the namespace `COLASOLVER` is `SIMCODE` (macros and
  include guards `COLASOLVER_*` -> `SIMCODE_*`). Makefiles, CI workflows, scripts and documentation follow; the
  executable is still `nbody` and parameter files are unchanged. Entries below keep the old name.

### MultigridSolver: faster f(R) and DGP solves (review Oct 30)
- Gauss-Seidel colour sweeps visit only the cells of the colour (was every cell per colour: 8 passes for the DGP cube
  ordering) and `get_cube_gridindex` builds the 27 indices from strides: identical solutions; DGP 7.4 s -> 3.6 s
  (128^3 CIC density of a COLA snapshot, 2 threads).
- f(R) pointwise update for n = 1 by the safeguarded Newton-bisection already used for n != 1 instead of the
  trigonometric cubic root: 7.0 s -> 4.7 s, solutions equal to 8e-14.
- Warm start: `set_previous_solution` in FofrSolverCosmology (rescaled to the new background) and DGPSolverCosmology;
  COLASolver starts each exact solve from the previous one (about 20% fewer V-cycles in a 10-step run).
- COLASolver runs the f(R), DGP and symmetron solvers quietly (verbose computed an extra residual per sweep, +18-35%)
  and prints the number of V-cycles per solve. In a 64^3, 10-step COLA run the force time went from 3.9 to 2.2 s
  (f(R)) and 5.4 to 2.1 s (DGP); P(k) at z = 0 unchanged to 4e-5.
- Default `multigrid_nsweeps` 3 (was 10; the example parameter files 3 instead of 5 for f(R) and symmetron). 64^3,
  10-step COLA run, force time with 10 / 5 / 3 / 2 sweeps: f(R) 3.2 / 2.1 / 2.0 / 1.8 s, DGP 3.4 / 2.7 / 2.2 / 2.1 s,
  symmetron 2.0 / 1.5 / 1.6 / 1.5 s; P(k) at z = 0 unchanged at 6 digits for f(R) and symmetron (DGP differences of
  1e-3 come from its 1e-4 tolerance in the example file). More V-cycles are needed (f(R) 32 -> 42).
- DGPSolverCosmology stops with an error for NDIM != 3 (the operator splitting is written for 3D); `set_ngs_steps`
  takes ints.

### PhaseSpaceHaloFinder: 2.9x faster unbinding
- Unbinding passes after the first update the potential by subtracting the removed particles (while cheaper than a
  new tree evaluation) instead of recomputing the tree potential; `newtonian_spline_green` (shared with
  ShortRangeGravity) without std::pow. COLA snapshot (2.1e6 particles): 71.5 s -> 24.7 s on 1 thread; 2 of 5686
  objects change membership by at most .05%.
- Default `potential_opening_angle` .7 (was .3): 24.7 s -> 21.6 s; 26 of 5686 objects change by at most 1.7% of
  their particles and .7% in Vmax; the ROCKSTAR comparison is unchanged.

### PhaseSpaceHaloFinder: Vmax as ROCKSTAR by default; cosmological ROCKSTAR comparison
- `Options::vmax_inclusive` (default true): Vmax/Rmax from the bound members of the object and all its
  descendants, radii floored at the softening, inside the assignment-density radius, as ROCKSTAR. `false` gives the
  previous exclusive estimate. Massive hosts on a COLA snapshot: median Vmax 0.976 of ROCKSTAR (was 0.936).
- `tests/compare_rockstar_cosmo.py` and a RESULTS.md section: 96-99% of hosts above 100 particles matched both
  ways; the extra small FML objects are groups ROCKSTAR finds but does not print. The example takes an optional
  Hubble velocity gradient.

### Survey mocks: MANGLE masks and HDF5 output (backlog item 53 phase 3)
- `read_mangle_polygons` / `mangle_footprint`: ascii MANGLE polygon masks (caps and weights) with an RA/Dec lookup
  grid; tested against analytic box, circle and ring membership. `footprint = "mangle"` in make_survey.
- `write_catalogue_hdf5` (USE_HDF5) and `output_format = "hdf5"` in make_survey (same columns as the ascii writer).

### Survey mocks: lightcone input, `make_survey` executable, end-to-end clustering check (item 53 phase 2)
- `make_survey_lightcone` for evolving-lightcone input (no tiling; a given parent density; an object's own observed
  redshift is used when present). Test added.
- `Survey/make_survey/`: Lua-driven executable (ascii, GADGET, COLASolver lightcone HDF5 input; H(z) from Omega_m,
  Omega_lambda, w0, wa; observer/pole/remap; full, RA-Dec or Healpix footprints; constant, nbar(z) or dN/dz n(z);
  data and randoms as ascii).
- `Survey/mock_clustering_example/`: Zel'dovich box -> mock and randoms -> SurveyPower P0/P2 against the
  window-convolved Kaiser model. P0 agrees to a few percent for 0.015 < k < 0.1 h/Mpc (mean of 3 realisations);
  the lattice start makes the shot noise 1/nbar - 1/n_parent, which the example accounts for.

### Survey mocks: cuboid remapping and Healpix footprints (backlog item 53 phase 2)
- `make_remapping` / `remap_objects`: the volume-preserving cuboid remapping of Carlson & White (2010) (one to
  one, checked by mapping back to the box, uniform occupation and a pencil survey 3x deeper than the box without
  repeated objects); `MockOptions::periodic = false` with `extent` for the cuboid (no tiling;
  `MockCatalog::truncated` when the survey sphere leaves it).
- `healpix_footprint` with a built-in RING ang2pix (equal to healpy for nside 4 and 1024), ascii maps, and with
  USE_HEALPIX FITS maps in any ordering.

### Survey: mock catalogues from periodic boxes (`SurveyMocks.h`, backlog item 53 phase 1)
- Snapshot projection around an observer with tiling, observer rotation, RA/Dec and redshifts from a user H(z)/c
  (r(z) inverted), redshift-space distortions (z_obs = z_cos + (1 + z_cos) v_r/c), angular footprints (callback,
  full sky, RA-Dec box), a target n(z) with a feasibility check, and matching randoms. The applied selection
  probability, the footprint completeness and nbar (for FKP) are kept separate. ID-keyed Philox randomness: the
  catalogue is the same for any number of MPI tasks. Adapters from FML particles and HOD galaxies; conversion to
  SurveyMesh's CatalogPoint; an ascii writer.
- `tests/test_mocks.cpp` (r(z), round trips, velocities, footprint area, n(z) of data and randoms, feasibility,
  1 vs 2 tasks) and `mock_example/`.

### COLASolver: review of COLA.h and the growth factors (Oct 29); Neff = 0
- `cosmology_Neffective = 0` gave a NaN background (0/0 in the neutrino mass and the neutrino density), and the
  run failed later with an unrelated message. Now it runs without neutrinos; with OmegaMNu > 0 it is an error.
- Comments: the 3LPT branches of the COLA kick/drift are not reachable (COLA order <= 2), the 3LPT assertion
  message, the k range of the scale-dependent growth splines (1e-4..100 h/Mpc, end values beyond).
- Review (no change): growth factors in EdS and LCDM with radiation to 5e-6, f(R)/DGP/massive-neutrino scale-
  dependent growth, the COLA frame velocity at z_ini, linear growth with COLA, 1 vs 2 tasks. The 2LPT IC uses the
  EdS -3/7 (D2/D1^2 is -0.436 at z = 49 with radiation); using D2(z_ini) changes P(k) at z = 0 by < 3e-4 (PM) and
  < 1.6e-3 (COLA, 10 steps, z_ini = 200), so the IC is kept as it is.

### Cosmology (EBS): tight coupling ends at k/kappa' = 0.01 (the TT/EE damping-tail deficit)
- TT and EE were 0.2-0.4% below CLASS at ell = 1000-2500 (up to 0.6% in the troughs). The cause was the end of
  the tight-coupling approximation: it ended when ck/(Hp |tau'|) > 0.1, but its first-order error grows with
  k/kappa'. CLASS ends it at tau_c/tau_k = 0.01. With `tc_k_over_tau = 0.01` (new default) TT against a
  high-precision CLASS run (Planck 2018) is +0.02%, +0.02%, -0.05% on average for ell = 1000-1500, 1500-2000,
  2000-2500 (was -0.19%, -0.32%, -0.39%); maximum 0.18% (was 0.64%). 0.003 changes it by 3e-5 more. No extra cost.
  Fiducial model: TT rms 3e-4 for ell = 1000-2000 (was 2.9e-3), EE rms 2e-3 (was 4e-3).
- Photon/neutrino lmax, k/x/LOS/ell sampling, ODE tolerances and tc_tau_min had no effect.
- Regression reference updated (C_ell up to 0.3%); report data, figures and text regenerated; README numbers;
  test_modified_gravity's mu-Sigma GR-limit source check is now at the ODE tolerance (2.6e-6).

### CosmologyFitting: review (Oct 29); theta_MC is CosmoMC's
- `theta_MC` (the `theta_MC_100` alias and derived value) used the exact baryon loading R = 3 rho_b/(4 rho_gamma);
  CosmoMC/CAMB's cosmomc_theta uses R = 3e4 a omega_b. It was 0.00107 (3.4 sigma_Planck) below CAMB, so sampling
  Planck's 1.04092 gave h = 0.6772 instead of 0.6736. Now CosmoMC's: 1.04090 at the Planck TT,TE,EE+lowE mean
  (Planck 1.04090), and the test recovers h = 0.67361 from 1.04092. Start values in params/ and the README updated.
- The derived chi2 of the free-amplitude SN likelihood was named `chi2_sn (free amplitude)`, which breaks GetDist's
  .paramnames: now `chi2_sn_free_amplitude`.
- ./mcmc options: booleans accept only true/false/1/0 (`mcmc_resume = yes` silently meant false) and integers must
  be integers (`mcmc_chains = 2.7` gave 2).
- README: the `precision = fast` Delta chi^2 at the Planck best fit is 1.2 (TTTEEE), 1.1 (TT), 0.01 (lensing), not 0.2.
- Review: DESI DR1/DR2 BAO, Pantheon+/DES-SN5YR/Union3 with analytic M marginalization, Chen et al. distance
  priors, plik_lite (4 variants) and Planck lensing (vs Cobaya's CMBlikes) all identical to independent
  implementations to 1e-10 for the same theory; aliases, derived parameters, the slow-parameter cache and MPI
  correct. Open: plik_lite TT-only chi2 is ~3 below CLASS's (our D_ell^TT 0.3-0.7% low at ell >~ 1500; the
  damping-tail item of the solver review).

### MCMC: review (Oct 29); R-1 as CosmoMC/Cobaya, error handling
- R-1 was max over parameters of B/W - 1/n (no (1+1/m) factor, single parameters only), 1.25-2.4x below the
  CosmoMC/Cobaya value, so `Rminus1_stop = 0.01` stopped runs that Cobaya would continue (3 of 6 test runs). It is
  now the largest eigenvalue of W^-1 B (W mean chain covariance, B covariance of the chain means), as CosmoMC and
  Cobaya; the 4D Gaussian test runs then need 16000-20000 samples instead of 16000. New check against an
  independent power-iteration value from the chains.
- A run that stops at max_steps without convergence now warns, and Sampler::converged() reports it.
- No valid starting point: the exception escaped an OpenMP region (std::terminate, not catchable); now caught and
  rethrown on every MPI process. An error on only some MPI processes (a failed Hessian point, a task of
  parallel_tasks, an unreadable checkpoint) left the others in a collective: all processes now throw together.
- max_steps <= burn_in is an error (it gave no samples); Nelder-Mead in 1D no longer collapses the simplex on a
  shrink; the .covmat comment in Sampler.h (samples, not the frozen proposal).
- Review: MH core, priors, NaN/inf handling, fast/slow updates, adaptation frozen after burn-in, checkpoint/resume
  across MPI counts, minimizer (Rosenbrock, correlated Gaussian, bounds, profiles, Hessian) all correct against
  exact targets over 60 seeds.

### HOD: review (Oct 29); particle satellites without replacement
- `SatelliteProfile::Particles` drew member particles with replacement, so two satellites of a halo could sit on
  the same particle (30 satellites from 50 members: duplicates in almost every halo), which adds zero-separation
  pairs to small-scale statistics. Members are now drawn without replacement (partial Fisher-Yates on the
  ID-sorted members, same replay guarantees), with replacement only when there are more satellites than members.
  New check in tests/test_hod.cpp. README: the satellite-mean convention vs Halotools' default.
- Review: Poisson sampler (product method and PTRS) against scipy for means 3 to 1e6 (chi^2 p = 0.25-0.51, mean
  and variance to 1e-3), NFW inverse CDF against the analytic truncated profile (KS p = 0.63-0.65 for c = 5e-4 to
  300), Zheng et al. (2007) occupation, isotropy/velocities by reading; tests pass on 1 and 2 tasks.
### FieldLevel: 2LPT, Lagrangian bias, redshift space and smooth mass assignment
- New `Model::LPT`: 1LPT or 2LPT particles (Crocce et al. 2006 convention) with Lagrangian bias weights
  1 + b1L delta + b2 (delta^2 - <delta^2>) + bG2 G2 and redshift-space displacements along z (growth rate f), with
  adjoint gradients through the 2LPT source, the bias operators and the RSD mapping. The HMC mass and the centring
  use the Kaiser amplitude b + f mu^2.
- New `Assignment::Smooth` (default): a compact smooth kernel with deconvolution, so the predicted modes are the
  Fourier transform of the particles (3e-5 at width 6 against a direct sum) with a continuous gradient.
- Fixed: the 1LPT CIC model put every particle on a density-grid node, where CIC responds through |Psi|. A plane
  wave of amplitude 1e-4 had a second harmonic at 38% of the fundamental (linear in the amplitude), and the linear
  response differed mode by mode by ~24%. CIC particles now start mid-cell (the shift is undone by a phase).
- Tests: gradients for 1LPT/2LPT with b2, bG2 and RSD; LPT without bias equals LPT1; analytic 2LPT displacement of
  two plane waves (also in redshift space); smooth assignment against the direct Fourier sum; the large-scale limit
  (b + f mu^2) delta_lin to 0.3%; no linear-order harmonics with CIC.
- Simulation-based calibration of the full model (2LPT, b2, bG2, RSD; 20 mocks): z mean -0.20 +- 0.24, std 1.05,
  uniform posterior quantiles (KS p = 0.57).

### Hamiltonian Monte Carlo (MCMC/HMC.h)
- Header-only HMC for gradient-based posteriors of any dimension: a state of [operator-mass block | parameters],
  dual-averaging step size, Stan-like windowed diagonal mass adaptation, reflection at parameter bounds, divergence
  count, plus `integrated_autocorrelation_time` and `gelman_rubin`. Used by `FieldLevel`.
- Tests (`MCMC/tests/test_hmc.cpp`): moments and adapted masses of a Gaussian with variances over 6 decades, an
  operator-mass correlated block coupled to two parameters, half-normal and uniform targets by reflection,
  Gelman–Rubin.

### Field-level BAO inference prototype (new module FieldLevel)
- `FieldLevel/FieldLevelBAO.h`: joint HMC sampling of the initial field and the BAO scale beta from a density field,
  with linear and 1LPT (Zel'dovich + CIC) forward models, a Gaussian per-mode likelihood below kmax, hand-written
  adjoint gradients, a Fourier-diagonal mass matrix and an S/(S+N) partially centred parametrisation of the field.
- Tests: gradients against finite differences (both models, three parametrisations); mock normalisation; the linear
  model's beta posterior against its exact marginal; recovery of beta with 1LPT. Prototype scope: serial, linear
  bias, constant noise power, toy wiggle template (see `FieldLevel/README.md`).
- Simulation-based calibration (`FieldLevel/example/Calibration.cpp`): over 24 1LPT and 30 linear mocks with
  beta drawn from the prior, z = (mean - truth) / sigma has mean -0.07 +- 0.20 and std 1.00 (1LPT) and the
  posterior quantiles of the truth are uniform (KS p = 0.85); linear HMC agrees with the exact posterior mock by mock.

### Review of Environment, EnsembleStatistics, Morphology and the streaming/storage changes (no defects found)
- Environment: for Poisson tracers the density-split cross-correlations equal the exact expectation
  E[N|q]/(nbar V) - 1 inside the smoothing sphere and ~0 outside, for all 5 quantiles (20 realizations).
- EnsembleStatistics: Monte Carlo of the full train / independent-mean / held-out pipeline (2000 experiments,
  full and diagonal fits): the controlled mean is unbiased, its empirical variance equals the predicted
  `covariance_of_mean` to 1-4% and the 95% intervals cover 94.4-96.1%.
- Morphology: Crofton densities of smoothed Gaussian random fields (128^3, smoothing 4 cells) agree with the
  continuum Minkowski-functional predictions to ~1% (V0, V1), 1-4% (V2), 2-7% (V3); recorded in the README.
- Polyspectra: the bispectrum of a local quadratic field equals the tree-level 2 f (P1 P2 + cyc.) (mean ratio
  1.008 +- 0.065 over 71 triangles, 2 MPI tasks). Chunked NUFFT exchange, streamed PGD and baryonification
  updates (each particle's displacement is complete before it is moved) and CosmicWeb byte storage read correct.
- Note: `RandomGenerator/CounterBasedRandom.h` `Stream` keys are (seed_lo ^ purpose, seed_hi ^ stream), so streams
  of different (seed, purpose, stream) can coincide, e.g. seed s with purpose P1 and seed s ^ (P1 ^ P2) with
  purpose P2, or seed 2^32 with stream 0 and seed 0 with stream 1. Harmless for small seeds and streams; not changed
  because a fix changes every Philox stream (HOD, uniform queries).

### kNN-CDF review (CountsInCells/SpatialStatistics.h): no defects; exact ensemble test
- kNN distances and sphere counts agree exactly with brute force for 3000 queries on 20000 tracers, periodic and
  nonperiodic, with coincident tracers, tracers on the box edge and self-excluded tracer-centred queries.
- The mean kNN-CDF of 400 uniform catalogues equals the exact binomial law (orders 1-16) to the statistical
  precision (~5e-4); Philox `uniform_queries` and an independent generator give statistically equal results.
- New test: the mean of 60 uniform catalogues against the binomial law (the existing check had a 2.5% tolerance).

### CI runs the module test directories
- The tests in FML/*/tests (Survey, HOD, MCMC, PerturbationTheory, ShortRangeGravity, ... 15 directories) were
  never run by CI, only FML/tests and COLASolver/tests. `.github/ci/run_module_tests.sh` builds and runs each on 1, 2
  and 4 MPI tasks: in CI all except the Einstein-Boltzmann solver's (~1.5 min), nightly all of them (that one takes
  ~15 min). All pass.

### PhaseSpaceHaloFinder: one-way seed merging (subhaloes no longer merged through host fragments)
- Seeds whose centres agree within their Poisson uncertainties were joined with a symmetric, transitive union. A
  small host fragment between a host and a subhalo (consistent with both through its large uncertainties) merged
  planted 400-800 particle subhaloes, 50 sigma from the host centre, into their hosts. Each seed now merges into
  at most one larger seed (the most consistent one). Planted-subhalo recovery over 48 realizations: 34 -> 40, none
  lost. New test with a portable random generator. Remaining limitation (documented): subhaloes at 1.5-2.5 host
  scale radii can still absorb the host particles of their lower-level group and be lost; finder time grows as
  ~N^1.6 (32 s for 2.5e5 particles).
- Reviewed otherwise without changes: binding potential tree, unbinding, centring, Vmax and host assignment.

### PerturbationTheory: tapered FastEdS P22 for realistic spectra, checked against FAST-PT; HaloHistory speed
- Checked against FAST-PT 4.1.1 (`one_loop_dd`): the direct quadrature (`direct_one_loop`) agrees to < 4e-4 for a
  CLASS LCDM spectrum at k = 1e-3-1 h/Mpc, and the custom-kernel path with the EdS F3 from the standard recursion
  reproduces the analytic P13 kernel. The fast P13 agrees with direct to 5e-6.
- The fast P22 (FFTLog products in configuration space) was unusable for realistic spectra: the transforms of
  k^{n+1.5} P(k), n = -2..2, of the abruptly truncated spectrum ring, and P22 is a cancellation among their products.
  For a LCDM spectrum on 1e-5..50 h/Mpc P22 was wrong by a factor ~5 at k = 0.1 h/Mpc and by 1e3-1e9 below 0.02
  (the built-in reference checks threw, so no wrong result was returned, but the fast path could not be used).
  `FastOptions::taper` (default 0.1) now tapers the spectrum smoothly to zero over 10% of the log range at each end
  for the P22 transforms (FAST-PT window); every mode in 0.02-1 h/Mpc then agrees with direct to 2e-4, ~15x faster.
- Tests: Eisenstein-Hu LCDM spectrum against stored FAST-PT values, tapered fast path vs direct for every mode,
  the untapered path is caught by the reference checks, EdS F3 recursion through the custom-kernel path.
- HaloHistory: `validate` used a std::set per particle (~2 us and ~50 bytes per member: 1e8 halo particles ran out
  of memory) and the matching an ordered map of halo-pair counters. Now sorted contiguous arrays: matching two
  snapshots with 1e7 halo particles takes 7 s instead of 107 s. `build` validates each snapshot once and reuses the
  particle indices within the lookahead window. The overlap-work budget (default 1e8) counted every shared
  particle, so exclusive catalogues with more than 1e8 halo particles were rejected; it now counts only the owner
  cross products of particles with several owners (inclusive memberships), as intended.

### VoidFinders: default grid size independent of the number of tasks
- The default voxel grid (also the spherical finder's candidate grid) was Revolver's floor(2 (4 pi N/3)^(1/3))
  rounded down to a multiple of the task count, so the spherical and voxel catalogues changed with the number of
  tasks. It is now rounded to the nearest multiple of 8 (32 from 256; cell size within 6% of Revolver's), which
  does not depend on the task count; a task count that does not divide it is an error asking to set Nmesh.
- The example (40k particles): Nmesh 149 -> 152 on 1 task; spherical voids 270 -> 267, voxel voids 1676 -> 1722;
  1 and 2 tasks now give identical catalogues (before: 1676 vs 1714 voxel voids). Replaces the warning added in the
  review fixes.

### VoidFinders: review fixes (Oct 29)
- SphericalVoidFinder: `max_overlap` must be in [0, 1) (a negative value let overlapping voids through: the overlap
  hash only compares neighbouring cells), and min radius > max radius is an error (was an empty catalogue).
- Clusters (`find_clusters`) with `ZoneMerging::Threshold` need `link_density_threshold > 1`: the void default 0.2
  merged every link, i.e. silently gave `Full`.
- ZOBOV: removed a `density_ratio >= 1` cut that never removed anything. README documents all four finders.
- Review (independent watershed/merging implementation, Poisson mocks with known holes, 1 vs 2 tasks): radii exact,
  voxel/ZOBOV catalogues and merging identical to the reference.

### Survey: review (Oct 29); mixing-matrix input range in the README and example
- The README and workflow example built the window mixing matrix with input k edges equal to the output edges, so
  the theory P(k) above the last measured bin was dropped: the convolved P0 was 22% low in the last bin (500 Mpc/h
  cube). They now use finer input edges extending well beyond the output range, and the README says why.
- README: the reconstruction test checks the solver against the same discrete operator (reworded). (The review's
  Q_L lattice finding is fixed by the lattice-shell correction below.)
- Review: FKP multipoles (fixed and local LOS) identical to independent numpy estimators, window Q0 analytic to
  0.1-1%, Wilson et al. coupling factors, reconstruction displacement vs exact spectral solution (slope 0.995,
  corr 0.99995), 1 vs 2 tasks to 1e-9.

### InitialConditions: the internal transfer provider rejects a running alpha_s
- `alpha_s` (new in the Einstein-Boltzmann solver) is not in InternalTransferProvider::primordial_power or in
  COLASolver's primordial spectrum, so a solver.ini with alpha_s != 0 would have been used without it. It is now
  rejected before the solve (tests/test_transfer_provider.cpp); README updated.

### Cosmology (EBS): Compton heating of the baryons after reionization
- T_b was evolved with the X_e of recombination only, so it kept cooling adiabatically through reionization
  (planck2018: 1.06 K at z = 6). From the start of reionization (z_reion + 8 delta_z) it is now integrated with the
  reionized X_e, as CLASS: T_b(z = 6) = 6.88 K and T_b(z = 1) = 1.34 K, both within 4e-5 of CLASS (new checks in
  tests/test_recombination.cpp). The baryon sound speed changes only at late times: C_ell and P(k) unchanged at the
  regression tolerance.

### Cosmology (EBS): tau_reio as CLASS (to z_reion + 8 delta_z)
- The reionization optical depth was integrated from z = 0 to 50, CLASS's tau_reio to the start of reionization,
  z_reion + 8 delta_z_reion (reio_camb). It is now the same: planck2018 tau_reio = CLASS to 3e-5 (was +0.27%).
  RecombinationHistory::tau_reionization_model (tau_reio -> z_reion in CosmologyFitting) uses the same range, so the
  full tau of a fit now differs from the sampled tau_reio by 8e-6 (was ~1.5e-4).
- New check in tests/test_recombination.cpp; test_fitting tolerance tightened to 3e-5; report numbers updated.

### Cosmology (EBS): reduced-mass ionization energies in Saha and Peebles
- Saha and the Peebles equation used the infinite-mass Rydberg (epsilon_0 = 13.6057 eV, He II 4 epsilon_0); they
  now use the reduced-mass values of RECFAST and CLASS (13.5984 eV, 54.4178 eV).
  - Peebles: X_e up to 0.7% (z_* 1089.9 -> 1089.4, r_s 0.03%), C_ell 4e-4.
  - Default RECFAST (Saha phase only): X_e up to 6.5e-5 at z ~ 5900, C_ell ~1e-7; regression reference updated.
- Report data and figures regenerated (./milestones, make_figures.py; this also brings in the lensing changes of
  the earlier quadrature fix), Table II and the validation numbers updated.
### Survey: window matrix quadrature, lattice-shell bias of the window multipoles, reconstruction threshold
- `make_window_matrix` took xi of each input bandpower and the Bessel kernel at one separation per window bin
  (the mean lattice separation). That is not converged unless k ds << 1: for a 500 Mpc/h cube with ds = 10 Mpc/h
  the convolved P0 was 20-25% too low at k = 0.07-0.2 h/Mpc compared with the mean of mock measurements. The s
  integrals now use 16-point Gauss-Legendre nodes in every separation bin, xi evaluated at the nodes and Q
  interpolated linearly between the bin separations. The result agrees with the convolution with the exact
  (analytic) cube window to < 0.5% and is the same for 5 and 10 Mpc/h bins. The table needs `edges` (filled by
  `estimate_window`).
- `estimate_window` averaged over the mesh lattice vectors of each separation shell. These are not isotropic
  (cubic symmetry, few vectors at small s), so L_ell does not average to zero for ell >= 4 and the isotropic part
  of the pair function leaked into Q4, Q6, Q8: Q4 = +4.4, -0.24, -0.25 in the first 10 Mpc/h bins of the cube
  (exact 0.005-0.016), +-0.05 out to 100 Mpc/h. Each shell now subtracts mean(G) [mean(F) - <F>_sphere] for the
  pair function G and angular factor F of every LOS tensor (exact for a pair function isotropic on the shell);
  errors ~0.005-0.01 for the cube with a fixed LOS and against a Monte Carlo pair integral with a local LOS.
  The ell > 0 averages exclude the s = 0 vector (they divided by the count including it). The self-pair terms
  of all LOS tensors are computed in one threaded pass over the randoms (they were recomputed per tensor: 95
  passes for a local LOS and maxell = 8).
- Power spectrum shot noise: the subtracted shot terms were the continuum values, but the compensated CIC mesh
  power contains the aliased images of the Poisson noise: for Poisson points P0 was +5% of the shot noise at
  k h = 1.6-2.6 (in the Kaiser mocks +3.5 (Mpc/h)^3 = 7% of P0 at k = 0.195 h/Mpc). The shot terms now include
  them (Jing 2005; `PowerOptions::aliased_shotnoise`, default true): the Poisson test gives 0.001 +- 0.009.
- Reconstruction: the random-density threshold was relative to the mean over the whole padded mesh, so it
  depended on the padding. Now relative to the mean smoothed random density of the survey (sum R^2 / sum R).
- Checked with mocks (not part of the tests): the mean of 100 Gaussian Kaiser mocks in a 500 Mpc/h cube agrees
  with the window-convolved multipoles (global integral constraint): for k = 0.03-0.2 h/Mpc chi^2 = 22 for 18 P0
  bins (mean deviation +0.7 sigma, ~1%), P2 and P4 within errors; only the first bin (k < 0.01, a few discrete
  mode lengths against a continuous shell average) is 3.5 sigma low; Zel'dovich catalogues are
  reconstructed with the right displacement (correlation 0.99, with and without RSD, footprint mask). New tests:
  window of a uniform cube against the exact Q4, window matrix converged for coarse separation bins.

### Cosmology (EBS): optional running of the spectral index
- New parameter `alpha_s` (default 0, bit-identical): P_R(k) = A_s (k/k_pivot)^{n_s - 1 + alpha_s/2 ln(k/k_pivot)}, as
  CLASS's alpha_s. Adiabatic mode only (an error with isocurvature modes). Passed to CLASS by python/params.py.
- Tests: the P_R ratio, and the TT/EE ratios for alpha_s = -0.02 against CLASS (5e-4 at ell = 10, < 4e-5 above) in
  tests/test_power_spectrum.cpp; the isocurvature check in tests/test_parameterfile.cpp.

### Cosmology (EBS): README on los_k_max
- The LOS k-range follows `pert_k_max` unless `los_k_max` is set, so raising pert_k_max for P(k) also makes the
  C_ell slower. The README now says so, and that k_max r_* > ell is only a minimum (ell <= 500: 0.045/Mpc gives 47%
  in TT, 0.1/Mpc 2%), so an automatic smaller LOS range was not added.

### Cosmology (EBS): z_reion and z_He_reion are validated; BBN table range
- With reionization on, z_reion and z_He_reion must be in (0, 50) (tau is integrated from z = 50); a negative or
  too large value was accepted. Checks in tests/test_parameterfile.cpp.
- BBN.h stated the range of the helium table as 0.005-0.04 in omega_b; it is 0.0073-0.0329.

### Cosmology (EBS): matter-radiation equality with massive neutrinos
- `x_matter_radiation_equality` left the massive neutrinos out of both sides; it now counts 3 p_ncdm as radiation
  and rho_ncdm - 3 p_ncdm as matter, as CLASS. z_eq now agrees with CLASS to 3e-6 for m_nu = 0.06 and 0.6 eV
  (new check in tests/test_background.cpp). Unchanged without massive neutrinos.

### Cosmology (EBS): warning for Halofit with massive neutrinos
- Halofit has no massive-neutrino correction (Bird et al. 2012; CLASS's halofit has it), so with m_nu > 0 the
  nonlinear P(k) is up to ~2% below CLASS. A run now warns (once per process); README updated.

### Cosmology (EBS): w0wa in the README, warning for its smooth dark energy
- The README model table had no `w0wa` (and named a nonexistent `wcdm` for isocurvature). w0wa's dark energy has
  no perturbations, which is gauge-inconsistent for w != -1 (2e-3 in P(k) at k = 0.001/Mpc): it is now in the table
  with that note, and a run with w0 != -1 or wa != 0 warns (once per process) and points to dark_scattering with
  ds_xi = 0 for a constant-w fluid with perturbations.

### Cosmology (EBS): parameter values nan, inf and integer overflow are errors
- ParameterFile accepted `nan` and `inf` as numbers, gave the bare std::stod message for 1e400, and cast integers
  outside the int range (undefined behaviour). These are now errors with the parameter name. Checks in
  tests/test_parameterfile.cpp.

### Cosmology (EBS): warning for a negative Omega_Lambda in DGP
- DGP with its own expansion sets Omega_Lambda from the closure; on the self-accelerating branch a too large
  Omega_rc gives Omega_Lambda < 0 (Omega_rc = 0.3: -0.41) without any message. It now warns (once per process).

### Cosmology (EBS): compute_cells = false writes P(k)
- With `compute_cells = false` the run stopped at the end with "output_matter_power: call solve() first" (the
  default `write_matter_power = true`), so no P(k) was written. New PowerSpectrum::solve_matter() sets up what the
  matter outputs need (the Halofit table) without the C_ell; solve() calls it, so runs with C_ell are bit-identical.
- New checks in tests/test_nonlinear.cpp.

### Cosmology (EBS): the planck2018 preset is labelled correctly; new planck2018_baseline preset
- `preset = planck2018` was described as the TT,TE,EE+lowE+lensing best fit, but its numbers are the means of the
  TT,TE,EE+lowE+lensing+BAO column (z_reion from the other column) with massless neutrinos. Its values are kept
  (the references, tests and report use it) and the documentation now says what it is.
- New `preset = planck2018_baseline` (CosmologyParameters::Planck2018Baseline()): Planck's baseline, the
  TT,TE,EE+lowE+lensing means with one massive neutrino of 0.06 eV. 100 theta_s = 1.04184 (planck2018: 1.04033,
  0.15% or about 5 sigma lower); tau = 0.0544, sigma8 = 0.811.
- New test of 100 theta_s against CLASS for both presets (1e-5) in tests/test_recombination.cpp.

### Cosmology (EBS): eta(x), t(x) and the recombination range outside the background solution are errors
- `eta_of_x` and `t_of_x` returned the end value of the spline outside [bg_x_start, bg_x_end]; with
  bg_x_start = -15 the sound horizon was off by 6e-4 (0.06% in theta_s) and the run only printed a warning. They now
  throw, RecombinationHistory throws (instead of the warning) when its range is outside the background solution,
  and Perturbations checks its x-range against it too. The defaults (-20, -20, -18) are unaffected.
- New checks in tests/test_recombination.cpp.

### Cosmology (EBS): CDM isocurvature in dark_scattering, ide and coupled_quintessence
- These models have their own CDM block, and it ignored the isocurvature initial conditions: the CDI mode was
  silently replaced by the adiabatic form with the (tiny) Psi of the mode, i.e. lost (delta_cdm 3e-5 of the right
  value). The CDM block now takes delta_c and v_c of the mode; the dark energy starts from its adiabatic form, like
  the other species without isocurvature values.
- New test in tests/test_isocurvature.cpp: CDI in dark_scattering = ide at zero coupling, and coupled_quintessence
  with beta = 0 = LCDM (2e-6); both failed before.

### Cosmology (EBS): Horndeski rejects a non-dynamical or too stiff scalar
- alpha_K = alpha_B = 0 with alpha_M != 0 gave D = alpha_K + 3 alpha_B^2/2 = 0, and the perturbation equations then
  dropped the scalar silently: P(0.1)/LCDM = 0.980 with c_K = 0, against 1.015 for any small c_K. Now an error
  (also with `hd_stability_check = 0`).
- alpha_K << alpha_B^2 at early times (e.g. c_K = 0, c_B = 0.6 with alpha propto Omega_DE) makes c_s^2 ~ 1/alpha_B
  diverge (max 5e22) and the run never finished. The stability check now also stops for c_s^2 > 1e5 (c_K = 1e-4:
  1.8e4 and 4x the run time; the report's model: 2.7). The info line shows max c_s^2.
- New checks in tests/test_horndeski.cpp.

### Cosmology (EBS): Hu-Sawicky f(R) mu(k, a) was a factor 3 off in Q
- `Models/HuSawicky.cpp` used Q = (k/a)^2 3 f_RR/(1 + f_R) in mu = (1 + 4Q)/((1 + 3Q)(1 + f_R)); the correct Q is
  (k/a)^2 f_RR/(1 + f_R) = (k/a)^2 lambda_C^2/3 (the Yukawa form [1 + k^2/(3(k^2 + a^2 m^2))]/(1 + f_R), m = 1/lambda_C).
  The transition to 4/3 was at a 1.7x too large scale, so the growth was too strong.
  - |f_R0| = 1e-5, z = 0: P/P_LCDM at k = 0.1 h/Mpc is 1.066 (was 1.133; an independent growth ODE gives 1.066),
    sigma_8 ratio 1.073 (was 1.109), C_ell^phiphi ratio at ell = 100 1.006 (was 1.013).
  - The limits (mu -> 1 and 4/3) were tested and are unchanged; new test of mu at k/a = m and 3m
    (tests/test_modified_gravity.cpp; fails before the fix with 1.250 instead of 1.167).
  - Header, README, report (equation, Table of models, models_mg figure, models_numbers.txt) updated.

### CosmicWeb: Nyquist mixed derivatives in the tidal tensor
- CosmicWeb: `tidal_tensor` (T-web) now sets the mixed components k_i k_j / k^2 (i != j) of the Nyquist modes to zero
  on even meshes, as `TidalTensor/Hessian.h`, the LPT code and the PM force already do. Before, they used +k_Ny,
  and the tensor of a reflected field differed from the reflected tensor by about 60%.
  - Only the Nyquist modes change; the classification can change in a few cells.
  - New reflection test in `tests/test_cosmicweb.cpp`.

### Chunkpix: chunks that save memory (NEST), no reallocation of the whole map
- The chunks were runs of consecutive RING pixel indices, i.e. pieces of the iso-latitude rings (32 full rings per
  chunk for nside = 8192, plc_nside_chunks = 8). A partial sky (a task's slab of lightcone particles, an octant)
  allocated most of them: with healpy, 58-100% of the chunks for MPI slabs covering 3-16% of the sky, so the
  memory saving that is the point of Chunkpix was mostly lost. For nside = 2^k the chunks are now in NEST ordering
  (a chunk = one pixel of an nside_chunks map, a compact patch): 8-20% for the same slabs, and a test with a 5%
  sky cap allocates 7%. Chunkpix::ordering() gives the ordering of the pixel indices (the lightcone computes them
  with it); reconstruct_full_map still gives a RING map. Other nside: RING chunks as before.
- The chunks were one vector resized for every new chunk: up to twice the memory of all the chunks while it was
  reallocated and copied (more than the full map when most chunks are active). Now one vector per chunk.
- Checked: COLASolver lightcone onion maps (delta and kappa, full sky, 4 MPI tasks) and their C_ell are bit-identical
  with and without plc_use_chunkpix; tests/test_particles.cpp (with USE_HEALPIX) compares the maps with directly
  filled RING maps for nside = 256 (NEST) and 48 (RING).

### MakePythonWrapper: builds with current SWIG; safe Data example
- The bundled numpy.i (2015) used the Python 2 API (PyString_Check, PyInt_Check, PyCObject), which SWIG 4.3+ no
  longer maps: the wrapper did not compile with current SWIG (4.5.1). Replaced by numpy.i from NumPy 2.3.4
  (tools/swig/numpy.i); builds and runs with SWIG 4.1.1 and 4.5.1, NumPy 2.3.
- The example exposed Data.n and Data.x as writable attributes: setting n defeated the bounds check in get_x
  (segfault on reading past the array) and assigning x made two objects own the same array (double free when they
  were deleted). n is now read-only, the raw pointer x is not exposed and Data has no default constructor
  (objects only from getData); test.py checks this.
- Makefile: the wrapper object no longer recompiles on every make (check_python is an order-only prerequisite).

### Cosmology (Einstein-Boltzmann solver): review against CLASS; lensing quadrature, low-ell multipoles, k-range check
- Reviewed the background, species (incl. massive neutrinos), RECFAST and Peebles recombination, reionization,
  perturbations (tight coupling, hierarchies, curvature, sources), line-of-sight C_ell, P(k), lensing, Halofit and
  tensor modes, and compared independently with CLASS 3.3.2 (RECFAST, matched reionization) for Planck 2018,
  m_nu = 0.15 eV, Omega_K = +-0.05, lensing, tensors (r = 0.05) and Halofit: H(z), d_A 1e-6; X_e 3e-4; z_*, r_s 1e-6;
  TT 3e-4 rms (ell 30-1000), 3e-3 above; P(k) < 1e-3 (k < 0.3/Mpc); Halofit P_NL 1e-3 (k < 1/Mpc); tensor C_ell
  ~0.3% (ell < 300); lensed TT, EE 3e-3.
- Lensing (Lensing.h): the Gauss-Legendre quadrature used N = L points (the comment said "as in CLASS"; CLASS uses
  L + 1000). The lensed correlation functions have power above L, which N = L aliases in the transform back to
  C_ell: lensed BB at ell_max was 19% low (4% at ell_max - 250), lensed TT 4e-3. Default now L + 1000: with CLASS's
  unlensed spectra as input the lensed spectra agree with CLASS to 1e-4 (L = 7000); with the default
  lensing_delta_ell lensed BB is 1% up to ell_max - 500 and 4% at ell_max (lensing_delta_ell = 1500: 1%).
- Default ell list: every ell up to 30 (was 2-10, 12, 15, 20, 25, 30). The spline of log D_ell between the sparse
  nodes missed the reionization feature of EE: up to 2.5% (flat) and 4.7% (closed) at ell = 11-23, and TE 1e-3.
  Planck's low-ell likelihoods use each ell = 2-29.
- An ell list beyond the k-range (k_max r_* < ell, e.g. ell_max > ~3150 with lensing and pert_k_max = 0.3) gave
  C_ell = 0 at the top, log(0) in the C_ell spline and NaN spectra at every ell without an error. Now an
  invalid_argument naming the k_max needed, and non-positive C_ell^TT/EE are an error.
- ./cmb with ell_max < 1000 failed at the end ("ell = 1000 not in the list": the default transfer_ells include
  1000) after writing cells.txt, without matter_power.txt and the other outputs. transfer.txt now skips ells that
  were not computed, with a warning.
- tests/reference/regression.txt updated (no fused multiply-adds): only the lensed values change (BB by up to 20% at
  ell_max = 800, TT by 5e-4 there). New checks in test_lensing (truncation at L) and test_power_spectrum (ell list,
  k-range error).

### PM force: Nyquist component of the continuous gradient
- NBody / COLASolver: the PM force with the default continuous gradient kernel now sets the Nyquist component of
  the gradient to zero on even meshes. The LPT code already does this, and the discrete gradients are effectively
  zero there too.
  - Why: that mode is its own mirror image. With +k_Ny, the force of a reflected density field differed from the
    reflected force.
  - Affected: every PM force path that uses the continuous gradient, including all gravity models, the interlaced
    and early-time forces, and PGD.
  - Unchanged: the finite-difference, NUFFT and discrete-kernel forces, and odd meshes.
  - Effect on P(k, z = 0): below 2e-4 up to the particle Nyquist frequency in a 128^3 run; about 0.8% for
    kNy/2 < k < kNy in the 32^3 regression cases.

### LPT Nyquist derivatives; Healpix nside limit
- LPT: on even meshes, the ambiguous derivatives of the Nyquist modes are now zero in the default (non-padded)
  path, as in `TidalTensor/Hessian.h`. Before, they used +k_Ny and the results were not symmetric under
  reflections.
  - Zeroed: first derivatives (`i k_i`) and mixed second derivatives (`k_i k_j`, i != j). The `k_i^2` terms are
    kept.
  - This covers the displacement from a potential (initial conditions, scale-dependent COLA, external initial
    conditions, reconstruction), the 2LPT and 3LPT sources, the curl term and `compute_3LPT_displacement_field`.
  - Effect at 32^3: the initial displacements change by about 1e-3 of their rms; P(k, z = 0) changes by less
    than 1e-4 for k < kNy/2 and by up to 1e-3 near the particle Nyquist frequency.
- COLASolver: `plc_nside` and `plc_nside_chunks` larger than 8192 are now rejected when the parameters are read.
  8192 is the limit of the int-based Healpix maps; before, the run failed when the first map was allocated.

### Hybrid bias spectra: accuracy notes
- COLASolver README: the hybrid bias spectra need the correct large-scale growth, and a force grid finer than the
  particle lattice.
  - Plain PM with 10 Quinn steps gave P_1delta/P_11 = 1.045 at k = 0.016 h/Mpc, against 1.004 with COLA or FastPM
    steps.
  - With `force_nmesh` = `particle_Npart_1D`, grid artifacts of up to 7% appear at low k.
  - The measurement and the Zel'dovich prediction were checked independently and agree; no code change.

### COLASolver: small fixes from the review (neutrino background, spline ranges, early force, cleanup)
- Neutrino background: for m_nu/T_nu > 1000 (late times or large masses) it now uses the non-relativistic limit
  instead of the constant end value of the spline.
  - rho_nu was up to 0.3% low, and p_nu up to 1000x too large.
  - The neutrino sound speed now uses the mass of one neutrino.
- Spline ranges:
  - The growth-factor splines now reach a = 10 and k = 100 h/Mpc; they stopped at a ~ 9.89 and k ~ 93.
  - The transfer-info k-table now reaches kmax, and the lightcone r(a) table now reaches alow.
  - The m(a),beta(a) phi(a) spline now extends to a = 10 (it was constant beyond a = 1).
  - Outputs change at the 1e-5 level.
- Tabulated cosmology: dlogH/dloga (w_DE) at the end of the table, normally today, is now accurate (w_DE(z=0) was
  off by up to 5e-3).
- JBD: H(a) beyond a = 10 is now consistent with dlogH/dloga.
- Linear massive neutrinos and the N-body gauge with `force_early_method`: the initial delta_cb used in the later
  steps is now assigned with the late-time density assignment. The neutrino term had the early-time window, which
  made P_total up to 0.2% off.
- External ICs:
  - Exact 2LPT reconstruction now stops with a clear error if the number of particles is not N^3.
  - q is now corrected by Psi_2LPT also for scale-dependent COLA.
- Lightcone maps: 64-bit pixel loops and MPI reductions in chunks.
- Removed the unused `ExampleParticles.h`, `ReadParameters.h` and the T(k,zini) spline.
- New tests: `tests/check_early_force.py`; `tests/test_models.cpp` is extended.

### COLA initial velocities with GR initial conditions and modified gravity
- COLASolver: with `ic_use_gravity_model_GR = true` and a modified-gravity model, COLA now starts from the GR
  initial velocities of the IC. Before, COLA started with the growth rate of the gravity model instead.
  - For the 1LPT and 2LPT orders the COLA frame carries, the particles get the difference between the GR growth
    rate and the growth rate of the frame. The frame uses the gravity model's growth rate: at k = 0, or f(k) for
    scale-dependent COLA.
  - At z = 20 the initial velocities used to differ from the run without COLA by 11.5% rms for mu(a) = 1.2, and by
    6% for a BZ mu(a,k) with scale-dependent COLA. f(R) was essentially unaffected.
  - With two species, the scale-dependent frame is now also the gravity model's.
  - Only COLA runs with `ic_use_gravity_model_GR` and a non-GR gravity model change. No regression case changes.

### COLA keeps the initial velocity of the LPT orders its frame does not have
- COLASolver: with COLA and `simulation_cola_LPT_order` < `ic_LPT_order`, the IC velocity of the LPT orders the
  COLA frame does not carry is now kept: 2LPT and 3LPT with COLA order 1, and 3LPT with COLA order 2.
  - Before, these velocities were dropped. With COLA order 1 and 2LPT IC in LCDM at z = 20, the initial
    velocities were 1.7% rms off.
  - COLA order 1 runs with 2LPT IC now have up to about 2% more nonlinear power at z = 0. In a GR 64^3 test, a
    30-step run is now within 0.5% of a 200-step no-COLA run at k = 0.6 h/Mpc, against 2.8% before.
  - Runs with the COLA order equal to the IC order are unchanged.
  - Regression: `fofr_cola1_tsc` changes, by up to 2.3% in P(k).

### Shared transfer providers and gauge-converted IC input

- Move linear input preparation and CDM/baryon ratio/mass-mode helpers into `InitialConditions`.
  Existing simple P(k), single-transfer and CAMB-table inputs preserve their arithmetic.
- Add explicit species, k/a ranges, density/velocity gauges, unit-curvature density transfers,
  direct Newtonian velocities and density growth rates. Missing direct velocities are not synthesized.
- Add an owning internal-solver provider with native Newtonian and CDM-synchronous density views;
  validate converted density/velocity transfers against independent CAMB values.
- Optional COLASolver builds (`USE_INTERNAL_COSMOLOGY=true`) support `internal_transfer` input for
  flat GR LCDM with CDM/baryons and no massive neutrinos. Existing builds need no Boltzmann solver.
  Cosmology/domain checks precede solving; see `InitialConditions/README.md` for conventions.


### Scale-dependent 2LPT initial velocities
- NBody: `NBodyInitialConditions` takes an optional scale-dependent 2LPT velocity norm,
  `velocity_norm_2LPT_of_kBox`. The default is unchanged.
- COLASolver: with scale-dependent growth (massive neutrinos, k-dependent gravity), the initial 2LPT velocity now
  uses the scale-dependent growth rate f2(k, z_ini) instead of f2(k = 0). This matches the scale-dependent COLA
  frame.
  - COLA and no-COLA initial velocities used to differ by 4.3e-4 rms; they now differ by 7e-7.
  - P(k) at z = 0 changes by at most 0.07% for k <= 0.8 h/Mpc with 0.4 eV neutrinos.
  - Scale-dependent COLA runs are unchanged.
- COLASolver: the README numbers for two-species COLA are re-measured after the time-stepping fix.
  `PARAMETERS.md` is regenerated with `./nbody --parameters`.

### Explicit force discretization options

- Replace mutable NBody force globals/setters with typed per-call `ForceOptions` for Laplacian,
  gradient and deconvolution choices. Default calls retain continuous kernels without deconvolution.
- Pass options through COLASolver gravity models and per-step force switching, isolating simulations
  from each other's choices. Existing parameter names and kernel formulas are unchanged.
- See `NBody/ForceOptions.md` for migration of direct global-setting code and custom gravity overrides.


### COLASolver: COLA, time stepping, DGP 2LPT, fNL and m(a)/beta(a) fixes
- `simulation_use_scaledependent_cola` (default true) only gives scale-dependent COLA when the growth is
  scale-dependent (massive neutrinos, k-dependent gravity).
  - In GR, standard COLA is used: the same result about 4x faster and with 40% less memory. A message is printed.
  - Exact LPT reconstruction of read particles works without COLA.
- `simulation_enforce_LPT_trajectories` with COLA gave velocities close to the initial ones. They now follow LPT.
- Non-linear step spacing (logarithmic, power-law, growth-factor):
  - Quinn kicks are now normalized at the force time (they used the midpoint).
  - Tassev drifts are now weighted at the velocity time.
  - Linear growth error with 20 logarithmic Quinn steps goes from -0.76% to -0.38%. Linear spacing is unchanged.
- DGP 2LPT growth: the Vainshtein term now only adds to the D1^2 source, and only with screening. D2 was
  0.5-0.7% too small, and 2% without screening.
- The scale-independent COLA frame kick now includes the source factors of the growth equations: 1 - f_nu for
  2LPT and higher, and the DGP term.
- Scale-dependent COLA with `particle_baryon_lattice = "offset"`: the baryon COLA frame is now computed on their
  own lattice. Their initial velocities were 22% off.
- Non-gaussian IC: fNL now multiplies Phi = (3/5) g(z) zeta at `ic_fnl_redshift`, with g = D/a.
  - z = 0 is the large-scale-structure convention; a matter-era redshift is the CMB convention.
  - The code used 1.5 OmegaM instead of (3/5) g(0). The effective fNL was therefore 0.84 fNL for OmegaM = 0.25
    and 2.5 fNL in EdS, and about right (1.006) for OmegaM = 0.32.
- m(a),beta(a):
  - phi(a) now includes the integral from 0 to a = 0.001, which was 3-25% of phi(a = 1).
  - phi(a) is only computed with screening.
- `gravity_model_dgp_smoothing_scale_over_boxsize` now defaults to 0. The old default of 1 smoothed over the whole
  box, which made the screening very weak.
- New and extended tests: `tests/check_cola.py`, `tests/test_cola_frame.cpp`, `tests/test_models.cpp` and
  `tests/check_initial_conditions.py`.
- Regression cases that change:
  - `nocola_tassev_log` and `powerlaw_spacing`, from the time stepping fix.
  - `dgp_exact_multigrid` and `lightcone_dgp`, from the DGP 2LPT fix.
  - `two_species_scaledep_cola_nu`, from the baryon COLA frame.
  - `scaledep_cola_fine_force_grid`, at round-off: it now uses standard COLA.
  - `nongaussian`, by 1.5e-4.

### Shared growth and cosmological timestep interfaces

- Extract Quinn/Tassev/FastPM/BullFrog coefficient generation into `NBody/TimeStepping.h`,
  independent of COLASolver and mesh dimension. COLASolver delegates to this shared implementation.
- Add `LPT/GrowthHistory.h` for consistently normalized linear/signed second-order amplitudes and
  rates, including an owning adapter for the existing LPT growth solver's log(a) splines.
- Keep COLASolver's existing large-scale growth convention, force normalization and output reporting;
  add analytic coefficient and growing-mode regressions for the shared interface.

### Polyspectrum workspaces and selectable Fourier random fields

- Optional shell-count and per-rank byte limits bound the polyspectrum shell cache. A deterministic LRU
  schedule pins each configuration's shells and rebuilds evicted grids when needed; full caching remains
  available. Statistics expose resident grids, shell builds and reduction batches.
- Canonical configuration integrals and shell metadata use batched MPI reductions. Selected configurations
  avoid unrequested FFTs/integrals and unnecessary high-frequency padding, while preserving dense accessors.
- New mode-keyed Philox4x32-10 Gaussian sampling avoids line-seed collisions and is independent of MPI slab
  decomposition and OpenMP thread count. It supports fixed amplitudes, streams, and the non-Gaussian helpers.
- COLASolver's `ic_random_field_backend` selects `ngenic` or `philox`. **`ngenic` remains the default**, preserving
  the existing line seeding (including repeated seeds), GSL/MT19937 paths and initial conditions. The selector
  stays optional in strict parameter files. See `RandomFields/README.md` for reproducibility conventions.

### COLASolver: clear errors for unsupported or inconsistent settings
These used to crash late, hang or be silently ignored. Now they stop with a message, mostly when the parameters
are read.

COLA and time stepping:
- `simulation_cola_LPT_order = 3`: the COLA particles only store the 1LPT and 2LPT displacements, so this aborted
  after the IC. The docs are corrected.
- `simulation_enforce_LPT_trajectories` with COLA turned off by `simulation_cola_LPT_order < 1`: the particles
  never moved.
- Tassev with `timestep_cola_nLPT = 0`: 0/0, which segfaulted.
- `timestep_algorithm` other than KDK: it was ignored.
- An output with 0 steps after the first: it wrote the previous snapshot at another redshift. This is also checked
  when the total number of steps is split over the outputs.

Gravity models and cosmologies:
- `gravity_model_fofr_fofr0 <= 0`: the ODE failed.
- `gravity_model_mbeta_params` without 4 numbers: out-of-bounds read.
- `cosmology_ede_n = 1`: the ODE failed.
- A Tabulated H/H0 table that does not reach z = 0: H(a=1) was silently not H0.
- The Geff file reader skips empty lines and lines starting with #. A header line made it loop forever.

Parameters that were read in too few cases:
- `force_nufft_epsilon` is also read for `force_early_method = nufft`.
- `pofk_subtract_shotnoise` is also read with `pofk_every_step` (it was only read with `pofk = true`).
- `ic_sigma8(_redshift)` are only needed with `ic_sigma8_normalization`.

Other fixes:
- Symmetron screening: zero fifth force before symmetry breaking, where PhiCrit/PhiNewton could be 0/0.
- JBD restores the format of `std::cout` after its init. Later small numbers, such as As, were printed as
  0.00000000.
- DGP cosmology: a message when `cosmology_OmegaK` is replaced by the closure value.
- `nbody` prints the message of an error and stops all tasks, instead of a backtrace.
- `nbody` gives a non-zero exit code with no parameterfile, an unknown `--option`, or `--parameters` to a file
  that cannot be written.

New tests are in `tests/check_validation.py`.

### Polyspectrum and portability correctness

- Nonlinear Fourier-shell estimators now enforce true wavevector closure, padding high-frequency products
  and their geometry masks together. `PolyspectrumBinning::dealias = false` reproduces legacy modulo-grid
  closure. The corrected default excludes ambiguous even-mesh Nyquist planes for nonlinear orders and can
  substantially increase memory use near Nyquist; see `ComputePowerSpectra/README.md`.
- Geometry counts are cached automatically with mesh, bin-edge and closure-policy checks. Shell work grids
  no longer copy unused deposition halos. Odd meshes count the last stored Fourier plane's conjugate partner.
- LPT and polyspectra share the Fourier resizing implementation in `FFTWGrid/FourierResampling.h`.
- Serial COLASolver map reductions no longer reference MPI symbols. Spherical Bessel backend selection checks
  the standard-library feature macro, supporting libc++ through GSL or the existing recurrence.
- Cosmology reference comparisons measure TE changes on the TT/EE covariance scale at TE zero crossings.
  Reference data and tolerances are unchanged; deterministic tests reject real changes and nonfinite outputs.

### COLASolver review fixes: lightcone, halos, initial conditions, validation
Lightcone:
- With COLA (also scale-dependent), the lightcone no longer counts the LPT displacement of a step twice. The COLA
  drift is now done after the lightcone. With 10 steps, the median position error vs a 200-step run went from
  0.49 to 0.085 Mpc/h. Snapshots are unchanged.
- Without `plc_output_in_batches`, a step with more crossings than particles on a task flushed the buffer to the
  same unsuffixed file, losing up to 96% of the particles. With MPI it crashed (`MPI_ERR_TRUNCATE`, a collective
  called from one rank). Now:
  - the buffer is only flushed in batch mode;
  - batch mode is decided per step (it was switched off for the rest of the run after one small shell);
  - every batch has one file per task (NumFiles was wrong);
  - memory is reserved per task instead of the global estimate on every task.
- Particles are no longer lost when `plc_z_finish` or `plc_z_init` falls inside a step. The chord approximation
  of r(a) used to cut them.
- Without replicas, an incomplete octant (r(z_init) > 1 - max(`plc_pos_observer`) boxsize) is an error on all
  tasks.
- Onion density and kappa maps with fsky < 1 (the octant without replicas):
  - they are normalized over the observed pixels and are zero outside. Before, unobserved pixels were set to
    delta = -1 and the mean was taken over the whole sky, which shifted the observed pixels by about +0.8;
  - C_ell are divided by the observed fsky, which is written in the header;
  - `plc_make_onion_density_maps` without Healpix is now a parameter error.
- New test: `tests/check_lightcone.py`.

Halos:
- FoF/SO: the SO radius is now the outermost radius where the mean enclosed density is above Delta (as in
  Rockstar).
  - Before, the sphere stopped at the first particle below the threshold, counted from the center. That gave 1-2
    particles even for halos with hundreds of particles: a 750-particle FoF halo had N200c = 1, against 22.
  - SO masses, radii and N in halo catalogues and the SO mass functions change.
  - Halos whose density is nowhere above Delta at the simulation resolution still get 1-2 particles.
- Mass function:
  - halos just below `fof_massfunction_Mmin` are no longer counted in the first bin (`int()` instead of
    `floor`);
  - n(>M) is the number density of halos with mass at or above the mass written in the first column.
- Baryonification:
  - hosts with fewer than `baryonification_fof_min_particles` particles inside R200c are skipped
    (`rejected_unresolved`);
  - hosts whose support `max_radius_over_r200 * R200c` reaches half the box are skipped
    (`rejected_support_over_half_box`) instead of aborting the run.
- The halo gathers fail with a clear error instead of overflowing their int MPI counts.
- `pofk_multipole_ellmax < 0` is rejected.
- New tests: `tests/check_halos.py` and `FML/tests/test_so.cpp`.

Initial conditions:
- Initial velocities with COLA:
  - CDM+baryon particles with scale-independent COLA and scale-dependent growth (massive neutrinos) got wrong
    initial velocities: residual against f_cb(k) but frame with f(0); 1.75% rms for 0.4 eV.
  - The N-body gauge with COLA lost its scale-dependent initial growth rate (0.75% on the largest scales).
- `cosmology_OmegaMNu > 0` without `ic_type_of_input = transferinfofile` is an error instead of a segfault.
- `read_particles`:
  - Exact reconstruction handles offset particle lattices. It was off by 1-2% with the default offset when
    `force_nmesh > Npart_1D`, and by a factor of several with half_force_cell.
  - Exact reconstruction with COLA and scale-dependent growth is an error, since f(k) is not known per particle.
  - Grid reconstruction deconvolves the window before interpolating the displacements. With COLA it keeps the
    velocities from the file, relative to the frame. With PCS, P(k) at k = 0.37 h/Mpc went from -25% to +1.6% vs
    the original run.
  - The file header (a, BoxSize, Omega0, h) is checked against the parameter file.
- A warning when the input P(k)/T(k) does not reach the largest k of the IC grid. Beyond the table it was held
  constant without notice.
- New test: `tests/check_initial_conditions.py`.

Validation:
- The FoF validation was compiled out in HDF5 builds. A bad SO definition aborted after the whole run, and bad
  mass-function bins segfaulted.
- `pofk_nmesh` is required (it was optional with default 0, which gave a SIGFPE at the first output).
- All grid sizes and bin counts must be > 0.
- New test: `tests/check_validation.py`.

DGP:
- The screening approximation is documented as not being the spherical Vainshtein solution: it uses 1 + delta,
  and there is no 1/a^3. It is kept since it gives results closer to the exact solution.
- The default smoothing over the whole box, which makes the screening very weak, is documented.

### ParticleTypes, TidalTensor: guards
- The fiducial particle communication (`AppendToBuffer` / `AssignFromBuffer` when the particle has no
  `append_to_buffer` / `assign_from_buffer`, used by `MPIParticles::communicate_particles` and `dump_to_file`) copies
  the raw bytes. For a particle that owns memory (e.g. a `std::vector` member) this compiled and then corrupted memory
  when particles moved between tasks; it is now a compile error (`static_assert(std::is_trivially_copyable_v<T>)`)
  telling you to provide the three methods. All the particle types in the library, tests, examples and COLASolver
  pass it.
- `PARTICLE::info` showed [Mass] only for particles with `set_mass` (now `get_mass`).
- `HESSIAN::SymmetricTensorEigensystem` reads all N(N+1)/2 components in every cell but only checked that the
  tensor was non-empty (out of bounds reads for a shorter vector); it now requires N(N+1)/2 grids of the same size.

### MPIGrid non-periodic edges, WKB Bessel function for ell = 0
- `MPIGrid::communicate_boundaries` for non-periodic grids decided the edges of the box from the task id (task 0 and
  task NTasks-1). With fewer slices than tasks the last tasks have no cells, so the last task with cells got the
  wrapped slice from task 0 in its right ghost slice. The edges are now found from the slices.
- `MATH::HyperSphericalBesselWKB(0, ...)` returned NaN (the WKB formula divides by sqrt(ell(ell+1))); ell = 0 is now
  the exact sin(nu chi) / (nu sin_K(chi)). Tests in `test_grids.cpp` (4 tasks) and `test_numcore.cpp`.

### COLASolver refactoring: gravity models, parameter defaults, parallel build
- Gravity models: the force from the density (finite-difference or Fourier) was written out in each of the 8 models
  and the fifth-force pipeline (exact multigrid solution, screening approximation with the optional large-scale linear
  blend, linear fifth force, adding the Newtonian part) in each of f(R), symmetron, DGP and m(a)/beta(a). Now
  `GravityModel::compute_force_from_total_density` does the former and the new base class `GravityModelScreened`
  (GravityModel_Screened.h) the latter, with the screening and multigrid parameters; a model only provides
  `GeffOverG`, its screened fifth force and (optionally) its multigrid solver. The models are 40% shorter (1914 ->
  1294 lines incl. the new base class) and a new screened model needs only these parts. Results are bit-identical
  (regression, and an m(a)/beta(a) run: the gravitymodel output differs only for a > 2.5, beyond the phi(a) spline,
  which only goes to a = 1, where the 3LPT growth factors were already numerically unstable).
- Parameter defaults are only defined in the parameter table (ParameterSchema.h): the settings structs and the models
  read optional parameters with `COLASOLVER::get_parameter<T>(param, name)` (ParameterDefaults.h), which takes the
  default from the table, instead of repeating it in the code (21 defaults were written twice). Reading a name that is
  not in the table is an error, and `tests/check_parameter_names.py` (run by CI) checks that every name the code reads
  is in the table, also for code paths the regression does not run.
- The simulation is compiled once per particle type (7 types) in its own file (src/RunSimulation_*.cpp) instead of all
  in Main.cpp, so `make -j` compiles them in parallel: with 8 or more cores a full build takes about as long as one
  file (~50 s here vs 160 s for the old Main.cpp); with 2 cores the total is longer (each file parses the headers:
  ~350 s of CPU in total).
- Regression: identical except the FoF halos at round-off level. These files (and one float in the z = 0 snapshot of
  two_species_mass_ini) change with the code layout through floating-point contraction (FMA): with -ffp-contract=off
  the outputs before and after are identical. The 1-ulp snapshot difference in round 55 was this too, not the exact
  restore of the positions.

### New Einstein-Boltzmann solver, MCMC samplers and cosmology fitting
- `Cosmology/`: a new Einstein–Boltzmann solver (namespace `FML::COSMOLOGY`), in the folders `Background`, `Models`, `Recombination`, `Perturbations`, `Spectra` and `EinsteinBoltzmannSolver` (the program
  `./cmb`, parameter files, tests, report). RECFAST recombination, massive neutrinos, curvature, lensing, tensor and
  isocurvature modes, Halofit, two-point functions and a library of dark-energy and modified-gravity models; validated against
  CLASS module by module (`Cosmology/EinsteinBoltzmannSolver/README.md`). It uses FML's `Spline` and `ODESolver`.
- `Cosmology/Legacy/`: the previous teaching solver (`BackgroundCosmology`, `RecombinationHistory`,
  `LinearPerturbations`, `LinearPowerSpectra`, `EinsteinBoltzmannSolver`), unchanged apart from the paths, until it
  is removed.
- `MCMC/` (namespace `FML::MCMC`): `Posterior`, `Sampler` (adaptive Metropolis–Hastings, parallel chains over
  OpenMP/MPI, fast/slow parameters, checkpoints), `Minimizer` (best fit, profiles, Hessian); example and tests.
- `Spline`: move constructor and assignment (no copy of the GSL data), `GSLSpline::integral(a, b)`, `UniformSpline`
  (cubic spline on a uniform grid with O(1) evaluation), and the per-thread accelerators on their own cache lines
  (they were next to each other in memory, and threads writing them slowed each other down: 2D evaluation in an
  OpenMP loop was ~20% slower with 2 threads than without accelerators; now about as fast or faster). The define
  `SPLINE_THROW_ON_ERROR` makes errors exceptions also with MPI.
- `ODESolver`: `solve` takes const references (temporaries and lambdas can be passed),
  `set_finite_difference_jacobian(true)` lets the implicit steppers run without a jacobian (forward finite
  differences), the error message of a failed step gives x and the GSL error, and the define
  `ODESOLVER_THROW_ON_ERROR` makes errors exceptions also with MPI. Tests in `tests/test_numcore.cpp`.
- `CosmologyFitting/` (namespace `FML::COSMOLOGY::FITTING`): theory and likelihoods (SN, BAO, Planck distance priors,
  BBN, Planck 2018 plik_lite and lensing, mock CMB), `SampledParameterMap`, the program `./mcmc`, parameter files and
  data.

### FFTWGrid, MPIGrid, MPIParticles, particle helpers, LPT, RandomFields, NBody, PGD fixes
- `FFTWGrid`: with a planner flag other than FFTW_ESTIMATE the first transform used freed memory (the plan creation
  replaced the buffer; segfault with 2 tasks); in 2D the in-place MPI FFT overwrote the right extra slices (FFTW uses
  more local memory than Local_nx slices when Nmesh/2+1 does not divide by the tasks); no move operations, so moving
  a grid copied it (+64 MB peak for a 34 MB grid); thin slabs (more extra slices than local slices) got zeros in the
  far ghost slices (now forwarded); `load_from_file` accepted truncated files and files from another decomposition
  (and never set NmeshTotReal), `dump_to_file` only warned when it could not write (both now errors); MPI byte counts
  are sent in chunks of at most 1 GB (one slice above 2 GB overflowed an int, 3D Nmesh 16384); `nan_in_grids` also
  finds inf; `free()` resets the grid. The normal 3D path is bit-identical.
- `MPIGrid`: the index functions overflowed int for N >= 2048 (wrong neighbor cells in the multigrid solver for
  2048^3), `a + b` (and -, *, /) returned a reference to a temporary (segfault), periodic ghosts were zero with one
  task, the farthest left ghost was wrong for thin slabs, plus documentation fixes in MPIMultiGrid.
- `MPIParticles`: the lattice buffer was `allocation_factor` times the local number of particles, so with Npart_1D
  not divisible by the number of tasks the tasks with fewer lattice slices than average had almost no room (Npart_1D
  = 10 on 4 tasks: a half-lattice shift aborted with "Too many particles received"; tasks with no slices had none).
  It is now based on the most lattice slices the domain can hold. `create` from a buffer read in batches aborted
  ("Reached allocation limit") and dropped particles at x = 1.0 or -1e-17 (now wrapped as in
  `communicate_particles`); `dump_to_file` wrote particles past the end of the buffer when there were more particles
  than fit in it (and `load_from_file` overran). Positions after `shift_particles` are always in [0,1) (y = -1e-17 gave
  1.0), and the interlaced density assignment (P(k) output and `force_interlacing`) now restores the positions
  exactly instead of shifting back (which changed them in the last digit, so computing an interlaced P(k) changed
  the rest of the run at round-off level). Particles with their own `append_to_buffer`/`assign_from_buffer` did not
  compile, overloaded (const / non-const) or template methods were not detected (`get_pos` then aborted at run time),
  `SimpleGalaxy.h` did not compile, `ParticlesInBoxes` wrote out of bounds for x < -1/ngrid.
- `Chunkpix` and the lightcone with `plc_use_chunkpix = true`: the chunk index was 16 bit (12 nside_chunks^2 chunks:
  wrong pixels for `plc_nside_chunks = 256`, the value suggested in parameterfile.lua) and the COLASolver chunkpix path
  crashed (division by zero, and the maps were reconstructed after the reduction over tasks). Now the maps are
  reconstructed before the reduction and are identical to the maps without chunkpix.
- LPT: the 3LPT "b" term and the curl term read the second-order potential derivatives in Fourier space as if they
  were real space (`LPT_order = 3`: phi_3LPT_b had correlation -0.002 with the right answer); now equal to an
  independent computation to 1e-13. `compute_3LPT_displacement_field` (unused) did not compile and applied the factors
  twice; the ALPT potential was NaN and the spherical-collapse potential was its source; a non-Gaussian field with a
  0/0 ratio at k = 0 was NaN everywhere; the growth-factor helpers assumed flat LCDM for dlogH/dloga (D1(a=1) -3% for
  w = -0.8) and stopped short of a = 1; `set_seed` did not reset the cached normal number (all white-noise slices
  started with the same value); `GaussianRandomField.h` could not be included in two translation units. The
  Gaussian + 2LPT initial conditions are bit-identical.
- Documented (not changed, for compatibility with N-GenIC / 2LPTic): the per-line seeds are drawn as INT_MAX times a
  uniform number, so some lines get the same seed and identical random numbers (with GSL and seed 1234: 20, 249 and
  4239 lines for Nmesh = 512, 1024, 2048).
- NBody: the `discrete_4pt` Green's function had +sin^2 where it should be -sin^2 (force 11% low on a plane wave with
  `force_greens_function_kernel = discrete_4pt`); the finite-difference force ignored the Green's function and the
  window deconvolution (now as the Fourier force: equal to it to 1e-15 with the matching gradient kernel); the drift
  deadlocked when a task had no particles; the periodic wrap could give exactly 1.0 and handled only one box length;
  missing includes and ODR (10 multiple definitions); too few extra slices or an invalid stencil order (std::terminate
  inside OpenMP) are now clear errors, and COLASolver rejects `force_finite_difference_stencil_order` other than 2, 4,
  6 and an explicit `force_gradient_kernel` with the finite-difference force (which does not use it). The library
  example used km/s for the IC velocities and the kick factor at the mid-step time for the first and last steps.
- PGD: empty tasks aborted; an `MPIParticles` overload communicates the particles; documented the normalisation (Dai,
  Feng & Seljak 2018 eq. 2.8 have 4 pi G rho / H0^2 = 1.5 OmegaM; the example's 1.5 OmegaM a agrees at a = 1) and the
  k_lowpass / k_highpass meaning. Python wrapper: no linking with (possibly another) libpython, bounds check, no
  double free.
- Tests: `tests/test_grids.cpp`, `test_particles.cpp`, `test_lpt.cpp` (+ `test_lpt_odr.cpp`), `test_nbody.cpp`
  (+ `test_nbody_odr.cpp`), and five bad-input runs; each fails, crashes, hangs or does not compile with the old code.
- Regression: identical except a 1-ulp difference in one float of a z = 0 snapshot (two_species_mass_ini, which
  computes interlaced spectra at its earlier outputs: the exact restore of the positions) and the FoF halos at round-off level.
- Measured (not changed): the first derivatives of the LPT potentials use +k_Nyquist on the Nyquist planes, which in
  x and y gives a grid-scale checkerboard in the 2LPT displacement (8.7% rms of Psi_2 on 64^3; z is not affected).
  Setting the Nyquist derivative to zero changes P(k) of a 96^3 run (384 Mpc/h, COLA, z = 49 -> 0) by < 2e-6 for
  k < kNy/2 and < 6e-5 up to 1.5 kNy (particle Nyquist frequency), and the initial P(k) by < 1e-6.

### LuaFileParser, FoF, Interpolation, Units fixes
- `LuaFileParser` (reads COLASolver's parameter files): every optional parameter that was not in the file left a value
  on the Lua stack, which was never checked or emptied: after about 50 such parameters memory was overwritten. A
  COLASolver parameter file with only the required parameters aborted with "realloc(): invalid next size" (and
  hung); the regression files set nearly everything. Values of the wrong type were silently ignored (`fof = 1` gave
  the default `false`, a required one was reported as not found), `2.5` read as an integer gave 0, a string in an
  array of numbers was read as 0 and a non-string in an array of strings was a null pointer. Now a value of the wrong
  type is always an error saying what was expected, the stack is left as it was, `open` closes the previous file and
  everything is inline (13 multiple definitions with two translation units). `tests/test_lua.cpp` (+ four bad-input
  runs; built with USE_LUA=true, the default in tests/Makefile).
- `FriendsOfFriends`: a user halo class (`FoFHaloClass`, the documented way to bin other quantities) did not compile
  (the groups were always `FoFHalo`). The mean particle separation was N^(-1/3) also in 2D (2D linking distance 0.0093
  instead of 0.002 for 100 x 100 particles). The grid of cells used to find neighbors was sized only from the linking
  length (up to 1024^3 cells, 24 bytes each: 6.3 GB for 256^3 particles on one task); it now has at most about one
  cell per particle (the groups do not depend on it; the order in which particles are added changes the halo
  positions in the last digit). Positions at exactly 1.0 (from wrapping -1e-17) are clamped to the grid, the globals
  in the header are inline, the cell storage is a local vector (was a global raw pointer, leaked on exceptions), group
  ID offsets are 64 bit, and the sort of the particles (in place) is documented. Tests in `tests/test_fof.cpp`.
- Particle-grid interpolation:
  - The vector interpolation (forces) with NGP gave weight 0 to the particle's cell when the particle was in the
    right half of the cell in any dimension: 87.5% of the particles got zero force with
    `force_interpolation_method = NGP` (also in the original code). Now weight 1, as in the scalar version.
  - Density assignment: a particle in the local domain within round-off of the slab boundary could get the cell of
    the neighbor task (x = 63/90 has int(90 x) = 62 while the task starts at 63, e.g. a lattice with 90 particles on 10
    tasks): NGP lost the particle (a whole lattice plane), higher orders wrote outside the grid. It now uses the
    nearest cell in the domain (as the interpolation already did).
  - Fewer slices on a task than the kernel needs as extra slices (e.g. Nmesh 8 on 8 tasks with TSC) silently lost
    mass (sum(delta) = -10 for TSC) and gave wrong interpolation: now an error.
  - An unknown method name (e.g. "cic") did nothing: now an error. With `-DCELLCENTERSHIFTED` TSC and PQS used an
    uninitialized start cell (segfault). Sheet interpolation: the MPI counts were in bytes as int (overflow above 54M
    particles per task); now elements of a contiguous MPI type.
  - Documented that the two-grid interlacing (used for the P(k) output) uses exp(i k.s) also on the Nyquist planes
    (not the shift of a real grid, cos(k s), but only |delta(k)|^2 is used; changing it would change the last P(k)
    bins by ~3%), and that threads give bit-identical results only with at least 4(2 ORDER + 2) slices per task
    (else atomic adds).
  - `tests/test_interpolation.cpp` (+ two bad-input runs; NGP: 87.6% wrong and a lost plane with the old code).
- `ConstantsAndUnits`: could not be copied (a declared move assignment deleted the copy constructor), `info()` did not
  compile with MPI without Global.h, and the members were documented as the size of the unit in SI (they are one SI
  unit in your units). The constants are unchanged. Tests in `tests/test_utils.cpp`.
- Regression: identical except the FoF halos (positions and velocities in the last digit, mass 3e-16) from the
  smaller FoF cell grid.

### Utilities: FileUtils, RandomGenerator, FoFBinning, MemoryLogging, Timings, ParameterMap, Matplotlibcpp
- `FileUtils::read_regular_ascii` (used by COLASolver for the input P(k) / transfer file): a comment line or a token
  like `nan` after the first data line made it loop forever (adding the same row until memory ran out), a first line
  with more columns than `ncols` wrote out of bounds and a later line with another number of columns silently shifted
  the data. Both readers now read line by line: blank lines, lines starting with #, ! or / and everything after a #
  are skipped, nan / inf / denormals are read, and a wrong number of columns or a token that is not a number gives an
  error with the line number. `loadtxt` returned an empty row for a blank line (callers then read out of bounds) and
  threw "stod" for values below 2.2e-308. `read_file_and_extract_two_columns` was declared without the filename (could
  not be called). `read_regular_ascii_subsampled` always kept the first line.
- `RandomGenerator`: `set_normal_sigma` did nothing for the GSL generator (the argument shadowed the member: rms 1
  instead of 10), and assigning a GSL generator to another (`b = a`) made them share the state (copies and `clone`
  were fine). Documented that `std::normal_distribution` (mt19937 + normal numbers) differs between standard
  libraries, and that seeds 0 and 1 are the same for GSL's ranlxd1. `GaussianRandomField::
  generate_white_noise_field_real` printed every value of the first slice (debug output).
- `FoFHalo` (FoFBinning.h): `get_velocity_dispersion()` did not compile (returned an array as a double), and the
  velocity dispersion was NaN when <v^2> - <v>^2 rounded below zero (all members with the same velocity: 981 of 3000
  components in a test); now clamped at 0.
- `MemoryLog` (COLASolver builds with it): the singleton was created without synchronisation and `add_label` searched
  the allocation map before taking the lock (data races with allocations from OpenMP threads). The limit of 100000
  allocations counted all allocations ever made, so long runs stopped logging; it now counts the allocations alive
  at the same time (the memory-vs-time history is capped separately). When the log stops, `print` still shows the
  resident set size. Getters for the memory in use, the peak, the number of allocations, labels.
- `Timings`: a second `EndTiming` without a new `StartTiming` added the time again; it now adds nothing and returns 0.
  `Timings` is copyable (the mutex made every class holding it non-copyable) and has `GetTotalTime`.
- `ParameterMap::get(name, fiducial)` returned the fiducial value when the parameter existed with another type (an
  int 5 read as double gave the fiducial value); it is now an error with readable type names. Missing includes.
- `Matplotlibcpp.h`: without numpy (`-DWITHOUT_NUMPY`, as in the Plotting example) the first call to `plot`, `xlim`
  etc. crashed (segfault: Python was called before the interpreter was started); all functions now start it first.
  `Py_SetProgramName` (deprecated from Python 3.11) is only called for older versions, and `register` is no longer
  defined away for code that includes the header.
- `tests/test_utils.cpp` (21 checks; the old code hangs in the first one).
- Regression: identical except the FoF halo positions and velocities in fof_two_species_hdf5 (1 ulp) and the SO
  velocity dispersion of halos with a single particle in R_200m (0 vs 1e-6 km/s): floating-point contraction (FMA)
  differences from the changed code layout; with -ffp-contract=off the outputs are identical.

### FFTLog fixes
- The output grid was one log-step off: the transform b[n] was labelled with r[n] = kcrc e^{-L} / k[0] ... instead
  of kcrc e^{-L + L/N} / k[0] ..., so xi(r) was evaluated at the wrong r (and normalised with the wrong (2 pi r)^-1.5).
  For P(k) = exp(-k^2) with N = 1024 over k = 1e-4 - 1e4 the error was 2.7% (ell = 0, 0.05 < r < 10); for an LCDM
  P(k) with N = 4096 xi(r = 100 Mpc/h) was 1.6% too high and the BAO peak 0.45% too small in r. Now 3e-9.
- The bias q != 0 gave wrong results (the phase of the coefficients used arg Gamma(x_+) - arg Gamma(x_-) instead of
  the sum). It now works, and `ComputeXiLM` takes the bias as a new last argument (default 0, as before): with
  q = -1 xi_2 and xi_4 are accurate to 1e-14 also at small r (with q = 0 they ring there).
- log Gamma of the coefficients was computed as log(Gamma(z)), which under/overflows for |Im z| >~ 470 (many points
  over few decades, e.g. N = 8192 over 8 decades): now the log of the Lanczos formula (and a stable reflection).
  The public `DiscreteHankelTransform` (with precomputed coefficients) was declared with a different signature than
  it was defined with and could not be linked.
- `tests/test_fftlog.cpp` (xi_ell for ell = 0, 2, 4 of exp(-k^2) against the analytic result, N = 8192, the round
  trip and precomputed coefficients; 5 checks failed before).

### Emulator (EuclidEmulator2) fixes
- A missing data file gave a segfault (`open` returns -1, `!fp` was tested; the size and `mmap` were not checked),
  more than 101 redshifts overflowed a buffer, copies of the emulator double-freed the splines and the
  accelerators, the memory mapped file and the GSL objects of `Cosmology` leaked, and the header could not be
  included in two translation units (34 multiple definitions). Now errors with a message, `EuclidEmulator` is not
  copyable (COLASolver holds it in a shared pointer), `Cosmology` copies its GSL objects, everything is freed, and
  the globals/functions are inline. The boost is unchanged (to the last digit). Outside the k-range of the emulator
  (0.0087 - 9.4 h/Mpc) a spline of the boost is constant: documented.
- COLASolver passed A_s at its own pivot (`cosmology_kpivot_mpc`) to EuclidEmulator2, which uses 0.05/Mpc: for
  kpivot = 0.002 and ns = 0.96 the non-linear boost (the P_NL column of the P(k) output) was 3-7% off at k = 0.3-3
  h/Mpc. It is now converted (A_s (0.05/kpivot)^(ns-1)); no change for the default pivot 0.05.
- `tests/test_emulator.cpp` (reference boosts, errors, copies; + test_emulator_odr.cpp).

### Spline, ODESolver, Math: numerical core fixes
- `MATH::find_root_bisection(Spline, y_value, xrange)`: a range given as (high, low) became (low, low) and always
  threw "same sign" (y = x^2 = 4 on (5,0)); a root exactly at an end-point of the spline range (e.g. `y_value =
  y(xmax)`) threw instead of returning the end-point. Both fixed; results for the normal case are unchanged.
- `MATH::find_root_bisection(function, xrange, epsilon)`: looped forever when epsilon times the range was below the
  floating point spacing at the root (epsilon = 1e-17 on [1,2], or [1e10, 1e10+1] with epsilon = 1e-7). It now stops
  when the interval cannot be split further (and after 10000 iterations). A NaN at an end-point passed the bracket
  check and gave a wrong root (3.0 instead of 1.25 for sqrt(x-1) - 0.5 on (0,3)); it now throws. The tolerance
  semantics (relative to the range) and the treatment of f = 0 (on the side of xlow, which SphericalCollapse relies
  on) are unchanged and documented, so HaloModel, SphericalCollapse and RecombinationHistory give identical results.
- `MATH::j_ell_array`: j_ell for all ell >= 1 was normalized with j_0 = sin(x)/x, which loses all precision at the
  zeros of j_0: at x = 2 pi j_4 was 5e-13 instead of 0.186, at x = 10 pi j_28 was 70 times too small. It now
  normalizes with j_1 when |j_0| < 0.01 |j_1|. The downward recursion started at lmax when 1.2x (1.6x, 5x) < lmax,
  i.e. assumed j_(lmax+1) = 0: j_10(6.862) with lmax = 10 was 12% off, j_100(84) with lmax = 100 29% off, j_5(1.19)
  with lmax = 5 1% off. It now starts at least at max(lmax, x) + 4 x^(1/3) + 20 (also in
  `Hyperspherical_j_ell_array` for K <= 0). Accuracy vs scipy is now < 1e-12 relative to the envelope for lmax = 5 to
  3000 (was up to 5e-3). The PowerSpectrum Bessel splines (keta_max = 8000, 16 samples per oscillation, ell_max =
  4000) change by at most 5e-11 of the envelope (98.7% of the values bit-identical); the EinsteinBoltzmannSolver
  example output (background, recombination, perturbations, transfer, P(k), C_ell) is byte-identical.
- `MATH::j_ell`: returned 0 for x > 14000 for all ell (|j_ell| ~ 1/x there, libstdc++ `std::sph_bessel` throws for
  such arguments); it now uses the recursion (j_10(20000) = -2.921094e-5 as scipy). Same for the GSL version (x >
  9000, ell < 500).
- `MATH::linspace`: num = 1 returned {xmax} (numpy: {xmin}), num = 0 wrote out of bounds (crash); now {xmin} and {}.
- `MATH::Airy_Ai`: outside the spline range [-50, 5] the leading order asymptotic formulas were used: 0.9% too large
  just above z = 5 (a 0.9% jump at z = 5), 3e-4 below z = -50. It now uses `gsl_sf_airy_Ai` there (in [-1e6, 100],
  the asymptotic formulas outside). Values inside [-50, 5] are unchanged. `HyperSphericalBesselWKB` changes only
  where it uses these arguments, and at the turning point (chi nu = sqrt(ell(ell+1))) it returned NaN (0 within
  ~1e-12 of it, 1% off within 1e-10): w is now kept 1e-6 away from 1 (changes < 5e-5 relative within 1e-6 of the
  turning point, where the WKB approximation is good to ~3e-4 anyway).
- `SPLINE::Spline2D::eval_deriv(x, y, 2, 1)` called a null function pointer (segfault) and invalid combinations like
  (4,-1) silently returned f_x; only (0,0), (1,0), (0,1), (2,0), (1,1), (0,2) are accepted now.
- Splines: too few points (nx = 1 read x[1] out of bounds, nx < 3 for cubic / < 4 for bicubic aborted in GSL) and
  non-monotone 2D axes (GSL abort) now give an error via `throw_error` with the spline name (the "not monotone"
  message printed the previous name). 2D splines with decreasing x and/or y arrays are now reversed like in 1D.
  Copies (copy constructor and assignment) keep the out-of-bounds warning setting. The natural boundary conditions
  (f'' = 0 at the ends: for sin on [0,10] with 101 points f' is 2e-2 off at the ends vs 8e-6 inside) and the
  clamping of x out of range also for the derivatives (deriv_x(x > xmax) = deriv_x(xmax), relied on near the ends by
  e.g. HaloModel `powerlaw_extend_logY_of_logx_spline`) are unchanged and documented.
- Splines with OpenMP: in an inactive (one-thread) parallel region nested in an active one (a library `omp parallel
  for` called from a user's parallel loop) all threads got thread number 0 and shared one GSL accelerator (data race).
  The accelerator is now picked with the thread number of the active level. Results are bit-identical.
- `ODESolver`: implicit steppers (rk1imp, rk2imp, rk4imp, bsimp, msbdf) used without a Jacobian with the
  `std::function` interface got a dummy Jacobian that never set dfdy, dfdt (uninitialized memory, valgrind); the
  function pointer interface would call a null pointer. Both now give an error. The GSL driver is freed if the ODE
  function throws (leaked before). Documented that `get_data()` is data[ix][icomponent], that the derivatives are
  computed from the ODE function, and that rkf45/rk8pd are much more efficient than the fiducial rk2 (y'' = -y on
  [0,1000]: 350000 vs 15000 function calls); the fiducial stepper is unchanged.
- Tests (`tests/test_numcore.cpp`, 26 checks with MPI / 31 without, < 1 s): the cases above against scipy/analytic
  values, plus four bad-input modes that must stop with a clear message. With the old code: 9 FAIL, then a segfault
  in `linspace(.., 0)`; the bad-input modes gave two GSL aborts, a segfault and one silent run.
- Regression: no change in test_core, test_halomodel, test_sphericalcollapse, test_survey, test_fnl and
  test_reconstruction (identical output with 1 and 2 tasks); test_pofk and test_paircount differ only in round-off
  digits (1e-16, 1e-14) that also change between runs of the old code (thread reduction order).

### RamsesUtils fixes
- `read_ramses` with `keep_only_particles_in_domain = false` returned an empty vector (the particles were written
  beyond the size of the vector, which was only reserved). `read_ramses_single` allocated the whole file and filled
  only the particles in the local domain: with MPI the rest were zero particles (id 0 at the origin). A CPU file
  without particles crashed the reader (division by zero) and a particle at exactly x = 1 was dropped on all tasks.
- The boxsize and velocities assumed Mpc = 3.08e24 cm: for newer RAMSES versions (3.0857e24, e.g. TestData/
  ExampleRamsesSnapshot) they were 0.18% too large (boxsize 1001.84 instead of 1000 Mpc/h). Both are now computed
  from unit_l, unit_t and aexp, which is right for either constant.
- The `header_XXXXX.txt` file is optional: without it the format is taken from `part_file_descriptor.txt` (newer
  RAMSES), otherwise the default/set format is used (the module's example could not read the bundled snapshot).
  `write_icdeltab` is inline (the header could not be included in two translation units); `get_npart` returns size_t.
- `tests/test_ramses.cpp` (synthetic snapshots written by the test: both Mpc constants, header file or
  part_file_descriptor.txt, an empty CPU file, a particle at x = 1, 1-4 tasks). The old code crashed on the empty
  CPU file.

### CAMBUtils fixes
- The total-matter transfer function was the matter-weighted sum with a constant OmegaMNu, wrong while the neutrinos
  are not fully non-relativistic: P_total / P_cb was 0.2% off at z = 51 and 1.9% at z = 200 (0.4 eV) compared with
  CAMB. It now uses the total column of the tables (now 6e-6). P_cb and P_nu are unchanged to the last digit (the
  total cancels there). In COLASolver this changes only the linear total-matter P(k) column and the "total"
  species transfer function of the outputs, for runs with massive neutrinos.
- Above the largest k of the tables T(k) was constant, so P(k) grew as k^ns (P(5 kmax)/P(kmax) = 4.7); it is now a
  power law with the slope at kmax. Growth rates requested outside the redshift range of the tables were
  extrapolated with the 4-point Lagrange polynomial (f_cb = 1.07 at z = 332 for tables up to z = 200); now the value
  at the end of the table (with a warning). `get_zmin_splines` returned the largest redshift. An infofile not
  ordered in redshift aborted in GSL; the files are now sorted (with a message). The header could not be included
  in two translation units (33 multiple definitions): everything is inline now.
- The massive neutrino growth rate from the 60-redshift tables (input/camb_data_*_zmax200) is 8-66% off at z >= 150
  and k >= 0.05 h/Mpc (T_nu oscillates in time faster than the table spacing resolves; fine for z <= 49): documented,
  with a warning above z = 50 (it is used for the initial velocities of neutrino particles, where T_nu/T_cb is small).
- `scripts/make_camb_transfer_tables.py` wrote the redshifts to the infofile with 3 decimals: the growth rates at
  z = 0.15-1 were 0.3-0.6% off (the 4-point Lagrange derivative used slightly wrong redshifts). Now 10 significant
  digits (the existing tables in input/ are not regenerated: they are regression inputs).
- `tests/test_camb.cpp` (P_cb and P_total/P_cb vs CAMB at z = 0, 51, 200, k > kmax, z outside the tables, an
  unordered infofile; 4 checks failed before and the unordered infofile aborted).
- Regression: the total-matter P(k) of the neutrino cases changes by 1e-6 - 1e-5 at z <= 4 and 1e-3 at z = 20, and the
  `D1_Tk` columns of the gravitymodel output at k = 10 h/Mpc for nbody_gauge (tables up to k = 2.1 h/Mpc) by 2.5e-4;
  everything else (particles, cb/cdm/baryon P(k), snapshots) is bit-identical. The SO velocity dispersion of FoF
  halos with a single particle inside R_200m (exactly 0, the round-off of v^2 - v^2) changes from 0 to 1e-6 km/s
  with the new build (no other halo property changes).

### GadgetUtils fixes
- Reading a file with several particle types into particles with `set_family` while keeping only the particles in
  the local domain (MPI) set the type with the indices of the whole file: writes past the end of the vector and wrong
  types (2000 of 5000 particles with 2 tasks, 3991 with 4). The type is now set when the particle is added.
- `write_gadget_single` (binary and HDF5) divided the mass of every type by the number of type 1 particles: with
  types 0/1/3 of 1000/3000/1000 particles the MassTable of types 0 and 3 was 3x too small (69384 and 34692 instead
  of 208152 and 104076 x 1e10 Msun/h). Now the number of particles of the type. In the binary writer particles with
  `get_family` and the default OmegaFamilyOverOmegaM got NumPart_Total = 0 and MassTable = 0 (the totals are now
  summed over the tasks as in the HDF5 writer: with families the call is collective). Particles with a family
  outside 0-5 made the writer abort on an assert (or write garbage with NDEBUG); they are now skipped.
- IDs were written as 32 bit int: an ID of 3000000000 was read back as -1294967296. The writers now use 8 byte IDs
  if some ID does not fit in an int or there are more than 2^31 particles (no MPI calls; 4 bytes otherwise, as
  before). The reader takes the ID size (4 or 8), and float or double for POS/VEL/MASS, from the block sizes, so
  files with 64 bit IDs can be read.
- The reader guessed the bytes per particle from the file size including the header: files with 288 or fewer
  particles were rejected and a file with no particles crashed (division by zero). The block sizes are now checked
  against the header and files with no particles are skipped.
- New in the reader: format 2 (SNAP) files (labelled blocks, unknown blocks are skipped) and the MASS block (types
  with MassTable = 0; stored with `set_mass` in 1e10 Msun/h, only for these particles). Files written by
  `write_gadget_species` with per-particle masses (COLASolver mass-encoded baryon mode) could not be read back.
- The endianness was only detected once: a reader used for a big-endian and then a little-endian file aborted. The
  HDF5 reader kept the number of files of the first snapshot it read (a 2-file snapshot after a 1-file one: 300 of
  600 particles, no error). `BoxSize` with 3 elements (SWIFT) is accepted by the HDF5 reader.
- Blocks larger than 2^31 - 1 bytes (about 179M particles per file) now give a clear error instead of a wrong block
  size. `GADGET_ONLY_DM` applies to the reader and the writer (`GADGET_ONLY_READ_DM`, used by the writer before,
  is the same). `write_section` takes the size as `size_t`.
- Tests: `tests/test_gadget.cpp` (all the cases above, binary and HDF5, 1-4 tasks; on the old code every part except the plain dark matter round trip fails
  or aborts). The `MassTable` check of `GadgetUtils/example/TestHDF5.cpp` expected the old (wrong) ratio.
- Output: COLASolver snapshots (binary and HDF5, one or several species, with and without masses) are bit-identical.
  Changed: the MassTable of types other than 1 and NumPart_Total for particles with `get_family`
  (`write_gadget_single`), and files with IDs >= 2^31 (8 byte IDs instead of truncated ones).

### Global: FFTW threads, sub-communicators and smaller fixes
- FFTW was initialized before `init_fml` had counted the OpenMP threads, so with `USE_FFTW_THREADS` (the default for
  COLASolver) FFTW made all its plans with 1 thread while the startup info said thread support was enabled. FML is now
  initialized first (and `init_fftw` uses the OpenMP thread count itself). 256^3 r2c + c2r 1.7x faster on 2 cores;
  COLASolver force calculation ~20% faster on 2 cores (64^3 particles, 128^3 force grid), more with more cores.
  Results unchanged.
- `init_fml` reduced the CPU-affinity check over `MPI_COMM_WORLD` instead of `FML::communicator`, so running on a
  sub-communicator (as documented in Global.h) hung.
- `assert_mpi` can be used outside namespace FML (`assert_mpi_impl` was not found).
- `SystemMemory.h` functions are inline (including the header in two files failed to link).
- `create_folder`: all tasks get the result and throw together (task 0 threw while the others waited in a barrier).
- `GatherFromTasks` (and the fallback of Min/Max/SumOverTasks) static_asserts that the type is trivially copyable (it
  sends the bytes). The `MultigridSolver` generic example's `MyType` had a user-written copy constructor and did
  not compile with this check: it is now defaulted (the grids are sent between tasks as bytes).

### COLASolver: linear growth with massive neutrinos
- The scale-dependent LPT growth factors (used by scale-dependent COLA and for the `Pcb_linear` column of the P(k)
  output) evolved the neutrinos with a fluid approximation with a free-streaming scale: for 0.4 eV the growth of
  delta_cb from z = 49 to 0 was 2% too large at k = 0.01-0.1 h/Mpc (4% in P(k)) compared with CAMB. They now use the
  neutrino transfer functions directly in the source (fnu T_nu(k,a) / T_cb(k,a)) and the CAMB growth rate at the
  start of the integration; the growth agrees with CAMB to 1e-4. (A Newtonian integration with the CAMB background,
  initial conditions and neutrino source reproduces CAMB to 1e-4, so linear neutrinos in the force are exact.)
- The initial 1LPT velocities used the growth rate at k = 0 for all k (0.998 at z = 49 for 0.4 eV, where neutrinos
  cluster) instead of f(k, zini) (0.976 for k above the free-streaming scale): +1.7% in P_cb(z = 0) on linear scales
  for runs without scale-dependent COLA. With scale-dependent growth (massive neutrinos with transfer functions, or
  modified gravity) the velocities now use f(k, zini); with scale-independent COLA the particles get the residual
  (f(k) - f(0)) Psi relative to the COLA frame.
- 64^3 particles in 256 Mpc/h, 0.4 eV linear neutrinos at linear amplitude, growth z = 49 -> 0 vs CAMB at k = 0.03
  h/Mpc: scale-dependent COLA +4.0% -> -0.1%, PM (Quinn) +1.5% -> -0.2%, scale-independent COLA +2.2% -> +0.9% with
  10 + 10 steps (0.0% with 100 + 100 steps). (Round 35 reported -2.5% / -1.9% / -0.1%: that comparison used the
  `Pcb_linear` column, which had the error above.) All methods still fall below linear theory at k > 0.1 h/Mpc (-3%
  at 0.125, -20% at 0.37), unchanged with a 2x finer force grid: particle discreteness of the 64^3 lattice.
- Regression: the neutrino cases change by -1% (PM, particle neutrinos), -3.3% to -0.7% (two species,
  scale-dependent COLA, k = 0.03-0.1) and +0.1% (scale-dependent COLA, linear neutrinos) in P(k), and the
  `D1mnu` columns of the gravitymodel output (now T_nu(k,a) / T_cb(k,zini)); f(R) and mu(a,k) cases change by < 1e-5.

### MultigridSolver: DGP error handling, symmetron tests, examples
- `DGPSolverCosmology`: a negative discriminant threw an exception inside the OpenMP loop (the program terminated
  without unwinding). It is now set to zero while iterating and the converged solution is checked: the run stops with
  a message if it is negative anywhere. For the normal branch the discriminant is > 1/9 for any rc, a and field when
  delta >= -1, so this only happens for a bad density field.
- The mean-residual option only uses the arithmetic every solver type supports (the generic example with a
  user-defined type did not compile).
- Tests (`tests/test_multigrid.cpp`): symmetron (zero field before symmetry breaking, linear theory for a small cosine
  perturbation to 5e-7 of the amplitude, screening in a halo with the field below the vacuum value) and DGP with a
  clustered field. Regression case `symmetron_exact_multigrid`. In COLA (64^3 in 200 Mpc/h, a_ssb = 0.5, L = 4
  Mpc/h) the exact symmetron P(k) agrees with the approximate screening method on large scales (+4.2% over GR at
  k = 0.07 h/Mpc) and is more screened on small scales (1.31 vs 1.40 times GR at k = 1 h/Mpc).
- All examples build and run (the `test` target in the examples Makefile referred to a file that does not exist and
  is removed).
- COLASolver symmetron: `GeffOverG` was NaN at k = 0 when a = assb exactly (0 / 0: the background field and the mass
  both vanish), which made the run fail with NaN positions when a time step landed on assb (with the exact solver or
  the screening method). It is now 1 when the background field is zero.
### HaloModel fixes
- The NFW Fourier transform was integrated with equal weights across the jump of the profile at Rvir (first order,
  0.4-2% errors that did not decrease with the accuracy setting) and tabulated on 75 x 75 nodes over 16 decades in R
  and k (up to 3.5% in P(k) at k > 10 h/Mpc); the one/two-halo integrals used 200 points in nu (1% at k = 20-100).
  Now the analytic transform for the (default) NFW profile (`use_analytic_nfw_fourier`, `NFWHaloDensityProfile`),
  the trapezoidal rule up to Rvir for other profiles, 400 x 400 nodes and 600 points in nu. HMCode P(k) vs CAMB
  (HMcode 2016) for z = 0-2: max error 0.11% for k <= 100 h/Mpc (was 1.7-2.9% at k > 10); vs the example's HMCode
  output: 0.34% (was 1.6%). Without HMCode P(k) changes by up to -3.8% at k = 10-100 (z = 1), now converged to 0.1%.
- M(R) used the physical mean density with a comoving R: halo masses were (1+z)^3 too large at z > 0 (n(M) wrong by
  factors 7 to 7500 at z = 1, also the R, Rvir and nu columns of output_nofM and the power-law c(M)); P(k) unchanged.
- cofM_multiplier was applied again on every compute_at_redshift call (cmin x1.5 per call). The values used are now
  cmin_current and cofM_0_current.
- Robustness: compute_at_redshift aborted at high z (the R where nu = 1 for neff out of range), z beyond the spherical
  collapse splines (z > 10) silently used z = 10 (now an error; `zmax_spherical_collapse`), output_pofk beyond
  [kmin_pofk, kmax_pofk] gave a wrong P(k) (now an error), read_pofk_file aborted in GSL on P(k) = 0 (now a clear
  error) and estimated the end slopes outside the data range, a HaloModel could not be copied (the timer), and the
  n(M) output header said dlogn/dlogM for dn/dlnM.
- `tests/test_halomodel.cpp` (9 checks failed before and 2 did not compile).

### SphericalCollapse fixes
- DeltaVir in curved models: the virial energy counted curvature as dark energy (OmegaDE = 1 - OmegaM(z)), -4.2%
  (z = 0) and -2.8% (z = 1) for OmegaM = 0.3, OmegaK = 0.7. The force of the smooth components is now taken from the
  background acceleration (2(1 + dlogE/dloga) + OmegaM(z) = -sum OmegaDE (1 + 3w)), which also handles several dark
  energy components and radiation in E(x).
- The initial conditions of the non-linear equation were the linear growing mode only: deltac was biased by ~0.8
  delta_ini (+2.1% at z = 10 when starting at a = 1e-3, the default of the free functions, and 2.08 at z = 100). Now
  the second-order growing mode (delta + 17/21 delta^2); the default start of the free functions is now a = 1e-5
  (as the classes). EdS deltac = 1.686470 and DeltaVir = 18 pi^2 for any collapse redshift.
- Tolerances: the absolute ODE tolerance (1e-6) was large compared with delta_ini ~ 1e-5 (delta_ini ~1% too high)
  and the bisection tolerance of delta_ini (1e-8) biased deltac by ~2e-4 and DeltaVir by ~4e-4 (with noise in
  deltac(z)). Now 1e-12 and 1e-13. LCDM deltac and DeltaVir agree with an independent integration to ~1e-6.
- Robustness: the search for the virialization time could loop forever, a failed bracket for delta_ini (no collapse
  in time) returned garbage silently, the linear solution was corrupted after the collapse (-16%), mu <= 0 was
  checked after the computation and exceptions inside the OpenMP loop aborted the program. Copies of the default
  LCDM SphericalCollapseModel referred to the original object (OmegaM of the original, dangling after it is gone).
  compute_sphericalcollapse_splines and SphericalCollapse::run_at_all_redshifts take an optional zmax (default 10).
- `tests/test_sphericalcollapse.cpp` (EdS, LCDM, open, w0wa + mu against analytic/independent results; 12 checks
  failed before and the error checks aborted the program).

### MultigridSolver: f(R) in terms of sqrt(|f_R|) (the new default)
- `FofrSolverCosmology::set_method("sqrt")` (the default) solves for u = sqrt(|f_R|) (Bose, Hellwing & Li 2017). The
  equation in a cell is solved exactly in the Gauss-Seidel sweeps: for n = 1 it is a cubic with exactly one positive
  root, otherwise it is monotone in u (safeguarded Newton, ~2-3 iterations), so f_R stays negative on every level.
  `"log"` is the original ln|f_R| with Newton steps. On a clustered 64^3 field, of 48 cases (|f_R0| = 1e-4 - 1e-6,
  n = 0.5 - 4, a = 0.1 - 1) sqrt converged in all and log gave NaN in 29 (and did not converge in 200 V-cycles in one).
  In COLA (64^3 particles, 128^3 force grid) log fails at the third force calculation for |f_R0| = 1e-6. Where both
  converge they agree to 0.1-0.5% in the fifth force (different discretizations of the kinetic term) and 0.3% in P(k);
  for n = 1 the cost is the same, otherwise ~1.2-1.5 times that of log.
- The log method computes its kinetic term directly (it built two `std::function`s per cell evaluation).
- A non-finite solution now stops the run with a message (it went on with NaN forces); the min/max of f_R printed are
  over all tasks.
- `MultiGridSolver::set_custom_update`: a pointwise solve of the equation in a cell to replace the Newton update.
- COLASolver: `gravity_model_fofr_multigrid_method` (`sqrt` or `log`). The regression case `fofr_exact_multigrid`
  changes by < 1e-3 in P(k).
- Based on a contributed patch (sqrt method, cubic solver and update hook).

### MultigridSolver: fixes and faster convergence
- Prolongation: the N-linear interpolation of the coarse-grid correction summed only one of the neighbors (`iAdd =`
  instead of `+=`) and used vertex-centered weights on the cell-centered grids. It is now cell-centered N-linear
  interpolation (weights 3/4, 1/4 per direction) with the neighbors communicated across tasks (the residual grid,
  used for the correction, now has one extra slice on each side). Poisson: the residual is reduced by 0.14 per V-cycle
  with 2+2 sweeps (was 0.33); f(R): 0.12 (was 0.15) and 0.03 with 10 sweeps (was 0.04).
- The residual was computed after every sweep on the main grid (and twice after the last one) and after each
  prolongation even when not verbose; it is now only computed when needed (verbose output, the last sweep). A V-cycle
  takes ~55-60% of the time it did, and fewer V-cycles are needed.
- `get_Gradient(level, index, order)` and `get_Gradient2`: with MPI the x-derivative used the cell x-1 for all points
  of the stencil (zero derivative); the order-2 first derivative had the wrong sign of its last weight.
- New `set_cube_ordering(true)`: the Gauss-Seidel sweeps color a cell by the parity of each coordinate (2^NDIM colors)
  so no cell in the 3^NDIM cube around a cell is updated at the same time. Needed for equations with mixed
  derivatives: with the chess-board ordering the result depended on the number of threads and tasks.
- New `set_subtract_mean_residual(true)` for equations where L(f + c) = L(f): solves L(f) = const (the constant is the
  mean of L on each level). The discretized DGP equation has no exact periodic solution (the non-linear term does
  not have exactly zero mean), so its residual stalled at ~1e-2 - 1e-6 and the exact DGP solver in COLASolver never
  reached the tolerance (1000 V-cycles per force calculation, ~12 minutes for a 64^3 grid; the force was accurate to
  ~3e-4). `DGPSolverCosmology` uses both options and now converges in ~5 V-cycles; the P(k) agrees with the approximate
  screening method to 0.3%.
- The coarsest level is swept until its residual is reduced by 10 (with MPI it has one slice per task, so with 16
  tasks the convergence factor was 0.78 per V-cycle; now 0.14 for any number of tasks).
- `MPIMultiGrid::restrict_down` is OpenMP parallel; the level check for a single task was the MPI one.
- `FofrSolverCosmology`, `DGPSolverCosmology`, `SymmetronSolverCosmology`: the density multigrid was constructed with
  the arguments shifted (`nleft` as `periodic`); same result for the values used.
- `tests/test_multigrid.cpp` (run by `make test`, 1/2/4 tasks): derivatives, Poisson convergence, DGP-type equation.
  Regression cases `fofr_exact_multigrid` and `dgp_exact_multigrid`.

### ComputePowerSpectra: one-loop hybrid bias spectra with the LPT kernels of modified gravity
- `HybridBiasOneLoopMG.h`: `oneloop_hybrid_bias_spectra_mg` gives the one-loop LPT prediction of all 15 hybrid bias
  spectra with the full scale- and time-dependent kernels (as in Aviles & Cervantes-Cota 2017; Brando, Li & Koyama
  2026) of a general mu(k,a) model (`mgmodel_mu`), Hu-Sawicki f(R) (`mgmodel_fofr`) and normal-branch DGP
  (`mgmodel_dgp`), with or without screening, or LCDM (`mgmodel_gr`), for several output times at once. The kernels
  are derived directly from the Eulerian quasi-static equations through T Psi(q) = int_k (ik/k^2) Sigma(k)
  e^(ik.(q + Psi(q))) (set partitions of the legs), which gives the frame-lagging terms and also the transverse part
  of the second order displacement that a scale-dependent force generates (it enters the third order kernel and the
  one-loop correlators). The growth ODEs are solved for every node of the loop integrals (no interpolation of the
  kernels). `mg_linear_growth` gives D(k,a).
- Tests: with EdS kernels all 15 spectra agree with `oneloop_hybrid_bias_spectra` to 1e-4; the second and third
  order kernels agree with the Eulerian SPT kernels of the same equations (mapped to LPT) to 1e-5 for f(R) with and
  without screening, DGP and a mu(k,a) model; LCDM kernels give the expected +0.9% (2nd order) and +1.9% (3rd order)
  corrections to EdS; the second order loop functions agree with mgpt to 0.1% (f(R), unscreened DGP).
  `tests/test_hybridbias.cpp` (run by `make test`) checks the EdS limit and the third order kernels against stored
  Eulerian values.
- `oneloop_hybrid_bias_spectra` (EdS): the loop spectra are no longer interpolated across the cut (a node on each side
  of it), which changes the nabla^2 delta spectra near the cut by up to 1.5e-3 (now converged to 1e-4), the
  refinement of the R-type integrals towards p = k now goes towards p = k (it went the other way), and R1, R2 at r = 1
  are no longer NaN. The other spectra change by less than 1e-4.
- COLASolver: `hybridbias_oneloop_kernels` (`EdS`, the default, or `model`: the kernels of the gravity model; f(R)
  and DGP use their screening setting, the other models G_eff(k,a) without screening, GR the LCDM kernels).
- Regression cases `scaledep_cola_fine_force_grid` (scale-dependent COLA with an offset lattice: in GR identical P(k)
  to `fine_force_grid`) and `hybridbias_zeldovich`.
### Reconstruction, Hessian and smoothing fixes
- `RSDReconstructionFourierMethod` removed the wrong RSD shift: (Psi.r)r/(1+beta) instead of beta (Psi.r)r, and
  each iteration subtracted another shift from the already shifted positions, so more iterations made it worse
  (Zeldovich test with beta = 0.5: removed / put in = 1.6 after 1 iteration, 3.1 after 3, 4.3 after 8). It now uses
  the iterative scheme of Burden et al. (2015): the shift of iteration n is beta (Psi_n(s).r)r with Psi_n from the
  density of the positions of iteration n - 1 and always applied to the observed positions s (removed / put in =
  0.96 after 3 iterations, rms residual 27% of the RSD shift; stays within 0.8-1.1 with more iterations). The
  particle count is no longer stale after particles move between tasks. Survey data (`survey_data = true`) was not
  implemented (the line of sight ignored the observer) and now aborts with a message.
- Hessian: `SymmetricTensorEigensystem` shared one set of GSL workspaces between the OpenMP threads (wrong
  eigenvalues/eigenvectors with more than one thread); `ComputeHessianWithFT` allocated N(N-1) grids (out of bounds
  in 2D, N(N+1)/2 now), and the mixed derivatives of the Nyquist modes are set to zero. The eigenvector layout is
  documented (component i of eigenvector k is `eigenvectors[i * N + k]`).
- Smoothing: the 2D tophat filter was 2(1 - cos kR)/(kR)^2 instead of 2 J1(kR)/kR (Bessel J1 from Abramowitz &
  Stegun, error < 1e-7, as `std::cyl_bessel_j` is missing in libc++). `compute_grid_PDF` added to old values when the
  output vector was reused, left out the cell(s) with the largest value, divided by zero for a constant grid and could
  index past the per-thread arrays.
- `tests/test_reconstruction.cpp` checks these against analytic results (10 checks failed before and the 2D Hessian
  crashed). COLASolver output is unchanged (regression: 1168 files identical).

### ComputePowerSpectra fixes
- Shot noise for particles with masses or delta-f weights: P(k), the multipoles and the mono-/bispectrum subtracted
  1/N, now sum m^2/(sum m)^2 (sum w^2/N^2 for delta-f weights) and for the bispectrum S2 (P1 + P2 + P3) + S3 with
  S3 = sum m^3/(sum m)^3 (new helper `particle_shotnoise`). Unchanged for equal-mass particles. Masses uniform in
  [0.2, 3]: 1/N left +20% of the shot noise in P(k); delta-f weights uniform in [-1, 1]: -200%.
- Bispectrum: the bins with fewer than (2pi)^3 ~ 248 triangles were set to zero (the threshold of 1 triangle was
  applied to the count times the measure 1/(2pi)^3). The bin counts now match a brute-force count of the triangles
  (also 14 small bins of the test). COLASolver bispectrum output changes for those bins (they had B = 0).
- NGP with interlacing on one MPI task lost the particles in the last half cell (the shifted particles were put in
  an extra slice that is only folded back with several tasks): mean density contrast -0.06 in the test.
- Multipoles from a Fourier grid: without OpenMP the mode counts were multiplied by the number of MPI tasks (summed
  over the tasks twice).
- The P(k) bin index truncated towards 0, so k up to a full bin below the first bin was put in the first bin; now -1.
- PolyspectrumBinning: the binning type passed to the constructor was not stored (always linear in the member),
  `reset()` did not clear `bincount_is_set` (a later estimate used the zeroed N123), at least 2 bins are required,
  and the reduced spectrum of an empty bin is 0 (was NaN).
- `compute_LPT_growth_factors_*` in DisplacementFields.h are inline (ComputePowerSpectrum.h could not be included in
  two translation units), the declaration and definition of the direct summation agree (`const T *`),
  `FML::power` returns 0 for a negative exponent instead of recursing forever, and `FFTWGrid<1>` (which crashed in
  the constructor) is a compile-time error.
- `tests/test_pofk.cpp` checks all of these against brute force (10 checks failed before). COLASolver output is
  unchanged (regression: 1168 files identical).

### Survey: GalaxiesToBox fixes
- `GalaxiesRandomsToBox` with `shiftPositions` added the minimum instead of subtracting it: for a survey not in the
  first octant the points ended up outside [0,1). `GalaxiesToBox` shifted (and scaled) the observer once per galaxy
  (wrong observer for more than one galaxy). The largest redshift (for the r(z) table) was found with a data race over
  the threads (a galaxy beyond the table could get a wrong distance), and the box extent and z range were per MPI task
  (different boxes on different tasks); both are now reduced over the threads and tasks. Scaling without shifting and
  a zero-extent box are now caught by an assert. `tests/test_survey.cpp` checks |x - observer| * boxsize = r(z)
  against independent values, all points in [0,1) and the same box on all tasks (5 checks failed before).

### Particles with default member initializers
- `MPIParticles::create_particle_grid` and `RamsesReader::read_ramses` took the dimension from `GetNDIM(T())` in a
  constant expression, which does not compile for a particle class with a default member initializer (e.g.
  `double mass{1.0};` next to an uninitialized `pos[3]`). They now use a local object (as PairCounting,
  ParticlesInBoxes and KDTree); no `constexpr ... GetNDIM(T())` is left in the library. `tests/test_core.cpp` checks
  `MPIParticles` with such a particle.

### PairCounting: new counting engine
- The box and survey correlation functions use a new engine (`PAIRCOUNTS::detail`): both catalogues on one grid
  (cells of ~rmax/2, at least ~2 particles per cell), positions/weights sorted by cell in flat arrays, loops over pairs
  of cells (neighbour offsets pruned by the cell-cell distance, the periodic shift per cell pair instead of per pair,
  every auto pair once), the binning compiled in (no `std::function` per pair), cells distributed over the MPI tasks
  by estimated cost (instead of slabs) and over the threads. The survey functions put every catalogue on the grid once
  (instead of once per pair type) and take the estimator as a new last argument (default "LZ"; "LS" is an alias).
  `GeneralPairCounter` (with `ParticlesInBoxes`) is unchanged.
- The counts are identical to the fixed old code (all bins, auto/cross/(r,mu)/weights; the example gives the same
  output). Speed with 2 threads, 3D: 1e6 points rmax 0.03 9.0 -> 1.9 s, rmax 0.01 1.4 -> 0.38 s; 2e5 points rmax 0.1
  6.5 -> 2.2 s; (r, mu) with 20 mu bins 3.8x faster; survey with 1e5 data and 2e6 randoms 17.9 -> 6.1 s.

### PairCounting: fixes
- Cross pairs of catalogues of very different size (e.g. data x many more randoms) missed pairs: the search in the
  finer grid started from the cell at the corner of the cell of the coarser grid. 200 x 200000 points with rmax 0.02:
  635 of 1380 pairs; 4000 data x 50 times more randoms with rmax 0.1: -1.4% in the last r bin (the opposite order
  was right). Now the search starts from the cell of the particle. Without a periodic box the search was also capped
  at half the grid (pairs with r > ~0.5 missed).
- The correlation function from the box functions used the 3D shell volume in 1D and 2D (xi of random points 4776 in
  1D and 74 in 2D) and a uniform-in-mu shell fraction in 2D; now the NDIM-dimensional volume and the right fraction.
- Auto pairs: the sign of mu depended on the order the cells are visited (N(mu > 0) - N(mu < 0) = -13% of the
  pairs). Every auto pair is now counted half at mu and half at -mu (folded |mu| counts unchanged).
- Out-of-bounds writes: a pair at r (mu) just below rmax (mumax) could get the bin index nbins (clamped now), and
  `FromAngularCorrelationToMultipoles` with one multipole. mu = 1 is included in the last bin when mumax = 1 (1D).
- The header can be included in several translation units (inline functions and variables); particles with default
  member initializers compile (also in ParticlesInBoxes and KDTree: the dimension is no longer taken from `T()` at
  compile time); the survey D1R2 counts use the type of the second randoms.
- New `tests/test_paircount.cpp` (brute force; 1/2/4 MPI tasks).

### KDTree: new implementation
- A flat kd-tree (coordinates in one array reordered by node, leaves of 8 points, split at the median of the widest
  dimension, bounding boxes; periodic searches prune with the minimum-image distance to the node boxes, so no
  periodic images are needed) behind the same interface. New: `knearest_indices` (k nearest, with squared
  distances), `neighborhood_indices_and_distances`, `size()`; all queries are const (thread safe). The internal
  node classes (`KDNode`, `KDNodePtr`, `comparer`, `sort_on_idx`) are gone.
- 3D, uniform points, against the fixed old tree (below): memory 51 instead of ~140 bytes per point; radius queries
  with ~30 neighbours 4-10 us instead of 30-58 us, with ~3000 neighbours 0.06-0.17 ms instead of 1.6-3.3 ms;
  building 1e6 / 4e6 points 0.55-0.65 / 3.0-3.7 s instead of 0.9-1.0 / 7-10 s; nearest neighbour the same
  (2-7 us). `DensityProfileBinner` does one MPI reduction instead of one per profile.
- `tests/test_kdtree.cpp` also checks the k nearest neighbours and the tree from particles.

### KDTree: fixes
- The header defined non-inline functions, so it could not be included in two translation units (28 multiple
  definitions at link time). All are now inline.
- Periodic nearest neighbour: every query searched all 2^ndim periodic images from a poor starting bound, which made
  it 50-500 times slower than without a box (0.36 / 2.0 ms per query for 1e5 / 1e6 points). Now the point itself is
  searched first and only the images that can hold a nearer point, with the best distance as bound: 3 / 5 us.
- Periodic radius queries with r > boxsize/2 silently used r = boxsize/2 (1014 of 1926 points for r = 0.7). Now all
  3^ndim images are searched and every point within the minimum-image distance is returned once. The query point is
  wrapped into the box, `neighborhood()` is periodic like `neighborhood_indices/points()`, and `periodic_wrap` can no
  longer return boxsize for tiny negative x.
- `DensityProfileBinner`: the bin index is clamped (r just below rmax could round to nbins).
- New `tests/test_kdtree.cpp` (brute force: 2D/3D, with and without a box, the edge cases above, the profile binner,
  1/2/4 MPI tasks).

### Fixed: scale-dependent COLA with an offset particle lattice
- With `ic_lattice_offset` (the fiducial half force cell when `force_nmesh > particle_Npart_1D`, introduced earlier in
  this cleanup) scale-dependent COLA interpolated its LPT potentials at the offset Lagrangian positions with CIC,
  which smooths the displacements of the COLA frame: P(k) at z = 0 too low already in linear theory, by 1.4% /
  5% / 18% / 33% at k = 0.1 / 0.2 / 0.4 / 0.6 h/Mpc (64^3, 256 Mpc/h, 2x grid; relative to scale-independent COLA
  and Quinn without COLA, which agree to 0.1%), and +8% in the baryon-CDM relative mode with linear neutrinos. Now
  the potentials are interpolated at q - offset (the grid nodes): scale-dependent COLA agrees with scale-independent
  COLA to < 0.01% in GR and with 200 Quinn steps to 0.02% for f(R) and mu(a,k) at normal amplitude. Runs with
  `force_nmesh = particle_Npart_1D` (no offset) are unchanged; no regression case had the offset with
  scale-dependent COLA (new case `mu_bz_scaledep_cola`, and `tests/check_mu_gravity.py` catches it).

### Gravity model `mu`: phenomenological mu(a,k)
- `gravity_model = "mu"` with `gravity_model_mu_parametrization` = `DE` (mu = 1 + mu0 Omega_DE(a)/Omega_DE),
  `BZ` (Bertschinger & Zukin mu(a,k)) or `table` (mu(a) or mu(a,k) from a file, e.g. from hi_class; example
  `input/mu_table_BZ_example.txt`). No screening. Growth factors with mu(a,k) (scale-dependent growth for a
  k-dependent mu).
- Validation (`tests/check_mu_gravity.py`, linear amplitude): P_mu/P_GR = (D_mu/D_GR)^2 from an independent growth
  solution to 0.05% for k <= 0.1 h/Mpc and 0.2-1.2% up to k = 0.6 h/Mpc (PM force resolution), with and without
  scale-dependent COLA; growth factors to 3e-5; tables = parametrisations to 0.001%. Regression cases `mu_de_cola`,
  `mu_bz_scaledep_cola`, `mu_table`; all other files unchanged bit for bit.

### Big Bang starts: the early-time force (resolved open issue)
- The difference between BullFrog runs from z = 1e7 and from 2LPT at z = 19 (+0.4% at k < 0.1, +3% at k = 0.5 h/Mpc
  with the interlaced TSC force on a 1x grid) comes from the interlaced force while the particles are close to the
  lattice: modes with k > ~k_Ny/8 grow too fast at z > ~19. With the NUFFT force the two starts agree (0.02% at
  k = 0.2, 0.3% at k = 0.4 h/Mpc), and with `force_early_method = nufft` for z > 10 the Big Bang start gives the
  result of the 2LPT start with the same force, at almost no extra cost. README table; the code now warns when
  starting at z > 100 without an early force. No change of defaults or results.

### Baryons: mass-encoded baryon-CDM relative mode
- `particle_baryon_relative_mode` (default `displacement`, unchanged): with `mass` both species follow the total
  CDM+baryon flow and the relative density is carried by the particle masses m_i = 1 + eps_i(q), eps_i =
  delta_cb(zini) (T_i - T_cb)(z=0) / T_cb(zini) (compensated, Hahn, Rampf & Uhlemann 2021); `mass_ini` uses the
  relative density at zini and keeps the relative velocity. A particle type with a mass is used only in these modes.
  The density assignment, the per-species P(k), FoF and SO are mass weighted; GADGET binary files get a MASS block and
  HDF5 files `PartTypeN/Masses` (MassTable 0 for those types). Library: optional mass contrast in
  `NBodyInitialConditions` / `generate_species_from_delta_cb`, `GadgetSpecies::get_mass`.
- Validation (64^3 + 64^3, 256 Mpc/h, z_ini = 49, z = 0): P(delta_c - delta_b) / linear = 1.03 / 1.04 / 0.98 at
  k = 0.031 / 0.055 / 0.10 h/Mpc with `mass` (G = 0.98 / 0.98 / 0.86 relative to its own linear run) vs 0.49 / 0.52 /
  0.49 with `displacement` and 0.87 / 0.92 / 0.86 with `mass_ini`; independent of the force grid (4x: unchanged, where
  `displacement` and `mass_ini` break down); P_cb unchanged (0.02%). `mass` is exact at z = 0 in linear theory and
  overestimates the relative mode by 1.5% / 4% / 9% at z = 1 / 3 / 10.
- Warning for `displacement` / `mass_ini` with `force_nmesh > 2 particle_Npart_1D`. New regression cases
  `two_species_mass_cola_fof_hdf5` and `two_species_mass_ini`; all other files unchanged bit for bit.

### Lightcone: potential, Doppler and gravitational redshift
- `plc_relativistic_effects` (default false): during the steps that record the lightcone the potential Phi/c^2 =
  -1.5 Omega_M (H0/c)^2 delta / (a k^2) is computed from the density used for the force (one extra FFT), interpolated
  to the particles and stored with each lightcone particle (+4 bytes per stored particle). HDF5 lightcone files get
  `Potential`, `RadialVelocity`, `CosmologicalRedshift` and `ObservedRedshift` (1 + z_obs = (1 + z)(1 + v_r/c -
  Phi/c^2)), ascii files the same as columns; with onion maps also Healpix maps of Phi/c^2 sampled at the shells'
  mid-radius (`OnionMap_phi_cb_imap<N>` + C_ell). Library-side: `OnionSlice::pixel_direction`, `set_pixel`,
  `sum_field_over_tasks`.
- Validation (512 Mpc/h, 128^3, full sky to z = 0.15): stored Phi vs an independent Poisson solve of the z = 0
  snapshot: correlation 1.0000, slope 1.008 for the last step and 1.011-1.071 for the shells, as expected from the
  decay of D/a (1.012-1.062); maps idem. Phi/c^2 rms 2.3e-5, z_obs - z rms 1.2e-3 (Doppler; gravitational 2.6e-5).
- New regression case `hdf5_lightcone_relativistic`; all other files unchanged bit for bit.

### Neutrinos: energy density in the Poisson equation
- `force_neutrino_energy_density` (default false): the massive neutrinos source the Poisson equation with their
  energy density. Linear neutrinos (`force_linear_massive_neutrinos`): f_nu <E/m>(a) delta_nu (delta_nu from the
  transfer functions is already the energy-density contrast); 0.1 eV: P_cb at z = 0 +0.022% at k = 0.01 h/Mpc, the
  linear-theory estimate. Neutrino particles: each weighted by E/m = sqrt(1 + u^2) (u = q/(a m c)), normalised by the mean <E/m>(a) of the
  unperturbed Fermi-Dirac distribution (checked against scipy to 1e-15). The source is (1 - f_nu) delta_cb +
  f_nu <E/m>(a) delta_nu, and the neutrino P(k) (every step and at the outputs, with its shot noise) is that of
  the energy-density contrast, as in CAMB/CLASS; the total P(k) at the outputs is the energy-density contrast of all
  matter. Only the energy density enters (the Poisson constraint; as in Elbers et al. 2021). Implemented with
  scoped weights w E / (m <E/m>) that are restored exactly afterwards.
- <E/m> - 1 for one 0.033 eV neutrino (sum 0.1 eV): 0.33 at z = 50, 0.067 at z = 20, 0.019 at z = 10. Effect on
  P_cb at z = 0 (1024 Mpc/h, 0.1 eV, from z = 50): +0.033% at k = 0.01 h/Mpc, +0.01% at 0.02 (linear-theory
  estimate +0.022%); on P_nu a few % at z >= 20. Comparing P_nu with CAMB at z >~ 20 is limited by the delta-f noise
  (and the white shot-noise model, also for the near-lattice CDM) in both cases.
- New regression case `neutrino_particles_energy_density`; all other files unchanged bit for bit. (The option was
  briefly called `particle_neutrino_energy_density` before it also covered the linear neutrinos.)

### Threaded density assignment without atomics, spatial sorting of particles
- `particles_to_grid` with more than one OpenMP thread: the local x-range is split into chunks of at least
  2 ORDER + 2 slices, the particles of the even chunks are added in parallel, then those of the odd chunks (no two
  threads write the same cell, no atomic adds). Deterministic: the same result for any number of threads > 1, equal
  to the one-thread result up to round-off (test in `tests/test_grid_tools.cpp`). Falls back to atomic adds for slabs
  thinner than 4 chunks. One thread: a plain loop (it was an OpenMP region with one thread). Assignment of 128^3
  particles to a 256^3 grid (this machine, 2 threads vs 1): TSC 1.5x (lattice order) / 2.1x (shuffled); with atomics
  2 threads were slower than 1. Default results unchanged except one float32 velocity in one regression file that
  changed by 1 ulp: the compiler fuses the multiply-adds of the new loop differently (with -ffp-contract=off the
  old and new code give identical results).
- `FML::PARTICLE::sort_particles_by_position` / `MPIParticles::sort_by_position(nblocks)`: stable counting sort of the
  particles by block (x-major), in place (4 bytes per particle). COLASolver `particle_sort_every_nsteps` (default 0 =
  never): sorts all species every n steps with blocks of 4^3 force cells. 128^3 COLA, 20 steps, sort every 5 steps:
  kick (force interpolation) -31 to -37%, total -4 to -6% (the FFTs dominate); P(k) identical to the printed digits.

### Performance (results unchanged bit for bit)
- COLASolver: the EuclidEmulator2 boost (written with the P(k) every step, on by default) built the emulator from
  scratch for every call, i.e. at every step (reading its data file and setting up 15 2D splines, ~0.2 s, a third of
  the run time of a 64^3 COLA run). It is now built once per cosmology (`src/EE2Boost.h`).
- `FML::INTERPOLATION::WindowFunctionTable`: the Fourier window of the density assignment from a table of the 1D
  factors (identical values, no sines and no std::function per mode); used in `bin_up_deconvolved_power_spectrum`,
  `deconvolve_window_function_fourier` and the force.
- `particles_to_grid` and `interpolate_grid_vector_to_particle_positions`: the kernel weights and cell indices are
  computed once per dimension (ORDER*N kernel evaluations per particle instead of ORDER^N*N), multiplied in the
  same order as before.
- 3D fast paths without decoding every Fourier index (no integer divisions per mode) in `bin_up_power_spectrum`,
  `bin_up_deconvolved_power_spectrum` and `compute_force_from_density_fourier` (which also computed the wavevector
  twice per mode).
- Run time, 1 thread: 64^3 particles / 128^3 force grid, 20 COLA steps: 12.9 s -> 6.8 s; 128^3 / 256^3: 96.9 s ->
  66.7 s (the FFTs are now ~60%). All 955 regression files are bit for bit identical.
- New timers `DensityAssignment+FFT` and `PofkEveryStep` in the summary at the end of a run.
- Startup warning when the OpenMP threads of a task have fewer cores to run on than threads (CPU affinity, Linux).
  With OpenMPI's default binding for 1-2 tasks all threads of a task share one core: 2 threads ran 9% slower than 1
  in the 128^3 test, and 5% faster with `--bind-to none` (README).

### Test of local primordial non-gaussianity
- `tests/test_fnl.cpp` (run by `make test`, 1/2/4 tasks): generates Phi = phi + fNL (phi^2 - <phi^2>) with
  `generate_nonlocal_gaussian_random_field_fourier` and recovers fNL = 0, +100, -100 from the reduced bispectrum
  Q = B / (P1P2 + P2P3 + P3P1) = 2 fNL, plus the same-seed difference (Q(fNL) - Q(0)) / 2 to 3%. The expectation is
  the exact binned prediction 2 fNL sum_tri (P1P2 + cyc) / N123 / (Pbar1 Pbar2 + cyc), computed in the test: for
  P ~ k^-3 binning alone raises the estimator by 3% (8 bins on 64^3) to 1.3% (16 bins), so compare to the binned
  prediction rather than to 2 fNL when measuring fNL at the percent level.

### Spherical overdensity masses
- `FML::FOF::SphericalOverdensity` (`FriendsOfFriends/SphericalOverdensity.h`): SO properties around given centers
  (shrinking sphere center, radius and mass for any number of overdensities, velocity and dispersion), using all
  particles within a search radius (copied from the neighbor tasks), independent of the number of tasks; warns about
  spheres that do not close within the search radius. `tests/test_so.cpp` (isothermal spheres, 1/2/4 tasks).
- COLASolver: `fof_so_definitions` (e.g. `{"200m", "200c", "vir"}`): SO masses around the FoF halos in the halo
  catalogue (text and HDF5, with truncation and overlap flags) and a mass function per definition with the Tinker
  et al. 2008 fit for the same Delta. Checked against an independent calculation (identical radii and particle
  counts). README: SO masses with PM forces need R_Delta of several force cells (numbers).
- `ParameterMap::get` for string lists (was declared but not instantiated).
- Regression: new case `fof_so`; `fof_two_species_hdf5` now also has SO masses.

### ComputePowerSpectra: hybrid bias spectra
- `HybridBiasSpectra.h` (namespace `FML::CORRELATIONFUNCTIONS::HYBRIDBIAS`): the Lagrangian bias basis spectra of
  Modi, Chen & White 2020 and Kokron et al. 2021. The operators 1, delta_L, delta_L^2 - <delta_L^2>, s^2 - <s^2> and
  nabla^2 delta_L are formed from the linear field on a grid of the size of the particle lattice (exact at the
  lattice points), each particle gets the values at its lattice point (from its ID, or a user function; fetched
  from the task that owns it with MPI) and the weighted particles give the advected fields. Returns the 15 cross
  spectra P_ab(k) (and the Poisson shot noise of each), the tracer spectrum sum_ab b_a b_b P_ab for given biases and
  the cross spectra of a tracer field with the advected operators. The steps (Lagrangian fields, values at the
  particles, advected fields, spectra) are also available separately. Optional growth factor D(k,z)/D(k,zini) and
  smoothing of the linear field.
- Tests: s^2 = (2/3) delta^2 and nabla^2 delta = -k^2 delta exactly for a plane wave, without displacements the
  advected spectra equal those of the Lagrangian fields exactly, and the result is identical on 1, 2 and 4 tasks.
  Example in `ComputePowerSpectra/example/HybridBiasExample.cpp`.
- `bin_up_cross_power_spectrum` was declared with const grids but defined with non-const ones (a call with const
  grids did not link).

### ComputePowerSpectra: Zel'dovich prediction of the hybrid bias spectra
- `HybridBiasZeldovich.h`: `zeldovich_hybrid_bias_spectra` gives the Zel'dovich (resummed 1LPT) prediction of all 15
  basis spectra (including the nabla^2 delta ones) for a linear P(k), with separate filters for the operators and the
  displacement. The angular structure of the correlators comes from projecting the products of the kernels onto
  spherical harmonics (no hand-written tensor algebra), the part linear in the correlators is transformed
  analytically and the rest is integrated over q and mu.
- Tests: without displacements the delta^2/s^2 spectra agree with direct k-space convolutions to 1e-5; the 10 spectra
  without nabla^2 agree with ZeNBu (Chen et al.) to 2e-4; spectra measured from particles moved with the Zel'dovich
  approximation (6 realizations, 128^3 in 500 Mpc/h) agree to ~1-2% (with the cut at half the lattice Nyquist
  frequency up to 0.5 h/Mpc; with the cut at the Nyquist frequency the lattice sampling affects the operators with
  power near the cut for k > ~0.4 k_Ny).
- `HybridBiasOptions::kcut`: a spherical cut of the linear field (isotropic operators, as assumed by the theory).
  `modes_in_bins`: the Fourier modes in each bin, to average a prediction over the modes of the low-k bins.
- The operator enum is now in `HybridBiasOperators.h` (shared by both headers).

### ComputePowerSpectra: one-loop LPT prediction of the hybrid bias spectra
- `HybridBiasOneLoop.h`: `oneloop_hybrid_bias_spectra` gives the one-loop CLEFT prediction (Vlah, Castorina & White
  2016; the formulation of velocileptors) of all 15 spectra. The nabla^2 delta spectra (not in velocileptors) are
  derived the same way: nabla^2 delta_L = -k^2 delta_L is a linear operator, so its one-loop terms are those of
  delta_L with the weight -k^2 on the leg of the operator (U3, A10 = <delta_1 Delta_i Delta_j> and U11, with R_n
  weighted on the external or internal leg and Q5 on a loop leg); P_d2n and P_s2n are complete at Zel'dovich order.
  No counterterms or stochastic terms (add them when fitting). The loop spectra Q_n(k) and
  R_n(k) are computed in k-space with an exact treatment of a sharp cutoff of P(k) (same filter for the operators and
  the displacement).
- Tests: agrees with velocileptors' CLEFT (same P(k) with its Gaussian cutoff) to 2.5e-4 for the 10 spectra without
  nabla^2; converged in qmax and dq to 5e-4. The nabla^2 terms reduce to velocileptors' for a weight 1 (to 1e-6), and
  the loop corrections to P_1n, P_dn, P_nn agree with the difference between particles moved with 2LPT and with the
  Zel'dovich approximation (4 realizations at small amplitude) to a few percent, as for P_1d and P_dd. In COLA at
  z = 0 they reduce the Zel'dovich deficit of P_1n, P_dn, P_nn (-12% to -18% at 0.03 < k < 0.3 h/Mpc) to +5-8%.

### ComputePowerSpectra: f(R) prediction of the hybrid bias spectra (EdS kernels)
- `HybridBiasModifiedGravity.h`: Hu-Sawicki f(R) in the simplest approximation, EdS loop kernels with the f(R) linear
  power spectrum. `fofr_linear_growth_ratio` gives D_fR(k,a)/D_GR(a) (agrees with the COLA f(R) gravity model to
  ~1e-3) and `fofr_linear_power_spectrum` turns P_GR(k,a) into P_fR(k,a) for `zeldovich_hybrid_bias_spectra` /
  `oneloop_hybrid_bias_spectra`. Missing: the scale dependence of the 2nd/3rd order growth and screening in the
  kernels (Aviles & Cervantes-Cota 2017; Brando, Li & Koyama 2026).
- Test (COLA 128^3 in 500 Mpc/h, F5 vs GR with the same IC, standard COLA): the one-loop f(R)/GR ratios follow the
  screened COLA ratios to ~1-2% for P_11, P_1d, P_dd, P_1n, P_dn, P_nn at k < 0.3 h/Mpc at z = 0 and 1 (Zel'dovich
  ratios are off by 3-6% at z = 0); the P_1s2 ratio is off by ~7% and P_d2d2, P_s2s2 drift by up to ~5% towards
  the cut.

### COLASolver: hybrid bias spectra
- `hybridbias = true` writes the hybrid bias spectra at every output (`hybridbias_zX.txt` in the snapshot folder,
  with the linear P_cb(k)). The linear field of the initial conditions is kept on a grid of the size of the particle
  lattice and scaled to the output redshift with the 1LPT growth factor of the gravity model (scale-dependent
  growth included). Options: `hybridbias_nmesh`, `_noperators`, `_density_assignment_method`, `_interlacing`,
  `_subtract_shotnoise`, `_smoothing_scale`, `_smoothing_filter`. Not with `particle_baryons` or
  `ic_random_field_type = read_particles`.
- `hybridbias_kcut_over_nyquist` (default 1: spherical cut at the lattice Nyquist frequency) and
  `hybridbias_zeldovich` (write the Zel'dovich prediction with the same P(k), cut and smoothing, averaged over the
  modes in the low-k bins; the k-values are split over the MPI tasks).
- `hybridbias_oneloop`: also write the one-loop LPT prediction (`hybridbias_oneloop_zX.txt`; the operator cut is
  used for the displacement too; not with smoothing). The predictions are computed on a table of 40 log-spaced
  k-values for the low-k bins and splined (agrees with evaluating every mode to 4e-4); ~20 s per prediction and
  output on 2 cores, independent of the number of particles. In a COLA run (64^3 in 500 Mpc/h) one loop fixes most
  of the Zel'dovich deficit in P_11, P_1delta, P_deltadelta and P_1delta2 at z = 0 (P_11: -11% to +1% at
  0.05 < k < 0.3 h/Mpc).
- Test (64^3 particles in 500 Mpc/h): P_11 agrees with P(k) of the particles to 0.1%, P_1delta = P_deltadelta =
  P_linear on large scales, identical on 1, 2 and 4 tasks; also runs with scale-dependent COLA and without COLA.

- `hybridbias` is `always_optional` (it was `optional`, which made it required with `all_parameters_must_be_in_file =
  true`, so existing parameter files without it stopped, e.g. all regression cases).

### CosmicWeb: ORIGAMI halo grouping
- `ORIGAMIHalos.h`: the halo step of ORIGAMI (Falck et al. 2012) on the Delaunay tessellation of all particles:
  halo particles (morphology 3) above `core_density_threshold` (default 200 times the mean Voronoi density) that are
  neighbors form the cores, the other halo particles join through their neighbors in rounds (each joins the halo
  of its densest neighbor that already is in one, so the result does not depend on the order or the number of
  tasks), the halo particles not connected to a core form their own groups, groups with fewer than 20 particles
  are dropped (no unbinding). Gives the halo of each particle and a catalogue (particles, core particles, mass,
  center of mass, densest particle). MPI with label exchange between the tasks.
- Checked against an independent python implementation on scipy's Delaunay (identical halos, catalogue to 5e-13)
  and identical on 1-4 tasks. Added to the CosmicWeb example (with USE_CGAL).

### ComputePowerSpectra: bispectrum fixes
- The bispectrum shot noise had the wrong sign on the 1/n^2 term (B_obs = B + (P1+P2+P3)/n + 1/n^2): for
  Poisson particles the result was 2/n^2 instead of 0. Matters for sparse tracers (nP ~ 1).
- The bin count N123 included modes with |k| = khigh but the estimator did not, which biased the bins whose upper
  edge falls on grid modes (always the last bin): for a field with delta(k) = 1 23 of 90 configurations were
  off by up to 10%, now all are 1. Both now use [klow, khigh) and skip k = 0.
- P(k) and kmean of the polyspectrum binning use the same mode weights as bin_up_power_spectrum.
- `compute_trispectrum` from particles called the bispectrum (did not compile).
- `PolyspectrumBinning(nbins, Nmesh)` had the two arguments swapped in the definition.
- `get_reduced_spectrum` read out of bounds when nbins < ORDER.

### CosmicWeb: T-web, V-web and ORIGAMI
- New module `FML/CosmicWeb` (MPI). `CosmicWeb.h`: the T-web (Hahn et al. 2007, Forero-Romero et al. 2009), the
  tidal tensor k_i k_j / k^2 delta(k) of the Gaussian smoothed density field from a grid or from particles, cells
  classified by the number of eigenvalues above lambda_threshold (void, sheet, filament, knot), with volume and mass
  fractions and optionally the eigenvalues. `VWeb` does the same for the velocity shear (e.g. from the DTFE) and
  `classify_tensor` for any symmetric tensor. Eigenvalues with Jacobi rotations (accurate to rounding also for
  degenerate ones). No GSL needed.
- `ORIGAMI.h`: ORIGAMI (Falck, Neyrinck & Szalay 2012), the morphology of each particle from the number of
  orthogonal axes of the initial lattice along which it has been crossed (x, y, z and the two diagonals in each
  coordinate plane, 4 orthogonal triplets, search a quarter of the row), linear in N^3. The lattice point comes
  from the particle ID as numbered by `create_particle_grid` (or a user function).
- Checked: T-web against analytic tidal fields (exact classification, eigenvalues to 1e-15) and a numpy
  implementation (identical classes), ORIGAMI against a brute-force python implementation (identical bitmasks and
  morphologies), both identical on 1-4 tasks. Example in `CosmicWeb/example`.

### VoidFinders: merging zones into voids (ZOBOV hierarchy, VIDE)
- `ZoneMerging.h`: `merge_zones` builds the ZOBOV void hierarchy with a union-find over the zone links in
  increasing order: when two voids join at a link the shallower one is finished (its leak is the link, its parent
  the deeper void), equivalent to jozov's growing of a void from each zone until a deeper zone is reached.
- `ZobovOptions::merging` / `VoxelOptions::merging` (and `VoxelWatershed`): `None` (every zone is a void, as in
  Revolver, the default), `Threshold` (merge through links below `link_density_threshold`, default 0.2 of the mean,
  as in VIDE) and `Full` (the full hierarchy). The catalogue has all voids of the hierarchy with `parent` (-1 for
  top-level voids) and `nzones`; `write_catalogue` writes the two as the last columns.
- Triangulation: `WatershedGeneral`/`WatershedDensity` can return the links between the basins (`WatershedLink`).
- Checked against an independent brute-force jozov implementation (members, zones, leak ratios and parents
  identical for ZOBOV and voxel zones, full and threshold), identical on 1-4 tasks; without merging the catalogues
  are unchanged. The barycenter of a merged void is only meaningful for voids smaller than half the box.

### VoidFinders: spherical underdensity void finder
- `SphericalVoidFinder.h`: spheres with integrated density contrast Delta(<R) = delta_threshold (default -0.8)
  around the low density cells of the smoothed density grid (exact particle counts, masses if the particles have
  them), optional random-walk recentering to larger spheres, then the largest non-overlapping spheres are kept
  (allowed overlap and minimum/maximum radius in units of the mean separation are options). MPI: the particles
  within the max radius of the domain are copied from the neighbors, overlaps are removed globally.
- Checked against an independent python implementation (scipy KD-tree; identical catalogue to 5e-13), planted
  empty spheres are found at R = a / (1 + Delta)^(1/3) as expected, identical on 1-4 tasks (also with recentering).
- `void_density_field` (VoxelVoidFinder.h) is the density field used for the voxel voids and the candidates.

### VoidFinders: ZOBOV and voxel void finders as in Revolver
- New module `FML/VoidFinders` (periodic boxes, MPI). The voids are the watershed zones without merging, with
  the cuts and outputs of Revolver (Nadathur et al.): center, R_eff, delta_min, delta_avg, lambda, DensRatio.
  `Void.h`: the catalogue (`Void`, `write_catalogue` in Revolver's column format, sorted by minimum density).
- `ZobovVoidFinder.h`: watershed on the Voronoi densities, center = circumcenter of the minimum and its 3 lowest
  density mutually adjacent neighbors, cuts on the minimum density (< mean) and the number of particles (>= 5).
- `VoxelVoidFinder.h`: CIC + Gaussian smoothing (grid size and smoothing scale as in Revolver, the same truncated
  kernel as scipy's gaussian_filter) and a parallel 6-neighbor watershed on the grid. `VoxelWatershed` runs the
  watershed on any density grid (e.g. the DTFE density); `void_density_field` gives the smoothed density.
- Both can find clusters (overdensities). Checked against independent python implementations of Revolver's
  algorithms (catalogues equal to 5e-12, the voxel pipeline from the particles identical) and identical on 1-4 tasks.
- Triangulation: `WatershedBasin::pos_circ` (the circumcenter above) and `quantity_leak` (ZOBOV's leak density:
  the lowest link to a neighboring basin), set by `WatershedGeneral` for group classes that have
  `set_pos_circ`/`set_leak_quantity`.

### Friends-of-friends halos
- `FriendsOfFriends` warns when groups reach the edge of the buffer copied from the neighbor tasks (they might be cut
  off and found twice); `FML::FOF::FoF_number_of_groups_reaching_buffer_edge`. With a too small buffer a halo on a
  task boundary was split in two (the example: 64 instead of 63 halos with 2 tasks), silently.
- FoF IDs in the particles (`set_fofid`) are now correct with several tasks: only for halos that are kept, and for
  particles in halos kept by the neighbor task (sent back).
- `tests/test_fof.cpp` (in `make test`, 1/2/4 tasks): groups, centers and FoF IDs compared with a serial FoF, and the
  buffer warning. The FoF example reads its test data again (header line) and uses a 10 Mpc/h buffer (it then matches
  the reference catalogue exactly with any number of tasks).
- COLASolver (`src/HaloFinding.h`): FoF with CDM and baryons as separate particles (linked together with their
  masses) and with neutrino particles (CDM+baryons only); halo masses from OmegaCB (changes the masses with massive
  neutrinos by 1 - f_nu); HDF5 halo catalogue (`fof_output_fileformat`); configurable mass-function bins
  (`fof_massfunction_nbins`, `_Mmin`, `_Mmax`); the Tinker et al. 2008 and Watson et al. 2013 mass functions in
  `massfunc_zX.txt` (two new columns). Regression case `fof_two_species_hdf5`.

### Triangulation: DTFE (Delaunay Tessellation Field Estimator) in 3D
- `FML/Triangulation/DTFE.h`: `DTFE<T>` makes the periodic MPI tessellation and computes the DTFE density at the
  particles, (D+1) m / volume of the incident tetrahedra. Fields given at the particles are interpolated linearly in
  each Delaunay tetrahedron (constant gradient per tetrahedron) to a `FFTWGrid<3>`.
- `density_to_grid` (in units of the mean density), `velocity_to_grid` (velocity, divergence, vorticity and the
  traceless shear, from `get_vel`) and `fields_to_grid` (any number of fields, optionally their gradients). The
  general `interpolate_to_grid` calls a user function with the density, values and gradients in every grid cell.
- Grid value at the grid point or averaged over the grid cell (nsub^3 samples), volume or mass weighted. Grid points
  at (ix,iy,iz)/Nmesh as in the rest of FML. Each task fills its own x-slab (Nmesh divisible by the number of tasks).
- Samples in tetrahedra that might not be correct (too small buffer) are counted, not used, and give a warning.
- Validated against analytic fields: linear fields and their gradients exact (1e-15), smooth velocity fields
  converge with particle number (gradient error ~N^-1/3 at grid points), the volume averaged density integrates to
  the total mass, identical results (1e-12) on 1-4 tasks. Example in `Triangulation/example/DTFEExample.cpp`.
- `MPIPeriodicDelaunay::cell_is_reliable` (the buffer check for one cell, used by `num_bad_cells`).

### Triangulation: bug fixes, 2D support and faster tessellation / watershed
- Watershed results no longer depend on the number of MPI tasks. Every particle is linked to its lowest
  neighbor (ties broken by position, quantity kept in double instead of float) and the labels are exchanged with
  the neighbor tasks until converged (was: at most 3 merge passes, which often did not finish). With a large enough
  buffer the groups are identical to a serial run (50k particles: 2 and 3 tasks differed in 2 and 15 groups before).
- `WatershedGeneral` copied the whole CGAL triangulation (`auto dt = ...`) and walked the basins with a recursive
  function (stack overflow for large basins); now a reference and an iterative walk. 2-6x faster.
- Insertion in random order until the triangulation is 1-sheeted, then along a space filling curve with the last
  vertex as hint; `dt.is_valid()` only with `DEBUG_TESSELATION`. Tessellation 4-5x faster (200k particles: 14.8 s ->
  3.1 s). Voronoi volumes computed from the cells around each vertex (1.6x faster, same result as CGAL to 1e-11).
- Buffer check: counts the cells around local particles that contain a guard point or whose circumsphere extends
  outside the buffer (the old check missed cases where the volumes were wrong). A warning means increase
  `buffer_fraction`; without a warning the Voronoi cells are exactly those of a full-box tessellation.
- 2D: Voronoi areas implemented and the watershed compiles and runs (the guard points wrote out of bounds in 2D).
  Neighbors are mapped to the original vertices when the triangulation is not 1-sheeted (`random_fraction = 0`),
  which gave wrong minima before; a warning is printed in that case.
- Communication: the boundary particles are selected once and reused (`communicate_boundary_values`), MPI messages
  are split so that counts never overflow `int`, the groups are merged on task 0 with one `MPI_Reduce`. Guard points
  deterministic (fixed seeds) and placed correctly for all tasks; fixed `size_t` underflow in their count.
- `WatershedBinning`: `merge` takes a const reference, `finalize` skips empty groups. Example: radius uses `1.0/3.0`.

### COLASolver: COLA with CDM and baryons as separate particles
- The species share the COLA frame of the total CDM+baryon field (LPT fields of delta_cb, also scale-dependent);
  their initial velocities are relative to it (the baryon-CDM relative velocity), evolved by the PM part. The
  CDM+baryon P(k) equals that of one species with COLA (< 0.01%, also scale-dependent COLA with linear neutrinos).
- Needs `timestep_method = Quinn` or `FastPM` with baryons: the Tassev operators get the force-free relative mode
  wrong (+30% in P of delta_c - delta_b with 20 linear steps; Quinn: exact, FastPM: -3.5%).
- Library: `NBodyInitialConditions` can store the 1LPT field of another density field (for a shared COLA frame).
- Regression cases `two_species_cola`, `two_species_scaledep_cola_nu`. README: the relative mode at normal amplitude
  is ~30% below linear on large scales in all runs (displacement representation, see README).

### COLASolver: refactoring of the particle species (no change in results)
- `src/Species.h`: one `SpeciesInfo` per particle container (name, GADGET type, mass fraction, weight in delta_cb,
  ID offset, dynamics) and `species_transfer_function`. The every-step and output P(k), linear theory, shot noise
  and GADGET output loop over the species (`NBodySimulation::for_each_species` / `for_each_cb_species`, generic
  lambdas over the different particle types).
- `src/KickDrift.h`: one kick and one drift for all species, chosen by the species dynamics (relativistic for the
  neutrinos); the place to add species-dependent dynamics.
- `src/NeutrinoParticles.h`: class owning the neutrino particles (initial conditions, delta-f weights, density).
  `src/SimulationDensity.h`: the density field as a sum of contributions (CDM+baryon particles, then the N-body
  gauge source, the neutrino particles or linear neutrinos). `InitialConditions.h`: `generate_species_from_delta_cb`
  (shared by baryons and neutrinos) and `two_species_ic_splines`. `Simulation.h` 1800 -> 1190 lines.
- One table of what the species need (`species_requirements()` in `SimulationParameters.h`) used for the validation
  and printed at the end of PARAMETERS.md.
- Library: `FML::GRID::for_each_fourier_mode`, `transform_fourier_modes`, `multiply_fourier_by_function_of_k`,
  `linear_combination_fourier` (Smoothing/SmoothingFourier.h); used in COLASolver (incl. the scale-dependent COLA
  kernels).
- All regression results unchanged bit for bit.

### COLASolver: massive neutrinos as particles (delta-f method, optional)
- `particle_neutrinos = true`: neutrino particles (`particle_neutrino_Npart_1D`, default `particle_Npart_1D`) with the
  delta-f method of Elbers et al. 2021: Fermi-Dirac thermal momenta (reproducible per particle ID), relativistic
  drift and kick, and weights w = 1 - f0(y)/f_i so that the particles only carry the perturbation. The force uses
  delta_m = (1 - f_nu) delta_cb + f_nu delta_nu. `particle_neutrino_deltaf = false` for plain particles. Quinn time
  stepping only, no COLA (README). Default off: all regression results unchanged bit for bit.
- P_nu and P_total at the outputs and every step (with the neutrino shot noise sum w^2/N^2); GADGET binary/HDF5 output
  with the neutrinos as type 3 (and `PartType3/Weights`). Can be combined with `particle_baryons`.
- Library: particles with a `get_deltaf_weight()` method are assigned with that weight and without the mean
  (`particles_to_grid`; the MPI boundary slices now take the background value into account);
  `GadgetWriter::write_gadget_species` takes a list of species with accessors (any particle types, extra HDF5
  fields).
- Checked against CAMB for 0.1 and 0.4 eV (P_nu within ~5% for k < 0.15 h/Mpc at z = 0; P_cb and P_total within
  0.3% of the run with linear neutrinos). Regression cases `neutrino_particles`, `neutrino_particles_baryons_hdf5`.
- `scripts/make_camb_transfer_tables.py` and the tables `input/camb_data_lcdm_nu0.1_zmax200`, `..._nu0.4_zmax200`
  (60 redshifts up to z = 200, 3 degenerate massive neutrinos, accurate neutrino transfer functions and CAMB
  AccuracyBoost = 3: the default CAMB accuracy gives a P_nu that is up to 16% too low below the free-streaming scale).

### Growth rates from the transfer functions
- `LinearTransferData::get_*_growth_rate` used the derivative of the spline in z, which is inaccurate near the ends of
  the table (4% at the high-z end, 2% at z = 0). Now a 4-point Lagrange derivative in log(a) through the tabulated
  redshifts: 0.01-0.1% for CDM and baryons. **Changes results** for scale-dependent growth with massive neutrinos
  (regression case `scaledep_cola_neutrinos` by up to 0.8%, D_cb(k) from z = 20 to 0 now within 0.1% of CAMB instead
  of 0.3%) and `two_species_neutrinos_hdf5` (0.5%). The N-body gauge runs are not affected (their tables extend past
  zini).

### COLASolver: CDM and baryons as separate particles (optional)
- `particle_baryons = true`: CDM and baryons in two particle containers (gravity only), IC from the CDM and baryon
  transfer functions at zini (total velocity = growing mode, relative velocity from d log(T_i/T_cb)/dlna), the
  density for the force is (OmegaCDM delta_cdm + Omegab delta_b)/OmegaCB. Default off: one species as before
  (all regression results unchanged bit for bit).
- `particle_baryon_lattice` (`same`, default, or `offset`): with the same lattice the baryon-CDM difference follows
  linear theory on all scales; offset lattices give a spurious difference for k > k_Ny/8 (README).
- P(k) of CDM, baryons and CDM+baryons at outputs and every step; GADGET binary/HDF5 output with CDM as type 1
  and baryons as type 2 (`GadgetWriter::write_gadget_species`, `GadgetHDF5Writer::write_gadget_species`).
- `NBodyInitialConditions` can take a separate 2LPT source field.
- `pofk_subtract_shotnoise` now also applies to the every-step P(k) (it had no effect there).
- Regression cases `two_species_bullfrog`, `two_species_neutrinos_hdf5`.

### COLASolver: new cosmologies (dark energy backgrounds)
- `cosmology_model = "Quintessence"`: scalar-field dark energy with exponential, inverse power law
  (Ratra-Peebles), PNGB and hilltop potentials; V0 found by shooting for the dark energy density today
  (`src/Cosmology_ScalarField.h`, `src/Cosmology_Quintessence.h`).
- `cosmology_model = "EDE"`: axion-like early dark energy parametrized by fEDE, zc, theta_ini and n (m and f by
  shooting) plus a cosmological constant (`src/Cosmology_EDE.h`).
- `cosmology_model = "Tabulated"`: the background from a file, as H(z)/H0, a CLASS background file or w(a)
  (`src/Cosmology_Tabulated.h`, example `input/class_background_w0wa.dat`).
- Checked against an independent solution (H to < 1e-4, w to < 1e-5 for a < 1); a CLASS table of w0waCDM gives
  the same simulation as `w0waCDM` (P(k) to 3e-6). Regression cases `quintessence_exponential`,
  `quintessence_pngb`, `early_dark_energy`, `tabulated_class`.

### COLASolver: growth factors in the radiation era, time steps uniform in D, outputs
- The growth equations start from the growing mode of a matter + radiation universe (D1 = 1 + 3a/(2a_eq) and the
  matching 2LPT/3LPT modes), at a < a_eq/10, instead of the Einstein-de Sitter values. Before, the tables
  contained a decaying mode when they started in the radiation era (e.g. D(z=0)/D(z=1e7) was 3x too small; the
  simulations were consistent with the table, so P(k, z = 0) only changes by < 5e-4 in the regression cases).
- `timestep_scalefactor_spacing = "growthfactor"`: steps uniform in D(a). 15-40% smaller time-stepping errors for
  BullFrog (default unchanged).
- `plc_output_hdf5file`: lightcone particles as GADGET HDF5 files. `GadgetHDF5Writer::set_periodic_wrap`.
- `pofk_every_step` (default true) to switch off the P(k) at every step; the files are now written once (they were
  rewritten at every output). These files no longer subtract shot noise by default when `pofk = false`.
- **Removed** `output_fileformat = "FML"` (raw dump of the particles; use GADGET or HDF5). The library functions
  `MPIParticles::dump_to_file/load_from_file` are kept for checkpointing.
- Regression cases `hdf5_lightcone`, `bullfrog_growthfactor_spacing`; `check_timestepping.py` also tests the
  growth factor spacing.

### COLASolver: accurate forces on a grid equal to the particle grid (experimental)
- `force_early_method` (`none`, `nufft`, `interlaced`) with `force_early_until_redshift`: use an accurate force only
  at early times, when the particles are close to the lattice and CIC is least accurate.
- `force_interlacing_order`: compute the force for several copies of the particles shifted by a fraction of a cell
  and average it at the particles (cancels the leading aliasing of the assignment and the interpolation).
- `force_deconvolve_window`: divide the force by W(k)^2. Stable together with interlacing. TSC or PCS with two
  interlaced grids and deconvolution gives close to the P(k) of a much finer grid on a 1x grid.
- `force_density_method` (`assignment`, `nufft`, `sheet`, `sheet_nufft`) and `force_interpolation_method`
  (`fiducial`, `assignment`, `nufft`): exact density and force with non-uniform FFTs, and spectral sheet
  interpolation. `force_nufft_epsilon`, `force_sheet_refinement`.
- A warning when these options are used with a force grid finer than the particle grid (they amplify the
  discreteness of the particles there).
- Starting from (almost) the Big Bang with BullFrog: `ic_LPT_order = 1` and e.g. `ic_initial_redshift = 1e7`
  (the growth factor tables now start before the initial redshift).
- New particle type `ParticleBasicQ` (stores the Lagrangian position, needed for sheet interpolation).
- README section with accuracy and cost tables. Regression cases `nufft_force`, `sheet_nufft_force`,
  `interlaced_force`, `bullfrog_bigbang`, `early_force_switch`.

### COLASolver: force grid finer than the particle grid
- The continuous gradient kernel gives large spurious forces from the particle lattice when
  `force_nmesh > particle_Npart_1D`. The fiducial gradient kernel is now `discrete_4pt` for force grids up to 3x
  the particle grid and `discrete_2pt` for finer grids (continuous for grid = particle grid).
- `ic_lattice_offset` (`fiducial`, `none`, `half_force_cell`): by default the particle lattice is offset by half a
  force-grid cell when the force grid is finer (particles on the grid nodes make CIC respond to the size of the
  displacement). `tests/check_force_grid.py`, regression case `fine_force_grid`.
- **Changes results** for runs with `force_nmesh > particle_Npart_1D` (P(k) is much more accurate). Use
  `ic_lattice_offset = "none"` and `force_gradient_kernel = "discrete_2pt"` (or `"continuous"`) for the old
  behaviour.

### COLASolver: new features
- Time-stepping methods `FastPM` and `BullFrog` (Rampf, List & Hahn 2024) in `TimeStepping.h`;
  `tests/check_timestepping.py`.
- GADGET HDF5 snapshots: read and write (`USE_HDF5`, `output_fileformat = "HDF5"`, HDF5 initial conditions are
  detected automatically), `GadgetUtils/GadgetUtilsHDF5.h`, `./nbody --features`.
- N-body gauge (radiation, massive neutrinos and GR on large scales): `force_nbody_gauge`,
  `scripts/make_nbody_gauge_transfer.py` (CLASS via classy), `src/NBodyGauge.h`, scale-dependent initial
  velocities; `tests/check_nbody_gauge.py`.
- Parameter schema (`src/ParameterSchema.h`): one table of all parameters with defaults, validation, warnings for
  unknown keys and `./nbody --parameters PARAMETERS.md` to write the reference.
- Model registry (`src/Models.h`) and smaller particle types chosen automatically (`src/Particles.h`).

### COLASolver: refactoring and tests
- `Simulation.h` split into `SimulationParameters.h`, `TimeStepping.h`, `InitialPowerSpectrum.h`,
  `InitialConditions.h`, `ExternalIC.h`; COLA state in `COLA.h`.
- Regression suite (`tests/regression`: `run.sh`, `cases.py`, `compare.py`).
- MG-PICOLA accuracy tests revived (`tests/run_accuracy_tests.sh`), `tests/check_nongaussian.py`.

### Library
- `NUFFT/NUFFT.h`: non-uniform FFTs (type 1 and 2, MPI and OpenMP), density and force helpers.
- `Interpolation/SheetInterpolation.h`: spectral sheet interpolation of the displacement field.
- `GRID::shift_grid_fourier`, `shift_grid_real`, `PARTICLE::shift_particles`,
  `INTERPOLATION::generate_interlacing_shifts` and `particles_to_fourier_grid_interlaced` (interlacing of any order).
- `tests/test_grid_tools.cpp`.
- Faster particle assignment with one thread (no atomic adds).

### Build system
- One shared `Makefile.config` included by all Makefiles, machine settings in `Makefile.local` (not tracked).
- Top-level `make examples | examples-extra | python | test | clean`; `tests/test_core.cpp`.
- `.gitignore`, `.clang-format`, typo fixes (the FFTWGrid methods `create_wisdow`, `load_wisdow`, `save_wisdow` are renamed `create_wisdom`, `load_wisdom`, `save_wisdom`).

### Fixed
- Non-gaussian initial conditions gave NaN.
- `FFTWGrid::reallocate`; integer overflow in `get_index_real/fourier` for large grids.
- Out-of-bounds write in `MPIParticles::create`; check for unwrapped particles and bounds in the task search;
  communication of more than 2 GB of particles.
- Lambda in `FUNS` (Global.h); per-thread spline accelerators.
- Uninitialized GADGET header padding; EuclidEmulator2 boost above z = 10.
- Reductions with `MPI_Allreduce`, FFTW plan cache, `MPI_Alltoall` counts, ODESolver memory leak, no global
  `using namespace` in the multigrid solver headers.
