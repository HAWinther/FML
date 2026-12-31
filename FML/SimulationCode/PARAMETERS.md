# SimulationCode parameters

Generated with `./nbody --parameters PARAMETERS.md` from `src/ParameterSchema.h`.

Parameters marked *optional* take the default value if they are not in the parameterfile, unless `all_parameters_must_be_in_file = true`. A parameter is only used if the condition in the *Used when* column holds.

## General

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `all_parameters_must_be_in_file` | bool | `false` | always | If true every parameter that is used must be in the parameterfile (no default values are used) |

## Simulation

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `simulation_boxsize` | double | *required* | always | Boxsize of the simulation (Mpc/h) |
| `simulation_name` | string | *required* | always | Label used in the output filenames |
| `simulation_use_cola` | bool | `false` | always | Use the COLA method |
| `simulation_use_scaledependent_cola` | bool | `true` | always | If the growth is scale-dependent (massive neutrinos, k-dependent gravity models): use scale-dependent COLA. If false we use the k = 0 limit of the growth factors when doing COLA. With scale-independent growth (or without COLA) it is set to false (standard COLA gives the same result at a much lower cost) |
| `simulation_enforce_LPT_trajectories` | bool | `false` | simulation_use_cola = true | Do not compute the PM force, just let particles follow the LPT trajectories |
| `simulation_cola_LPT_order` | int | `2` | simulation_use_cola = true | The LPT order of COLA (1 or 2). Has to be <= ic_LPT_order. If < 1 COLA is turned off |
| `simulation_fftw_planner` | string | `"estimate"` | always | How FFTW makes its plans. estimate: no measuring (fast to start, slower transforms). measure, patient, exhaustive: time candidate algorithms the first time each grid size is transformed (faster transforms, often 1.5-2x for large grids, but planning can take seconds to minutes). The plans made are written to fftw_wisdom_[simulation_name].txt in the output folder (not for estimate): give that file as simulation_fftw_wisdom_file to skip the planning in later runs. Options: `estimate`, `measure`, `patient`, `exhaustive` |
| `simulation_fftw_wisdom_file` | string | `""` | always | FFTW wisdom (plans) to read at the start, e.g. the fftw_wisdom_[simulation_name].txt written by an earlier run ("": none). Plans in it are used for the transforms they match (same FFTW version, precision, grid size and number of threads; a different machine or thread count gives plans that are valid but possibly slow). Other transforms are planned with simulation_fftw_planner |

## Cosmology

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `cosmology_model` | string | `"LCDM"` | always | The cosmology (background evolution). Options: `LCDM`, `w0waCDM`, `DGP`, `JBD`, `Quintessence`, `EDE`, `DarkScattering`, `CovariantDarkScattering`, `CoupledQuintessence`, `FadingDarkSector`, `IDE`, `CubicGalileon`, `Horndeski`, `Tabulated` |
| `cosmology_Omegab` | double | *required* | always | Baryon density parameter |
| `cosmology_OmegaMNu` | double | `0` | always | Massive neutrino density parameter (3 equal masses; or use cosmology_neutrino_masses_eV) |
| `cosmology_neutrino_masses_eV` | double list | `{}` | always | The masses of the (up to 3) neutrinos in eV, e.g. {0.0, 0.0086, 0.05} (0 or not listed: massless). Instead of cosmology_OmegaMNu (which then follows from the masses) |
| `cosmology_OmegaCDM` | double | *required* | always | CDM density parameter |
| `cosmology_OmegaK` | double | *required* | always | Curvature density parameter (-k/H0^2) |
| `cosmology_Neffective` | double | *required* | always | Effective number of relativistic species |
| `cosmology_TCMB_kelvin` | double | *required* | always | Temperature of the CMB today (Kelvin) |
| `cosmology_h` | double | *required* | always | Hubble parameter H0 = 100h km/s/Mpc |
| `cosmology_JBD_wBD` | double | *required* | cosmology_model = JBD | The JBD parameter (wBD -> infinity gives GR) |
| `cosmology_JBD_GeffG_today` | double | `1` | cosmology_model = JBD | The value of G today relative to Newtons constant (GeffG_today != 1 effectively gives a different Newtons constant) |
| `cosmology_JBD_density_parameter_definition` | string | `"hi-class"` | cosmology_model = JBD | Definition of the density parameters Omega = 8pi G_* rho / 3H0^2 (which G_* to use). Options: `Gbare`, `Gnewton`, `Gtoday`, `hi-class` |
| `cosmology_w0` | double | *required* | cosmology_model = w0waCDM | Dark energy equation of state w(a) = w0 + wa(1-a): w0 |
| `cosmology_wa` | double | *required* | cosmology_model = w0waCDM | Dark energy equation of state w(a) = w0 + wa(1-a): wa |
| `cosmology_w0wa_perturbations` | int | `1` | cosmology_model = w0waCDM | The dark-energy perturbations: 1 PPF (any w(a)), 2 fluid (w must not reach -1), 0 none (smooth) (only for the IC and the N-body gauge source from the internal Einstein-Boltzmann solver) |
| `cosmology_w0wa_cs2` | double | `1` | cosmology_model = w0waCDM | The rest-frame sound speed squared of the dark energy (as cosmology_w0wa_perturbations) |
| `cosmology_quintessence_potential` | string | *required* | cosmology_model = Quintessence | The potential V = V0 u(phi), phi in units of Mpl: exponential u = exp(-lambda phi), inverse_power_law u = phi^-alpha, pngb u = 1 + cos(phi/f), hilltop u = (1 - (phi/mu)^p)^2. V0 is found so that OmegaDE today = 1 - OmegaM - OmegaR - OmegaK. Options: `exponential`, `inverse_power_law`, `pngb`, `hilltop` |
| `cosmology_quintessence_phi_ini` | double | `0` | cosmology_model = Quintessence | The initial value of the field (units of Mpl; deep in the radiation era) |
| `cosmology_quintessence_dphidlna_ini` | double | `0` | cosmology_model = Quintessence | The initial dphi/dlna (0: frozen) |
| `cosmology_quintessence_lambda` | double | *required* | cosmology_model = Quintessence and cosmology_quintessence_potential = exponential | The slope lambda |
| `cosmology_quintessence_alpha` | double | *required* | cosmology_model = Quintessence and cosmology_quintessence_potential = inverse_power_law | The power alpha |
| `cosmology_quintessence_f` | double | *required* | cosmology_model = Quintessence and cosmology_quintessence_potential = pngb | The scale f (units of Mpl) |
| `cosmology_quintessence_mu` | double | *required* | cosmology_model = Quintessence and cosmology_quintessence_potential = hilltop | The position of the minimum mu (units of Mpl) |
| `cosmology_quintessence_p` | double | *required* | cosmology_model = Quintessence and cosmology_quintessence_potential = hilltop | The power p |
| `cosmology_ede_fEDE` | double | *required* | cosmology_model = EDE | Early dark energy: the maximum of rho_EDE / rho_total |
| `cosmology_ede_zc` | double | *required* | cosmology_model = EDE | Early dark energy: the redshift of the maximum |
| `cosmology_ede_theta_ini` | double | `2.8` | cosmology_model = EDE | Early dark energy: the initial angle phi_ini / f |
| `cosmology_ede_n` | double | `3` | cosmology_model = EDE | Early dark energy: V = m^2 f^2 (1 - cos(phi/f))^n |
| `cosmology_tabulated_filename` | string | *required* | cosmology_model = Tabulated | The file with the background |
| `cosmology_tabulated_format` | string | *required* | cosmology_model = Tabulated | H: columns z, H/H0. CLASS: a CLASS background file. w: columns a, w(a) of the dark energy. Options: `H`, `CLASS`, `w` |
| `cosmology_ds_w` | double | *required* | cosmology_model in {DarkScattering, CovariantDarkScattering} | Dark scattering: the (constant) equation of state w of the dark energy (!= -1) |
| `cosmology_ds_cs2` | double | `1` | cosmology_model in {DarkScattering, CovariantDarkScattering} | Dark scattering: the rest-frame sound speed squared of the dark energy (only for the IC from the internal Einstein-Boltzmann solver) |
| `cosmology_cds_alpha` | double | *required* | cosmology_model = CovariantDarkScattering | Covariantised dark Thomson-like scattering: alpha = 8 pi G alpha_bar / (3 H0^3) of the interaction Q^mu = alpha_bar (u_DE^mu - u_c^mu) (0: wCDM). The dark matter feels the drag alpha a^3 / (Omega_cdm E(a)) per ln a (the CDM+baryon particles f_c = OmegaCDM / OmegaCB of it) |
| `cosmology_ds_xi` | double | *required* | cosmology_model = DarkScattering | Dark scattering: xi = sigma_D / m_c in barn/GeV (0: wCDM). The dark matter feels the drag (1 + w) c xi rho_DE / H per ln a (the CDM+baryon particles f_c = OmegaCDM / OmegaCB of it) |
| `cosmology_cq_lambda` | double | *required* | cosmology_model = CoupledQuintessence | Coupled quintessence: the slope lambda of the potential V ~ exp(-lambda phi) (phi in reduced Planck masses) |
| `cosmology_cq_beta` | double | *required* | cosmology_model = CoupledQuintessence | Coupled quintessence: the coupling beta (Amendola's sqrt(2/3) beta): the CDM particles have the mass m ~ exp(-beta phi) and feel G (1 + 2 beta^2) from the CDM. 0: uncoupled |
| `cosmology_fds_c` | double | *required* | cosmology_model = FadingDarkSector | Fading Dark Sector (arXiv:2611.17422): c of V_DE = V0 exp(-c phi) (phi in reduced Planck masses; = cosmology_cq_lambda). The paper's best fit: -0.85 |
| `cosmology_fds_cprime` | double | *required* | cosmology_model = FadingDarkSector | Fading Dark Sector: c' of m_DM = m0 exp(-c' phi) (= cosmology_cq_beta): the CDM feels G (1 + 2 c'^2) from the CDM. The paper's best fit: 0.05 |
| `cosmology_horndeski_filename` | string | *required* | cosmology_model = Horndeski | Generic reduced Horndeski: the _gravity.txt table of scripts/horndeski_frontend.py (its H(a), and the alphas for the internal Einstein-Boltzmann solver); use it with gravity_model = Horndeski |
| `cosmology_ide_w` | double | *required* | cosmology_model = IDE | Interacting dark energy: the (constant) equation of state w of the dark energy (!= -1) |
| `cosmology_ide_xi` | double | *required* | cosmology_model = IDE | Interacting dark energy: the coupling xi of the energy exchange Q = xi H rho_DE along the dark-matter 4-velocity (> 0: energy flows to the dark matter; 0: wCDM). Needs the doom factor xi / (3 (1 + w)) <= 0 (xi < 0 for w > -1, xi > 0 for w < -1) |
| `cosmology_ide_cs2` | double | `1` | cosmology_model = IDE | Interacting dark energy: the rest-frame sound speed squared of the dark energy (only for the IC from the internal Einstein-Boltzmann solver) |
| `cosmology_dgp_OmegaRC` | double | *required* | cosmology_model = DGP | The cross-over scale of the self-accelerating DGP model (Omega_rc = 1/(4 rc^2 H0^2)). A cosmological constant makes up E(0) = 1 (a warning if it is not zero; no dark energy for Omega_rc = (1 - Omega_matter - Omega_radiation)^2/4) |

## Gravity model

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `gravity_model` | string | `"GR"` | always | The gravity model (growth of perturbations and forces). Options: `GR`, `f(R)`, `DGP`, `CubicGalileon`, `Horndeski`, `JBD`, `Symmetron`, `Dilaton`, `mbeta`, `mu`, `CoupledQuintessence`, `FadingDarkSector` |
| `gravity_model_mu_parametrization` | string | *required* | gravity_model = mu | Poisson equation with G_eff/G = mu(a,k), no screening. DE: mu = 1 + mu0 Omega_DE(a)/Omega_DE(a=1). BZ: mu = (1 + beta1 lambda1^2 k^2 a^s) / (1 + lambda1^2 k^2 a^s) (Bertschinger & Zukin 2008). table: mu(a) or mu(a,k) from a file. Options: `DE`, `BZ`, `table` |
| `gravity_model_mu_mu0` | double | *required* | gravity_model = mu and gravity_model_mu_parametrization = DE | mu0 in mu = 1 + mu0 Omega_DE(a)/Omega_DE(a=1) |
| `gravity_model_mu_BZ_params` | double list | *required* | gravity_model = mu and gravity_model_mu_parametrization = BZ | {beta1, lambda1 (Mpc/h), s} in mu = (1 + beta1 lambda1^2 k^2 a^s) / (1 + lambda1^2 k^2 a^s) (k in h/Mpc) |
| `gravity_model_mu_filename` | string | *required* | gravity_model = mu and gravity_model_mu_parametrization = table | File with rows 'a mu' or 'a k mu' (k in h/Mpc, a regular grid in a and k; e.g. from hi_class). Splined in log a, log k; the closest value outside |
| `gravity_model_mbeta_params` | double list | *required* | gravity_model = mbeta | The parameters (beta0, n, m0, m) of beta(a) = beta0 a^n and m(a) = m0 H0 a^m |
| `gravity_model_fofr_fofr0` | double | *required* | gravity_model = f(R) | The value of f_R today |
| `gravity_model_fofr_nfofr` | double | `1` | gravity_model = f(R) | The index n of the Hu-Sawicky model |
| `gravity_model_symmetron_assb` | double | `0.5` | gravity_model = Symmetron | Symmetry breaking scale factor (no fifth-force for a < assb) |
| `gravity_model_symmetron_beta` | double | `1` | gravity_model = Symmetron | Coupling strength relative to gravity |
| `gravity_model_symmetron_L_mpch` | double | `1` | gravity_model = Symmetron | Range of the fifth force in vacuum (Mpc/h; for (N, M) = (2, 4) also the range in the background today if a_ssb^3 << 1) |
| `gravity_model_symmetron_N` | double | `2` | gravity_model = Symmetron | The power N in V = -(phi/phi_*)^N / N + (phi/phi_*)^M / M and beta(phi) ~ phi^(N-1) (even integer >= 2; Brax et al. 2012, arXiv:1206.3568). (N, M) = (2, 4) is the original symmetron |
| `gravity_model_symmetron_M` | double | `4` | gravity_model = Symmetron | The power M in the potential (even integer > N) |
| `gravity_model_dilaton_A2` | double | `500000` | gravity_model = Dilaton | A2 in the coupling A(phi) = 1 + A2 phi^2 / (2 Mpl^2) (A2 >> 1; Brax et al. 2012, arXiv:1206.3568). The screening threshold is Phi_crit = 1 / (2 A2) |
| `gravity_model_dilaton_beta0` | double | `0.5` | gravity_model = Dilaton | The coupling today beta0 in beta(a) = beta0 exp[s (a^(2r-3) - 1) / (2r - 3)], s = 9 OmegaM A2 xi^2 |
| `gravity_model_dilaton_r` | double | `1` | gravity_model = Dilaton | The index r in the mass m(a) = m0 a^-r (r <= 3/2; 3/2 is the original dilaton with beta = beta0 a^s) |
| `gravity_model_dilaton_xi` | double | `0.001` | gravity_model = Dilaton | xi = H0 / m0: the range of the fifth force today is 2998 xi Mpc/h |
| `gravity_model_dgp_rcH0overc` | double | *required* | gravity_model = DGP | The cross-over scale rc H0 / c |
| `gravity_model_horndeski_filename` | string | `""` | gravity_model = Horndeski | Generic reduced Horndeski gravity: the table made by scripts/horndeski_frontend.py from the Lagrangian (K, G3, G4); empty: that of cosmology_model = Horndeski (cosmology_horndeski_filename). With cosmology_model = Tabulated (the frontend's _background.txt, format H) it must be given |
| `gravity_model_screening` | bool | `true` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} | Use the approximate screening model (otherwise linear) |
| `gravity_model_dgp_smoothing_filter` | string | `"tophat"` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true and gravity_model = DGP | Screening approximation: the filter used to smooth the density field. Options: `tophat`, `sharpk`, `gaussian` |
| `gravity_model_dgp_smoothing_scale_over_boxsize` | double | `0` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true and gravity_model = DGP | Screening approximation: the smoothing scale R/boxsize (0: no smoothing; 1 smooths over the whole box, which makes the screening very weak) |
| `gravity_model_cubic_galileon_smoothing_filter` | string | `"tophat"` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true and gravity_model = CubicGalileon | Screening approximation: the filter used to smooth the density field. Options: `tophat`, `sharpk`, `gaussian` |
| `gravity_model_cubic_galileon_smoothing_scale_over_boxsize` | double | `0` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true and gravity_model = CubicGalileon | Screening approximation: the smoothing scale R/boxsize (0: no smoothing) |
| `gravity_model_horndeski_smoothing_filter` | string | `"gaussian"` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true and gravity_model = Horndeski | Screening approximation: the filter used to smooth the density field. Options: `tophat`, `sharpk`, `gaussian` |
| `gravity_model_horndeski_smoothing_scale_over_boxsize` | double | `0` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true and gravity_model = Horndeski | Screening approximation: the smoothing scale R/boxsize (0: no smoothing) |
| `gravity_model_screening_enforce_largescale_linear` | bool | `false` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true | Combine the screened solution with the linear solution to get the correct linear evolution on large scales |
| `gravity_model_screening_linear_scale_hmpc` | double | `0.05` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true | Use the linear solution for k < k* and the screened solution for k > k* (h/Mpc) |
| `gravity_model_screening_efficiency` | double | `1` | gravity_model in {mbeta, f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski} and gravity_model_screening = true | Screening efficiency (1 is standard). Increases or decreases the amount of screening (it scales Phi_crit, or for DGP the density in the Vainshtein factor) |
| `gravity_model_fofr_exact_solution` | bool | `false` | gravity_model = f(R) | Solve the exact f(R) equation with the multigrid solver (slow, mainly for testing) |
| `gravity_model_fofr_multigrid_method` | string | `"sqrt"` | gravity_model = f(R) and gravity_model_fofr_exact_solution = true | The field the multigrid solver solves for. sqrt: u = sqrt(|f_R|) with the equation in a cell solved exactly (a cubic for n = 1), robust for any f_R0, n and redshift. log: ln|f_R| with Newton steps (the original method; can give NaN for small f_R0 or at high redshift). Options: `sqrt`, `log` |
| `gravity_model_symmetron_exact_solution` | bool | `false` | gravity_model = Symmetron | Solve the exact symmetron equation with the multigrid solver (slow, mainly for testing) |
| `gravity_model_dilaton_exact_solution` | bool | `false` | gravity_model = Dilaton | Solve the exact dilaton equation with the multigrid solver (slow, mainly for testing) |
| `gravity_model_dgp_exact_solution` | bool | `false` | gravity_model = DGP | Solve the exact DGP equation with the multigrid solver (slow, mainly for testing; can be hard to get to converge) |
| `gravity_model_cubic_galileon_exact_solution` | bool | `false` | gravity_model = CubicGalileon | Solve the exact cubic Galileon equation (that of DGP with the Galileon's r_c(a) and beta(a)) with the multigrid solver (slow, mainly for testing) |
| `gravity_model_horndeski_exact_solution` | bool | `false` | gravity_model = Horndeski | Solve the exact field equation (that of DGP with the table's r_c(a) and beta(a)) with the multigrid solver (slow, mainly for testing; needs r_c^2 > 0) |
| `multigrid_nsweeps` | int | `3` | solving the exact equation of the gravity model | Multigrid solver: Newton-Gauss-Seidel sweeps on every level |
| `multigrid_nsweeps_first_step` | int | `20` | solving the exact equation of the gravity model | Multigrid solver: sweeps on the first step (increase if the solver fails to converge) |
| `multigrid_solver_residual_convergence` | double | `1e-06` | solving the exact equation of the gravity model | Multigrid solver: converged when the residual is below this |
| `multigrid_convergence_criterion` | string | `"residual"` | solving the exact equation of the gravity model | Multigrid solver: converged when the rms residual is below multigrid_solver_residual_convergence (residual) or below it times the rms of the linear source of the equation (relative; the residual scale changes by orders of magnitude over a simulation). Options: `residual`, `relative` |
| `multigrid_coarse_restriction` | string | `"sharpk"` | solving the exact equation of the gravity model | Multigrid solver with multigrid_coarse_factor > 1: the density on the coarse grid is its Fourier modes below the coarse Nyquist frequency (sharpk; delta < -1 set to -1) or a CIC deposit of the force-grid cells (cic; conserves the mass, delta >= -1). Options: `sharpk`, `cic` |
| `multigrid_start_redshift` | double | `-1` | solving the exact equation of the gravity model | Multigrid solver: solve the field equation only below this redshift; above it the fifth force is set by multigrid_force_before_start. < 0: at all redshifts |
| `multigrid_force_before_start` | string | `"linear"` | solving the exact equation of the gravity model | Multigrid solver with multigrid_start_redshift >= 0: the fifth force above that redshift is the linear one (linear; no screening) or none (GR; the growth factors, IC and COLA frame still have the modified gravity). Options: `linear`, `GR` |
| `multigrid_coarse_factor` | int | `1` | solving the exact equation of the gravity model | Multigrid solver: solve the field equation on a grid coarser by this factor than the force grid (the density and the solution go between the grids as their Fourier modes below the coarse Nyquist frequency). 1: on the force grid |
| `multigrid_dgp_cross_stencil` | string | `"standard"` | solving the exact equation of the gravity model | Multigrid solver of DGP, CubicGalileon and Horndeski: the stencil of the mixed derivatives in the nonlinear (Vainshtein) term. standard: the wide central differences of ECOSMOG; the discrete term then has a non-zero mean that suppresses P(k) by a constant 0.2-0.6% on the largest scales (a discretisation artefact). plaquette: one-sided (plaquette) differences that make the discrete term an exact total derivative like the continuum one, so it has no k^0 part. Options: `standard`, `plaquette` |

## Primordial power-spectrum

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `cosmology_As` | double | `2e-09` | always | Primordial amplitude |
| `cosmology_ns` | double | `1` | always | Spectral index |
| `cosmology_kpivot_mpc` | double | `0.05` | always | Pivot scale (1/Mpc) |

## Particles

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `particle_Npart_1D` | int | *required* | always | Number of CDM+baryon particles per dimension |
| `particle_baryons` | bool | `false` | always | Evolve CDM and baryons as two sets of particles (particle_Npart_1D^3 of each, IC from the CDM and baryon transfer functions at zini). false: one set of CDM+baryon particles |
| `particle_neutrinos` | bool | `false` | always | Massive neutrinos as particles with the delta-f method (Elbers et al. 2021): thermal Fermi-Dirac velocities, relativistic equations of motion, the particles only carry the perturbation. Replaces force_linear_massive_neutrinos (needs cosmology_OmegaMNu > 0, ic_type_of_input = camb, class, internal or tables, timestep_method = Quinn, no COLA) |
| `particle_neutrino_Npart_1D` | int | `0` | particle_neutrinos = true | particle_neutrinos: number of neutrino particles per dimension (0: particle_Npart_1D) |
| `particle_neutrino_deltaf` | bool | `true` | particle_neutrinos = true | particle_neutrinos: use the delta-f weights (false: plain particles, much noisier; for testing) |
| `particle_baryon_lattice` | string | `"same"` | particle_baryons = true | particle_baryons: start the baryons from the same lattice as the CDM (same, recommended: the baryon-CDM difference then follows linear theory on all scales) or from a lattice offset by half a particle spacing (offset: gives a spurious baryon-CDM difference on small scales). Options: `same`, `offset` |
| `particle_baryon_relative_mode` | string | `"displacement"` | particle_baryons = true | particle_baryons: how the baryon-CDM relative density is set up. displacement: each species is displaced by its own linear field (T_i/T_cb) and has its own velocity. mass: both species follow the total CDM+baryon flow (same displacements and velocities) and the relative density is carried by the particle masses m_i = 1 + eps_i(q) with eps_i = delta_cb(zini) (T_i - T_cb)(z=0) / T_cb(zini), the linear relative mode today (Hahn, Rampf & Uhlemann 2021; exact at z = 0 in linear theory, the relative mode is then constant in time). mass_ini: common displacements, masses with eps_i = T_i / T_cb - 1 at zini and each species keeps its own velocity (the relative mode then grows from zini). The mass modes need particle_baryon_lattice = same. Options: `displacement`, `mass`, `mass_ini` |
| `particle_allocation_factor` | double | `1.5` | always | Allocate this factor more particles than the average per task (particles move between tasks) |
| `particle_sort_every_nsteps` | int | `0` | always | Reorder the particles in memory by position (blocks of 4^3 force-grid cells) every this many steps, which makes the density assignment and the force interpolation faster when the particles have moved far from their initial (lattice) order. 0: never. Changes the results only by round-off (the order of the sums) and the order of the particles in the output |

## Time-stepping

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `timestep_nsteps` | int list | *required* | always | Number of steps between the outputs (one per output redshift). If only one number it is the total number of steps |
| `timestep_algorithm` | string | `"KDK"` | always | The order of the operations for timestep_method = Quinn and FastPM (BullFrog and PowerFrog are always DKD). KDK: kick-drift-kick. DKD: drift-kick-drift. Yoshida: 4th-order symplectic (Yoshida 1990), for tests: three KDK substeps and forces per step, one of them back in time (needs small or logarithmic steps); less accurate than FastPM at the same cost in a PM code. Options: `KDK`, `DKD`, `Yoshida` |
| `timestep_method` | string | `"Quinn"` | always | The time-stepping method. Quinn: standard leapfrog. Tassev: modified leapfrog for COLA. FastPM: leapfrog that follows linear growth exactly (Feng et al. 2016). BullFrog: follows 2LPT growth after every step (Rampf, List & Hahn 2024), not for COLA. PowerFrog: Zel'dovich-consistent DKD with the 2LPT asymptote (List & Hahn 2024), not for COLA. Options: `Quinn`, `Tassev`, `FastPM`, `BullFrog`, `PowerFrog` |
| `timestep_cola_nLPT` | double | `-2.5` | always | The nLPT parameter of the Tassev time-stepping |
| `timestep_scalefactor_spacing` | string | `"linear"` | always | Spacing of the steps in the scale factor (powerlaw: uniform in a^timestep_spacing_power, growthfactor: uniform in the linear growth factor D(a), as in Rampf, List & Hahn 2024). Options: `linear`, `logarithmic`, `powerlaw`, `growthfactor` |
| `timestep_spacing_power` | double | `1` | timestep_scalefactor_spacing = powerlaw | The steps are uniform in a^power |
| `timestep_scaledependent_kick` | bool | `false` | timestep_method = FastPM, BullFrog, PowerFrog | Experimental: multiply the force of each kick by a factor per k such that the linear growing mode of a scale-dependent growth D(k, a) (G_eff(k, a), massive neutrinos) is followed exactly for any step size (Zel'dovich-consistent at every k; the drift is unchanged and the velocities between the kicks are effective ones). BullFrog and PowerFrog need at least two steps before every output for exact linear velocities there. Nothing changes without scale-dependent growth (see ScaleDependentKick.h) |

## Initial conditions

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `ic_initial_redshift` | double | *required* | always | The initial redshift of the simulation |
| `ic_random_seed` | int | *required* | always | The random seed |
| `ic_random_generator` | string | `"MT19937"` | always | The random number generator (GSL is gsl_rng_ranlxd1 as used in 2LPTic, for comparisons). Options: `GSL`, `MT19937` |
| `ic_random_field_backend` | string | `"ngenic"` | always | Fourier mode sampling: ngenic preserves legacy line seeds and IC; philox uses independent mode counters. Options: `ngenic`, `philox` |
| `ic_nmesh` | int | *required* | always | The grid size used to generate the IC |
| `ic_ngenic_nmesh` | int | `0` | always | With ic_random_field_backend = ngenic: use the random numbers of a grid of this size (the Nmesh of the code whose IC are wanted) on the smaller grid ic_nmesh. The modes that both have are the same and it is much cheaper. For the IC of N-GenIC / 2LPTic with Nsample < Nmesh: ic_nmesh = 2 Nsample (a multiple of the particles per side, so that they start on nodes). 0: ic_nmesh |
| `ic_ngenic_nsample` | int | `0` | always | Nsample of N-GenIC / 2LPTic: keep only the modes with |k_i| <= Nsample/2 in every direction (a cube in k-space, as their SphereMode = 0). With ic_nmesh = their Nmesh, ic_random_field_backend = ngenic, ic_random_generator = GSL and the same seed this gives their initial conditions when Nmesh > Nsample. 0: keep all modes |
| `ic_lattice_offset` | string | `"fiducial"` | always | Offset of the initial particle lattice from the nodes of the force grid. fiducial: half a force grid cell if force_nmesh > particle_Npart_1D, otherwise none. With particles exactly on the nodes of a finer grid, CIC responds to the size of the displacement and gives large spurious forces (see the force grid section of EVOLUTION.md). quarter_force_cell: a quarter of a force cell (with force_interlacing_order = 2 no copy of the lattice is then on the nodes). Options: `fiducial`, `none`, `half_force_cell`, `quarter_force_cell` |
| `ic_type_of_input` | string | *required* | always | The input: powerspectrum (file with [k (h/Mpc), P(k) (Mpc/h)^3]), transferfunction (file with [k (h/Mpc), T(k) Mpc^2]), camb (a transfer info file listing T(k,z) files from CAMB; the old name transferinfofile is also accepted; the columns are read by name from the header, or by position: 13 CAMB, 9 AxionCAMB, 7 old CAMB / CLASS with format=camb), class (native CLASS output: ic_input_filename is the root of the run, with format = class, output = mTk,vTk, write_background = yes), internal (FML's Einstein-Boltzmann solver run with the cosmology of the simulation, cosmology_model included; the old name internal_transfer is also accepted) or tables (the tables of the internal solver in one file, made with ./nbody --write-transfers parameterfile.lua file; checked against the cosmology of the simulation). See FML/TransferProviders and INITIAL_CONDITIONS.md. Options: `powerspectrum`, `transferfunction`, `camb`, `class`, `internal`, `tables`, `internal_transfer`, `transferinfofile` |
| `ic_input_gauge` | string | `"synchronous"` | ic_type_of_input = class | The gauge CLASS was run in (newtonian is converted to the CDM-synchronous gauge the IC need; it needs output = mTk,vTk). Options: `synchronous`, `newtonian` |
| `ic_input_filename` | string | `""` | always | The input file (needed except for ic_type_of_input = internal, where it is an optional .ini file of the Einstein-Boltzmann solver with its precision, recombination and reionization settings: see ic_internal_solver_parameters) |
| `ic_internal_solver_parameters` | string list | `{}` | ic_type_of_input = internal | Settings of the Einstein-Boltzmann solver as "name=value", e.g. {"Yp=0.245", "z_reion=8", "precision=fast"}, applied after those of the .ini file ic_input_filename (the names of Cosmology/EinsteinBoltzmannSolver/params/default.ini). The cosmology (h, OmegaB, ..., model and its parameters, A_s, n_s, k_pivot, the neutrino masses, preset), alpha_s and the k-grid (pert_k_min, pert_k_max, pert_n_k, pert_dk_max) are set by the simulation and are an error here and in the .ini file. See INITIAL_CONDITIONS.md |
| `ic_axion_fraction` | double | `0` | ic_type_of_input = internal or tables | Ultralight axions in the IC only: the share of the dark matter (cosmology_OmegaCDM) that is an axion of mass 10^ic_axion_log10_m eV (the Einstein-Boltzmann solver's model axion, as axionCAMB). The particles are all the dark matter and start from the CDM + axion transfer functions (the axion's suppression of the small-scale power); the simulation itself is LCDM (cosmology_model = LCDM), so the axion's pressure after the start is neglected. 0 = off. Needs an axion that is a w = 0 fluid before the start (m >~ 1e-26 eV for z_ini ~ 50). See INITIAL_CONDITIONS.md |
| `ic_axion_log10_m` | double | `-22` | ic_type_of_input = internal or tables | log10 of the axion mass in eV (the solver's ax_log10_m; with ic_axion_fraction > 0) |
| `ic_axion_switch_mH` | double | `0` | ic_type_of_input = internal or tables | The switch of the axion to its oscillation-averaged fluid (the solver's ax_switch_mH; with ic_axion_fraction > 0): 0 = once it oscillates fast (m/H ~ 125), 3 = at m = 3H as axionCAMB |
| `ic_input_redshift` | double | *required* | always | The redshift of the input P(k) / T(k) |
| `ic_fix_amplitude` | bool | `true` | always | Fix the amplitude of the modes when generating the random field |
| `ic_newtonian_gauge` | bool | `false` | always | Displace the initial particles from the N-body gauge to the Newtonian gauge (use with force_newtonian_gauge = true). The displacement -grad L, nabla^2 L = -3 R, is constant in time, so the velocities do not change |
| `ic_reverse_phases` | bool | `false` | always | Reverse the phases (for paired simulations; with fNL those of the Gaussian field, fNL is the same) |
| `ic_random_field_type` | string | `"gaussian"` | always | Type of IC: gaussian, nongaussian, read_particles (read a GADGET file and use that, reconstructing the LPT fields if COLA) or read_phases (take the phases from a GADGET file). Options: `gaussian`, `nongaussian`, `read_particles`, `read_phases` |
| `ic_LPT_order` | int | `2` | always | The LPT order used to make the IC |
| `ic_LPT_dealiasing` | bool | `false` | always | Dealias the nonlinear 2LPT and 3LPT sources: compute them on a 3N/2 (2LPT) or 2N (3LPT) mesh so that the products of the modes do not alias onto the grid (LPT/Dealiasing.h). Costs (3/2)^3 or 8 times the memory of an IC grid while the IC are made |
| `ic_sigma8_normalization` | bool | `false` | always | Normalize P(k) to a given sigma8 (otherwise use the input) |
| `ic_sigma8_redshift` | double | `0` | ic_sigma8_normalization = true | The redshift of the sigma8 value |
| `ic_sigma8` | double | `0.8` | ic_sigma8_normalization = true | The sigma8 value to normalize to |
| `ic_use_gravity_model_GR` | bool | `false` | always | For modified gravity: the input P(k) is for LCDM, use GR growth factors to scale it to the initial redshift (same IC as the LCDM simulation) |
| `ic_fnl_type` | string | *required* | ic_random_field_type = nongaussian | Type of non-gaussianity. Options: `local`, `equilateral`, `orthogonal` |
| `ic_fnl` | double | *required* | ic_random_field_type = nongaussian | The value of fNL |
| `ic_fnl_redshift` | double | *required* | ic_random_field_type = nongaussian | The redshift of the potential Phi = (3/5) g(z) zeta (g = D/a) that fNL multiplies: 0 is the usual large-scale-structure convention, a matter-era redshift (e.g. 30) the CMB convention |
| `ic_reconstruct_gadgetfilepath` | string | *required* | ic_random_field_type in {read_particles, read_phases} | Path to the GADGET files without the file number: binary (path.0, path.1, ...) or HDF5 (path.hdf5 or path.0.hdf5, ...), detected automatically |
| `ic_reconstruct_assigment_method` | string | `"CIC"` | ic_random_field_type in {read_particles, read_phases} | Density assignment method used to reconstruct the density field. Options: `NGP`, `CIC`, `TSC`, `PCS`, `PQS` |
| `ic_reconstruct_smoothing_filter` | string | `"sharpk"` | ic_random_field_type in {read_particles, read_phases} | Filter used to remove small-scale modes from the reconstructed density field. Options: `tophat`, `sharpk`, `gaussian` |
| `ic_reconstruct_dimless_smoothing_scale` | double | `0` | ic_random_field_type in {read_particles, read_phases} | Smoothing scale R/boxsize of the reconstructed density field |
| `ic_reconstruct_interlacing` | bool | `false` | ic_random_field_type in {read_particles, read_phases} | Use interlacing when reconstructing the density field |
| `ic_reconstruct_exact` | bool | `false` | ic_random_field_type in {read_particles, read_phases} | Reconstruct the LPT fields exactly from the positions and velocities (always works for 1LPT IC; for 2LPT IC the particles must come from a regular grid) |

## Forces

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `force_nmesh` | int | *required* | always | Grid size used to compute the PM forces |
| `force_density_assignment_method` | string | `"CIC"` | always | Density assignment method (not NGP: its force only changes when a particle crosses a cell boundary, so near the initial lattice it is zero or jumps by order one, see EVOLUTION.md). Options: `CIC`, `TSC`, `PCS`, `PQS` |
| `force_greens_function_kernel` | string | `"fiducial"` | always | Kernel for D^2 when solving the Poisson equation (fiducial = continuous). Options: `fiducial`, `continuous`, `discrete_2pt`, `discrete_4pt` |
| `force_gradient_kernel` | string | `"fiducial"` | always | Kernel for D when computing the forces. fiducial = continuous if force_nmesh = particle_Npart_1D, discrete_4pt if force_nmesh is up to 3x larger and discrete_2pt if it is even larger (the continuous kernel gives spurious forces from the particle lattice when the force grid is finer than it). Options: `fiducial`, `continuous`, `discrete_2pt`, `discrete_4pt` |
| `force_density_method` | string | `"assignment"` | always | How the density field for the force is computed. assignment: particles to grid with force_density_assignment_method. nufft: the exact Fourier modes of the particle distribution (non-uniform FFT; no window function or aliasing). sheet: spectral sheet interpolation, R^NDIM tracers per particle placed by Fourier interpolating the displacement field x - q, assigned with force_density_assignment_method. sheet_nufft: sheet interpolation with the exact Fourier modes of the tracers (NUFFT). The force is always interpolated back to the particles with force_density_assignment_method. Options: `assignment`, `nufft`, `sheet`, `sheet_nufft` |
| `force_interlacing_order` | int | `1` | always | Force interlacing: compute the force for this many copies of the particles shifted by a fraction of a cell relative to the grid and average (at the particles). 1: off, 2: shift (1/2,1/2,1/2), 4: the half-cell face diagonals, 8: all half-cell corners, 16, 32: the half-cell corners refined along the diagonal, n^3 (27, 64, ...): a sub-lattice of n points per cell side, any other order below 64 (3, 5, 6, 7, 9, ...): a rank-1 lattice j g / M (7 and 9 cancel about as much as 16, 13 more). Cancels the leading aliasing of the density assignment and the force interpolation (the images at k + 2 k_Ny n with only one nonzero n_i, n_i = 1) at the cost of this many force calculations. 2 and 4 also cancel some of the others but leave n = (2,0,0) (so does 8; the rank-1 lattices cancel it); 16 and 64 leave (4,0,0), 27 leaves (3,0,0) (see generate_interlacing_shifts) |
| `force_deconvolve_window` | bool | `false` | always | Divide the force by W(k)^2 where W is the window function of force_density_assignment_method (corrects for the smoothing of the assignment and the interpolation; by W(k) if one of them is a NUFFT: force_density_method = nufft or sheet_nufft, or force_interpolation_method = nufft; not at all if both are). Unstable unless the aliasing is suppressed (force_interlacing_order > 1, see EVOLUTION.md) |
| `force_lattice_greens_function` | bool | `false` | always | Multiply the Green's function by the lattice-calibrated factor (1 - E)/(T - E), with T(k) the linear response of the PM force for particles on the initial lattice, computed in closed form from the assignment, kernels, grid factor, lattice offset, interlacing and deconvolution. The linear force is then exact up to the particle Nyquist frequency while the particles are close to the lattice. Needs force_nmesh = an integer times particle_Npart_1D, assignment density and interpolation, IC on a lattice and no CIC copy of the lattice on the grid nodes (use ic_lattice_offset). See EVOLUTION.md |
| `force_lattice_greens_until_redshift` | double | `-1` | force_lattice_greens_function = true | Use the lattice-calibrated Green's function for steps with z > this (-1: always) |
| `force_lattice_greens_taper_kmin` | double | `-1` | force_lattice_greens_function = true | The factor is applied fully below this wavenumber of the particle mode (units of the particle Nyquist frequency) and tapered to 1 at the particle Nyquist frequency. -1: fiducial (1, no taper, if force_nmesh = particle_Npart_1D, otherwise 0.7: on a finer grid the untapered factor is unstable over many steps) |
| `force_lattice_greens_cap` | double | `-1` | force_lattice_greens_function = true | Clip the factor to [1/cap, cap]. -1: fiducial (no clipping if force_nmesh = particle_Npart_1D, otherwise 3) |
| `force_correction_filter` | bool | `false` | always | Multiply the density of the force by 1 + A t^4/(1+t^4), t = u/u_s, u = k/(sqrt(3) k_Ny,force grid), an empirical boost on small scales fitted to a better simulation (ForceCorrection.h) |
| `force_correction_amplitude` | double | *required* | force_correction_filter = true | A = this (sigma8(a)/0.8)^power |
| `force_correction_amplitude_power` | double | `0` | force_correction_filter = true | The power for A |
| `force_correction_scale` | double | *required* | force_correction_filter = true | u_s = this (sigma8(a)/0.8)^power |
| `force_correction_scale_power` | double | `0` | force_correction_filter = true | The power for u_s |
| `force_correction_sigma8` | double | `0` | force_correction_filter = true | The linear sigma8 at z = 0 of the simulation. 0: from the initial power spectrum |
| `force_newtonian_gauge` | bool | `false` | always | The positions are those of the Newtonian gauge (use with ic_newtonian_gauge = true): the Poisson equation is (nabla^2 - k_s^2) Phi = 4 pi G a^2 rho delta with k_s^2 = (aH)^2 (9/2 Omega_m(a) + 3 f) (Hahn & Paranjape 2016). Matters for k < 0.01 h/Mpc. For late times: radiation is neglected in k_s |
| `force_early_method` | string | `"none"` | always | A more accurate force at early times (when the particles are still close to the lattice and CIC is inaccurate): nufft (NUFFT density and interpolation) or interlaced (force_early_interlacing_order shifted grids with force_early_density_assignment_method and window deconvolution) for steps at z > force_early_until_redshift, then the normal force settings. none: off. Options: `none`, `nufft`, `interlaced` |
| `force_early_until_redshift` | double | `10` | force_early_method in {nufft, interlaced} | Use the early force for z > this |
| `force_early_interlacing_order` | int | `2` | force_early_method = interlaced | Number of shifted grids at early times |
| `force_early_density_assignment_method` | string | `"TSC"` | force_early_method = interlaced | Assignment kernel at early times (not NGP). Options: `CIC`, `TSC`, `PCS`, `PQS` |
| `force_interpolation_method` | string | `"fiducial"` | always | How the force is interpolated to the particles. assignment: with the force_density_assignment_method kernel. nufft: exact evaluation of the Fourier series of the force at the particles (non-uniform FFT). fiducial: nufft if force_density_method = nufft (then assignment and interpolation are both exact, so there is no self-force), otherwise assignment. Options: `fiducial`, `assignment`, `nufft` |
| `force_nufft_epsilon` | double | `1e-05` | force_density_method in {nufft, sheet_nufft} or force_interpolation_method = nufft or force_early_method = nufft | Relative accuracy of the NUFFT (force_density_method = nufft or sheet_nufft, force_interpolation_method = nufft or force_early_method = nufft) |
| `force_sheet_refinement` | int | `2` | force_density_method in {sheet, sheet_nufft} | R: the number of tracers per particle per dimension for sheet interpolation |
| `force_linear_massive_neutrinos` | bool | `false` | always | Include massive neutrinos in the density field using linear theory (requires ic_type_of_input = camb, class, internal or tables) |
| `force_supereasy_massive_neutrinos` | bool | `false` | always | Include massive neutrinos with the SuperEasy linear response (Chen, Upadhye & Wong 2021, arXiv:2011.12504, eq. 3.20): delta_m(k) = R(k, a) delta_cb(k) in the Poisson equation and the same response in the growth factors. Needs no transfer functions (any ic_type_of_input). Instead of force_linear_massive_neutrinos (only one of the neutrino options can be on) |
| `force_neutrino_energy_density` | bool | `false` | always | Source the Poisson equation with the energy density of the massive neutrinos instead of their mass density: f_nu <E/m>(a) delta_nu with <E/m> = <sqrt(1 + (q/am)^2)> over the Fermi-Dirac distribution (both for force_linear_massive_neutrinos, where delta_nu from CAMB/CLASS is already the energy-density contrast, and for particle_neutrinos, where each particle is weighted by its E/m and the neutrino P(k) is then the energy-density contrast). Matters at high redshift for light neutrinos (<E/m> = 1.33 at z = 50 for 0.033 eV) |
| `force_nbody_gauge` | bool | `false` | always | Run in the N-body gauge: the initial conditions in the N-body gauge and the linear source from radiation, neutrinos and GR added to the density field. With ic_type_of_input = internal both come from the Einstein-Boltzmann solver; with camb from the tables made with CLASS by scripts/make_nbody_gauge_transfer.py |
| `force_nbody_gauge_filename` | string | *required* | force_nbody_gauge = true and ic_type_of_input = camb | The table T_extra(k,z) (nbgauge_extra.txt from scripts/make_nbody_gauge_transfer.py) |
| `force_use_finite_difference_force` | bool | `false` | always | Experimental: compute forces with finite differences of the potential |
| `force_finite_difference_stencil_order` | int | `4` | always | Experimental: order of the finite difference stencil |
| `force_one_mesh` | bool | `false` | always | One mesh and two Fourier transforms per step instead of four and four: the density mesh becomes the potential, and the finite differences (force_finite_difference_stencil_order: 2, 4 or 6 points) are taken at the particles. Order 4 gives the same force as force_gradient_kernel = discrete_4pt. 3D, gravity_model = GR, no force interlacing, no nufft, no neutrino particles |

## Lightcone

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `lightcone` | bool | `false` | always | Make a lightcone |
| `plc_pos_observer` | double list | `{0, 0, 0}` | lightcone = true | Position of the observer in units of the boxsize |
| `plc_z_init` | double | `0` | lightcone = true | The redshift we start recording the lightcone |
| `plc_z_finish` | double | `0` | lightcone = true | The redshift we stop recording the lightcone |
| `plc_boundary_mpch` | double | `20` | lightcone = true | Boundary region around the shell to make sure we get all particles (Mpc/h) |
| `plc_use_replicas` | bool | `false` | lightcone = true | Replicate the box to get the sky coverage we want |
| `plc_ndim_rep` | int | `0` | lightcone = true | Number of dimensions with replicas in both directions (3D: 0 = octant, 3 = full sky) |
| `plc_output_gadgetfile` | bool | `false` | lightcone = true | Output the lightcone particles in GADGET format |
| `plc_output_asciifile` | bool | `false` | lightcone = true | Output the lightcone particles in ascii |
| `plc_output_hdf5file` | bool | `false` | lightcone = true | Output the lightcone particles as GADGET HDF5 files (needs USE_HDF5; positions in Mpc/h, peculiar velocities in km/s) |
| `plc_output_in_batches` | bool | `false` | lightcone = true | Output in batches to save memory |
| `plc_relativistic_effects` | bool | `false` | lightcone = true | Store the potential Phi/c^2 at the lightcone particles and write it with the radial velocity, the cosmological redshift and the observed redshift 1 + z_obs = (1 + z)(1 + v_r/c - Phi/c^2) (Doppler + gravitational redshift; observer at rest with Phi = 0) to the HDF5 and ascii lightcone files. With plc_make_onion_density_maps also Healpix maps of Phi/c^2 at the shells. Phi from the Poisson equation with the density used for the force (the GR potential also for modified gravity models). Costs one extra FFT per step while recording the lightcone |
| `plc_halos` | bool | `false` | lightcone = true | Friends-of-friends halos on the lightcone: at every step that records the lightcone, FoF on the particles near the lightcone shell of the step (with their true velocities); each halo is recorded once, when its center of mass crosses the lightcone (moving with the mean velocity of its particles, as the particles do), in lightcone_<name>/halos_lightcone.txt |
| `plc_halos_nmin_per_halo` | int | `20` | lightcone = true and plc_halos = true | Minimum number of particles per lightcone halo |
| `plc_halos_linking_length` | double | `0.2` | lightcone = true and plc_halos = true | Linking length of the lightcone halos in units of the mean particle separation |
| `plc_halos_buffer_mpch` | double | `0` | lightcone = true and plc_halos = true | FoF buffer region from neighbor tasks for the lightcone halos (Mpc/h; larger than the largest halo). 0: the larger of 3 Mpc/h and 10 linking lengths |
| `plc_halos_shell_only` | bool | `true` | lightcone = true and plc_halos = true | Link only the particles within plc_boundary_mpch (plus the largest displacement of the step) of the lightcone shell of the step (in any replica). false: all the particles every step (for tests; the same halos) |
| `plc_halos_midstep` | bool | `true` | lightcone = true and plc_halos = true | Find the lightcone halos in the middle of the step they cross in. false: at the start of the step (the masses then lack half a step of growth on average) |
| `plc_make_onion_density_maps` | bool | `false` | lightcone = true | Make (Healpix) density maps delta(z, theta) |
| `plc_nside` | int | `256` | lightcone = true and plc_make_onion_density_maps = true | Healpix nside of the maps (npix = 12 nside^2; at most 8192) |
| `plc_da_maps` | double | `0.02` | lightcone = true and plc_make_onion_density_maps = true | Roughly the size of the bins in a for the maps |
| `plc_use_chunkpix` | bool | `false` | lightcone = true and plc_make_onion_density_maps = true | Store the maps with chunkpix (useful for sparse maps) |
| `plc_nside_chunks` | int | `8` | lightcone = true and plc_make_onion_density_maps = true and plc_use_chunkpix = true | Healpix nside of the chunks (at most 8192) |

## Output

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `output_folder` | string | *required* | always | Folder to put the output in ("" is the current folder) |
| `output_redshifts` | double list | *required* | always | The output redshifts (decreasing) |
| `output_particles` | bool | `true` | always | Write the particles at the output redshifts |
| `output_fileformat` | string | `"GADGET"` | always | File format for the particles. GADGET: binary GADGET files. HDF5: GADGET HDF5 files (compile with USE_HDF5=true). Options: `GADGET`, `HDF5` |

## Baryonification (snapshot post-processing)

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `baryonification` | bool | `false` | always | Correct a temporary snapshot copy; 3D GR, no massive neutrinos, single CDM+baryon species; needs pofk=true |
| `baryonification_model` | string | `"schneider2019"` | baryonification = true | Finite-support Schneider2019 profile family; illustrative, uncalibrated defaults |
| `baryonification_output_particles` | bool | `false` | baryonification = true | Write a separate corrected snapshot; velocities are unchanged |
| `baryonification_min_halo_mass_msunh` | double | `1e+12` | baryonification = true | Minimum host M200c (Msun/h) |
| `baryonification_gas_mass_scale_msunh` | double | `1e+14` | baryonification = true | Gas-slope mass scale M_c (Msun/h) |
| `baryonification_stellar_mass_scale_msunh` | double | `2.5e+11` | baryonification = true | Stellar-fraction pivot M1 (Msun/h) |
| `baryonification_gas_mass_exponent` | double | `0.3` | baryonification = true | Exponent mu in beta=3-(M_c/M200c)^mu |
| `baryonification_gas_core_radius_over_r200` | double | `0.1` | baryonification = true | Gas core radius / R200c |
| `baryonification_gas_ejection_radius_over_r200` | double | `4` | baryonification = true | Gas ejection radius / R200c |
| `baryonification_truncation_radius_over_r200` | double | `4` | baryonification = true | NFW truncation radius / R200c |
| `baryonification_stellar_radius_over_r200` | double | `0.015` | baryonification = true | Central stellar scale R_h / R200c |
| `baryonification_stellar_amplitude` | double | `0.09` | baryonification = true | Stellar mass fraction at M1 |
| `baryonification_stellar_total_exponent` | double | `0.32` | baryonification = true | Total stellar fraction power-law exponent |
| `baryonification_stellar_central_exponent` | double | `0.6` | baryonification = true | Central stellar fraction power-law exponent |
| `baryonification_relax_collisionless` | bool | `true` | baryonification = true | Apply collisionless contraction/expansion |
| `baryonification_relaxation_amplitude` | double | `0.3` | baryonification = true | Dimensionless collisionless relaxation amplitude |
| `baryonification_relaxation_exponent` | double | `2` | baryonification = true | Dimensionless collisionless relaxation exponent |
| `baryonification_concentration_norm` | double | `5` | baryonification = true | Illustrative c200c normalization; not a fitted relation |
| `baryonification_concentration_pivot_mass_msunh` | double | `1e+14` | baryonification = true | Concentration pivot mass (Msun/h) |
| `baryonification_concentration_mass_slope` | double | `-0.1` | baryonification = true | c=c0*(M200c/Mpivot)^slope*(1+z)^redshift_power |
| `baryonification_concentration_redshift_power` | double | `-1` | baryonification = true | Power of (1+z) in the concentration relation |
| `baryonification_fof_linking_length` | double | `0.2` | baryonification = true | FoF seed linking length / mean particle separation |
| `baryonification_fof_min_particles` | int | `20` | baryonification = true | Minimum particles in a FoF seed halo |
| `baryonification_fof_nmesh_max` | int | `0` | baryonification = true | Maximum FoF search mesh (0: automatic) |
| `baryonification_fof_buffer_mpch` | double | `3` | baryonification = true | Halo/SO search buffer (comoving Mpc/h); larger than halo radii |
| `baryonification_profile_radial_bins` | int | `2048` | baryonification = true | Number of positive profile-table radii |
| `baryonification_min_radius_over_r200` | double | `1e-06` | baryonification = true | First positive profile radius / R200c |
| `baryonification_max_radius_over_r200` | double | `30` | baryonification = true | Finite profile support / R200c; must be smaller than half the box |

## Halo finding

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `fof` | bool | `false` | always | Locate friends-of-friends halos at every output |
| `fof_nmin_per_halo` | int | `20` | fof = true | Minimum number of particles per halo (of one species with particle_baryons) |
| `fof_linking_length` | double | `0.2` | fof = true | The linking length in units of the mean particle separation (of one species with particle_baryons) |
| `fof_nmesh_max` | int | `0` | fof = true | Maximum grid size used to bin particles to speed up the linking (0: the code chooses) |
| `fof_buffer_length_mpch` | double | `3` | fof = true | Buffer region (larger than the largest halo) from neighbor tasks (Mpc/h). The code warns if halos reach its edge (they might then be cut off and found twice) |
| `fof_output_fileformat` | string | `"ascii"` | fof = true | fof: the halo catalogue halos_z<z>.txt (ascii, one row per halo) or halos_z<z>.hdf5 (HDF5, compile with USE_HDF5=true). Options: `ascii`, `HDF5` |
| `fof_massfunction_nbins` | int | `30` | fof = true | fof: number of logarithmic bins of the mass function |
| `fof_massfunction_Mmin` | double | `1e+10` | fof = true | fof: smallest mass of the mass function (Msun/h) |
| `fof_massfunction_Mmax` | double | `1e+16` | fof = true | fof: largest mass of the mass function (Msun/h) |
| `fof_so_definitions` | string list | `{}` | fof = true | fof: spherical overdensity masses around the FoF halos, e.g. {"200m", "500c", "vir"} (<Delta>m: Delta times the mean CDM+baryon density, <Delta>c: the critical density, vir: Bryan & Norman 1998). Empty: none. The spheres must fit in fof_buffer_length_mpch |
| `fof_so_grow_radius_factor` | double | `2` | fof = true | fof: Spherical overdensity: grow each sphere to this factor times its starting radius (1.5 R_200m of the FoF mass), doubled while the mean density inside is still above Delta, up to fof_buffer_length_mpch, and take the outermost crossing within it. 0: the whole buffer (then a small halo next to a cluster can get a mass larger than the cluster's, and it is much slower) |
| `fof_relaxed` | bool | `false` | fof = true | fof: relaxed FoF instead of standard FoF (Dai et al. 2019; FastPM's RFOF; see FriendsOfFriends/RelaxedFoF.md): a linking length that is longer for small halos, and rejection of fake halos by their velocity dispersion. fof_linking_length and fof_nmin_per_halo are then not used |
| `fof_relaxed_mode` | string | `"fastpm"` | fof = true and fof_relaxed = true | fastpm: the halo bins only, as FastPM (its parameters were fitted for this); paper: then shorter linking lengths (x 0.9 per pass) for the particles of rejected halos, as Algorithm 1 of the paper. Options: `fastpm`, `paper` |
| `fof_relaxed_l1` | double | `0.25` | fof = true and fof_relaxed = true | Linking length of the smallest halos: l1 - a1 / (1 + z) (units of the mean particle separation; FastPM's defaults are fitted to TNG300-2-Dark for FastPM with a mean separation of 0.3 Mpc/h and 40 steps) |
| `fof_relaxed_a1` | double | `0.012` | fof = true and fof_relaxed = true | See fof_relaxed_l1 |
| `fof_relaxed_l6` | double | `0.24` | fof = true and fof_relaxed = true | Linking length of the largest halos: max(l6 - a2 / (1 + z), fof_relaxed_linking_length_min); linear in the bin in between |
| `fof_relaxed_a2` | double | `0.06` | fof = true and fof_relaxed = true | See fof_relaxed_l6 |
| `fof_relaxed_linking_length_min` | double | `0.2` | fof = true and fof_relaxed = true | Smallest linking length of the largest halos (units of the mean particle separation) |
| `fof_relaxed_bin_edges` | int list | `{20, 40, 80, 160, 320}` | fof = true and fof_relaxed = true | Upper edges (particles) of the halo bins; the last bin has no upper edge |
| `fof_relaxed_nmin` | int | `8` | fof = true and fof_relaxed = true | Minimum number of particles per halo (of one species with particle_baryons) |
| `fof_relaxed_velocity_rejection` | bool | `true` | fof = true and fof_relaxed = true | Reject halos with a 3D velocity dispersion above r0(z) V0 (E(z) M / 1e15 Msun/h)^(1/3), V0 = 1100 km/s, r0 = b1 - b2 ln(1 + z) |
| `fof_relaxed_b1` | double | `7.02` | fof = true and fof_relaxed = true | See fof_relaxed_velocity_rejection |
| `fof_relaxed_b2` | double | `6.025` | fof = true and fof_relaxed = true | See fof_relaxed_velocity_rejection. With the defaults r0 is 0.40 at z = 2 and <= 0 for z > 2.2 (all halos rejected): they were fitted at z <= 2 |
| `fof_relaxed_r0_min` | double | `0` | fof = true and fof_relaxed = true | Floor of r0(z) (0: none, as FastPM) |

## Power-spectrum

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `pofk` | bool | `false` | always | Compute the power-spectrum at every output |
| `pofk_every_step` | bool | `true` | always | Write P(k) of the density field used for the force at every step (cheap; same grid and assignment as the force, the window is deconvolved): pofk_<name>_cb_z<z>.txt in output_folder |
| `pofk_subtract_shotnoise` | bool | `false` | pofk = true or pofk_every_step = true | Subtract shot-noise (pofk and pofk_every_step) |
| `pofk_nmesh` | int | *required* | pofk = true | Grid size |
| `pofk_interlacing` | bool | `false` | pofk = true | Use interlaced grids to reduce aliasing |
| `pofk_density_assignment_method` | string | `"CIC"` | pofk = true | Density assignment method. Options: `NGP`, `CIC`, `TSC`, `PCS`, `PQS` |

## Power-spectrum multipoles

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `pofk_multipole` | bool | `false` | always | Compute the redshift space multipoles P_ell(k) at every output |
| `pofk_multipole_nmesh` | int | *required* | pofk_multipole = true | Grid size |
| `pofk_multipole_interlacing` | bool | `false` | pofk_multipole = true | Use interlaced grids to reduce aliasing |
| `pofk_multipole_subtract_shotnoise` | bool | `false` | pofk_multipole = true | Subtract shot-noise from P0 |
| `pofk_multipole_ellmax` | int | `4` | pofk_multipole = true | Compute P_ell for ell = 0, 2, ..., ellmax |
| `pofk_multipole_density_assignment_method` | string | `"CIC"` | pofk_multipole = true | Density assignment method. Options: `NGP`, `CIC`, `TSC`, `PCS`, `PQS` |

## Bispectrum

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `bispectrum` | bool | `false` | always | Compute the bispectrum at every output |
| `bispectrum_nmesh` | int | *required* | bispectrum = true | Grid size |
| `bispectrum_nbins` | int | *required* | bispectrum = true | Number of k-bins (memory and time scale as nbins grids and nbins^3 integrals) |
| `bispectrum_density_assignment_method` | string | `"CIC"` | bispectrum = true | Density assignment method. Options: `NGP`, `CIC`, `TSC`, `PCS`, `PQS` |
| `bispectrum_interlacing` | bool | `true` | bispectrum = true | Use interlaced grids to reduce aliasing |
| `bispectrum_subtract_shotnoise` | bool | `false` | bispectrum = true | Subtract shot-noise |
| `bispectrum_shell_overlap_weights` | bool | `false` | bispectrum = true | Weight the Fourier cells by their volume overlap with the k-shells (continuous shells, as in CONCEPT) instead of 0/1 from the cell centre |
| `bispectrum_kmin` | double | `0` | bispectrum = true | Lower edge of the first k-bin (h/Mpc). If this or bispectrum_kmax is > 0 all bins have the same width; else the first and the last bin are half as wide as the others |
| `bispectrum_kmax` | double | `0` | bispectrum = true | Upper edge of the last k-bin (h/Mpc). 0: the Nyquist frequency of the grid |

## Potential gradient descent (PGD)

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `pgd` | bool | `false` | always | Potential gradient descent (Dai, Feng & Seljak 2018) at every output, on a copy of the particles: P(k) of the displaced particles in pofk_pgd_z<z>.txt (with pofk = true, the same settings) and their snapshot gadget_pgd_z<z> (with output_particles = true). The halos and the other outputs use the particles without PGD |
| `pgd_alpha` | double | `0` | pgd = true | The strength alpha at z = 0 (the normalisation 1.5 OmegaM of the paper); 0: calibrated against EuclidEmulator2 for COLA with a 2x CIC force grid and 40 steps (runs/pgd): 0.0044 (Delta / 0.977 Mpc/h)^2.69 with Delta the mean particle separation, fitted at Delta = 1 and 2 Mpc/h (rms of P/P_EE2 - 1 up to k_Ny 1.1-2.7% at z <= 1). The paper's fitting formula is for Delta <= 1 Mpc/h and FastPM |
| `pgd_alpha_a_power` | double | `-1.25` | pgd = true | alpha(a) = pgd_alpha a^pgd_alpha_a_power (-1.25: fitted with the calibrated pgd_alpha) |
| `pgd_klowpass` | double | `1.5` | pgd = true | k_l (h/Mpc) of the filter exp(-k_l^2/k^2) that removes the large scales |
| `pgd_khighpass` | double | `0` | pgd = true | k_s (h/Mpc) of the filter exp(-k^4/k_s^4) that removes the small scales; 0: 6 / Delta with Delta the mean particle separation in Mpc/h (fitted: 6 at 1 Mpc/h, 3 at 2 Mpc/h) |
| `pgd_nmesh` | int | `0` | pgd = true | Grid size of the PGD force; 0: 2 particle_Npart_1D (as fitted) |
| `pgd_density_assignment_method` | string | `"CIC"` | pgd = true | Density assignment method of the PGD force. Options: `NGP`, `CIC`, `TSC`, `PCS`, `PQS` |

## Velocity correction

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `velocity_kick` | bool | `false` | always | Velocity correction of PM halos (FML/Analysis/VelocityKick.h) at every output, on a copy of the particles and after pgd: P(k), P_ell(k) and snapshot of the copy (pofk_kick_z<z>.txt, pofk_multipole_kick_z<z>.txt, gadget_kick_z<z>; with the settings of pofk, pofk_multipole and output_particles). Needs fof = true, whose halo definition is used |
| `velocity_kick_mode` | string | `"apply"` | velocity_kick = true | apply: change the velocities with the table; measure: write the table of this (converged) simulation |
| `velocity_kick_table` | string | `""` | velocity_kick = true | The table to use (mode = apply), from mode = measure; <z> in the name is replaced by the redshift, e.g. velocity_kick_table_z<z>.txt |
| `velocity_kick_nparticle_edges` | double list | `{20, 50, 100, 300, 1000, 2000, 4000, 8000, 16000, 32000, 64000}` | velocity_kick = true | mode = measure: edges of the bins in the number of particles of the halo; the last bin is open |
| `velocity_kick_min_halos` | int | `10` | velocity_kick = true | Bins of the table with fewer halos use the next smaller bin (mode = apply) |
| `velocity_kick_max_sigma_ratio` | double | `2` | velocity_kick = true | Leave halos with a larger dispersion than this times the expected one (unbound groups) out of the mean profiles; 0: use all |
| `velocity_kick_correlation_length` | double | `0.1` | velocity_kick = true | Correlation length of the random velocities in a halo in units of R200m; 0: independent particles |
| `velocity_kick_field` | bool | `true` | velocity_kick = true | Also change the velocities of the particles outside halos |
| `velocity_kick_field_nmesh` | int | `0` | velocity_kick = true | Grid for the local density and mean velocity of the field; 0: one cell per particle |
| `velocity_kick_thin` | int | `1` | velocity_kick = true | mode = measure: use only every thin-th particle of the initial lattice in each direction (from the IDs), to get the table for a simulation with thin times the mean particle separation |
| `velocity_kick_seed` | int | `1234` | velocity_kick = true | Seed of the random velocities |
| `velocity_kick_sigma8` | double | `0` | velocity_kick = true | sigma8 at z = 0 of this simulation: stored in the table, and used to scale the table to this cosmology. 0: the field part of the table is not scaled (SimulationCode: from the initial power spectrum) |

## Hybrid bias spectra

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `hybridbias` | bool | `false` | always | Compute the hybrid bias (Lagrangian bias basis) spectra P_ab(k) at every output: the cross spectra of the operators 1, delta_L, delta_L^2, s^2, nabla^2 delta_L advected with the particles (Modi et al. 2020, Kokron et al. 2021). delta_L is the linear field of the IC scaled to the output redshift with the growth factor of the gravity model |
| `hybridbias_nmesh` | int | *required* | hybridbias = true | Grid size for the advected fields |
| `hybridbias_output_linear_field` | bool | `false` | hybridbias = true | Write the linear field delta_L(z_ini) on the particle lattice to hybridbias_linear_field_<name>.dat in output_folder (FML linear field file, ComputePowerSpectra/HybridBiasLinearFieldIO.h): the input of the hybrid bias spectra of SnapshotAnalyzer (hybridbias_linear_field_source = "file") |
| `hybridbias_rsd` | bool | `false` | hybridbias = true | Also the redshift-space multipoles P_ab^l(k) of the spectra (the operators assigned at the redshift-space positions of the particles, mean over the three axes): hybridbias_rsd_z<z>.txt. With hybridbias_zeldovich_field / hybridbias_zeldovich / hybridbias_oneloop also the Zel'dovich field (hybridbias_rsd_zeldovichfield_z<z>.txt), its exact mean (hybridbias_rsd_zeldovich_z<z>.txt), the control variate (hybridbias_rsd_cv_z<z>.txt) and the one-loop LPT prediction with EdS kernels (hybridbias_rsd_oneloop_z<z>.txt), with the growth rate f at k = 0.01 h/Mpc (ComputePowerSpectra/HYBRID_BIAS_RSD.md) |
| `hybridbias_rsd_ellmax` | int | `4` | hybridbias = true | The largest multipole of the redshift-space spectra (even) |
| `hybridbias_noperators` | int | `5` | hybridbias = true | Use the first noperators of (1, delta, delta^2, s^2, nabla^2 delta): 15 spectra for 5 |
| `hybridbias_density_assignment_method` | string | `"CIC"` | hybridbias = true | Density assignment method. Options: `NGP`, `CIC`, `TSC`, `PCS`, `PQS` |
| `hybridbias_interlacing` | bool | `true` | hybridbias = true | Use interlaced grids to reduce aliasing |
| `hybridbias_subtract_shotnoise` | bool | `false` | hybridbias = true | Subtract the Poisson shot noise mean(w_a w_b)/Npart (the usual basis spectra keep it) |
| `hybridbias_smoothing_scale` | double | `0` | hybridbias = true | Smooth the linear field with this scale (Mpc/h) before forming the operators (0: none) |
| `hybridbias_smoothing_filter` | string | `"gaussian"` | hybridbias = true | The smoothing filter. Options: `tophat`, `sharpk`, `gaussian` |
| `hybridbias_kcut_over_nyquist` | double | `1` | hybridbias = true | Keep only the modes with k < this times the Nyquist frequency of the particle lattice in the linear field (a spherical cut, so the operators are isotropic as assumed in the LPT prediction). 0: keep all the modes of the lattice grid (a cube) |
| `hybridbias_zeldovich` | bool | `false` | hybridbias = true | Also write the Zel'dovich (resummed 1LPT) prediction of the spectra with the same cut and smoothing of the operators: hybridbias_zeldovich_z<z>.txt |
| `hybridbias_zeldovich_field` | bool | `false` | hybridbias = true | Also write the spectra of the Zel'dovich field of the same initial conditions (the lattice moved with the 1LPT displacement of the linear field at the output, with the same operator weights): hybridbias_zeldovichfield_z<z>.txt. With the Zel'dovich prediction (hybridbias_zeldovich, the mean of these spectra) this is the control variate of Kokron et al. 2022: P_cv = P - beta (P_zeldovichfield - P_zeldovich) has the same mean as P and much less sample variance on large scales |
| `hybridbias_zeldovich_field_only` | bool | `false` | hybridbias = true | No time stepping: generate the initial conditions and write only the spectra of their Zel'dovich field at the output redshifts (as hybridbias_zeldovich_field). Cheap: for the mean of the control variate over many realizations in the same box, or for adding the control variate to existing runs (same seed and IC settings) |
| `hybridbias_oneloop` | bool | `false` | hybridbias = true | Also write the one-loop LPT (CLEFT) prediction of the spectra (no counterterms): hybridbias_oneloop_z<z>.txt |
| `hybridbias_lpt_kmin` | double | `0` | hybridbias = true | Lower limit (h/Mpc) of the k-integrals of the LPT predictions (0: the start of the linear P(k) table, or 1e-5). The box has no modes below its fundamental mode |
| `hybridbias_zeldovich_cv_beta_k0` | double | `0.618` | hybridbias = true | The coefficient of the Zel'dovich control variate written to hybridbias_cv_z<z>.txt (with hybridbias_zeldovich_field and hybridbias_zeldovich): beta(k) = [1 - tanh((k - k0) / dk)] / 2 (Kokron et al. 2022, Eq. 4.7) with k0 (h/Mpc) this. 0: beta = 1 |
| `hybridbias_zeldovich_cv_beta_dk` | double | `0.167` | hybridbias = true | The width dk (h/Mpc) of beta(k) of the Zel'dovich control variate (see hybridbias_zeldovich_cv_beta_k0) |
| `hybridbias_oneloop_kernels` | string | `"EdS"` | hybridbias = true | The kernels of the one-loop prediction. EdS: the Einstein-de Sitter kernels with the linear P(k) of the gravity model. model: the scale- and time-dependent LPT kernels of the gravity model (f(R) and DGP with their screening if gravity_model_screening, the other models from G_eff(k,a) without screening, LCDM for GR). Options: `EdS`, `model` |

## Images

| Parameter | Type | Default | Used when | Description |
|---|---|---|---|---|
| `images` | bool | `false` | always | Draw PNG images of fields at every output: a slab projected along an axis (image_<field>_z<z>.png in the snapshot folder) |
| `images_fields` | string list | `{density}` | images = true | The fields to draw, e.g. {"density", "velocity_divergence"}: density (1 + delta of the particles, log colours), velocity_divergence (-div v / (a H) = f delta in linear theory); SimulationCode also neutrinos (delta_nu), baryons_minus_cdm (delta_b - delta_c) and fifth_force (|F_5th| / |F_Newton|) |
| `images_nmesh` | int | `256` | images = true | Grid size of the fields |
| `images_npix` | int | `0` | images = true | Pixels per side of the images (0: nmesh) |
| `images_axis` | int | `2` | images = true | Projected along this axis (0, 1, 2: x, y, z) |
| `images_slab_center` | double | `0.5` | images = true | Centre of the projected slab along the axis (units of the box) |
| `images_slab_thickness` | double | `0.1` | images = true | Thickness of the projected slab (units of the box; 1: the whole box). The image is the mean over it |
| `images_density_assignment_method` | string | `"CIC"` | images = true | Density assignment method (NGP, CIC, TSC, PCS, PQS) |
| `images_colormap` | string | `""` | images = true | Colour map for all fields (magma, inferno, viridis, plasma, cividis, coolwarm, grey, cubehelix; _r reverses). Empty: each field its own (density magma, signed fields coolwarm) |
| `images_npy` | bool | `false` | images = true | Also write the projected values as .npy files (for numpy) |

## Options with separate particle species

Not everything is implemented yet for CDM and baryons as separate particles (`particle_baryons`) and for neutrino particles (`particle_neutrinos`). The code stops with a message if one of these is not satisfied (generated from `species_requirements()` in `src/SimulationParameters.h`):

| Needs | `particle_baryons` | `particle_neutrinos` |
|---|---|---|
| `timestep_method = Quinn` (the relativistic factors of each neutrino are applied on the plain kick and drift; FastPM, Tassev and BullFrog take their factors from the growth of a cold fluid, which the free-streaming neutrinos do not follow) |  | yes |
| `simulation_use_cola = false` (the LPT frame of the CDM+baryons does not describe the neutrinos: their thermal motion is not small relative to it) |  | yes |
| `timestep_method` other than `Tassev` with COLA (the modified Tassev operators get the baryon-CDM relative velocity wrong: +30% in P_b-c with 20 linear steps) | yes |  |
| `simulation_cola_LPT_order` <= `ic_LPT_order` (with COLA) | yes |  |
| `simulation_enforce_LPT_trajectories = false` | yes | yes |
| `ic_type_of_input = camb`, `class`, `internal` or `tables` (species transfers at zini) | yes | yes |
| `ic_random_field_type = gaussian` or `nongaussian` | yes | yes |
| `ic_LPT_order = 1` or `2` | yes |  |
| `force_linear_massive_neutrinos = false` (the particles replace the linear neutrinos) |  | yes |
| `force_density_method = assignment` or `nufft` (not the sheet densities) | yes | yes |
| `force_nbody_gauge = false` | yes | yes |
| `lightcone = false` | yes | yes |
| `pofk_multipole = false` | yes | yes |
| `bispectrum = false` | yes | yes |
| `pgd = false` (PGD is applied to one set of particles) | yes | yes |
| `velocity_kick = false` (applied to one set of particles) | yes | yes |
| `hybridbias = false` | yes |  |
