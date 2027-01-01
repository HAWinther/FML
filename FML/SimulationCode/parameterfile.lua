------------------------------------------------------------
-- Simulation parameter file
-- This is a LUA script so you can write simple code
-- and use parameter names to set other parameters
-- See PARAMETERS.md (or run ./nbody --parameters) for all the parameters
-- and what the standard value is. Every parameter is listed below (with its
-- default value unless the comment says otherwise); a parameter inside an
-- "if" block is only read when that condition holds
-- Include other paramfile into this: dofile("param.lua")
------------------------------------------------------------

-- Don't allow any parameters to take optional values?
-- If so we have to provide every parameter that is used (except the experimental
-- ones, which always take their default). If not most of the parameters below
-- don't have to be provided and the default values are used instead (see PARAMETERS.md)
all_parameters_must_be_in_file = true

------------------------------------------------------------
-- Simulation options
------------------------------------------------------------
-- Label
simulation_name = "TestSim"
-- Boxsize of simulation in Mpc/h
simulation_boxsize = 512.0

------------------------------------------------------------
-- COLA
------------------------------------------------------------
-- Use the COLA method
simulation_use_cola = true
-- If the growth is scale-dependent (massive neutrinos, k-dependent gravity models): use
-- scale-dependent COLA. If false we use the k=0 limit of the growth factors when doing COLA.
-- With scale-independent growth it is set to false (standard COLA gives the same result, faster)
simulation_use_scaledependent_cola = false
-- How FFTW plans the transforms: estimate (no planning), measure, patient
-- or exhaustive (time the candidate algorithms: faster transforms, slower start).
-- The plans made are written to fftw_wisdom_[simulation_name].txt in the
-- output folder: give that file below to skip the planning in later runs
simulation_fftw_planner = "estimate"
-- FFTW wisdom (plans) to read at the start ("" = none)
simulation_fftw_wisdom_file = ""
-- Let the particles follow the LPT trajectories during the simulation
-- i.e. we do not compute any forces
-- NB: for normal simulations make sure this is set to false
if simulation_use_cola then
  simulation_enforce_LPT_trajectories = false

  -- The LPT order of COLA: 1 = 1LPT, 2 = 2LPT. Has to be <= ic_LPT_order
  -- If < 1 then we turn off COLA
  simulation_cola_LPT_order = 2
end

------------------------------------------------------------
-- Choose the cosmology 
------------------------------------------------------------
-- Cosmology: LCDM, w0waCDM, DGP, JBD, Quintessence, EDE, DarkScattering, CovariantDarkScattering, CoupledQuintessence,
-- FadingDarkSector, IDE, CubicGalileon, Horndeski, Tabulated ... add your own ...
cosmology_model = "LCDM"
--- CDM density
cosmology_OmegaCDM = 0.2685
--- Baryon density
cosmology_Omegab = 0.049
-- Massive neutrino density (3 equal masses)
cosmology_OmegaMNu = 0.0
-- Or the masses of the (up to 3) neutrinos in eV, e.g. {0.0, 0.0086, 0.05} (instead of cosmology_OmegaMNu,
-- which must then be 0; 0 or not listed: massless). Empty: 3 equal masses from cosmology_OmegaMNu
cosmology_neutrino_masses_eV = {}
-- Curvature parameter (-k/H0^2)
cosmology_OmegaK = 0.0
-- Effective number of relativistic species
cosmology_Neffective = 3.046
-- Temperature of CMB today
cosmology_TCMB_kelvin = 2.7255
-- Hubble parameter
cosmology_h = 0.671
-- Primordial amplitude
cosmology_As = 2.215e-9 
-- Spectral index
cosmology_ns = 0.966
-- Pivot scale in 1/Mpc
cosmology_kpivot_mpc = 0.05

-- The w0wa parametrization
if cosmology_model == "w0waCDM" then 
  cosmology_w0 = -1.0
  cosmology_wa = 0.0
  -- Dark-energy perturbations (only for ic_type_of_input = "internal"): 1 PPF, 2 fluid (w must not reach -1), 0 none,
  -- and the rest-frame sound speed squared
  cosmology_w0wa_perturbations = 1
  cosmology_w0wa_cs2 = 1.0
end

-- Quintessence
if cosmology_model == "Quintessence" then
  -- V = V0 u(phi) with phi in units of Mpl: exponential, inverse_power_law, pngb, hilltop
  -- (V0 is found so that we get the dark energy density today)
  cosmology_quintessence_potential = "exponential"
  -- Initial field value and dphi/dlna (deep in the radiation era)
  cosmology_quintessence_phi_ini = 0.0
  cosmology_quintessence_dphidlna_ini = 0.0
  -- exponential: u = exp(-lambda phi)
  cosmology_quintessence_lambda = 1.0
  -- inverse_power_law: u = phi^-alpha (needs phi_ini > 0)
  cosmology_quintessence_alpha = 1.0
  -- pngb: u = 1 + cos(phi/f)
  cosmology_quintessence_f = 1.0
  -- hilltop: u = (1 - (phi/mu)^p)^2
  cosmology_quintessence_mu = 1.0
  cosmology_quintessence_p = 2.0
end
if cosmology_model == "EDE" then
  -- Axion-like early dark energy V = m^2 f^2 (1 - cos(phi/f))^n (+ a cosmological constant)
  -- The maximum of rho_EDE/rho_total and the redshift where it happens
  cosmology_ede_fEDE = 0.1
  cosmology_ede_zc = 3500.0
  -- The initial angle phi_ini/f and the power n
  cosmology_ede_theta_ini = 2.8
  cosmology_ede_n = 3.0
end
if cosmology_model == "DarkScattering" then
  -- Dark matter - dark energy scattering: wCDM with w = cosmology_ds_w and xi = sigma_D / m_c in barn/GeV
  -- (a velocity friction of the dark matter); cs2 only for the IC from the internal solver
  cosmology_ds_w = -0.9
  cosmology_ds_xi = 10.0
  cosmology_ds_cs2 = 1.0
end
if cosmology_model == "CovariantDarkScattering" then
  -- The covariantised dark Thomson-like scattering Q^mu = alpha_bar (u_DE^mu - u_c^mu): wCDM with w = cosmology_ds_w and
  -- the dark-matter drag alpha a^3 / (Omega_cdm E(a)) per ln a (alpha = 8 pi G alpha_bar / (3 H0^3)); cs2 only for
  -- the IC from the internal solver
  cosmology_ds_w = -0.98
  cosmology_cds_alpha = 1.0
  cosmology_ds_cs2 = 1.0
end
if cosmology_model == "CoupledQuintessence" then
  -- A scalar field with V ~ exp(-lambda phi) coupled to the CDM (CDM mass ~ exp(-beta phi)): the background.
  -- Needs gravity_model = "CoupledQuintessence" (the CDM feels G (1 + 2 beta^2) from the CDM and the velocity term
  -- +beta phi' v)
  cosmology_cq_lambda = 0.5
  cosmology_cq_beta = 0.05
end
if cosmology_model == "FadingDarkSector" then
  -- The Fading Dark Sector (Obied, Vafa & Wu, arXiv:2611.17422): V_DE ~ exp(-c phi), m_DM ~ exp(-c' phi). The same
  -- model as CoupledQuintessence with lambda = c, beta = c'. Needs gravity_model = "FadingDarkSector" (or
  -- "CoupledQuintessence"). The paper's best fit (CMB + DESI + DES-Dovekie):
  cosmology_fds_c = -0.85
  cosmology_fds_cprime = 0.05
end
if cosmology_model == "IDE" then
  -- Interacting dark energy: the energy exchange Q = xi H rho_DE along the dark-matter 4-velocity (xi > 0: energy flows
  -- to the dark matter), a dark energy with constant w. Needs xi / (3 (1 + w)) <= 0. The CDM particles carry their own
  -- masses (they change with the volume of the particle); cs2 only for the IC from the internal solver
  cosmology_ide_w = -0.9
  cosmology_ide_xi = -0.1
  cosmology_ide_cs2 = 1.0
end
-- CubicGalileon: the cubic Galileon on its tracker (no parameters; use it with gravity_model = "CubicGalileon")
-- Horndeski: a reduced Horndeski theory (K(phi, X), G3(phi, X), G4(phi)) from the table of
-- scripts/horndeski_frontend.py (made for the cosmology here: OmegaM, h, TCMB, Neff); use it with gravity_model =
-- "Horndeski". The internal Einstein-Boltzmann solver (ic_type_of_input = "internal") has its alphas
if cosmology_model == "Horndeski" then
  cosmology_horndeski_filename = "input/horndeski/cubic_galileon_gravity.txt"
end
if cosmology_model == "Tabulated" then
  -- The background from a file: H (columns z, H/H0), CLASS (a CLASS background file) or w (columns a, w(a))
  cosmology_tabulated_filename = "input/class_background_w0wa.dat"
  cosmology_tabulated_format = "CLASS"
end
-- DGP self-accelerating background: Omega_rc = 1/(4 rc^2 H0^2). A cosmological constant makes up E(0) = 1
-- (a warning if it is not zero; no dark energy for Omega_rc = (1 - Omega_matter - Omega_radiation)^2/4)
if cosmology_model == "DGP" then 
  cosmology_dgp_OmegaRC = 0.11642
end

-- Jordan-Brans-Dicke. Connection to the hi-class implementation:
-- If hi-class is run with M_pl_today_smg = ... and normalize_G_NR = no then we should use:
-- cosmology_JBD_wBD = 100.0
-- cosmology_JBD_GeffG_today = (4+2*cosmology_JBD_wBD)/(3+2*cosmology_JBD_wBD) / M_pl_today_smg
-- cosmology_JBD_density_parameter_definition = "hi-class"
-- If we run hi-class with normalize_G_NR = yes then we need
-- cosmology_JBD_wBD = 100.0
-- cosmology_JBD_GeffG_today = 1.0
-- cosmology_JBD_density_parameter_definition = "hi-class"
if cosmology_model == "JBD" then 
  -- The JBD parameter (wBD -> infty gives us GR)
  cosmology_JBD_wBD = 100.0 
  -- The value of G today ("should" by unity). We have G_N = G / phi_* where phi_* = (4+2w)/(3+2w).
  -- G_today = G/phi(a=1) so GeffG_today = phi_*/phi(a=1) so if GeffG_today != 1.0
  -- we effectively have a different Newtons constant
  cosmology_JBD_GeffG_today = 1.0
  -- Density parameter definition Omega = 8pi G_* rho / 3H0^2
  -- Different choices for G_* (Gbare, Gnewton, Gtoday, hi-class)
  cosmology_JBD_density_parameter_definition = "hi-class"
end

------------------------------------------------------------
-- Choose the gravity model
------------------------------------------------------------
-- Gravity model: GR, f(R), DGP, CubicGalileon, Horndeski, JBD, Symmetron, Dilaton, mbeta, mu, CoupledQuintessence,
-- FadingDarkSector ...
-- add your own ...
-- (JBD needs cosmology_model = "JBD": it takes phi(a) from the background; CoupledQuintessence goes together with
-- cosmology_model = "CoupledQuintessence": the force and velocity term of the coupled CDM; FadingDarkSector is the
-- same with cosmology_model = "FadingDarkSector")
gravity_model = "GR"

-- Poisson equation with G_eff/G = mu(a,k), no screening
if gravity_model == "mu" then
  -- DE: mu = 1 + mu0 Omega_DE(a)/Omega_DE(a=1)
  -- BZ: mu = (1 + beta1 lambda1^2 k^2 a^s) / (1 + lambda1^2 k^2 a^s) (Bertschinger & Zukin 2008)
  -- table: mu(a) or mu(a,k) from a file
  gravity_model_mu_parametrization = "DE"
  if gravity_model_mu_parametrization == "DE" then
    gravity_model_mu_mu0 = 0.0
  end
  if gravity_model_mu_parametrization == "BZ" then
    -- {beta1, lambda1 (Mpc/h), s} (k in h/Mpc)
    gravity_model_mu_BZ_params = {1.0, 0.0, 4.0}
  end
  if gravity_model_mu_parametrization == "table" then
    -- Rows "a mu" or "a k mu" (k in h/Mpc, a regular grid in a and k; e.g. from hi_class)
    gravity_model_mu_filename = "mu_of_a_k.txt"
  end
end

-- (m(a),beta(a)) models
if gravity_model == "mbeta" then 
  
  -- The parameters defining m(a) and beta(a)
  -- In this example implementation we have beta(a) = beta0 a^n, m(a) = m0*H0*a^m
  -- where (beta0, n, m0, m) are the parameters
  gravity_model_mbeta_params = {0.5, 0.0, 1e3, -2.0}

  -- Approximate screening model (otherwise linear)
  gravity_model_screening = true
  -- Screening efficiency (1.0 is standard)
  -- This can be used to increase or decrease the amount of screening if using gravity_model_screening
  gravity_model_screening_efficiency = 1.0
  -- Combine screened solution with linear solution to enforce correct
  -- linear evolution on large scales
  gravity_model_screening_enforce_largescale_linear = true
  -- The fourier scale for which we use the linear solution for k < k*
  -- and the screened solution for k > k*
  gravity_model_screening_linear_scale_hmpc = 0.1

end

-- Hu-Sawicky f(R) model
if gravity_model == "f(R)" then 
  -- f_R0 value
  gravity_model_fofr_fofr0 = 1e-5
  -- The index n
  gravity_model_fofr_nfofr = 1.0
  -- Solve exact f(R) equation using the multigridsolver (slow and mainly for testing)
  -- This option takes precedent over the approximate screening model below if both are set
  gravity_model_fofr_exact_solution = false
  -- The field the multigrid solver solves for: "sqrt" (sqrt|f_R|, robust; the default) or "log" (ln|f_R|, the
  -- original method, can give NaN for small f_R0 or at high redshift)
  gravity_model_fofr_multigrid_method = "sqrt"
  -- Approximate screening model (otherwise linear)
  gravity_model_screening = true
  -- Screening efficiency (1.0 is standard)
  -- This can be used to increase or decrease the amount of screening if using gravity_model_screening
  gravity_model_screening_efficiency = 1.0
  -- Combine screened solution with linear solution to enforce correct
  -- linear evolution on large scales
  gravity_model_screening_enforce_largescale_linear = true
  -- The fourier scale for which we use the linear solution for k < k*
  -- and the screened solution for k > k*
  gravity_model_screening_linear_scale_hmpc = 0.1

  -- Options for the multigrid solver in case we solve exact equation:
  multigrid_solver_residual_convergence = 1e-7
  -- How many Newton-Gauss-Seidel sweeps to do every level
  multigrid_nsweeps = 3
  -- In some cases the multigrid solver fails if we are not close to the
  -- solution before starting multigrid. Increase this if so
  multigrid_nsweeps_first_step = 5
end

-- Symmetron model
if gravity_model == "Symmetron" then 
  -- Symmetry breaking scalefactor (no fifth-force for a < assb)
  gravity_model_symmetron_assb = 0.333
  -- Coupling strength relative to gravity
  gravity_model_symmetron_beta = 1.0
  -- Range of force in vacuum (Mpc/h)
  gravity_model_symmetron_L_mpch = 1.0
  -- The powers in V = -(phi/phi_*)^N / N + (phi/phi_*)^M / M, beta(phi) ~ phi^(N-1) (even integers, M > N >= 2;
  -- Brax et al. 2012). (2, 4) is the original symmetron
  gravity_model_symmetron_N = 2
  gravity_model_symmetron_M = 4
  -- Solve exact symmetron equation using the multigridsolver (slow and mainly for testing)
  -- This option takes precedent over the approximate screening model below if both are set
  gravity_model_symmetron_exact_solution = false
  -- Approximate screening model (otherwise linear)
  gravity_model_screening = false
  -- Screening efficiency (1.0 is standard)
  -- This can be used to increase or decrease the amount of screening if using gravity_model_screening
  gravity_model_screening_efficiency = 1.0
  -- Combine screened solution with linear solution to enforce correct
  -- linear evolution on large scales
  gravity_model_screening_enforce_largescale_linear = false
  -- The fourier scale for which we use the linear solution for k < k*
  -- and the screened solution for k > k*
  gravity_model_screening_linear_scale_hmpc = 0.1

  -- Options for the multigrid solver in case we solve exact equation:
  multigrid_solver_residual_convergence = 1e-7
  -- How many Newton-Gauss-Seidel sweeps to do every level
  multigrid_nsweeps = 3
  -- In some cases the multigrid solver fails if we are not close to the
  -- solution before starting multigrid. Increase this if so
  multigrid_nsweeps_first_step = 5
end

-- The (generalised) environment-dependent dilaton (Brax, Davis, Li, Winther & Zhao 2012, arXiv:1206.3568)
-- A(phi) = 1 + A2 phi^2 / (2 Mpl^2), m(a) = m0 a^-r, beta(a) = beta0 exp[s (a^(2r-3) - 1) / (2r-3)], s = 9 OmegaM A2 xi^2
if gravity_model == "Dilaton" then
  -- A2 (>> 1). The screening threshold is Phi_crit = 1 / (2 A2)
  gravity_model_dilaton_A2 = 5e5
  -- The coupling today
  gravity_model_dilaton_beta0 = 0.5
  -- The index r in m(a) = m0 a^-r (r <= 3/2; 3/2 is the original dilaton)
  gravity_model_dilaton_r = 1.0
  -- xi = H0/m0: the range of the fifth force today is 2998 xi Mpc/h
  gravity_model_dilaton_xi = 1e-3
  -- Solve exact dilaton equation using the multigridsolver (slow and mainly for testing)
  -- This option takes precedent over the approximate screening model below if both are set
  gravity_model_dilaton_exact_solution = false
  -- Approximate screening model (otherwise linear)
  gravity_model_screening = true
  -- Screening efficiency (1.0 is standard)
  -- This can be used to increase or decrease the amount of screening if using gravity_model_screening
  gravity_model_screening_efficiency = 1.0
  -- Combine screened solution with linear solution to enforce correct
  -- linear evolution on large scales
  gravity_model_screening_enforce_largescale_linear = true
  -- The fourier scale for which we use the linear solution for k < k*
  -- and the screened solution for k > k*
  gravity_model_screening_linear_scale_hmpc = 0.1

  -- Options for the multigrid solver in case we solve exact equation:
  multigrid_solver_residual_convergence = 1e-7
  -- How many Newton-Gauss-Seidel sweeps to do every level
  multigrid_nsweeps = 3
  -- In some cases the multigrid solver fails if we are not close to the
  -- solution before starting multigrid. Increase this if so
  multigrid_nsweeps_first_step = 5
end

-- The normal branch of DGP (nDGP), on any background (e.g. LCDM). The self-accelerating
-- background is cosmology_model = "DGP"
if gravity_model == "DGP" then 
  -- The cross-over scale rc*H0/c
  gravity_model_dgp_rcH0overc = 1.0
  -- Solve exact DGP equation using the multigridsolver (slow and mainly for testing)
  -- This option takes precedent over the approximate screening model below if both are set
  -- NB: this is not always easy to get to work, its a tricky equation, and might saturate at
  -- a given residual level (and then you will have to reduce the epsilon and deem that to be converged)
  gravity_model_dgp_exact_solution = false
  -- Approximate screening model (otherwise linear)
  gravity_model_screening = true
  -- For screening approx: smoothing filter for density (tophat, gaussian, sharpk)
  gravity_model_dgp_smoothing_filter = "tophat"
  -- For screening approx: smoothing scale R/boxsize (0: no smoothing; 1 smooths over the whole box,
  -- which makes the screening very weak), e.g. 1.0 / simulation_boxsize for R = 1 Mpc/h
  gravity_model_dgp_smoothing_scale_over_boxsize = 0.0
  -- Screening efficiency (1.0 is standard)
  -- This can be used to increase or decrease the amount of screening if using gravity_model_screening
  gravity_model_screening_efficiency = 1.0
  -- Combine screened solution with linear solution to enforce correct
  -- linear evolution on large scales
  gravity_model_screening_enforce_largescale_linear = true
  -- The fourier scale for which we use the linear solution for k < k*
  -- and the screened solution for k > k*
  gravity_model_screening_linear_scale_hmpc = 0.1
  
  -- Options for the multigrid solver in case we solve exact equation:
  multigrid_solver_residual_convergence = 1e-4
  -- How many Newton-Gauss-Seidel sweeps to do every level
  multigrid_nsweeps = 2
  -- In some cases the multigrid solver fails if we are not close to the
  -- solution before starting multigrid. Increase this if so
  multigrid_nsweeps_first_step = 2
end

-- The cubic Galileon (needs cosmology_model = "CubicGalileon"): the DGP equation with the Galileon's r_c(a), beta(a)
if gravity_model == "CubicGalileon" then
  -- Solve the exact equation with DGP's multigrid solver (slow and mainly for testing)
  gravity_model_cubic_galileon_exact_solution = false
  -- Approximate screening model (otherwise linear)
  gravity_model_screening = true
  -- For screening approx: smoothing filter for density (tophat, gaussian, sharpk) and the smoothing scale R/boxsize
  gravity_model_cubic_galileon_smoothing_filter = "tophat"
  gravity_model_cubic_galileon_smoothing_scale_over_boxsize = 0.0
  gravity_model_screening_efficiency = 1.0
  gravity_model_screening_enforce_largescale_linear = true
  gravity_model_screening_linear_scale_hmpc = 0.1
  -- Options for the multigrid solver in case we solve exact equation:
  multigrid_solver_residual_convergence = 1e-5
  multigrid_nsweeps = 3
  multigrid_nsweeps_first_step = 20
end

-- Generic reduced Horndeski (K(phi, X), G3(phi, X), G4(phi)): the table of scripts/horndeski_frontend.py. Use it with
-- cosmology_model = "Horndeski" (or "Tabulated" with cosmology_tabulated_format = "H" and the frontend's
-- _background.txt)
if gravity_model == "Horndeski" then
  -- The table ("": that of cosmology_model = "Horndeski")
  gravity_model_horndeski_filename = ""
  -- Solve the exact equation with DGP's multigrid solver (slow and mainly for testing; needs r_c^2 > 0)
  gravity_model_horndeski_exact_solution = false
  -- Approximate screening model (otherwise linear)
  gravity_model_screening = true
  gravity_model_horndeski_smoothing_filter = "gaussian"
  gravity_model_horndeski_smoothing_scale_over_boxsize = 0.0
  gravity_model_screening_efficiency = 1.0
  gravity_model_screening_enforce_largescale_linear = true
  gravity_model_screening_linear_scale_hmpc = 0.1
  multigrid_solver_residual_convergence = 1e-5
  multigrid_nsweeps = 3
  multigrid_nsweeps_first_step = 20
end

-- The multigrid solver of the exact equations (f(R), Symmetron, Dilaton, DGP, CubicGalileon, Horndeski with
-- *_exact_solution = true)
if gravity_model_fofr_exact_solution or gravity_model_symmetron_exact_solution or gravity_model_dilaton_exact_solution or gravity_model_dgp_exact_solution or gravity_model_cubic_galileon_exact_solution or gravity_model_horndeski_exact_solution then
  -- Converged when the rms residual is below multigrid_solver_residual_convergence (residual) or below it times
  -- the rms of the linear source of the equation (relative; the residual scale changes a lot during a simulation)
  multigrid_convergence_criterion = "residual"
  if gravity_model == "CubicGalileon" or gravity_model == "Horndeski" then
    multigrid_convergence_criterion = "relative"
  end
  -- Solve the field equation on a grid coarser by this factor than the force grid (1: the force grid)
  multigrid_coarse_factor = 1
  -- With multigrid_coarse_factor > 1: the density on the coarse grid is its Fourier modes below the coarse
  -- Nyquist frequency (sharpk) or a CIC deposit of the force-grid cells (cic; conserves the mass)
  multigrid_coarse_restriction = "sharpk"
  -- Solve the field equation only below this redshift (< 0: at all redshifts)...
  multigrid_start_redshift = -1.0
  -- The dilaton: only below z ~ 3-5 (beta(a) << 1 before anyway). At high redshift the field varies by
  -- e^(+-40) between the empty and full cells of the particle lattice and the solver does not converge
  if gravity_model == "Dilaton" then
    multigrid_start_redshift = 4.0
  end
  -- ...and above it use the linear fifth force (linear) or none (GR)
  multigrid_force_before_start = "linear"
  -- DGP, CubicGalileon, Horndeski: the stencil of the mixed derivatives in the nonlinear term. standard: the wide
  -- central differences of ECOSMOG (gives a constant 0.2-0.6% suppression of P(k) on the largest scales, a
  -- discretisation artefact); plaquette: an exact total derivative on the lattice like the continuum term
  multigrid_dgp_cross_stencil = "standard"
end

------------------------------------------------------------
-- Particles
------------------------------------------------------------
-- Number of CDM+b particles per dimension
particle_Npart_1D = 128
-- Factor of how many more particles to allocate space
particle_allocation_factor = 1.25
-- Reorder the particles in memory by position every this many steps (faster density assignment and
-- force interpolation once the particles have moved far from the lattice; 0: never)
particle_sort_every_nsteps = 0
-- CDM and baryons as two sets of particles (particle_Npart_1D^3 of each)? Needs ic_type_of_input = camb, class, internal or tables
particle_baryons = false
-- Start the baryons from the same lattice as the CDM (same, recommended) or offset by half a particle spacing (offset)
particle_baryon_lattice = "same"
-- How the baryon-CDM relative density is set up: displacement (each species displaced by its own linear field),
-- mass (common displacements and velocities, the relative mode in the particle masses; exact at z = 0 in linear
-- theory) or mass_ini (common displacements, masses from zini, own velocities). The mass modes need lattice = same
particle_baryon_relative_mode = "displacement"
-- Massive neutrinos as particles with the delta-f method? Needs massive neutrinos, ic_type_of_input = camb, class, internal or tables
-- (accurate neutrino transfer functions up to zini, see scripts/make_camb_transfer_tables.py), timestep_method = Quinn
-- and force_linear_massive_neutrinos = false
particle_neutrinos = false
-- Number of neutrino particles per dimension (0: particle_Npart_1D)
particle_neutrino_Npart_1D = 0
-- Use the delta-f weights (false: plain particles, much noisier)
particle_neutrino_deltaf = true

------------------------------------------------------------
-- Output
------------------------------------------------------------
-- List of output redshifts
output_redshifts = {0.0}
-- Output particles?
output_particles = true
-- Fileformat: GADGET (binary), HDF5 (GADGET HDF5, compile with USE_HDF5=true)
output_fileformat = "GADGET"
-- Output folder
output_folder = "output"

------------------------------------------------------------
-- Time-stepping
------------------------------------------------------------
-- Number of steps between the outputs (in output_redshifts). 
-- If only one number in the list then its the total number of steps 
timestep_nsteps = {10}
-- The time-stepping method: Quinn, Tassev (for COLA), FastPM or BullFrog (not with COLA)
-- FastPM and BullFrog need far fewer steps than Quinn when not using COLA
timestep_method = "Quinn"
-- For Tassev: the nLPT parameter
timestep_cola_nLPT = -2.5
-- The time-stepping algorithm: KDK
timestep_algorithm = "KDK"

-- Spacing of the time-steps in 'a' is: linear, logarithmic, powerlaw or growthfactor (uniform in D(a),
-- recommended for BullFrog)
timestep_scalefactor_spacing = "linear"
if timestep_scalefactor_spacing == "powerlaw" then
  timestep_spacing_power = 1.0
end
-- Experimental, FastPM: a kick factor per k so that a scale-dependent linear growth D(k, a) (G_eff(k, a), massive
-- neutrinos) is followed exactly for any step size (see src/ScaleDependentKick.h)
if timestep_method == "FastPM" then
  timestep_scaledependent_kick = false
end

------------------------------------------------------------
-- Initial conditions
------------------------------------------------------------
-- The random seed
ic_random_seed = 1234
-- The random generator: MT19937 (the default) or GSL (gsl_rng_ranlxd1 as used in 2LPTic, for comparisons)
ic_random_generator = "GSL"
-- Fourier mode sampling: ngenic (the legacy line seeds, the same IC as before) or philox (independent mode counters)
ic_random_field_backend = "ngenic"
-- Fix amplitude when generating the gaussian random field
ic_fix_amplitude = true
-- Mirror the phases (for amplitude-fixed simulations)
ic_reverse_phases = false
-- Type of IC: gaussian, nongaussian, read_particles, read_phases
-- read_particles   (read GADGET file and use that for sim - reconstruct LPT fields if COLA) 
-- read_phases      (read GADGET file and use that to set the phases for the sim)
ic_random_field_type = "gaussian"
-- The grid-size used to generate the IC
ic_nmesh = particle_Npart_1D
-- N-GenIC / 2LPTic Nsample: keep only the modes with all |k_i| <= Nsample/2 (a cube in k-space, their SphereMode = 0).
-- With ic_nmesh = their Nmesh, the ngenic backend, GSL and the same seed this gives their IC also when Nmesh > Nsample.
-- 0: keep all the modes of the ic_nmesh grid
ic_ngenic_nsample = 0
-- Offset of the particle lattice from the force grid nodes: fiducial (half a force-grid cell if
-- force_nmesh > particle_Npart_1D, see EVOLUTION.md), none, half_force_cell, quarter_force_cell
ic_lattice_offset = "fiducial"
-- For MG: input LCDM P(k) and use GR to scale back and ensure same IC as for LCDM
-- ONLY use this if you don't have the P(k) for the MG model or if you want to consider PMG/PLCDM run with same IC at high z
ic_use_gravity_model_GR = false
-- The LPT order to use for the IC
ic_LPT_order = 2
-- Dealias the 2LPT/3LPT sources (computed on a 3N/2 or 2N mesh; (3/2)^3 or 8x the memory of an IC grid while
-- the IC are made)
ic_LPT_dealiasing = false
-- The type of input: 
-- powerspectrum    (file with [k (h/Mpc), P(k) (Mpc/h)^3])
-- transferfunction (file with [k (h/Mpc), T(k) Mpc^2])
-- camb             (a transfer info file listing T(k,z) files from CAMB; the old name transferinfofile also works)
-- class            (native CLASS output: ic_input_filename is the root, e.g. "output/run_" for run_z1_tk.dat, ...,
--                   run_background.dat; CLASS run with format = class, output = mTk,vTk, write_background = yes)
-- internal         (FML's Einstein-Boltzmann solver run with the cosmology of the simulation; ic_input_filename:
--                   an optional .ini of the solver; see also ic_internal_solver_parameters)
-- tables           (the tables of the internal solver in one file, written once with
--                   ./nbody --write-transfers parameterfile.lua file (with ic_type_of_input = "internal" in it);
--                   checked against the cosmology here. The tests use input/transfer_tables)
ic_type_of_input = "powerspectrum"
ic_input_gauge = "synchronous" -- class: the gauge CLASS was run in (synchronous or newtonian; converted to CDM-synchronous)
-- internal: settings of the solver as "name=value", e.g. {"Yp=0.245", "z_reion=8", "precision=fast"}
-- (not the cosmology or the k-range, which are the simulation's; see INITIAL_CONDITIONS.md)
ic_internal_solver_parameters = {}
-- internal / tables: ultralight axions in the IC only (the share ic_axion_fraction of the dark matter is an axion of
-- 10^ic_axion_log10_m eV in the transfer functions; the simulation is LCDM; 0 = off; see INITIAL_CONDITIONS.md)
ic_axion_fraction = 0.0
ic_axion_log10_m = -22.0
ic_axion_switch_mH = 0.0
-- Path to the input (NB: for using the example files update the path at the top of the file below;
-- internal: an optional .ini file of the solver, "" for its defaults (internal_solver_default.ini lists the
-- settings that are yours, with their defaults: copy it and change what you need); tables: the file)
ic_input_filename = "input/example_power_spectrum_cb_z0.000.txt"
-- The redshift of the P(k), T(k) we give as input
ic_input_redshift = 0.0
-- The initial redshift of the simulation
ic_initial_redshift = 20.0
-- Normalize wrt sigma8? Otherwise use normalization in input + As etc.
-- If ic_use_gravity_model_GR then this is the sigma8 value is a corresponding GR universe!
ic_sigma8_normalization = false
-- Redshift of sigma8 value to normalize wrt
ic_sigma8_redshift = 0.0
-- The sigma8 value to normalize wrt
ic_sigma8 = 0.83

if ic_random_field_type == "nongaussian" then
  -- Type of non-gaussian IC: local, equilateral, orthogonal
  ic_fnl_type = "local"
  -- The fNL value
  ic_fnl = 100.0
  -- The redshift of the potential Phi = (3/5) g(z) zeta (g = D/a) that fNL multiplies: 0 is the usual
  -- large-scale-structure convention, a matter-era redshift (e.g. 30) the CMB convention
  ic_fnl_redshift = ic_initial_redshift
end

-- For reading IC from an external file
-- If COLA then we reconstruct the LPT fields 
if ic_random_field_type == "read_particles" or ic_random_field_type == "read_phases" then
  -- Path to GADGET files (binary: path.0, path.1, ... or HDF5: path.hdf5 or path.0.hdf5, ...)
  ic_reconstruct_gadgetfilepath = "output/snapshot_TestSim_z20.000/gadget_z20.000"
  -- COLA settings to (naively) reconstruct the LPT fields:
  -- Density assignment method: NGP, CIC, TSC, PCS, PQS
  -- We use ic_nmesh to set the grid to compute the density field on
  -- NB: this should be equal to the nmesh used to generate the IC (i.e. NpartTot^1/3)
  ic_reconstruct_assigment_method = "PCS"
  ic_reconstruct_interlacing = true
  -- Smoothing filter to remove small-scale modes (only relevant if for
  -- some reason you want ic_nmesh to be larger than the grid it was created on)
  ic_reconstruct_smoothing_filter = "sharpk"
  ic_reconstruct_dimless_smoothing_scale = 1.0 /(2.0 * math.pi * ic_nmesh / 2)

  -- This method does the reconstruction exactly using the data in the gadget-files
  -- Overrides the options above
  -- For 1LPT IC this always works. For 2LPT IC this assumes the q-grid the IC
  -- was created on is a regular grid (i.e. does not work for a glass)
  -- When using this with COLA we assume the COLA LPT order is the same as in the IC ( set in ic_LPT_order )
  -- If you have 1LPT IC and want 2LPT COLA then the D2LPT fields are simply put to zero
  -- Only works with scaleindependent COLA
  ic_reconstruct_exact = true
end

------------------------------------------------------------
-- Force calculation
------------------------------------------------------------
-- Grid to use for computing PM forces
force_nmesh = 128
-- Density assignment method: CIC, TSC, PCS, PQS (not NGP, see EVOLUTION.md)
force_density_assignment_method = "CIC"
-- The kernel to use for D^2 when solving the Poisson equation
-- Options: (fiducial = continuous, discrete_2pt, discrete_4pt)
force_greens_function_kernel = "fiducial"
-- The kernel to use for D when computing forces (with fourier)
-- Options: fiducial (= continuous; discrete_4pt if particle_Npart_1D < force_nmesh <= 3 particle_Npart_1D;
--          discrete_2pt for finer grids), continuous, discrete_2pt, discrete_4pt
force_gradient_kernel = "fiducial"
-- Experimental: how the density for the force is computed: assignment (default), nufft (exact Fourier
-- modes, no window/aliasing; then the force is also evaluated exactly at the particles), sheet or
-- sheet_nufft (spectral sheet interpolation with force_sheet_refinement^3 tracers per particle). See EVOLUTION.md
force_density_method = "assignment"
if force_density_method == "sheet" or force_density_method == "sheet_nufft" then
  -- The number of tracers per particle per dimension
  force_sheet_refinement = 2
end
-- How the force is interpolated to the particles: assignment (the force_density_assignment_method kernel),
-- nufft (exact evaluation of the Fourier series at the particles) or fiducial (nufft if force_density_method =
-- nufft, otherwise assignment)
force_interpolation_method = "fiducial"
-- Experimental: force interlacing (average the force over this many shifted grids; 1 = off) and deconvolution
-- of the assignment window W(k)^2 (only stable with interlacing). See EVOLUTION.md
force_interlacing_order = 1
force_deconvolve_window = false
-- Experimental: the lattice-calibrated Green's function, which makes the linear force exact while the particles
-- are close to the initial lattice (no extra cost; needs force_nmesh = integer x particle_Npart_1D and no CIC
-- copy of the lattice on the grid nodes). -1 = fiducial for the taper and the cap. See EVOLUTION.md
force_lattice_greens_function = false
if force_lattice_greens_function then
  force_lattice_greens_until_redshift = -1.0
  force_lattice_greens_taper_kmin = -1.0
  force_lattice_greens_cap = -1.0
end
-- Experimental: a more accurate force at early times (nufft or interlaced) for z > force_early_until_redshift
-- (only for force_nmesh = particle_Npart_1D). See EVOLUTION.md
force_early_method = "none"
if force_early_method == "nufft" or force_early_method == "interlaced" then
  force_early_until_redshift = 10.0
end
if force_early_method == "interlaced" then
  -- Number of shifted grids and the assignment kernel at early times
  force_early_interlacing_order = 2
  force_early_density_assignment_method = "TSC"
end
-- Relative accuracy of the NUFFT (used by force_density_method = nufft or sheet_nufft,
-- force_interpolation_method = nufft or force_early_method = nufft)
force_nufft_epsilon = 1e-5
-- Include the effects of massive neutrinos when computing
-- the density field (density of mnu is the linear prediction)
-- Requires: ic_type_of_input = camb, class, internal or tables above (we need all T(k,z)); not used without
-- massive neutrinos
force_linear_massive_neutrinos = true
-- Or: massive neutrinos from the SuperEasy linear response (Chen, Upadhye & Wong 2021, arXiv:2011.12504):
-- delta_m(k) = R(k, a) delta_cb(k) in the Poisson equation and in the growth factors. Needs no transfer functions
-- (works with ic_type_of_input = powerspectrum). Only one of the massive neutrino options can be on
-- (set force_linear_massive_neutrinos = false to use it)
force_supereasy_massive_neutrinos = false
-- Source the Poisson equation with the energy density of the massive neutrinos instead of their mass
-- density (f_nu <E/m>(a) delta_nu; matters at high redshift for light neutrinos)
force_neutrino_energy_density = false

-- Run in the N-body gauge (Fidler et al. 2015, 2016): add the linear source from photons,
-- massless and massive neutrinos and GR to the density field. This makes the simulation
-- correct to linear order in GR on all scales (matters for k < ~0.01 h/Mpc).
-- With ic_type_of_input = "internal" the solver gives the N-body gauge transfer functions and the
-- source, nothing else is needed (LCDM, w0waCDM, quintessence or EDE with GR).
-- With ic_type_of_input = "camb" make the input with CLASS:
--   python3 scripts/make_nbody_gauge_transfer.py parameterfile.lua --outdir nbgauge_input
-- which prints the lines to use (the N-body gauge transfer functions, ic_input_redshift =
-- ic_initial_redshift, and the table force_nbody_gauge_filename; LCDM only).
-- Replaces force_linear_massive_neutrinos
force_nbody_gauge = false
if force_nbody_gauge and ic_type_of_input == "camb" then
  force_nbody_gauge_filename = "nbgauge_input/nbgauge_extra.txt"
end

-- Experimental feature: Use finite difference on the gravitational 
-- potential to compute forces instead of using Fourier transforms.
force_use_finite_difference_force = false
force_finite_difference_stencil_order = 4

------------------------------------------------------------
-- Lightcone option
------------------------------------------------------------
lightcone = false
if lightcone then
  -- The origin of the lightcone in units of the boxsize (e.g. 0.5,0.5,0.5 is the center of the box in 3D)
  plc_pos_observer = {0.0, 0.0, 0.0}
  -- The boundary region we use around the shell to ensure we get all particles belonging to the lightcone
  plc_boundary_mpch = 20.0
  -- The redshift we turn on the lightcone
  plc_z_init = 1.0
  -- The redshift when we stop recording the lightcone
  plc_z_finish = 0.0
  -- Replicate the box to match the sky coverage we want?
  -- If not then we need to make sure boxsize is big enough to cover the sky at z_init
  plc_use_replicas = true
  -- Number of dimensions where we do replicas in both + and - direction
  -- The sky fraction is fsky = 1/2^(ndim_rep - NDIM)
  -- For 3D: if 0 we get an octant and 3 we get the full sky
  plc_ndim_rep = 3
  -- Output gadget (NB: with output_in_batches = true then NumPartTotal == NumPart in the gadget files as we don't have an
  -- easy way to compute this on the fly)
  plc_output_gadgetfile = false
  -- Output ascii
  plc_output_asciifile = false
  -- Output GADGET HDF5 (needs USE_HDF5)
  plc_output_hdf5file = false
  -- To save memory output in batches (we only alloc as many particles as we already have to reduce memory consumption)
  plc_output_in_batches = true
  -- Store the potential Phi/c^2 at the lightcone particles and write it with the radial velocity, the
  -- cosmological and the observed redshift (Doppler + gravitational) to the HDF5 and ascii files (and Phi
  -- maps with plc_make_onion_density_maps). Costs one extra FFT per step while recording
  plc_relativistic_effects = false

  -- Make delta(z, theta) maps? This is Healpix maps in 3D (needs USE_HEALPIX=true) where we always use the
  -- RING scheme for the maps. For 2D we use output textfiles with the binning
  plc_make_onion_density_maps = false
  if plc_make_onion_density_maps then
    -- Roughly the size of the size of the bins you want in a
    -- The exact value we use will depend on the time-steps (but not bigger than 2x this value)
    -- At minimum we make one map per timestep
    plc_da_maps = 0.025
    -- Healpix nside of the maps (npix = 12 nside^2, at most 8192). The largest lmax we can get from
    -- the maps is lmax ~ 2nside
    plc_nside = 512
    -- Use chunkpix. Only useful for very sparse maps
    plc_use_chunkpix = false
    if plc_use_chunkpix then
      plc_nside_chunks = 256
    end
  end
end


------------------------------------------------------------
-- On the fly analysis (at every output)
------------------------------------------------------------

------------------------------------------------------------
-- Halofinding
------------------------------------------------------------
-- Do halofinding every output?
fof = false
-- Minimum number of particles per halo
fof_nmin_per_halo = 20
-- The linking length (distance in units of mean particle separation)
fof_linking_length = 0.2
-- Limit the maximum grid to use to bin particles to
-- to speed up the fof linking. 0 means we let the code choose this
fof_nmesh_max = 0
-- The size of the buffer region (larger than the largest halo; 2-3 Mpc/h should be fine)
fof_buffer_length_mpch = 3.0
-- The halo catalogue halos_z<z>.txt (ascii) or halos_z<z>.hdf5 (HDF5, needs USE_HDF5=true)
fof_output_fileformat = "ascii"
-- The mass function massfunc_z<z>.txt: number of logarithmic bins and the mass range (Msun/h)
fof_massfunction_nbins = 30
fof_massfunction_Mmin = 1e10
fof_massfunction_Mmax = 1e16
-- Spherical overdensity (SO) masses around the FoF halos, e.g. {"200m", "500c", "vir"}
-- (<Delta>m: Delta times the mean CDM+baryon density, <Delta>c: times the critical density,
-- vir: Bryan & Norman 1998). Empty: none. The spheres must fit in fof_buffer_length_mpch
fof_so_definitions = {}
-- Grow the SO spheres to this times their starting radius (1.5 R_200m of the FoF mass), doubled while the mean
-- density inside is above Delta (up to the buffer). 0: the whole buffer (slow, and small halos next to clusters
-- can get the cluster's mass)
fof_so_grow_radius_factor = 2.0
-- Relaxed FoF instead of standard FoF (Dai et al. 2019, as FastPM's RFOF; see FriendsOfFriends/RelaxedFoF.md):
-- a longer linking length for small halos (better halos in low-resolution simulations) and rejection of fake
-- halos by their velocity dispersion. fof_linking_length and fof_nmin_per_halo are then not used
fof_relaxed = false
if fof_relaxed then
  -- fastpm: the halo bins only (as FastPM); paper: then shorter linking lengths for rejected halos (Algorithm 1)
  fof_relaxed_mode = "fastpm"
  -- Linking lengths (units of the mean separation): l1 - a1/(1+z) for the smallest halos, max(l6 - a2/(1+z),
  -- fof_relaxed_linking_length_min) for the largest, linear in the bin in between. FastPM's defaults are fitted
  -- to TNG300-2-Dark for FastPM with a mean separation of 0.3 Mpc/h and 40 steps: refit for other setups
  fof_relaxed_l1 = 0.25
  fof_relaxed_a1 = 0.012
  fof_relaxed_l6 = 0.24
  fof_relaxed_a2 = 0.06
  fof_relaxed_linking_length_min = 0.2
  -- Upper edges of the halo bins (particles) and the minimum halo size
  fof_relaxed_bin_edges = {20, 40, 80, 160, 320}
  fof_relaxed_nmin = 8
  -- Reject halos with sigma_v(3D) > r0(z) * 1100 km/s (E(z) M / 1e15 Msun/h)^(1/3), r0 = b1 - b2 ln(1+z)
  -- (with the defaults r0 <= 0, i.e. all halos rejected, for z > 2.2; fof_relaxed_r0_min sets a floor)
  fof_relaxed_velocity_rejection = true
  fof_relaxed_b1 = 7.02
  fof_relaxed_b2 = 6.025
  fof_relaxed_r0_min = 0.0
end

------------------------------------------------------------
-- Potential gradient descent (PGD; Dai, Feng & Seljak 2018)
-- At every output, on a copy of the particles: P(k) of the displaced particles in pofk_pgd_z<z>.txt (with
-- pofk = true, the same settings) and their snapshot gadget_pgd_z<z> (with output_particles = true).
-- The halos and the other outputs use the particles without PGD
------------------------------------------------------------
pgd = false
if pgd then
  -- The strength alpha at z = 0; 0: calibrated against EuclidEmulator2 for COLA with a 2x CIC force grid and
  -- 40 steps (runs/pgd), 0.0044 (Delta / 0.977 Mpc/h)^2.69 with Delta the mean particle separation
  pgd_alpha = 0.0
  -- alpha(a) = pgd_alpha a^pgd_alpha_a_power
  pgd_alpha_a_power = -1.25
  -- k_l (h/Mpc) of the filter exp(-k_l^2/k^2) that removes the large scales
  pgd_klowpass = 1.5
  -- k_s (h/Mpc) of the filter exp(-k^4/k_s^4) that removes the small scales; 0: 6 / Delta (Delta in Mpc/h)
  pgd_khighpass = 0.0
  -- Grid size of the PGD force; 0: 2 particle_Npart_1D
  pgd_nmesh = 0
  -- Density assignment method of the PGD force
  pgd_density_assignment_method = "CIC"
end

------------------------------------------------------------
-- Baryonification (snapshot post-processing)
-- Correct a temporary copy of the snapshot (3D GR, no massive neutrinos, one CDM+baryon species;
-- needs pofk = true, whose mesh, assignment and shot-noise settings it uses). The defaults are
-- illustrative and not calibrated
------------------------------------------------------------
baryonification = false
if baryonification then
  -- The profile family
  baryonification_model = "schneider2019"
  -- Write a separate corrected snapshot (the velocities are unchanged)
  baryonification_output_particles = false
  -- Minimum host M200c (Msun/h)
  baryonification_min_halo_mass_msunh = 1e12
  -- Gas: the slope mass scale M_c (Msun/h) and exponent mu in beta = 3 - (M_c/M200c)^mu, the core and
  -- ejection radius / R200c
  baryonification_gas_mass_scale_msunh = 1e14
  baryonification_gas_mass_exponent = 0.3
  baryonification_gas_core_radius_over_r200 = 0.1
  baryonification_gas_ejection_radius_over_r200 = 4.0
  -- NFW truncation radius / R200c
  baryonification_truncation_radius_over_r200 = 4.0
  -- Stars: the fraction pivot M1 (Msun/h), the central scale R_h / R200c, the fraction at M1 and the
  -- power-law exponents of the total and central fractions
  baryonification_stellar_mass_scale_msunh = 2.5e11
  baryonification_stellar_radius_over_r200 = 0.015
  baryonification_stellar_amplitude = 0.09
  baryonification_stellar_total_exponent = 0.32
  baryonification_stellar_central_exponent = 0.6
  -- Collisionless contraction/expansion and its amplitude and exponent
  baryonification_relax_collisionless = true
  baryonification_relaxation_amplitude = 0.3
  baryonification_relaxation_exponent = 2.0
  -- c200c = c0 (M200c/Mpivot)^slope (1+z)^redshift_power (illustrative, not a fitted relation)
  baryonification_concentration_norm = 5.0
  baryonification_concentration_pivot_mass_msunh = 1e14
  baryonification_concentration_mass_slope = -0.1
  baryonification_concentration_redshift_power = -1.0
  -- The FoF seed halos: linking length / mean particle separation, minimum particles, maximum search mesh
  -- (0: automatic) and the halo/SO search buffer (comoving Mpc/h, larger than the halo radii)
  baryonification_fof_linking_length = 0.2
  baryonification_fof_min_particles = 20
  baryonification_fof_nmesh_max = 0
  baryonification_fof_buffer_mpch = 3.0
  -- The profile table: number of radii, the first radius / R200c and the support / R200c (less than half the box)
  baryonification_profile_radial_bins = 2048
  baryonification_min_radius_over_r200 = 1e-6
  baryonification_max_radius_over_r200 = 30.0
end

------------------------------------------------------------
-- Power-spectrum evaluation
------------------------------------------------------------
-- Write P(k) of the force density field at every step (cheap, accurate only on large scales)
pofk_every_step = true
-- Compute power-spectrum when we output
pofk = true
-- Gridsize to use for this
pofk_nmesh = 128
-- Use interlaced grids for alias reduction?
pofk_interlacing = true
-- Subtract shotnoise?
pofk_subtract_shotnoise = false
-- Density assignment method: NGP, CIC, TSC, PCS, PQS, ...
pofk_density_assignment_method = "PCS"

------------------------------------------------------------
-- Power-spectrum multipole evaluation
------------------------------------------------------------
-- Compute redshift space multipoles P_ell(k) when outputting
pofk_multipole = false
-- Gridsize to use for this
pofk_multipole_nmesh = 128
-- Use interlaced grids for alias reduction?
pofk_multipole_interlacing = true
-- Subtract shotnoise for P0?
pofk_multipole_subtract_shotnoise = false
-- Maximum ell we want P_ell for
pofk_multipole_ellmax = 4
-- Density assignment method: NGP, CIC, TSC, PCS, PQS
pofk_multipole_density_assignment_method = "PCS"

------------------------------------------------------------
-- Bispectrum evaluation
------------------------------------------------------------
-- Compute the bispectrum when we output?
bispectrum = false
-- Gridsize to use for this
bispectrum_nmesh = 128
-- Number of bins in k. NB: we need to store nbins grids and 
-- do nbins^3 integrals so both memory and computationally expensive
bispectrum_nbins = 10
-- Use interlaced grids for alias reduction?
bispectrum_interlacing = true
-- Subtract shotnoise?
bispectrum_subtract_shotnoise = false
-- Weight the Fourier cells by their volume overlap with the k-shells (continuous
-- shells, as in CONCEPT) instead of 0/1 from where the cell centre is
bispectrum_shell_overlap_weights = false
-- Density assignment method: NGP, CIC, TSC, PCS, PQS
bispectrum_density_assignment_method = "PCS"

------------------------------------------------------------
-- Images: PNG pictures of fields at every output, image_<field>_z<z>.png
-- in the snapshot folder (see ANALYSIS.md). A slab of the field
-- projected along an axis (the mean over the slab)
------------------------------------------------------------
-- Draw the images when we output?
images = false
-- The fields: density, velocity_divergence, baryons_minus_cdm (particle_baryons),
-- neutrinos (neutrino particles or linear neutrinos), fifth_force (|F_5th| / |F_Newton|)
images_fields = {"density"}
-- Grid size of the fields and pixels per side of the images (0: the grid size)
images_nmesh = 256
images_npix = 0
-- Projected along this axis (0, 1, 2), the slab centre and thickness in units of the box (1: the whole box)
images_axis = 2
images_slab_center = 0.5
images_slab_thickness = 0.1
-- Density assignment method: NGP, CIC, TSC, PCS, PQS
images_density_assignment_method = "CIC"
-- Colour map for all fields (magma, inferno, viridis, plasma, cividis, coolwarm, grey, cubehelix; _r
-- reverses). "": each field its own
images_colormap = ""
-- Also write the projected values as .npy files (for numpy)
images_npy = false

------------------------------------------------------------
-- Hybrid bias (Lagrangian bias basis) spectra
-- The cross spectra P_ab(k) of the operators 1, delta_L, delta_L^2, s^2
-- and nabla^2 delta_L (delta_L is the linear field of the IC scaled to the
-- output redshift) advected with the particles. The tracer spectrum for
-- any bias parameters is P_tt = sum_ab b_a b_b P_ab
-- Written to snapshot_<name>_z<z>/hybridbias_z<z>.txt
------------------------------------------------------------
-- Compute the hybrid bias spectra when we output?
hybridbias = false
-- Gridsize for the advected fields
hybridbias_nmesh = 128
-- Also write the linear field of the IC (real space, at ic_initial_redshift) to
-- output_folder/hybridbias_linear_field_<simulation_name>.dat, so the SnapshotAnalyzer can
-- measure the hybrid bias spectra of the snapshots later (hybridbias_linear_field_source = "file")
hybridbias_output_linear_field = false
-- Number of operators: 5 gives (1, delta, delta^2, s^2, nabla^2 delta) and 15 spectra
hybridbias_noperators = 5
-- Use interlaced grids for alias reduction?
hybridbias_interlacing = true
-- Subtract the Poisson shot noise? (the usual basis spectra keep it)
hybridbias_subtract_shotnoise = false
-- Density assignment method: NGP, CIC, TSC, PCS, PQS
hybridbias_density_assignment_method = "CIC"
-- Smooth the linear field before forming the operators (Mpc/h; 0 = no smoothing)
hybridbias_smoothing_scale = 0.0
-- The smoothing filter: gaussian, sharpk, tophat
hybridbias_smoothing_filter = "gaussian"
-- Keep only |k| < this times the Nyquist frequency of the particle lattice in the
-- linear field (a spherical cut so the operators are isotropic, as assumed in the
-- LPT prediction). 0: all the modes of the lattice grid
hybridbias_kcut_over_nyquist = 1.0
-- Also write the Zel'dovich prediction (same cut and smoothing): hybridbias_zeldovich_z<z>.txt
hybridbias_zeldovich = false
-- Also write the spectra of the Zel'dovich field of the same IC: the particle lattice moved with the
-- 1LPT displacement of the linear field at the output, with the same operator weights, grid and
-- binning: hybridbias_zeldovichfield_z<z>.txt. Its mean is the Zel'dovich prediction, so
-- P - (P_zeldovichfield - P_zeldovich) is a control variate (Kokron et al. 2022) with much less
-- sample variance on large scales
hybridbias_zeldovich_field = false
-- With hybridbias_zeldovich_field and hybridbias_zeldovich also write the control variate
-- P_cv = P - beta(k) (P_zeldovichfield - P_zeldovich): hybridbias_cv_z<z>.txt, with
-- beta(k) = [1 - tanh((k - k0) / dk)] / 2 (Kokron et al. 2022; k0, dk in h/Mpc; k0 = 0: beta = 1)
hybridbias_zeldovich_cv_beta_k0 = 0.618
hybridbias_zeldovich_cv_beta_dk = 0.167
-- No time stepping: write only the Zel'dovich-field spectra of the IC (and the Zel'dovich prediction
-- if hybridbias_zeldovich) at the output redshifts. For adding the control variate to existing runs
-- (same seed and IC settings) or for testing its mean over many realizations
hybridbias_zeldovich_field_only = false
-- Lower limit (h/Mpc) of the k-integrals of the LPT predictions (0: the start of the P(k) table)
hybridbias_lpt_kmin = 0.0
-- Also write the one-loop LPT (CLEFT) prediction of all 15 spectra (no counterterms;
-- same cut and smoothing of the operators): hybridbias_oneloop_z<z>.txt
hybridbias_oneloop = false
-- The kernels of the one-loop prediction: EdS (Einstein-de Sitter kernels with the linear P(k) of
-- the gravity model) or model (the scale- and time-dependent LPT kernels of the gravity model:
-- f(R) and DGP with their screening, other models from G_eff(k,a), LCDM for GR; slower)
hybridbias_oneloop_kernels = "EdS"

