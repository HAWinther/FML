# AMRCode

A simple adaptive mesh refinement (AMR) N-body code for LCDM (and symmetron, dilaton, f(R), nDGP, coupled quintessence / the Fading Dark Sector, covariant dark scattering), in the spirit of RAMSES, built on
`AdaptiveMPIGrid` (Hilbert-ordered linear octree, MPI) and `AMRMultiGridSolver` (FAS multigrid on the leaves).

```
make && mpirun -np 4 ./amrnbody parameterfile.txt
cd tests && make run && make run-zeldovich
```

`make run` in `tests` runs the deposit, blob and partial-solve tests on 1, 2 and 4 tasks (seconds); the
Zel'dovich test takes a few minutes and runs with `make run-zeldovich` (4 tasks; nightly CI). The code is built in
CI with the examples (`make examples` in `FML`).

Needs MPI, FFTW (initial conditions and P(k) output) and GSL (FML's spline/ODE code used by the IC routines),
set in `../Makefile.config` / `Makefile.local` as for the rest of FML.

## What it does

1. **Initial conditions.** 1LPT/2LPT with `FML::NBODY::NBodyInitialConditions` from a linear P(k) at z = 0 (a
   CAMB-format file `k [h/Mpc]  P [(Mpc/h)^3]`, or Eisenstein & Hu no-wiggle normalized to `sigma8`). Velocities
   `v = a^2 E f_n Psi_n` with the 1LPT/2LPT growth rates of the flat LCDM background (`LCDM`, growth factors from
   an ODE; checked against CAMB to 5e-4).
   The random field is generated as in N-GenIC (line seeding); `random_generator = GSL` (default:
   `gsl_rng_ranlxd1`, the generator of N-GenIC, 2LPTic and L-PICOLA, so the same seed gives their IC) or `MT19937`
   (`std::mt19937`, the default before November 2026).
2. **Grid.** Base level `levelmin` (usually `log2(Npart_1D)`), refined up to `levelmax`. A leaf is refined when it
   holds more than `n_refine` particles (cloud-in-cell mass, as RAMSES), and a family of leaves is merged when
   together they hold at most `n_refine`. Done once per coarse step, then load balanced (weight: 1 + particles);
   the particles follow the grid's Peano-Hilbert domain (`particles.set_domain(grid.get_domain())`).
3. **Gravity.** Cloud-in-cell assignment on the tree (each particle on the cells of its own leaf's level; a refined
   cell of the cloud splits its mass equally among its children, so mass is conserved exactly; mass falling in
   other tasks' cells is sent to them). `D^2 phi = delta` (box units) is solved with `AMRMultiGridSolver`. The force
   is the 4th order (5 point, as RAMSES) gradient of phi where the neighbours are at the same level, else 2nd order,
   interpolated back to the particles with the same CIC stencil.
4. **Time stepping.** Kick-drift-kick in `tau = log(a)` with block time steps: a particle in a leaf at level `l` has
   the step `dt_coarse / 2^(l - levelmin)` (or smaller, `cfl`: `|dx| < cfl * cellsize` per step). The coarse steps
   (`timestep_method`): `fixed` (default), uniform in `log(a)` (`nsteps`, plus the output times); or `ramses`, adaptive
   as RAMSES chooses them (newdt_fine): on every level with particles the Courant condition (a particle moves at most
   `courant_factor` times the cell size, default 0.5) and the free-fall time of its densest leaf
   (`courant_factor * sqrt(3 pi / (32 G rho_max))`, with G_eff and the varying mass of the model), the level taking
   `2^(l - levelmin)` steps per coarse step (all the finest step without subcycling), and at most `max_da_over_a`
   (default 0.1) change of a per coarse step; the outputs are hit exactly. In the 64^3 / 128 Mpc/h LCDM run (levels
   6-10) the expansion limit sets the steps to z ~ 5 and the Courant condition on levels 9-10 later: 63 coarse steps
   (4m13s on 2 cores against 40 fixed steps), and P(k) as with the fixed steps (within 2% to k = 2 h/Mpc: the spatial
   resolution, not the steps, limits it there; against EuclidEmulator2 0.73 at k = 1 h/Mpc at z = 0 with either).
   Every particle is drifted at every fine sub-step, only the
   active ones are kicked. At a sub-step where only the bins of levels `>= L` are active, Poisson is solved only on
   the leaves at levels `>= L` (a *partial solve*); the coarser leaves keep the potential of their last solve and
   act as Dirichlet values, as in RAMSES.

Units: positions in [0,1), velocities `v = a^2 dx/dt / (H0 B)` (FML's convention), and
`dx/dtau = v / (a^2 E)`, `dv/dtau = -(3/2) OmegaM / (a E) D phi`, `D^2 phi = delta`.

5. **Symmetron gravity** (`gravity_model = Symmetron`, parameters `symmetron_assb`, `symmetron_beta`,
   `symmetron_L_mpch`, `symmetron_N`, `symmetron_M`): the scalar field chi = phi / phi_* of the quasi-static
   symmetron equation (with screening; `MultigridSolver/AMRSymmetronSolver.h`) is solved on the same leaves with
   the same multigrid, with full and partial solves exactly as the potential (so at every sub-step), started from
   the last field (carried through refinement like phi). The fifth force -D(PhiF) / (a^2 E), PhiF = forcenorm
   chi^N, is added to the force on the leaves. Before symmetry breaking (a < a_ssb) the run is LCDM. The Newton
   update uses the derivative of the source only where it is positive (where chi is below the minimum of the
   potential, just after symmetry breaking, the full derivative vanishes on cells larger than the range and the
   update blew up). Check (64^3 in 128 Mpc/h, a_ssb = 0.5, beta = 1, L = 1 Mpc/h): P_Symmetron / P_LCDM at z = 0 is
   1.023 / 1.031 at k = 0.3 / 0.5 h/Mpc, against 1.019 / 1.027 from SimulationCode (PM with the exact symmetron
   solver, the same initial amplitude); at k > 1 h/Mpc it stays near 1.03 while PM goes up to 1.09 at k = 2: the
   AMR resolves the halos, where the field is screened. The symmetron costs about 10% more time and 15% more memory
   (a second solver, which shares the multigrid hierarchy with the Poisson solver and only adds its fields).
6. **Dilaton gravity** (`gravity_model = Dilaton`, parameters `dilaton_A2`, `dilaton_beta0`, `dilaton_r`,
   `dilaton_xi`, `dilaton_start_redshift`, `dilaton_epsilon`): the generalised dilaton of Brax, Davis, Li, Winther &
   Zhao 2012 (as SimulationCode's `Dilaton`) with `MultigridSolver/AMRDilatonSolver.h`, solved for `w = phi / phi_bar`
   on the same leaves exactly as the symmetron (full and partial solves, the field carried through refinement). The
   cell update solves for `ln w` and the coarse/fine ghosts use a limited gradient (`set_coarse_fine_limiter`), so `w`
   stays positive across ~15 e-folds; without the limiter a negative ghost next to a screened halo stalled the solve.
   The fifth force is `-D(PhiF) / (a^2 E)`, `PhiF = PhiF_bar(a) w^2`. The field is solved from
   `dilaton_start_redshift` (default 4; LCDM before, where `beta(a)` is small and the field contrasts on the particle
   lattice too large, as in SimulationCode). Check (64^3 in 128 Mpc/h, levels 6-10, beta0 = 0.5, r = 1, xi = 1e-3)
   against SimulationCode (PM, 128^3 grid, the exact multigrid solver from z = 4, the same initial amplitude), P / P_LCDM
   at z = 0:

   | k [h/Mpc] | 0.1 | 0.3 | 0.5 | 1 | 1.5 | 2 | 3 |
   |---|---|---|---|---|---|---|---|
   | A2 = 5e5, SimulationCode exact | 1.001 | 1.004 | 1.006 | 1.008 | 1.011 | 1.014 | 1.020 |
   | A2 = 5e5, AMRCode | 1.001 | 1.005 | 1.006 | 1.006 | 1.006 | 1.005 | 1.005 |
   | A2 = 1e5, SimulationCode exact | 1.010 | 1.042 | 1.059 | 1.079 | 1.085 | 1.088 | 1.083 |
   | A2 = 1e5, AMRCode | 1.011 | 1.046 | 1.063 | 1.078 | 1.077 | 1.063 | 1.037 |

   The same to 0.5% up to k = 1 h/Mpc (at z = 1 too: 1.040 against 1.039 at k = 0.5 for A2 = 1e5); above it lower,
   where AMR resolves the screened halos (as for the symmetron). All solves converged, no partial solve had to be
   redone. The dilaton costs about 70% more time (2m05s against 1m14s on 2 cores; SimulationCode's exact solver ~8 min
   against 4 s for GR).

7. **f(R) gravity** (`gravity_model = f(R)`, parameters `fofr_fR0` (|f_R0|), `fofr_n`, `fofr_epsilon`,
   `fofr_start_redshift` (default -1: at all times; LCDM before), `fofr_screened_cutoff` (default 0: off)): Hu-Sawicki
   f(R) with `MultigridSolver/AMRFofrSolver.h`, solved for `w = |f_R| / |f_R_bar|(a)` on the same leaves as the potential
   (full and partial solves, the field carried through refinement and from step to step) with the cell solve of Bose
   et al. 2017 (the positive root of a cubic for n = 1), limited coarse/fine ghosts and the V-cycles stopped at cells of
   about 2 Compton wavelengths (see AMRMultiGridSolver.md). The fifth force is `-D(PhiF) / (a^2 E)`,
   `PhiF = PhiF_bar(a) w`. Check (F5, n = 1, 64^3 in 128 Mpc/h, levels 6-9, 20 steps from z = 49, fixed amplitude)
   against SimulationCode (PM, 128^3 grid, the exact multigrid solver, 40 steps, the same initial amplitude with
   `ic_use_gravity_model_GR`), P_f(R) / P_LCDM:

   | k [h/Mpc] | 0.063 | 0.20 | 0.39 | 0.79 | 1.57 | 2.36 | 3.0 |
   |---|---|---|---|---|---|---|---|
   | z = 0, SimulationCode exact | 1.019 | 1.092 | 1.139 | 1.206 | 1.232 | 1.227 | 1.180 |
   | z = 0, AMRCode | 1.017 | 1.091 | 1.146 | 1.214 | 1.244 | 1.233 | 1.215 |
   | z = 1, SimulationCode exact | 1.004 | 1.028 | 1.052 | 1.077 | 1.109 | 1.106 | 1.092 |
   | z = 1, AMRCode | 1.004 | 1.030 | 1.057 | 1.081 | 1.092 | 1.059 | 1.032 |

   The same to 0.3-0.8% up to k ~ 2 h/Mpc at z = 0; at z = 1 lower above k ~ 1, where AMR resolves the screened halos.
   All solves converged. f(R) costs about 70% more time (60 s against 35 s on 2 cores). `fofr_screened_cutoff`: the
   partial solves of the sub-steps leave out the refined leaves with |f_R| / |f_R_bar| below it (the full solve of each
   coarse step updates all leaves: holding them for the whole run moved P(k) by up to 2% at z = 0). With 0.01 in this
   run: P(k) the same to 0.005% (z = 1) and 0.2% / 0.55% (z = 0, k < 1 / 3), f(R) time 20.9 s against 22.3 s; the gain
   is for deep screening at high resolution (3x for one solve of F6 at a = 0.3).

8. **Coupled quintessence / the Fading Dark Sector** (`gravity_model = FadingDarkSector`, parameters `fds_c`,
   `fds_cprime`, default the paper's best fit -0.85, 0.05; or `gravity_model = CoupledQuintessence` with `cq_lambda`,
   `cq_beta`): the Fading Dark Sector of Obied, Vafa & Wu (arXiv:2611.17422), V ~ exp(-c phi), m_DM ~ exp(-c' phi),
   is coupled quintessence with lambda = c, beta = c' (as in SimulationCode and the Einstein-Boltzmann solver). The
   field is light (unscreened, scale independent on N-body scales), so nothing is solved on the grid: the background
   `E(a)`, `phi(a)` and the CDM density with its varying mass are FML's (`Cosmology/Background`,
   `make_coupled_quintessence`; `OmegaB` does not couple), and the particles (CDM + baryons as one fluid, as
   SimulationCode's `GravityModel_CoupledQuintessence`) have
   `dv/dtau = -Gamma v - (3/2) OmegaM P(a) / (a E) D phi`, with `P = (1 + 2 beta^2 f_c^2) rho_m(a) a^3 / OmegaM`,
   `Gamma = -f_c beta dphi/dlna` and `f_c = rho_c / (rho_c + rho_b)`. A kick is `v -> F v + K Acc` with the friction
   integrated exactly (`Cosmology::kick_factor`, `friction_factor`), the growth factors of the ICs include `P` and
   `Gamma`. `ic_growth = model` (default): `pk_file` / sigma8 is the model's linear P(k) at z = 0; `ic_growth = LCDM`:
   LCDM's (the same initial amplitude as an LCDM run with the same seed). Checks: lambda = beta = 0 gives the LCDM
   background, growth, kick and drift factors to 6e-16; the one-fluid growth equals a two-fluid (CDM + baryons)
   integration to 1e-5; a plane wave with beta = 0.3 (G_eff/G = 1.18) follows the model's Zel'dovich solution
   (2.3% rms, as LCDM; 26% with the LCDM growth). 64^3 in 128 Mpc/h, levels 6-10, best fit, `ic_growth = LCDM`, the
   same seed as LCDM: P_FDS / P_LCDM = 1.012 at z = 1 and 0.995 at z = 0 for k < 0.3 h/Mpc, as linear theory
   (1.0121, 0.9948); at z = 0 0.983 at k = 0.5, 0.996 at 1 and 1.009 at 3 h/Mpc. No extra cost (3m45s against 3m41s
   on 2 cores).

9. **CDM and baryons as two sets of particles** (`particle_baryons = true`, `transfer_source`, `transfer_file`,
   `baryon_lattice`): `Npart_1D^3` CDM (`species = 0`) and baryon (`species = 1`) particles on the same lattice
   (`baryon_lattice = offset`: the baryons half a spacing off), with the initial conditions of SimulationCode's
   `particle_baryons` (relative mode in the displacements): one Gaussian field delta_cb(k, zini) with the CDM+baryon
   P(k) of the transfer functions, delta_i = (T_i / T_cb) delta_cb, the 2LPT term of delta_cb, and the velocities
   f_i = f_cb + dlog(T_i/T_cb)/dlna (`InitialConditions/SpeciesIC.h`, `NBody::generate_species_from_delta_cb`). The
   transfer functions are FML transfer tables (`transfer_source = tables`, e.g. from SimulationCode's
   `nbody --write-transfers` with the Einstein-Boltzmann solver, checked against OmegaB, OmegaM, h and the model; the
   background radiation `OmegaR` is then taken from the tables), a CAMB info file (`camb`) or a CLASS run (`class`,
   `class_gauge`), with their amplitude (`A_s`; `pk_file` / `sigma8` are not used). `transfer_file` also works with one
   set of particles (the same delta_cb field: the same seed gives the same phases). The tables must reach zini: a
   redshift outside them is an error (`TransferProviders/README.md`; tables from `nbody --write-transfers` start at
   half the initial scale factor of the SimulationCode parameter file they were made with).
   The density is that of all the CDM+baryons, each species weighted by f_c(a), f_b(a); the refinement counts a
   CDM-baryon pair as one particle, so the grid is that of a one-fluid run. The baryons are collisionless (no
   hydrodynamics). With coupled quintessence / FDS the CDM also feels the fifth force 2 beta^2 f_c(a) of the CDM
   density (a second Poisson solve on the same leaves, full and partial like the first: `compute_cdm_force`) and the
   friction -beta dphi/dlna; the baryons only gravity. Outputs: `pofk_cdm_`, `pofk_baryon_` and `pofk_` (CDM+baryons,
   mass-weighted), with linear theory from the transfer functions; GADGET `gadget_cdm_` and `gadget_baryon_`.
   Checks (EBS tables, 64^3 of each species, z = 49 -> 0):
   - LCDM in 128 Mpc/h: P_cb with two species / one species = 1.0000 +- 5e-4 for k < 0.5 h/Mpc (the same field);
     FDS (best fit) / LCDM per species follows linear theory to < 0.6% for k <= 0.3.
   - 1024 Mpc/h (linear): sqrt(P_b / P_c) at z = 0 is 0.9346 for coupled quintessence (lambda = 0.5, beta = 0.15;
     EBS 0.9342; SimulationCode's PM 0.9386) and 0.9981 for LCDM (0.9980); the CQ / LCDM growth of each species
     within 0.6% of linear theory.
   - 128 Mpc/h, coupled quintessence: the baryon-CDM split on large scales is smaller than linear (0.951 against
     0.932 at k = 0.06, z = 0; PM 0.964): the nonlinear evolution of the relative mode, independent of levelmax (7 or
     10). Part of it may be discreteness instead: the CDM-baryon partners share a cell of the base level (the cell is
     the spacing), whose force couples them more strongly than the fluid would (TreePMCode, where the partner pairs
     are softened, keeps more of the split; SimulationCode's SPECIES.md). Not tested: a run with levelmin + 1, or with
     the offset lattice, would show whether the large-scale split depends on it. On small scales (k > 1) the split depends on the lattice set-up (0.907 same, 0.920 offset at k = 2.5):
     discreteness of the CDM-baryon pairs.
   - Cost (2 cores, CQ): 5m07s against 2m10s with one species (twice the particles and the second Poisson solve);
     LCDM 2m06s against 1m20s.

10. **Covariantised dark Thomson-like scattering** (`gravity_model = CovariantDarkScattering`, parameters `ds_w`,
   `cds_alpha`; Beltran Jimenez et al. 2020, N-body: arXiv:2510.12551; SimulationCode's `CovariantDarkScattering`):
   Q^mu = alpha_bar (u_DE^mu - u_c^mu) exchanges momentum only, so the background is wCDM (FML's
   `make_dark_scattering`), and the CDM has the drag `Gamma = alpha a^3 / (Omega_c0 E)` per ln a
   (`covariant_dark_scattering_cdm_drag`, the rate of the Einstein-Boltzmann solver; alpha = 8 pi G alpha_bar /
   (3 H0^3)): one set of particles `f_c Gamma`, with `particle_baryons` the CDM the full drag and the baryons none. No
   field solve, the Poisson equation is that of GR. The dark energy is smooth and at rest (as SimulationCode): the
   solver's dark energy moves with the dark matter on large scales (R ~ 1/(1 + w)), so the drag is too strong for
   k < ~0.05 h/Mpc. Checks (alpha = 1, w = -0.98):
   - alpha = 0, w = -1 is LCDM to 1e-15; the two-fluid linear growth z = 49 -> 0 relative to alpha = 0 is CDM -9.13%,
     baryons -0.32%, CDM+baryons -7.78% (SimulationCode's SPECIES.md: -9.13, -0.32, -7.77); Gamma = 3.72 today, 0.26
     at a = 0.5. Plane waves: one fluid on the model's Zel'dovich solution; two fluids D_b / D_c = 1.05107 against
     1.05137 from linear theory.
   - 64^3 of each species in 1024 Mpc/h with EBS tables, the growth from z = 49 to 0 relative to LCDM (k = 0.008 -
     0.025 h/Mpc): CDM -9.55%, baryons -0.82%, CDM+baryons -8.20%; SimulationCode (PM, Quinn) -9.56%, -0.87%, -8.22%.
     The EBS has -6.8% for the CDM at k = 0.008 and -9.2% at 0.025 (the moving dark energy). One set of particles
     suppresses P_cb by 0.48% more (the momentum-weighted one-fluid approximation, as in SimulationCode).

11. **DGP gravity** (`gravity_model = DGP`, parameters `dgp_rcH0` (r_c H0, normal branch), `dgp_cross_stencil`
   (`standard` or `plaquette`), `dgp_epsilon`): the brane-bending mode of `MultigridSolver/AMRDGPSolver.h`,
   D^2 phi + [(D^2 phi)^2 - (D_i D_j phi)^2] / alpha = Omega_M a delta / beta(a), alpha = 3 beta a^4 / (r_c H0)^2,
   beta = 1 + 2 r_c H0 E (1 + dlnE/dlna / 3), on the LCDM background (as SimulationCode's `DGP`). It is solved on the
   same leaves with full and partial solves as the potential (the Hessian from the gradient field, the mean of the
   residual subtracted), started from the last field; the fifth force is -D(PhiF) / (a^2 E), PhiF = phi / 2. The
   `plaquette` cross stencil removes the spurious k^0 offset of the standard one (about 0.3% in P_DGP / P_LCDM here;
   see the note on the stencil artefact) at 30-45% more time. Level truncation (`scalar_truncation_level = T`, for any
   scalar field; Barreira, Bose & Li 2015, see MultigridSolver/AMRMultiGridSolver.md): the field is solved only up to
   refinement level T and interpolated to the finer leaves (a full multigrid hierarchy is then used). In this setup
   (levels 6-9, 2 tasks) the DGP solves take 52.6 s on a full hierarchy, 31.0 s with T = 7 and 17.6 s with T = 6,
   with P_DGP changed by 0.17% / 0.52% (T = 7) and 0.7% / 1.7% (T = 6) for k < 1 / k < 5 h/Mpc at z = 0. Check (64^3 in 128 Mpc/h, levels 6-10, r_c H0 = 1,
   against SimulationCode PM with the exact DGP solver on a 128^3 grid, the same initial amplitude), P_DGP / P_LCDM:

   | z | k [h/Mpc] | 0.06 | 0.1 | 0.3 | 0.5 | 1 | 1.5 | 2 | 3 |
   |---|---|---|---|---|---|---|---|---|---|
   | 1 | linear theory 1.078 | | | | | | | | |
   | 1 | SimulationCode | 1.072 | 1.077 | 1.088 | 1.098 | 1.131 | 1.157 | 1.130 | 1.098 |
   | 1 | AMRCode | 1.073 | 1.078 | 1.088 | 1.101 | 1.150 | 1.184 | 1.168 | 1.114 |
   | 0 | linear theory 1.139 | | | | | | | | |
   | 0 | SimulationCode | 1.124 | 1.133 | 1.143 | 1.177 | 1.184 | 1.173 | 1.149 | 1.131 |
   | 0 | AMRCode | 1.126 | 1.135 | 1.147 | 1.188 | 1.223 | 1.199 | 1.186 | 1.146 |
   | 0 | SimulationCode, plaquette | 1.130 | 1.140 | 1.149 | 1.184 | 1.190 | 1.178 | 1.151 | 1.131 |
   | 0 | AMRCode, plaquette | 1.130 | 1.138 | 1.153 | 1.192 | 1.234 | 1.209 | 1.196 | 1.158 |

   The same to 0.4% up to k = 0.3 h/Mpc at all redshifts (z = 0.5 too). For k >= 0.5 AMRCode has 1-3% more of the
   enhancement, not less as for the symmetron and the dilaton: the Vainshtein screening is not stronger at the AMR
   resolution here (not understood in detail; the PM grid smooths the halos that source the boost). All 440 solves
   converged, none redone as full, no negative discriminant. On 2 and 8 tasks P(k) agrees to 0.16% for k < 1 (0.7% at
   k = 3, z = 0). Cost: 102 s against 44 s for LCDM on 8 cores (plaquette 146 s).

Outputs: `pofk_<label>_z<z>.txt` (k, P(k) without shot-noise subtraction, linear P(k)) and optionally GADGET
snapshots and a PNG of the particles in a slab through the middle of the box (`output_images`, `images_npix`,
`images_slab_thickness`), at `output_redshifts`. The parameter file can `include = file` another (shared
settings), and keys that are not parameters give a warning. Every coarse step prints the leaves and particles per level and a timing
breakdown.

## Files

| File | |
|---|---|
| `AMRNBody.h` | The code: `AMRParticle`, `Cosmology` (LCDM, coupled quintessence/FDS or covariant dark scattering), `assign_mass_to_leaves`, `interpolate_to_particle`, `compute_force_field`, `refine_on_particle_count`, `AMRNBodySimulation` |
| `Main.cpp` | Parameter file, power spectrum, initial conditions, time loop and outputs |
| `parameterfile.txt` | Example (64^3 or 32^3 in a 100 Mpc/h box) |
| `tests/TestAMRNBody.cpp` | Deposit, Gaussian blob force, Zel'dovich plane wave (with/without refinement and subcycling), coupled quintessence, two fluids |
| `tests/TestPartialSolve.cpp` | Partial solves of `AMRMultiGridSolver` against full solves |

The library parts (partial solves in `MultigridSolver/AMRMultiGridSolver.h`, the faster `adapt` and lookups in
`AdaptiveMPIGrid/AdaptiveMPIGrid.h`, the table-driven keys in `PeanoHilbertDomain/HilbertCurve.h`) are in the library.

## Tests

- **Deposit:** total mass conserved to 1e-15 (CIC) on a grid refined to level 9; a lattice gives delta = 0.
- **Gaussian blob** (2^18 particles, sigma = 0.02) against the exact periodic force `M(<r)/(4 pi r^2) - r/3`: rms
  radial force error 47-54% on the uniform level 5 grid, 2-5% with levels 5-7 and 1.3-1.6% with levels 5-9 (the
  particle noise).
- **Zel'dovich plane wave** from z = 49 to just before shell crossing (D b = 0.88): rms position error 2.3% with
  32^3 particles on level 5 and 1.0% with 64^3 on level 6 (the force on a plane wave is 0.999 of the exact one at
  the fundamental mode); refined to level 7 on the pancake 0.8-0.9%. Subcycling vs. every particle on the finest
  step: 0.15% of the amplitude. The result does not depend on the time step (40 vs 160 steps: 0.2%).
- **Two fluids** (`testamrnbody twofluid`, ~45 s; also covariant dark scattering, D_b / D_c = 1.05107 against
  1.05137): CDM and baryon particles on a plane wave (D b = 0.15 at a = 0.8):
  LCDM: both species on the Zel'dovich solution together (D_b / D_c = 1 to 1e-6); coupled quintessence with
  beta = 0.3: D_b / D_c = 0.784746 against 0.784771 from the linear two-fluid growth, each species within 8e-4 of it
  (relative to the LCDM run, which removes the force resolution of the 32^3 grid); the same on 1-3 tasks.
- **Coupled quintessence / FDS, covariant dark scattering** (`testamrnbody cq`, seconds): lambda = beta = 0 is LCDM
  to 6e-16; the FDS best fit has G_eff/G of the one fluid in (1, 1 + 2 c'^2); the beta = 0.3 plane wave follows the
  model's Zel'dovich solution and not LCDM's. Covariant dark scattering: alpha = 0, w = -1 is LCDM; the two-fluid
  linear growth is SimulationCode's (to 0.02%); the plane wave (alpha = 1, w = -0.98) follows the model's growth.
- **Partial solves:** recover the full solution to 1e-10 with the fixed cells unchanged (bitwise), 0.05-0.1
  residual reduction per V-cycle. Compact hierarchies give the solutions of full ones: Poisson to the last bit, with
  the mean residual subtracted and DGP (standard and plaquette stencils, full and partial solves) to 3e-16-6e-16 with
  the same V-cycles, on 1, 2 and 4 tasks.
- **LCDM 64^3, 100 Mpc/h, levels 6-10, z = 49 -> 0:** large-scale growth follows linear theory (the growth factor
  agrees with CAMB to 5e-4); P(k) on 1 and 2 tasks agrees to 0.4% at all k; refinement adds the small-scale power
  missing from the uniform base grid (x1.35 at k = 1, x3.3 at k = 3 h/Mpc). With the base grid equal to the
  particle grid the intermediate scales lose a few % of growth (k = 0.3-0.5 h/Mpc at z = 3), as in a PM code with
  Nmesh = Npart; one level finer base grid removes it.

## Performance

The 64^3 LCDM run to z = 0 (42 coarse steps, up to 16 sub-steps at the end) takes 1m12s on 2 cores (8m27s for the
first version). At z = 0 a coarse step costs: refinement 0.8 s, solver setup 1.1 s, densities 1.0 s, solves 2.6 s
(of which the full solve 1.1 s), forces 0.25 s, kicks/drifts 0.2 s. What made it fast (several in the library):

- `AdaptiveMPIGrid::adapt`: 2:1 balance with a work list (only leaves next to a leaf being refined are checked):
  a no-op adapt went from 2.7 s to 0 for 300k leaves, refining from scratch 15.8 s -> 3.1 s. Same leaf sets
  (the grid tests give the same hashes on 1-5 tasks).
- `HilbertCurve`: keys from state tables (derived from the bitwise Skilling transform, so the same curve): 4-5x
  faster in 3D; `cell_key(x, level)` computes only the top levels for a whole cell.
- `AdaptiveMPIGrid::find_leaf_near(x, hint, level)`: searches the leaves around a hint first (face neighbours,
  CIC stencils).
- `AMRMultiGridSolver`: partial solves whose V-cycles only touch the unknowns (lists per level, selective
  transfers `restrict_average_selected`/`gather_from_coarse_selected`, stopping at the coarsest level with
  unknowns): a sub-step solving only level 10 costs ~1/100 of a full V-cycle. Full solves: a cell with the same
  equation on the next coarser level gets its FAS source copied instead of computing a residual and the coarse
  operator (S_c = S), and the prolongation only computes gradients where they are used (2.5x faster full solve;
  `AMRPoissonExample` gives the same output).
- The potential and the particle counts are carried through refinement and load balancing on the grid: the full
  solve starts from the last potential, and the counts of the refinement are the density of the full solve.
- Particles are sorted along the curve at each regrid and cache their leaf; sub-step densities only deposit the
  particles that can reach the solved levels (leaf at those levels, or touching a finer leaf: exact).

## Limitations / next steps

- **Partial solves next to large fixed regions.** On the coarse levels a cell mixing fixed and unknown leaves is
  held fixed, which moves the boundary of the unknown region by up to a coarse cell. For a large unknown region
  next to fixed cells the V-cycle can stagnate; the solver then stops early and the step is redone as a full solve
  (counted as "redone as full"; once in the refined Zel'dovich run, never in the LCDM run). Also, with less than
  10% of the box fixed a full solve is done directly. A coarse operator that knows where the boundary is (Guillet &
  Teyssier 2011, as RAMSES) would remove this.
- Every sub-step drifts all particles (Gadget-style) and passes once over all particles to find which to deposit.
  The full solve, the solver setup (truncated grids, faces, transfers) and the refinement are O(leaves) per coarse
  step and now dominate.
- With the base level equal to the particle grid, intermediate scales lose a few % of growth (see Tests).
- No OpenMP. Flat LCDM backgrounds (no massive neutrinos).
- **Memory**: about 1.0 kB per particle for LCDM and 1.15 kB with the symmetron or the dilaton (peak, 64^3 in
  128 Mpc/h, levels 6-12: 0.26 and 0.30 GB; a 256^3 run with levels 8-14 should need some 16-18 GB). Measured in the
  64^3 LCDM run: the multigrid solver 0.54 kB per particle (the log gives it by part at every output, "solver
  memory"), the particles 0.14 kB (96 bytes, 1.5 times reserved for the MPI exchange), the grid 0.09 kB, the forces
  per leaf 0.03 kB, the program and MPI about 20 MB; the rest is temporary (refinement, solves, outputs) and memory
  that the allocator keeps once freed. It was 2.7 kB (LCDM) and 4.8 kB (symmetron) per particle. Then (1) the solvers
  of a run share one hierarchy (the scalar field's solver only adds its fields); (2) the faces take 5 instead of 20
  bytes, the transfers between levels 9 instead of 24 bytes per cell, and the gradient is kept in one buffer instead
  of one array per level (1.7 and 1.9 kB); (3) the levels between the base level and the finest store only the cells
  near the refined regions instead of a copy of the whole base grid each (`AMRMultiGridHierarchy` with compact =
  true; 1.3 and 1.4 kB); (4) lower peaks: the old solvers are freed before the grid is refined (when it changes) and
  before the outputs (rebuilt at the next force computation), the grid and the forces have no spare capacity, the
  P(k) copies only the positions, and the temporaries of the V-cycle are one set for all the levels. The results are
  the same to the last bit (P(k) and snapshots of LCDM, symmetron and dilaton runs on 1 and 2 tasks), and the runs
  are faster (64^3 on one task: LCDM 102 -> 94 s, symmetron 140 -> 103 s; the solves take 25% less time, the solver
  setup at a regrid 10% more). Before that, freeing the old solver before building the new one at a regrid and 32
  bit face indices had brought it down from 5.8 kB.
  DGP: the Hessian needs the gradients of the neighbours, so on the compact levels 3 rings of cells are kept around
  the refined regions (4 with the plaquette stencil), a cell has the same equation on the next level only if no cell
  within 2 face hops is merged, and the mean of the residual on a compact level adds the level-0 residuals of the
  leaves that are the same cell there (`AMRMultiGridHierarchy` stencil_radius, `leaf_same`). Solver memory per
  particle (64^3 in 128 Mpc/h, levels 6-10, peak): LCDM 0.55 kB, DGP 0.98 kB (1.27 kB on a full hierarchy), with the
  plaquette stencil 1.33 kB (1.64 kB); P(k) identical to the full-hierarchy runs.
