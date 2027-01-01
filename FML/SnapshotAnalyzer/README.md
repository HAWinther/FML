# SnapshotAnalyzer

`SnapshotAnalyzer` is a standalone executable for post-processing Gadget snapshots (binary or HDF5). It uses FML's Gadget reader and analysis kernels, and does not include
or depend on `SimulationCode` or `NBodySimulation`.

## Build

From this directory, use the same compiler and dependency configuration as the
rest of FML:

```sh
make
```

Lua and FFTW are required. MPI and OpenMP follow the normal `Makefile.config`
options. ZOBOV and DTFE use FML's own tessellation, or CGAL's in a `make USE_CGAL=true` build (`zobov_tessellation`,
`dtfe_tessellation` = "cgal"). Gadget HDF5 snapshots
need `make USE_HDF5=true`.

## Capabilities

All the analyses are the shared analysis code in [FML/Analysis](../Analysis/README.md). P(k), multipoles, the
bispectrum, FoF/SO halos (and relaxed FoF) and baryonification have the same parameter names, defaults, algorithms
and output files as SimulationCode, so the two give the same result for the same particles.

- Particle positions, velocities, IDs, types and masses from Gadget binary (`prefix.0, prefix.1, ...` or a single
  file `prefix`) or Gadget HDF5 snapshots (`prefix.hdf5` or `prefix.0.hdf5, ...`; per-particle `Masses` are read
  for types with MassTable = 0); `particle_types` selects the Gadget types to analyse (default: all).
- `snapshot_read_mode = "files_per_task"` (default): each MPI task reads every NTasks-th file and the particles are
  then sent to the task owning their position, so every file is read once. `"all_tasks"`: every task reads every
  file and keeps its own particles (the earlier behavior).
- The cosmology for the analyses (critical-density SO masses, redshift-space displacements) is LCDM from the
  snapshot header (`Omega0`, `OmegaLambda`, plus `cosmology_Omega_r`), or H(a)/H0 from a table
  (`cosmology_hubble_table`, columns a and H/H0, e.g. SimulationCode's `cosmology_<name>.txt`). The density parameter
  of the selected particles comes from their total mass.
- Mass-weighted P(k) (`pofk_z<z>.txt`) with interlacing, density assignment and shot-noise subtraction.
- Redshift-space multipoles (`pofk_multipole_z<z>.txt`): the velocity-to-displacement factor
  `1 / (100 a E(a) B)` comes from the cosmology.
- Bispectrum B(k1, k2, k3) (`bispectrum_z<z>.txt`, SimulationCode's parameters and columns: the bin indices, the
  mean k of the bins, B, the reduced bispectrum Q and the number of triangles / (2 pi)^3, for all
  `bispectrum_nbins`^3 bins; linear bins from 0 to the Nyquist frequency, or of equal width from `bispectrum_kmin`
  to `bispectrum_kmax`). Memory and time grow as `bispectrum_nbins` grids of `bispectrum_nmesh`^3 and
  `bispectrum_nbins`^3 integrals. On a SimulationCode snapshot it equals SimulationCode's own bispectrum to the
  float32 precision of the Gadget positions (~2e-6).
- Cosmic-web classification with the T-web (Hahn et al. 2007; [FML/CosmicWeb](../CosmicWeb/README.md)): the
  eigenvalues of the tidal tensor of the Gaussian-smoothed density (`cosmicweb_smoothing_scale_mpch`) classify the
  cells as voids, sheets, filaments or knots (0-3 eigenvalues above lambda_th). `cosmicweb_z<z>.txt`: the volume and
  mass fractions of the four types for each of `cosmicweb_lambda_thresholds` (the mass fractions weight the cells by
  the unsmoothed density on the same grid).
- Comparison with a reference snapshot of the same initial phases (`compare = true`, `compare_z<z>.txt`): P, P_ref,
  the cross spectrum, P/P_ref - 1 and 1 - r^2 in the same bins. The two may have different particle numbers and file
  formats. The offset of each particle lattice (the mean of x - q, q from the IDs) is subtracted; with
  `compare_particles = true` the displacements and velocities of the particles on common lattice points are compared
  (rms, largest difference, correlation; in the header of the file). See FML/Analysis/Comparison.h.
- Simulations with opposite initial phases (`phasepair = true`, `phasepair_z<z>.txt`): half the difference and half the sum
  of the displacements (and velocities) of `snapshot_input` and `phasepair_opposite_snapshot` are the odd (first, third)
  and even (second, fourth) orders of perturbation theory. Their spectra, and the errors against a reference pair.
  Needs IDs in lattice order, and a number of tasks that divides N (N^3 particles). See FML/Analysis/PhasePairs.h.
- Halo counts above given particle numbers (`fof_count_npart`, `halo_counts_z<z>.txt`).
- Halo power spectra (`halopofk = true`, `halopofk_z<z>.txt`): P_hh (1/n subtracted) and the cross spectrum P_hm with
  the particles, for the halos with at least `halopofk_npart_min` particles and for the most massive ones with a number
  density `halopofk_number_density` (e.g. for the bias at fixed abundance; with `halopofk_mass_definition = "so"` at the
  SO centers and without overlapping halos). See FML/Analysis/HaloStatistics.h.
- Halo profiles (`haloprofile = true`, `haloprofile_z<z>.txt`): stacked in mass bins the density, its error from the
  scatter between the halos, the mean radial velocity and the radial and tangential velocity dispersion. Radii in units
  of the halo radius or in Mpc/h; around the SO centers if `fof_so_definitions` is set.
- Halos against those of a reference simulation with the same phases (`halomatch = true`, `halomatch_z<z>.txt`): N(>M) of
  both, and in bins of the reference mass the median and scatter of the mass ratio, the distance and the velocity
  difference of the halos that are each other's nearest neighbour within `halomatch_max_distance`;
  `halomatch_abundance_z<z>.txt`: the masses of both at the same number density (the mass calibration). The reference is
  a catalogue `halos_z<z>.txt`. The offset between the particle lattices of the two codes is measured from the pairs and
  subtracted (`halomatch_remove_offset`): otherwise many pairs are lost. See FML/Analysis/HaloMatching.h.
- Galaxies (`hod = true`, `galaxypofk_z<z>.txt`): placed in the halos (Zheng et al. 2007, FML/HOD), and their spectra in
  real and redshift space, with the masses found or by abundance matching (`hod_reference_catalogue`). See
  FML/Analysis/GalaxyMocks.h.
  The halo spectra, profiles, matching and galaxies use the halos of `fof = true`, or of a catalogue written earlier (`halo_catalogue`): e.g. with
  `particle_types = {3}` the neutrinos around the halos of the cold matter.
- Shot noise of particles from a lattice (`shotnoise = true`, `shotnoise_z<z>.txt`): the noise of the sublattice of every
  `shotnoise_step`-th particle, <|delta_sub - delta|^2>, and the estimate <|delta_A - delta_B|^2>/4 from the halves of a
  checkerboard, for the sublattice and for all the particles. It is far below 1/n at early times. Not
  for a glass, whose parts are noisy. See FML/Analysis/LatticeNoise.h.
- Redshift-space multipoles without virial motions (`bulkvelocity = true`): the particles in halos get the velocity of the
  halo, or all particles the smoothed velocity field. See FML/Analysis/BulkVelocities.h.
- Corrections of PM runs before all analyses: potential gradient descent (`pgd = true`, FML/Analysis/PGDCorrection.h) and the
  missing velocity dispersion of the halos (`velocity_kick = true`, FML/Analysis/VelocityKick.h;
  [VELOCITY_DISPERSION.md](../SimulationCode/VELOCITY_DISPERSION.md)).
- Hybrid bias spectra (Modi, Chen & White 2020; Kokron et al. 2021): the 15 cross spectra P_ab(k) of the Lagrangian
  bias operators 1, delta_L, delta_L^2 - <delta_L^2>, s^2 - <s^2>, nabla^2 delta_L, evaluated on the particle lattice
  and advected with the particles (`hybridbias_z<z>.txt`, SimulationCode's columns plus `Plinear(k)`, the linear
  field of this realization scaled to the snapshot, in the same bins). Needs a simulation started from a lattice.
  The linear field delta_L comes from
  - an initial-conditions snapshot of the same particles (`hybridbias_ic_snapshot`, e.g. SimulationCode with the
    initial redshift in `output_redshifts`): the lattice (and its offset) from the positions, delta_L = -div Psi of
    the displacement Psi = x - q, minus the second order part (3/7) sum_{i<j} (phi_ii phi_jj - phi_ij^2) with
    nabla^2 phi = -div Psi (`hybridbias_ic_lpt_correction = "2lpt"`; "none" for Zel'dovich IC). The particles are
    matched to the lattice by ID, so any ID scheme works. The IC must be early enough that every particle is within half a cell of
    its lattice point (checked: every lattice point must get exactly one particle);
  - or a file (`hybridbias_linear_field_source = "file"`, `hybridbias_linear_field_file`): a real-space grid on the
    lattice written by SimulationCode (`hybridbias_output_linear_field = true`) or by your own IC code (format and a
    numpy writer in `FML/ComputePowerSpectra/HybridBiasLinearFieldIO.h`). The lattice index of a particle is
    `id - hybridbias_id_offset` = (ix N + iy) N + iz (SimulationCode's IDs), or from `hybridbias_ic_snapshot` if
    that is also given.

  The field is scaled with D(z)/D(z_L) of the analysis cosmology (scale independent; `hybridbias_growth_ratio`
  overrides it, e.g. for scale-dependent growth set it per run or use SimulationCode's in-run spectra). Set
  `cosmology_Omega_r` to the radiation of the simulation: without it D(z)/D(z_L) is ~0.4% too large from z_L = 20.
  On a SimulationCode run (64^3 in 256 Mpc/h) the spectra from the linear field file equal the in-run ones to 2e-5 of
  sqrt(P_aa P_bb); from the IC snapshot (2LPT IC at z = 20) to < 0.3% for most pairs (0.8% for delta^2 delta^2,
  s^2 s^2) with the 2LPT correction and up to 18% without it.

  With `hybridbias_rsd = true` also the redshift-space multipoles P_ab^l(k), l = 0, 2, ..., `hybridbias_rsd_ellmax`,
  of the 15 spectra: the operators are assigned at the redshift-space positions s = x + v_n n of the particles
  (plane-parallel along each box axis, the mean of the three; the velocities are converted as for `pofk_multipole`),
  `hybridbias_rsd_z<z>.txt` (k, number of modes, then the multipoles of each pair; the shot noise in the header).
  With `hybridbias_rsd_bulkvelocity = true` also with the velocities of `bulkvelocity` (halo or smoothed).
  The snapshot needs velocities. Predictions (Zel'dovich, one loop) and the Zel'dovich control variate are in
  `FML/ComputePowerSpectra/HYBRID_BIAS_RSD.md` (SimulationCode writes them in the run). On a SimulationCode run the
  multipoles equal the in-run ones to 1e-5 - 4e-4.
- Minkowski functionals V0-V3 (volume, surface area, integrated mean curvature, Euler characteristic per volume) of
  the excursion sets delta >= delta_th of the Gaussian-smoothed density contrast ([FML/Morphology](../Morphology/README.md),
  exact counts of the voxel complex, the isotropic Crofton estimator). Thresholds in nu = delta / sigma_0
  (`minkowski_threshold_variable = "nu"`) or in delta. `minkowski_z<z>.txt`: per threshold V0-V3 in (h/Mpc)^k, the
  Gaussian random field predictions for the sigma_0 and sigma_1 of the same field (Tomita 1986; Schmalzing &
  Buchert 1997; departures measure non-Gaussianity), the Euler characteristic of the excursion set and the exact
  voxel-surface V1, V2. On a Gaussian random field the measured functionals agree with the predictions to ~1% (V0,
  V1), ~5% (V2) and ~8% (V3) of their amplitude for one 96^3 realization. The density is not deconvolved by the
  assignment window: use a smoothing scale of several cells.
- Distributed periodic Friends-of-Friends halos with optional spherical overdensity masses
  (`fof_so_definitions = {"200m", "500c", "vir"}`), overlap flags, the halo catalogue (`halos_z<z>.txt`, or `.hdf5`
  with `fof_output_fileformat = "HDF5"` and `USE_HDF5=true`) and mass functions (`massfunc_z<z>.txt`,
  `massfunc_so<def>_z<z>.txt`).
- Relaxed FoF (`fof_relaxed = true`; [FriendsOfFriends/RelaxedFoF.md](../FriendsOfFriends/RelaxedFoF.md)) instead of
  standard FoF, for low-resolution simulations (Dai et al. 2019, as FastPM's RFOF): a linking length per halo-size
  bin (longer for small halos) and rejection of fake halos by their velocity dispersion. The `fof_relaxed_*`
  parameters and defaults are SimulationCode's (FastPM's fit for a 0.3 Mpc/h mean separation and 40 FastPM steps:
  refit for other simulations); the catalogue gets the pass, bin, linking length and sigma_v / V_std of each halo
  (text columns, HDF5 group `RelaxedFoF`). The velocities must be peculiar velocities (km/s after the Gadget
  sqrt(a) convention) and the redshift that of the snapshot: r0(z) <= 0 (every halo rejected) for z > 2.2 with the
  defaults.
- Voxel watershed void catalogues from a smoothed density field, with grid, smoothing, density cut, and
  zone-merging controls (`voids_z<z>.txt`).
- Spherical underdensity voids with configurable density threshold, radius cuts, recentering, and overlap removal
  (`voids_spherical_z<z>.txt`).
- ZOBOV Voronoi-watershed void catalogues (`voids_zobov_z<z>.txt`).
- DTFE density contrast, peculiar velocity (km/s), divergence and vorticity (km/s per Mpc/h) spectra
  (`dtfe_spectra_z<z>.txt`); optionally the fields as one text file per MPI task
  (`dtfe_fields_z<z>.rank<NNNNN>.txt`).
- Images (`images = true`): PNG pictures of a slab of the density (1 + delta) and the velocity divergence
  (-div v / (a H) = f delta in linear theory) projected along an axis, `image_density_z<z>.png` and
  `image_velocity_divergence_z<z>.png` (and `.npy` with `images_npy`), as SimulationCode's images (the same keys;
  the other fields of SimulationCode need a simulation). See FML/Analysis/Images.h and FML/Visualization.
- Position-only baryonification with M200c hosts around FoF halos and the FML finite-support profile transport:
  the host catalogue (`baryonification_z<z>.txt`), P(k) before and after (`pofk_baryonified_z<z>.txt`) and, with
  `baryonification_output_particles = true`, the corrected Gadget snapshot (`gadget_baryonified_z<z>.*`).
- The Newtonian gauge (`newtonian_gauge = true`, `pofk_newtonian_gauge_z<z>.txt`): the particles (whose positions are
  those of the N-body gauge) are moved to their positions in the Newtonian gauge; P(k) before, of the counts after, and
  of the density in the Newtonian gauge, delta_counts + 3 Phi. Late times (radiation neglected in the displacement);
  matters for k < 0.01 h/Mpc only. Not together with baryonification: both move the particles. See
  FML/Analysis/NewtonianGauge.h. `newtonian_gauge_first = true`: displace before the other analyses, which then see the
  Newtonian-gauge positions.

The files are written to `output_folder` with SimulationCode's names (z with three decimals). The reader currently
loads Gadget binary and HDF5 snapshots.

## Parameter file

The executable accepts a Lua file. Names in the file that are not parameters give a warning; names that were
parameters in earlier versions give an error that says what to use instead. A configuration with the defaults:

```lua
snapshot_input = "./snapshot_001/snapshot_001" -- Gadget file prefix
snapshot_format = "gadget" -- or "gadget_hdf5" (USE_HDF5=true)
snapshot_read_mode = "files_per_task" -- or "all_tasks"
particle_types = {} -- Gadget types to analyse, e.g. {1}; empty: all
snapshot_length_unit_mpch = 1.0 -- the snapshot length unit in Mpc/h (0.001 for kpc/h)
snapshot_mass_unit_msunh = 1e10 -- the snapshot mass unit in Msun/h
particle_allocation_factor = 1.25 -- room for particles moving between MPI tasks
cosmology_Omega_r = 0.0 -- radiation in the LCDM expansion history from the header
cosmology_hubble_table = "" -- or a file with columns a, H(a)/H0
output_folder = "."

pofk = true
pofk_nmesh = 256 -- must be divisible by the number of MPI tasks
pofk_interlacing = false
pofk_subtract_shotnoise = false
pofk_density_assignment_method = "CIC" -- NGP, CIC, TSC, PCS, PQS
pofk_nbins = 0 -- 0: nmesh/2 linear bins of width 2pi/B (as SimulationCode)
pofk_log_binning = false -- logarithmic bins from 2pi/B to the Nyquist k (with nbins > 0)

pofk_multipole = false
pofk_multipole_nmesh = 256
pofk_multipole_interlacing = false
pofk_multipole_subtract_shotnoise = false
pofk_multipole_ellmax = 4 -- even; P_0, P_2, ..., P_ellmax
pofk_multipole_density_assignment_method = "CIC"
pofk_multipole_nbins = 0
pofk_multipole_log_binning = false
pgd = false -- potential gradient descent of the particles before all analyses, with the parameters pgd_* of SimulationCode (FML/Analysis/PGDCorrection.h)
velocity_kick = false -- velocity correction of PM halos before all analyses (after pgd), with the halos of the fof_ settings (FML/Analysis/VelocityKick.h):
velocity_kick_mode = "apply" -- or "measure": write velocity_kick_table_z<z>.txt, the dispersion profiles of this (converged) simulation
velocity_kick_table = "" -- the table to use (apply)
velocity_kick_sigma8 = 0.0 -- sigma8 at z = 0 of this simulation; needed in both runs to scale the field part to another cosmology
velocity_kick_nparticle_edges = {20, 50, 100, 300, 1000, 2000, 4000, 8000, 16000, 32000, 64000} -- halo-size bins (measure)
velocity_kick_min_halos = 10 -- bins with fewer halos in the table use the next smaller one
velocity_kick_max_sigma_ratio = 2.0 -- halos hotter than this times the expected dispersion are left out of the mean profiles; 0: use all
velocity_kick_correlation_length = 0.1 -- of the random velocities in a halo, in R200m; 0: independent particles
velocity_kick_field = true -- also the particles outside halos
velocity_kick_field_nmesh = 0 -- grid of the local density and velocity; 0: one cell per particle
velocity_kick_thin = 1 -- measure: every thin-th particle of the lattice per dimension (IDs), for a table at thin times the mean particle separation
velocity_kick_seed = 1234
bulkvelocity = false -- P_ell without virial motions, with the settings of pofk_multipole (FML/Analysis/BulkVelocities.h):
bulkvelocity_halo_mass_min = {0.0} -- pofk_multipole_halo<i>_z<z>.txt: particles in FoF halos (settings fof_) above this mass (Msun/h) get the velocity of the halo (relaxed FoF with fof_relaxed = true); {}: not done
bulkvelocity_smoothing_mpch = {} -- pofk_multipole_smooth<i>_z<z>.txt: all particles get the mass-weighted velocity field smoothed over this radius (Mpc/h)
bulkvelocity_smoothing_filter = "gaussian" -- or "tophat"
bulkvelocity_smoothing_nmesh = 512

bispectrum = false
bispectrum_nmesh = 128
bispectrum_nbins = 16 -- linear bins from 0 to the Nyquist frequency
bispectrum_density_assignment_method = "CIC"
bispectrum_interlacing = true
bispectrum_subtract_shotnoise = false
bispectrum_shell_overlap_weights = false -- weight the cells by their overlap with the shells
bispectrum_kmin = 0.0 -- lower edge of the first bin (h/Mpc); with this or bispectrum_kmax > 0 all bins have the same width
bispectrum_kmax = 0.0 -- upper edge of the last bin (h/Mpc); 0: the Nyquist frequency

images = false
images_fields = {"density"} -- and "velocity_divergence"
images_nmesh = 256
images_npix = 0 -- pixels per side (0: images_nmesh)
images_axis = 2
images_slab_center = 0.5 -- units of the box
images_slab_thickness = 0.1 -- units of the box (1: the whole box)
images_density_assignment_method = "CIC"
images_colormap = "" -- "": magma for the density, coolwarm for the velocity divergence
images_npy = false

compare = false
compare_reference_snapshot = "" -- prefix of the reference snapshot
compare_reference_format = "" -- gadget or gadget_hdf5; empty: snapshot_format
compare_reference_length_unit_mpch = 1.0 -- 0.001 for kpc/h
compare_nmesh = 256
compare_interlacing = true
compare_density_assignment_method = "CIC"
compare_nbins = 0
compare_log_binning = false
compare_lattice_offset = true -- needs IDs that are N^3 consecutive numbers; false: compare as they are
compare_particles = false -- also particle by particle (one lattice a multiple of the other)
compare_id_tile = 0 -- 0: id = (ix N + iy) N + iz + const; 64: 2LPTic order (blocks of 64^3)
compare_reference_id_tile = 0
compare_use_reference_velocities = false -- before all measurements, every particle gets the velocity of its partner

phasepair = false
phasepair_opposite_snapshot = "" -- the same simulation with the initial field times -1
phasepair_reference_snapshot = "" -- a better simulation (empty: only the spectra)
phasepair_reference_opposite_snapshot = ""
phasepair_nbins = 0
phasepair_log_binning = false
phasepair_id_tile = 0

hybridbias = false
hybridbias_nmesh = 128
hybridbias_noperators = 5 -- 1, delta, delta^2, s^2, nabla^2 delta: 15 spectra
hybridbias_density_assignment_method = "CIC"
hybridbias_interlacing = true
hybridbias_subtract_shotnoise = false
hybridbias_smoothing_scale = 0.0 -- Mpc/h, of the linear field; 0: none
hybridbias_smoothing_filter = "gaussian" -- or tophat, sharpk
hybridbias_kcut_over_nyquist = 1.0 -- spherical cut of the linear field at this times the lattice Nyquist; 0: none
hybridbias_linear_field_source = "ic_snapshot" -- or "file"
hybridbias_ic_snapshot = "" -- prefix of the IC snapshot (same snapshot_format)
hybridbias_ic_lpt_correction = "2lpt" -- or "none" (Zel'dovich IC)
hybridbias_linear_field_file = "" -- e.g. SimulationCode's hybridbias_linear_field_<name>.dat
hybridbias_id_offset = 0 -- lattice index = id - offset (file source without an IC snapshot)
hybridbias_growth_ratio = 0.0 -- D(z)/D(z_L); 0: from the cosmology
hybridbias_rsd = false -- also the redshift-space multipoles: hybridbias_rsd_z<z>.txt
hybridbias_rsd_ellmax = 4 -- even
hybridbias_rsd_velocity_scale = 1.0 -- multiply the velocities in redshift space (response to the growth rate)
hybridbias_rsd_bulkvelocity = false -- also with the velocities of the halos or smoothed (settings bulkvelocity_, fof_): hybridbias_rsd_<name>_z<z>.txt

cosmicweb = false
cosmicweb_nmesh = 128
cosmicweb_smoothing_scale_mpch = 2.0 -- Gaussian, exp(-k^2 R^2 / 2); 0: none
cosmicweb_lambda_thresholds = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}
cosmicweb_density_assignment_method = "CIC"

minkowski = false
minkowski_nmesh = 128
minkowski_smoothing_scale_mpch = 5.0 -- Gaussian; several cells
minkowski_density_assignment_method = "CIC"
minkowski_threshold_variable = "nu" -- nu: delta_th = nu sigma_0 of the smoothed field; delta: delta_th itself
minkowski_threshold_min = -3.0
minkowski_threshold_max = 3.0
minkowski_nthresholds = 25 -- linear from min to max

fof = false
fof_nmin_per_halo = 20
fof_linking_length = 0.2 -- units of the mean particle separation
fof_nmesh_max = 0 -- 0: automatic
fof_buffer_length_mpch = 3.0 -- buffer from the neighbor tasks and SO search radius
fof_output_fileformat = "ascii" -- or "HDF5"
fof_massfunction_nbins = 30
fof_massfunction_Mmin = 1e10
fof_massfunction_Mmax = 1e16
fof_so_definitions = {} -- e.g. {"200m", "500c", "vir"}
fof_count_npart = {} -- e.g. {50, 100}: also halo_counts_z<z>.txt, the number of halos with >= n particles

halo_catalogue = "" -- halos_z<z>.txt for halopofk, haloprofile and halomatch; empty: the halos of fof = true
halo_so_definition = "" -- the SO mass for the so options of these three: e.g. "100m" (in fof_so_definitions); empty: the first one
halo_mass_ratio_table = "" -- so_mass_ratio_<def>_z<z>.txt of a converged run (fof_so_mass_ratio): multiply that mass by the ratio
halomatch = false
halomatch_reference_catalogue = "" -- halos_z<z>.txt of the reference
halomatch_mass_definition = "fof" -- or so: the first SO definition, without overlapping halos
halomatch_reference_mass_definition = "" -- the same for the reference; empty: as halomatch_mass_definition
halomatch_max_distance = 1.0 -- Mpc/h
halomatch_npart_min = 20
halomatch_remove_offset = true
halomatch_log10mass_edges = {11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0}
hod = false -- galaxies in the halos and their spectra: galaxypofk_z<z>.txt (real space, P0, P2, P4)
hod_log10_mmin = 13.0 -- masses M_200m in Msun/h
hod_sigma_log10_mass = 0.3
hod_log10_m0 = 13.0
hod_log10_m1 = 14.0
hod_alpha = 1.0
hod_mass_definition = "so" -- or "fof"; the SO mass is that of halo_so_definition
hod_reference_catalogue = "" -- abundance matching: the masses of this halos_z<z>.txt, by rank
hod_number_density = 0.0 -- > 0: shift log10 Mmin, M0 and M1 together until the expected number density (h/Mpc)^3 is this
hod_satellites = "nfw" -- NFW profile and Gaussian velocities from the mass; "particles": random particles within the radius of the halo, with their velocities (needs the snapshot of the halos)
hod_satellite_velocity_bias = 1.0
hod_nrealizations = 1 -- average over the random occupation
hod_seed = 1234
hod_nmesh = 256
hod_interlacing = true
hod_density_assignment_method = "PCS"
hod_nbins = 0
hod_log_binning = false
hod_output_galaxies = false -- galaxies_z<z>.txt of the first realization
halopofk = false
halopofk_nmesh = 256
halopofk_interlacing = true
halopofk_density_assignment_method = "PCS"
halopofk_nbins = 0
halopofk_log_binning = false
halopofk_npart_min = {} -- e.g. {100, 300}
halopofk_number_density = {} -- (h/Mpc)^3, e.g. {3e-4}
halopofk_mass_definition = "fof" -- or "so": the mass for halopofk_number_density
haloprofile = false
haloprofile_log10mass_edges = {12, 13, 14, 15}
haloprofile_mass_definition = "fof" -- or "so"
haloprofile_radius_unit = "r200m" -- the radius of the halo (first SO definition), or "mpch"
haloprofile_rmin = 0.05
haloprofile_rmax = 4.0
haloprofile_nbins = 20

shotnoise = false
shotnoise_nmesh = 256
shotnoise_interlacing = true
shotnoise_density_assignment_method = "PCS"
shotnoise_nbins = 0
shotnoise_log_binning = false
shotnoise_step = 2
shotnoise_id_tile = 0 -- as compare_id_tile
fof_so_nmin_center = 20
fof_so_grow_radius_factor = 2.0 -- SO spheres grown to this x 1.5 R_200m(FoF mass), doubled while above Delta; 0: the whole buffer
fof_so_clean_definitions = {} -- e.g. {"100m"} with fof_so_definitions = {"200m", "100m"}: a halo inside R_100m of a heavier one gets the typical M_100m for its M_200m (for ranking halos by M_100m, e.g. abundance matching)
fof_so_mass_ratio = false -- write so_mass_ratio_<def>_z<z>.txt, the median M_first / M_<def>, for each other SO definition
fof_relaxed = false -- relaxed FoF instead (then fof_linking_length and fof_nmin_per_halo are not used)
fof_relaxed_mode = "fastpm" -- or "paper" (shorter linking lengths for the particles of rejected halos)
fof_relaxed_l1 = 0.25 -- linking length of the smallest halos: l1 - a1 / (1 + z)
fof_relaxed_a1 = 0.012
fof_relaxed_l6 = 0.24 -- of the largest halos: max(l6 - a2 / (1 + z), fof_relaxed_linking_length_min)
fof_relaxed_a2 = 0.06
fof_relaxed_linking_length_min = 0.2
fof_relaxed_bin_edges = {20, 40, 80, 160, 320} -- upper edges (particles) of the halo bins
fof_relaxed_nmin = 8
fof_relaxed_velocity_rejection = true -- reject sigma_v(3D) > r0 1100 km/s (E(z) M / 1e15 Msun/h)^(1/3)
fof_relaxed_b1 = 7.02 -- r0 = b1 - b2 ln(1 + z)
fof_relaxed_b2 = 6.025
fof_relaxed_r0_min = 0.0 -- floor of r0 (0: none)

voids = false
spherical_voids = false
zobov_voids = false
void_nmesh = 0 -- Revolver default; explicit sizes must be divisible by MPI task count
void_smoothing_scale = -1.0 -- negative selects mean particle spacing
void_smoothing_method = "revolver" -- or "gaussian"
void_density_assignment_method = "CIC"
void_min_density = 1.0
void_merging = "none" -- or "threshold", "full" (also used by ZOBOV)
void_link_density_threshold = 0.2
spherical_void_delta = -0.8
spherical_void_candidate_density_cut = 0.5
spherical_void_max_radius_mean_separation = 8.0
spherical_void_min_radius_mean_separation = 2.0
spherical_void_recentering_steps = 0
spherical_void_max_overlap = 0.0
zobov_tessellation = "native" -- or "cgal" (USE_CGAL=true builds)
zobov_buffer_fraction = 0.5 -- cgal only
zobov_random_fraction = 0.3 -- cgal only
zobov_min_density_cut = 1.0
zobov_min_particles = 5

dtfe = false
dtfe_tessellation = "native" -- or "cgal" (USE_CGAL=true builds)
dtfe_nmesh = 128 -- must be divisible by MPI task count
dtfe_buffer_fraction = 0.5 -- cgal only: increase if cells come out as NaN (large voids, many tasks)
dtfe_random_fraction = 0.3 -- cgal only
dtfe_sampling = "cell_average" -- or "grid_point"
dtfe_weighting = "volume" -- or "mass"
dtfe_nsub = 2 -- samples per dimension for cell_average
dtfe_nbins = 40 -- logarithmic k-bins of the spectra
dtfe_write_fields = false

newtonian_gauge = false
newtonian_gauge_nmesh = 256
newtonian_gauge_interlacing = true
newtonian_gauge_density_assignment_method = "PCS"
newtonian_gauge_nbins = 0
newtonian_gauge_log_binning = false
newtonian_gauge_growth_rate = 0.0 -- f = dlnD/dlna; 0: Omega_m(a)^0.55
newtonian_gauge_first = false -- Before the other analyses

baryonification = false -- uses the pofk_* settings for P(k) before/after
baryonification_baryon_fraction = 0.157 -- Omega_b / Omega_m; illustrative, set to the intended model value
baryonification_output_particles = false
baryonification_min_halo_mass_msunh = 1.0e12
baryonification_fof_linking_length = 0.2
baryonification_fof_min_particles = 20
baryonification_fof_nmesh_max = 0
baryonification_fof_buffer_mpch = 3.0
baryonification_profile_radial_bins = 2048
baryonification_min_radius_over_r200 = 1.0e-6
baryonification_max_radius_over_r200 = 30.0
baryonification_gas_mass_scale_msunh = 1.0e14
baryonification_gas_mass_exponent = 0.3
baryonification_gas_core_radius_over_r200 = 0.1
baryonification_gas_ejection_radius_over_r200 = 4.0
baryonification_truncation_radius_over_r200 = 4.0
baryonification_stellar_mass_scale_msunh = 2.5e11
baryonification_stellar_amplitude = 0.09
baryonification_stellar_total_exponent = 0.32
baryonification_stellar_central_exponent = 0.6
baryonification_stellar_radius_over_r200 = 0.015
baryonification_relax_collisionless = true
baryonification_relaxation_amplitude = 0.3
baryonification_relaxation_exponent = 2.0
baryonification_concentration_norm = 5.0
baryonification_concentration_pivot_mass_msunh = 1.0e14
baryonification_concentration_mass_slope = -0.1
baryonification_concentration_redshift_power = -1.0
```

Baryonification needs exactly one selected Gadget type, representing the total CDM+baryon matter field. It does
not change masses, velocities, IDs or types (Gadget's stored precision still applies); the output snapshot has the
format of the input and masses in the Gadget unit 1e10 Msun/h. Extra Gadget blocks beyond POS, VEL, ID and MASS are not preserved. Existing
`gadget_baryonified_z<z>.*` files (or the input) are never overwritten. The profile defaults are illustrative and
uncalibrated; read the [Baryonification module notes](../Baryonification/README.md) for the model's
finite-support, background, overlap, and calibration limitations.

Run with `./snapshot_analyzer parameterfile.lua` (or with `mpirun`). An error on any MPI task stops all tasks.

## Tests

`make -C tests run` (options `MPIRUN`, `NP_LIST`, `USE_CGAL=true`, `USE_HDF5=true`) builds the executable and runs
`tests/check_snapshot_analyzer.py` (needs numpy; h5py for the HDF5 check) on a synthetic snapshot with three halos
and a spherical void: every analysis on 1, 2 and 4 tasks and with both read modes gives the same result, the halos,
baryonification hosts and the largest void are where they were put, the baryonified snapshot keeps IDs, velocities
and masses, HDF5 input gives the same results as binary, and errors stop all tasks with a clear message. The shared
analysis code has its own unit tests in [FML/Analysis/tests](../Analysis/tests).

## Roadmap

1. Snapshot metadata checks beyond the header (e.g. units groups, SWIFT velocity convention).
2. Configurable SO centering controls.
3. Preserve additional Gadget blocks during baryonification output.
4. Use FML/Analysis from SimulationCode in place of its own copies of the P(k), halo and baryonification code (and
   add the void finders and DTFE to its outputs).

FoF uses the algorithm of Davis et al. (1985), [doi:10.1086/163168](https://doi.org/10.1086/163168),
through FML's standalone `FriendsOfFriends` module. Relaxed FoF is that of Dai, Feng, Seljak & Singh (2019),
[arXiv:1908.05276](https://arxiv.org/abs/1908.05276), as implemented in FastPM.

Voxel void finding follows Revolver ([Nadathur et al. 2019](https://github.com/seshnadathur/Revolver)); the watershed
can also merge zones using the VIDE threshold convention ([Sutter et al. 2015](https://arxiv.org/abs/1406.1191)).
Spherical underdensity finding follows Padilla, Ceccarelli & Lambas (2005),
[doi:10.1111/j.1365-2966.2005.09500.x](https://doi.org/10.1111/j.1365-2966.2005.09500.x). ZOBOV follows
Neyrinck (2008), [arXiv:0712.3049](https://arxiv.org/abs/0712.3049).
The hybrid bias spectra follow Modi, Chen & White (2020), [arXiv:1910.07097](https://arxiv.org/abs/1910.07097),
and Kokron et al. (2021), [arXiv:2101.11014](https://arxiv.org/abs/2101.11014).
The T-web follows Hahn et al. (2007), [arXiv:astro-ph/0610280](https://arxiv.org/abs/astro-ph/0610280), and
Forero-Romero et al. (2009), [arXiv:0809.4135](https://arxiv.org/abs/0809.4135). The Gaussian-field Minkowski
functionals are those of Tomita (1986) and Schmalzing & Buchert (1997),
[arXiv:astro-ph/9702130](https://arxiv.org/abs/astro-ph/9702130).
DTFE follows Schaap & van de Weygaert (2000), [arXiv:astro-ph/0011007](https://arxiv.org/abs/astro-ph/0011007),
and Cautun & van de Weygaert (2011), [arXiv:1105.0370](https://arxiv.org/abs/1105.0370).
