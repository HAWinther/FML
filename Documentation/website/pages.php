<?php
// =============================================================================
// The pages of the site, in one place. documentation_content.php prints the full list from this array and
// index_content.php the site map, so a new page is added here only.
//
//   group: [title, short title, pages]
//   page:  [href, full title (documentation page), short name (site map), one-line description (site map)]
// =============================================================================
$FML_PAGES = [
  ["The building blocks of the library", "Building blocks", [
    ["global.php", "Global (FML)", "Global", "MPI and OpenMP setup, the global settings"],
    ["fftwgrid.php", "Grid for Fourier transforms (FML::GRID::FFTWGrid)", "FFTWGrid", "distributed grids with Fourier transforms"],
    ["pencilgrid.php", "Pencil grids, complex grids and running FML on pencils (FML::GRID::PencilGrid)", "Pencil grids", "2D domain decomposition for many tasks"],
    ["mpigrid.php", "General grid (FML::GRID::MPIGrid)", "MPIGrid", "grids of any type with ghost cells"],
    ["mpiparticles.php", "Particle container (FML::PARTICLE::MPIParticles)", "MPIParticles", "particles distributed over tasks"],
  ]],
  ["Grids, fields and solvers", "Grids and solvers", [
    ["interpol.php", "Grid assignment, interpolation and NUFFT (FML::INTERPOLATION)", "Interpolation", "mass assignment, interlacing, NUFFT"],
    ["gridop.php", "Grid operations: smoothing, whitening and convolutions (FML::GRID)", "Grid operations", "smoothing, whitening, convolutions"],
    ["randomfield.php", "Gaussian and non-Gaussian random fields (FML::RANDOM)", "Random fields", "Gaussian and f<sub>NL</sub> fields"],
    ["multigridsolver.php", "Solving general PDEs (FML::SOLVERS::MULTIGRIDSOLVER)", "Multigrid", "nonlinear PDEs on a grid"],
    ["amr.php", "Adaptive mesh refinement: AdaptiveMPIGrid, AMR multigrid (Poisson, DGP, symmetron) and AMRCode", "AMR", "adaptive grids and multigrid"],
    ["tidaltensor.php", "Hessians and tidal tensor eigenvalues (FML::HESSIAN)", "Tidal tensor", "Hessians and their eigenvalues"],
  ]],
  ["Cosmological theory", "Theory", [
    ["cosmology.php", "Einstein&ndash;Boltzmann Solver: models, equations, recombination, perturbations, spectra and nonlinear power (FML::COSMOLOGY)", "Einstein&ndash;Boltzmann", "CMB and matter spectra, many models"],
    ["perturbationtheory.php", "Perturbation theory for power spectra: Eulerian (SPT, modified gravity, TNS, EFTofLSS, REPT) and Lagrangian (Zel'dovich, CLEFT, redshift-space LPT), FFTLog (FML::PERTURBATION)", "Perturbation theory", "one-loop Eulerian and Lagrangian spectra"],
    ["lpt.php", "Lagrangian displacement fields: 1&ndash;3LPT, the arbitrary-order EdS solver and initial conditions (FML::COSMOLOGY::LPT)", "LPT", "displacement fields and initial conditions"],
    ["halomodel.php", "Halo models: HMcode, Halofit+Bird, ReACT and AxionHMcode, plus HOD, baryonification and emulators", "Halo models", "HMcode, reactions, HOD, emulators"],
  ]],
  ["Simulations", "Simulations", [
    ["nbody.php", "PM N-body methods, force options, time stepping and PGD (FML::NBODY)", "N-body methods", "PM forces, COLA, time stepping, PGD"],
    ["shortrange.php", "Short-range gravity for P3M / TreePM, also with a Yukawa force (FML::SHORT_RANGE_GRAVITY)", "Short-range gravity", "P3M and TreePM forces"],
    ["nbodycode.php", "SimulationCode: PM/COLA model catalogue, equations and analysis capabilities", "SimulationCode", "the PM/COLA code and its models"],
    ["amr.php#AMRCode", "AMRCode: an adaptive-mesh-refinement N-body code", "AMRCode", "an AMR N-body code"],
    ["treepm.php", "TreePMCode: a GADGET-like TreePM N-body code with individual time steps", "TreePMCode", "a GADGET-like TreePM code"],
    ["wavedm.php", "Wave (fuzzy) dark matter: Schr&ouml;dinger&ndash;Poisson (FML::WAVEDM)", "Wave dark matter", "Schr&ouml;dinger&ndash;Poisson"],
    ["hydro.php", "Gas dynamics: finite-volume Euler equations and SPH (FML::HYDRODYNAMICS, FML::SPH)", "Gas dynamics", "finite volumes and SPH"],
  ]],
  ["Analysing simulations and surveys", "Analysis", [
    ["snapshotanalyzer.php", "SnapshotAnalyzer: standalone Gadget post-processing and shared FML/Analysis kernels", "SnapshotAnalyzer", "post-processing of snapshots"],
    ["corrfunc.php", "Correlation functions, power spectra and polyspectra (FML::CORRELATIONFUNCTIONS)", "Power spectra", "P(k), multipoles, polyspectra, &xi;(r)"],
    ["survey.php", "Survey multipoles, window functions and BAO reconstruction (FML::SURVEY)", "Surveys", "FKP multipoles, windows, reconstruction"],
    ["statistics.php", "kNN-CDFs, counts-in-cells, density split, Minkowski functionals and control variates", "Summary statistics", "kNN, density split, Minkowski"],
    ["fof.php", "Friends-of-Friends, relaxed FoF and spherical-overdensity halos (FML::FOF)", "Friends-of-Friends", "halos and SO masses"],
    ["phasespace.php", "Phase-space halo finder and merger histories (FML::PHASE_SPACE_HALOS)", "Phase-space halos", "subhalos and merger trees"],
    ["tesselation.php", "Periodic Delaunay tessellation and Voronoi diagram: FML's own (FML::DELAUNAY, MPI, no dependencies) and CGAL's (FML::TRIANGULATION)", "Tessellations", "periodic Delaunay and Voronoi"],
    ["dtfe.php", "Delaunay Tessellation Field Estimator, DTFE (FML::TRIANGULATION)", "DTFE", "density and velocity fields"],
    ["watershed.php", "Watershed groups from the Delaunay tessellation (FML::TRIANGULATION)", "Watershed", "groups from the tessellation"],
    ["voidfinders.php", "Void finders: ZOBOV, voxel watershed and spherical (FML::VOIDFINDER)", "Void finders", "ZOBOV, voxel and spherical voids"],
    ["cosmicweb.php", "Cosmic web classification: T-web, V-web and ORIGAMI (FML::COSMICWEB)", "Cosmic web", "T-web, V-web, ORIGAMI"],
    ["weaklensing.php", "Weak lensing: Born maps, flat-sky shear, Limber spectra, galaxy&ndash;galaxy lensing and tomographic cosmic shear with COSEBIs (FML::WEAKLENSING)", "Weak lensing", "Born maps, cosmic shear, COSEBIs"],
  ]],
  ["Inference", "Inference", [
    ["inference.php", "MCMC (Metropolis&ndash;Hastings, ensemble, nested sampling, importance reweighting), HMC/MCLMC and cosmological fits", "MCMC and fits", "samplers, evidence, cosmological fits"],
    ["fieldlevel.php", "Field-level inference: serial/MPI linear, LPT and PM models, HMC/MAP, reconstruction and restart (FML::FIELDLEVEL)", "Field-level inference", "HMC of the initial field"],
  ]],
  ["Other things", "Other things", [
    ["gslwrapper.php", "GSL wrappers: ODESolver (FML::SOLVERS::ODESOLVER) and Spline (FML::INTERPOLATION::SPLINE)", "GSL wrappers", "ODEs and splines"],
    ["fileutils.php", "Reading and writing files (FML::FILEUTILS)", "File I/O", "Gadget, Ramses, ASCII, Lua"],
    ["random.php", "Random numbers, counter-based Philox and Latin hypercube designs", "Random numbers", "Philox, Latin hypercubes"],
    ["python.php", "Python interfaces", "Python", "the Python package and wrappers"],
    ["other.php#Hilbert", "Peano&ndash;Hilbert keys, domain decomposition and distributed grid", "Peano&ndash;Hilbert", "space-filling-curve domains"],
    ["other.php", "Utils: timing, units, plotting, math, KD-tree and performance cases", "Utils", "timing, units, plotting, KD-tree"],
  ]],
];
?>
