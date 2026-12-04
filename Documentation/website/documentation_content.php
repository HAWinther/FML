<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p>
<a href="index.php">Back to the main page</a>
</p>

<p>
Each page below explains the theory behind the methods and shows how to use them. Every module folder also has a README with the full conventions and the validation, an <tt>example</tt> folder and (for most) a <tt>tests</tt> folder; <tt>FML/CAPABILITIES.md</tt> lists them all and <tt>FML/BUILDING.md</tt> explains the build options. The <a href="main.pdf" style="display: inline">FML book</a> (PDF) covers all of this in one document: the equations, algorithms, usage, validation and references. Detailed tests of the N-body code (PM force and time stepping, high-redshift starts, the PM settings study, halos and PGD) are in its <a href="nbodycode.php#Reports" style="display: inline">validation reports</a>. For every class and method see the <a href="doxygen/index.html" style="display: inline">doxygen documentation</a>. As always: test things before using them for something new.
</p>

<p class="page-toc">
  <span class="toc-group">1. The building blocks of the library</span><br>
  <a href="global.php" class="toc-sub">1.1 Global (FML)</a><br>
  <a href="fftwgrid.php" class="toc-sub">1.2 Grid for Fourier transforms (FML::GRID::FFTWGrid)</a><br>
  <a href="pencilgrid.php" class="toc-sub">1.3 Pencil grids, complex grids and running FML on pencils (FML::GRID::PencilGrid)</a><br>
  <a href="mpigrid.php" class="toc-sub">1.4 General grid (FML::GRID::MPIGrid)</a><br>
  <a href="mpiparticles.php" class="toc-sub">1.5 Particle container (FML::PARTICLE::MPIParticles)</a><br>
</p>

<p class="page-toc">
  <span class="toc-group">2. Grids, fields and solvers</span><br>
  <a href="interpol.php" class="toc-sub">2.1 Grid assignment, interpolation and NUFFT (FML::INTERPOLATION)</a><br>
  <a href="gridop.php" class="toc-sub">2.2 Grid operations: smoothing, whitening and convolutions (FML::GRID)</a><br>
  <a href="randomfield.php" class="toc-sub">2.3 Gaussian and non-Gaussian random fields (FML::RANDOM)</a><br>
  <a href="multigridsolver.php" class="toc-sub">2.4 Solving general PDEs (FML::SOLVERS::MULTIGRIDSOLVER)</a><br>
  <a href="amr.php" class="toc-sub">2.5 Adaptive mesh refinement: AdaptiveMPIGrid, AMR multigrid (Poisson, DGP, symmetron) and AMRCode</a><br>
  <a href="tidaltensor.php" class="toc-sub">2.6 Hessians and tidal tensor eigenvalues (FML::HESSIAN)</a><br>
</p>

<p class="page-toc">
  <span class="toc-group">3. Cosmological theory</span><br>
  <a href="cosmology.php" class="toc-sub">3.1 Einstein&ndash;Boltzmann Solver: models, equations, recombination, perturbations, spectra and nonlinear power (FML::COSMOLOGY)</a><br>
  <a href="perturbationtheory.php" class="toc-sub">3.2 Perturbation theory for power spectra: Eulerian (SPT, modified gravity, TNS, EFTofLSS, REPT) and Lagrangian (Zel'dovich, CLEFT, redshift-space LPT), FFTLog (FML::PERTURBATION)</a><br>
  <a href="lpt.php" class="toc-sub">3.3 Lagrangian displacement fields: 1&ndash;3LPT, the arbitrary-order EdS solver and initial conditions (FML::COSMOLOGY::LPT)</a><br>
  <a href="halomodel.php" class="toc-sub">3.4 Halo models: HMcode, Halofit+Bird, ReACT and AxionHMcode, plus HOD and baryonification</a><br>
</p>

<p class="page-toc">
  <span class="toc-group">4. Simulations</span><br>
  <a href="nbody.php" class="toc-sub">4.1 PM N-body methods, force options and time stepping (FML::NBODY)</a><br>
  <a href="shortrange.php" class="toc-sub">4.2 Short-range gravity for P3M / TreePM, also with a Yukawa force (FML::SHORT_RANGE_GRAVITY)</a><br>
  <a href="nbodycode.php" class="toc-sub">4.3 SimulationCode: PM/COLA model catalogue, equations and analysis capabilities</a><br>
  <a href="amr.php#AMRCode" class="toc-sub">4.4 AMRCode: an adaptive-mesh-refinement N-body code</a><br>
  <a href="treepm.php" class="toc-sub">4.5 TreePMCode: a GADGET-like TreePM N-body code with individual time steps</a><br>
  <a href="wavedm.php" class="toc-sub">4.6 Wave (fuzzy) dark matter: Schr&ouml;dinger&ndash;Poisson (FML::WAVEDM)</a><br>
  <a href="hydro.php" class="toc-sub">4.7 Gas dynamics: finite-volume Euler equations and SPH (FML::HYDRODYNAMICS, FML::SPH)</a><br>
</p>

<p class="page-toc">
  <span class="toc-group">5. Analysing simulations and surveys</span><br>
  <a href="snapshotanalyzer.php" class="toc-sub">5.1 SnapshotAnalyzer: standalone Gadget post-processing and shared FML/Analysis kernels</a><br>
  <a href="corrfunc.php" class="toc-sub">5.2 Correlation functions, power spectra and polyspectra (FML::CORRELATIONFUNCTIONS)</a><br>
  <a href="survey.php" class="toc-sub">5.3 Survey multipoles, window functions and BAO reconstruction (FML::SURVEY)</a><br>
  <a href="statistics.php" class="toc-sub">5.4 kNN-CDFs, counts-in-cells, density split, Minkowski functionals and control variates</a><br>
  <a href="fof.php" class="toc-sub">5.5 Friends-of-Friends, relaxed FoF and spherical-overdensity halos (FML::FOF)</a><br>
  <a href="phasespace.php" class="toc-sub">5.6 Phase-space halo finder and merger histories (FML::PHASE_SPACE_HALOS)</a><br>
  <a href="tesselation.php" class="toc-sub">5.7 Periodic Delaunay tessellation and Voronoi diagram: FML's own (FML::DELAUNAY, MPI, no dependencies) and CGAL's (FML::TRIANGULATION)</a><br>
  <a href="dtfe.php" class="toc-sub">5.8 Delaunay Tessellation Field Estimator, DTFE (FML::TRIANGULATION)</a><br>
  <a href="watershed.php" class="toc-sub">5.9 Watershed groups from the Delaunay tessellation (FML::TRIANGULATION)</a><br>
  <a href="voidfinders.php" class="toc-sub">5.10 Void finders: ZOBOV, voxel watershed and spherical (FML::VOIDFINDER)</a><br>
  <a href="cosmicweb.php" class="toc-sub">5.11 Cosmic web classification: T-web, V-web and ORIGAMI (FML::COSMICWEB)</a><br>
  <a href="weaklensing.php" class="toc-sub">5.12 Weak lensing: Born maps, flat-sky shear, Limber spectra, galaxy&ndash;galaxy lensing and tomographic cosmic shear with COSEBIs (FML::WEAKLENSING)</a><br>
</p>

<p class="page-toc">
  <span class="toc-group">6. Inference</span><br>
  <a href="inference.php" class="toc-sub">6.1 MCMC (Metropolis&ndash;Hastings, ensemble, nested sampling, importance reweighting), HMC/MCLMC and cosmological fits</a><br>
  <a href="fieldlevel.php" class="toc-sub">6.2 Field-level inference: serial/MPI linear, LPT and PM models, HMC/MAP, reconstruction and restart (FML::FIELDLEVEL)</a><br>
</p>

<p class="page-toc">
  <span class="toc-group">7. Other things</span><br>
  <a href="gslwrapper.php" class="toc-sub">7.1 GSL wrappers: ODESolver (FML::SOLVERS::ODESOLVER) and Spline (FML::INTERPOLATION::SPLINE)</a><br>
  <a href="fileutils.php" class="toc-sub">7.2 Reading and writing files (FML::FILEUTILS)</a><br>
  <a href="random.php" class="toc-sub">7.3 Random numbers, counter-based Philox and Latin hypercube designs</a><br>
  <a href="python.php" class="toc-sub">7.4 Python interfaces</a><br>
  <a href="other.php#Hilbert" class="toc-sub">7.5 Peano&ndash;Hilbert keys, domain decomposition and distributed grid</a><br>
  <a href="other.php" class="toc-sub">7.6 Utils: timing, units, plotting, math, KD-tree, PGD and performance cases</a><br>
</p>

<p>Scientific papers, external-code lineage and comparison targets are collected in the <a href="https://github.com/HAWinther/FML/blob/master/FML/REFERENCES.md" style="display: inline">FML reference index</a>. Each module documents its own implementation and validation scope.</p>
