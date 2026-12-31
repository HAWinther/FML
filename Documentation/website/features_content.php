<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p class="page-toc">
<a href="index.php">Back to the main page</a><br>
<a href="documentation.php">Back to the documentation</a><br>
<a href="#Ideas">1. The ideas behind FML</a><br>
<a href="#Features">2. Features</a><br>
</p>

<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title" id="Ideas">The ideas behind FML</h1>
</header>
<hr/>

<figure class="text-center" style="margin-bottom:24px">
  <a href="images/fml-architecture.svg"><img src="images/fml-architecture.svg" width="1120" height="640" loading="lazy" style="max-width:100%;height:auto" alt="FML is built up from a domain decomposition (slabs, pencils or a Peano-Hilbert curve), grids and particles that live on a domain, the algorithms that work on them, and the programs built from the algorithms"></a>
  <figcaption>How FML is built up: a domain decomposition at the bottom, grids and particles that live on a domain and do the communication, the algorithms on top of them, and the programs built from the algorithms.</figcaption>
</figure>

<p>
The goal of the library was, and is, that one should not have to make the tools before doing the science, and that the algorithms built on them should make as few assumptions as possible about how they are going to be used. A few ideas run through all of it:
</p>
<ul>
<li><b>Parallel without having to think about it.</b> The data structures know how they are distributed. A grid knows which part of the box it owns, exchanges its ghost cells and does distributed FFTs; a particle container sends particles to the task that owns them. Algorithms written on top of these run the same way in serial, with MPI, with OpenMP or with both, and MPI and FFTW are set up automatically. The one thing to keep in mind is that collective functions are called by all tasks.</li>
<li><b>Domains, grids and particles.</b> A <i>domain</i> says which MPI task owns which part of the box: slabs (the default), <a href="pencilgrid.php" style="display: inline">pencils</a> that split $x$ and $y$ (for up to $N_{\rm mesh}^2$ tasks) or load-balanced ranges of a Peano&ndash;Hilbert curve. Grids live on a domain: <a href="fftwgrid.php" style="display: inline">$\texttt{FFTWGrid}$</a> on slabs and $\texttt{PencilGrid}$ on pencils (both with in-place FFTs and the same interface), the general <a href="mpigrid.php" style="display: inline">$\texttt{MPIGrid}$</a> and the <a href="amr.php" style="display: inline">adaptively refined</a> $\texttt{AdaptiveMPIGrid}$. Particles (<a href="mpiparticles.php" style="display: inline">$\texttt{MPIParticles}$</a>) are distributed according to the same domain as a grid or according to another one, and the operations between them, such as <a href="interpol.php#AnyDomain" style="display: inline">mass assignment</a>, work across domains. Because the algorithms are written against the common grid interface, most of the library, SimulationCode and SnapshotAnalyzer run on slabs or on pencils.</li>
<li><b>General through templates.</b> Classes and algorithms are templated on the particle type and on the number of dimensions. Your own particle class works as it is: it needs <tt>get_pos()</tt>, and the library detects at compile time which other members (velocity, mass, ID, ...) it has and uses them where it needs them. Most of the library is header-only.</li>
<li><b>Easy to extend.</b> A module is a folder with its headers, a README, an example and tests. A new analysis method uses the grids and particles and gets the parallelisation from them.</li>
<li><b>Lightweight.</b> You need a C++17 compiler and make. FFTW (Fourier transforms) and GSL (splines, ODEs) are used by most of the library; MPI, OpenMP, Lua, HDF5, CGAL and Python are optional and only needed by the modules that use them. There are no large dependencies such as Boost: the multigrid solvers, halo and void finders, KD-tree, FFTLog, samplers, the Einstein&ndash;Boltzmann solver and so on are all part of the library. This now includes an exact, MPI-parallel Delaunay triangulation, used by default by the DTFE, ZOBOV and the ORIGAMI halos, so CGAL is optional everywhere.</li>
<li><b>Any cosmological model.</b> The physics is implemented once and shared: the same background and the same quasi-static gravity ($\mu$ and $\Sigma$) drive the Einstein&ndash;Boltzmann solver, the growth factors, LPT, the halo model and the simulations. A new model (dark energy, modified gravity, interacting dark sectors, ...) is a header and an entry in a registry; some twenty are included.</li>
<li><b>Programs as examples.</b> <a href="nbodycode.php" style="display: inline">SimulationCode</a> (formerly COLASolver), <a href="snapshotanalyzer.php" style="display: inline">SnapshotAnalyzer</a>, the Einstein&ndash;Boltzmann solver, <a href="inference.php#Fitting" style="display: inline">CosmologyFitting</a> <a href="amr.php#AMRCode" style="display: inline">AMRCode</a> and <a href="treepm.php" style="display: inline">TreePMCode</a> were written to show what can be done with the library. They have grown into codes that are useful in their own right, and they are also the most demanding tests of the building blocks.</li>
<li><b>Tested and validated.</b> About 200 test programs compare with analytic results, manufactured solutions, conservation laws and external codes (CLASS, CAMB, CCL, FAST-PT, MG-PICOLA, ...). They run in continuous integration on every push with 1 and 4 MPI tasks, and with longer accuracy checks every night. The module documentation says what has been validated and over which range.</li>
</ul>

<p align="center">
  <a href="https://github.com/HAWinther/FML/" title="Code on GitHub"><img src="images/github.png" alt="Code on GitHub"></a>
Code on GitHub
</p>

<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title" id="Features">Features</h1>
</header>
<hr/>

<p>
The library provides the following building blocks and cosmology workflows. Module documentation records the supported models, conventions and validation limits:
</p>
<div class="fml-gallery">
  <figure class="lead">
    <a href="images/fml-cosmic-web.jpg" aria-label="Full-size picture: dark matter at z = 0 from SimulationCode"><img src="images/fml-cosmic-web-512.jpg" srcset="images/fml-cosmic-web-512.jpg 512w, images/fml-cosmic-web.jpg 1024w" sizes="(max-width: 480px) 100vw, 440px" width="1024" height="1024" loading="lazy" decoding="async" alt="Projected dark-matter density from a COLA simulation: bright filaments and clusters around dark voids"></a>
    <figcaption><span class="tag">Simulation output</span><strong>Dark matter today.</strong> A 15&nbsp;Mpc/<i>h</i> slab of a <a href="nbodycode.php" style="display: inline">SimulationCode</a> COLA run (192<sup>3</sup> particles in 250&nbsp;Mpc/<i>h</i>, &Lambda;CDM, 20 steps, one minute on a laptop), drawn by FML's own <a href="other.php#Visualization" style="display: inline">Visualization</a>; parameter file in <tt>images/fml-cosmic-web.lua</tt>.</figcaption>
  </figure>
  <figure>
    <a href="nbodycode.php#Analysis"><img class="fit" src="images/simulation_images.png" loading="lazy" decoding="async" alt="Six projected fields from SimulationCode"></a>
    <figcaption><span class="tag">Simulation output</span>Fields drawn during a run: density, velocity divergence, baryons, neutrinos and <i>f</i>(<i>R</i>).</figcaption>
  </figure>
  <figure>
    <a href="amr.php"><img class="fit" src="images/amr_grid.png" loading="lazy" decoding="async" alt="AMR grid with MPI domains and refinement levels"></a>
    <figcaption><span class="tag">Adaptive mesh refinement</span>MPI domains along a Hilbert curve and the refinement levels.</figcaption>
  </figure>
  <figure>
    <a href="inference.php#Fitting"><img class="fit" src="images/fitting_w0wa.png" loading="lazy" decoding="async" alt="Triangle plot of w0, wa, Omega_m and H0"></a>
    <figcaption><span class="tag">Inference</span><i>w</i><sub>0</sub>&ndash;<i>w</i><sub>a</sub> from DESI DR2 BAO, Planck and Pantheon+ with <tt>./mcmc</tt>.</figcaption>
  </figure>
  <figure>
    <a href="fieldlevel.php"><img class="fit" src="images/fieldlevel_chains.png" loading="lazy" decoding="async" alt="HMC chains and posteriors of the BAO scale"></a>
    <figcaption><span class="tag">Field-level inference</span>HMC of the initial field and the BAO scale at once.</figcaption>
  </figure>
  <figure>
    <a href="voidfinders.php"><img src="images/cinematic/04-inside-cosmic-void.jpg" loading="lazy" decoding="async" alt="Illustration: view from inside a cosmic void"></a>
    <figcaption><span class="tag">Illustration</span>Inside a cosmic void: the <a href="voidfinders.php" style="display: inline">void finders</a>.</figcaption>
  </figure>
  <figure>
    <a href="survey.php"><img src="images/cinematic/07-survey-slice.jpg" loading="lazy" decoding="async" alt="Illustration: a galaxy survey slice"></a>
    <figcaption><span class="tag">Illustration</span>A survey's slice of the cosmos: <a href="survey.php" style="display: inline">survey analysis</a>.</figcaption>
  </figure>
  <figure>
    <a href="halomodel.php#Baryons"><img src="images/cinematic/08-baryonic-feedback.jpg" loading="lazy" decoding="async" alt="Illustration: baryonic feedback in a halo"></a>
    <figcaption><span class="tag">Illustration</span>Baryonic feedback: <a href="halomodel.php#Baryons" style="display: inline">baryonification</a>.</figcaption>
  </figure>
  <figure>
    <a href="snapshotanalyzer.php"><img src="images/cinematic/12-one-universe-many-scales.jpg" loading="lazy" decoding="async" alt="Illustration: one universe on many scales"></a>
    <figcaption><span class="tag">Illustration</span>One universe, many scales: <a href="snapshotanalyzer.php" style="display: inline">analysing snapshots</a>.</figcaption>
  </figure>
</div>
<p style="font-size: 13px; color: #64748b;">Simulation outputs and plots are produced by FML; the illustrations are AI-generated concept art, not simulation results.</p>

<p><b>Parallel building blocks</b></p>
<ul>
<li>A grid class <a href="fftwgrid.php" style="display: inline">$\texttt{FFTWGrid}$</a> for holding real and complex data (float, double, long double) shared among tasks built around FFTW for doing in-place Fourier transforms with MPI, threads or both, with reusable plans for changing the resolution of Fourier grids.</li>
<li><a href="pencilgrid.php" style="display: inline">Pencil decomposition</a>: $\texttt{PencilGrid}$ splits a grid over a 2D grid of tasks (up to $N_{\rm mesh}^2$ tasks instead of $N_{\rm mesh}$), and the grid code is written against a common interface, so the library, the N-body code and the snapshot analyzer run on slabs or on pencils (<tt>make USE_PENCIL_GRID=true</tt>). Complex-to-complex grids ($\texttt{CFFTWGrid}$, $\texttt{CPencilGrid}$) for complex fields such as a wave function.</li>
<li>A general grid class <a href="mpigrid.php" style="display: inline">$\texttt{MPIGrid}$</a> for holding any data shared between tasks.</li>
<li>A general particle container <a href="mpiparticles.php" style="display: inline">$\texttt{MPIParticles}$</a> for holding particles shared between tasks and communicating them if they leave their domain (neighbour-only routing when possible).</li>
<li><a href="interpol.php" style="display: inline">Particle-grid assignment and interpolation</a> (NGP, CIC, TSC, PCS, PQS, with interlacing and deconvolution; also for particles on <a href="interpol.php#AnyDomain" style="display: inline">any domain</a>), <a href="interpol.php#NUFFT" style="display: inline">non-uniform FFTs</a> (exact Fourier transforms of particles) and sheet interpolation.</li>
<li>A general <a href="multigridsolver.php" style="display: inline">multigrid solver</a> for solving PDEs with periodic or Dirichlet boundary conditions with a simple interface for defining the equation.</li>
<li><a href="amr.php" style="display: inline">Adaptive mesh refinement</a>: an adaptively refined grid $\texttt{AdaptiveMPIGrid}$ distributed along a Peano&ndash;Hilbert curve (refinement, 2:1 balance, load balancing, ghosts), a FAS multigrid solver on it (Poisson, DGP, symmetron) and an AMR N-body code.</li>
<li><a href="gridop.php" style="display: inline">Typical grid operations</a> like smoothing, whitening, convolutions of a field in Fourier space or real space with an arbitrary kernel.</li>
<li><a href="randomfield.php" style="display: inline">Gaussian and non-Gaussian random fields</a> (local, equilateral, orthogonal or generic $f_{\rm NL}$) with the N-GenIC generator or <a href="random.php#Philox" style="display: inline">counter-based Philox</a> fields that are independent of the resolution and the number of tasks.</li>
</ul>
<p><b>Cosmological theory</b></p>
<ul>
<li>A dedicated <a href="cosmology.php" style="display: inline">Einstein&ndash;Boltzmann Solver</a> site: background, recombination, scalar/tensor/isocurvature perturbations, CMB spectra, lensing and matter power. Models include $\Lambda$CDM, evolving dark energy with perturbations (also through $w=-1$), neutrinos, Horndeski and modified gravity; nonlinear options include Halofit, Bird, HMcode-2016/2020, native ReACT, e-MANTIS f(R) boosts, mixed cold/axion AxionHMcode, EuclidEmulator2 and a matched-GR Brans&ndash;Dicke boost.</li>
<li><a href="perturbationtheory.php" style="display: inline">One-loop perturbation theory</a> ($P_{22}$ and $P_{13}$ with FFTLog, as FAST-PT, or by direct quadrature with custom kernels), <a href="perturbationtheory.php#RSD" style="display: inline">TNS and EFTofLSS redshift-space multipoles</a>, <a href="perturbationtheory.php#REPT" style="display: inline">IR-resummed EPT</a> and <a href="perturbationtheory.php#LPTRSD" style="display: inline">one-loop LPT</a> for biased tracers in redshift space (as velocileptors), <a href="perturbationtheory.php#HybridBias" style="display: inline">Zel'dovich and CLEFT hybrid-bias spectra</a>, modified-gravity loop kernels, no-wiggle splits, correlation multipoles and <a href="perturbationtheory.php#FFTLog" style="display: inline">FFTLog</a> Hankel transforms.</li>
<li><a href="lpt.php" style="display: inline">Lagrangian perturbation theory</a>: 1LPT, 2LPT and 3LPT fields (dealiasing, transverse terms and scale-dependent growth), plus a standalone arbitrary-order EdS solver with small-reference validation through sixth order, growth histories, ALPT and reconstruction.</li>
<li><a href="halomodel.php" style="display: inline">Spherical collapse and halo models</a>: the general halo model, HMcode-2016/2020, Halofit with Bird neutrino corrections, native screened collapse and ReACT reactions (also for coupled dark energy and the Fading Dark Sector), and mixed cold/axion AxionHMcode.</li>
</ul>
<p><b>Simulations</b></p>
<ul>
<li><a href="nbody.php" style="display: inline">N-body</a> methods for computing forces and moving particles (with explicit force options and Quinn, Tassev, FastPM, BullFrog and PowerFrog time stepping), including modified gravity solved exactly or with the screening method of Winther &amp; Ferreira 2015, and <a href="nbody.php#PGD" style="display: inline">potential gradient descent</a> (PGD) and a <a href="nbody.php#VelocityKick" style="display: inline">velocity correction</a> for the halos of PM/COLA runs.</li>
<li>A dedicated <a href="nbodycode.php" style="display: inline">SimulationCode</a> site for the PM/COLA N-body code: cosmology and gravity model catalogues (including interacting dark sectors, cubic Galileon and reduced Horndeski), force and time-stepping equations, massive neutrinos, separate CDM/baryons, Big-Bang starts, lightcones and on-the-fly power spectra, multipoles, bispectra, halos, hybrid bias and baryonification.</li>
<li><a href="shortrange.php" style="display: inline">Short-range gravity</a> for P3M/TreePM codes: Gaussian force split, spline softening, cell lists, an octree, a Yukawa fifth force and MPI ghost exchange.</li>
<li><a href="amr.php#AMRCode" style="display: inline">AMRCode</a>: an adaptive-mesh-refinement N-body code for $\Lambda$CDM, symmetron and dilaton gravity (the fifth force solved with screening on the refined grid) with block time steps, in the spirit of RAMSES.</li>
<li><a href="treepm.php" style="display: inline">TreePMCode</a>: a TreePM N-body code for CDM, or CDM and baryons as two sets of particles, with GADGET-2 individual time steps on a Peano&ndash;Hilbert domain, for $\Lambda$CDM and coupled dark-sector models.</li>
<li><a href="wavedm.php" style="display: inline">Wave (fuzzy) dark matter</a>: a Schr&ouml;dinger&ndash;Poisson solver in a static or expanding box, on slabs or pencils, with checkpoints.</li>
<li><a href="hydro.php" style="display: inline">Gas dynamics</a>: a finite-volume Euler solver (Rusanov, HLLE and HLLC fluxes, exact Riemann reference) and conservative SPH, with MPI, OpenMP and gravity and expansion hooks.</li>
</ul>
<p><b>Analysis of simulations and surveys</b></p>
<ul>
<li><a href="snapshotanalyzer.php" style="display: inline">SnapshotAnalyzer</a>: standalone MPI post-processing of Gadget binary/HDF5 snapshots with shared analysis kernels, spectra, halos, HOD galaxies, voids, T-web, morphology and hybrid bias (real and redshift space), and <a href="snapshotanalyzer.php#Reference" style="display: inline">comparisons with a reference simulation</a>.</li>
<li><a href="corrfunc.php" style="display: inline">Correlation functions</a> by general pair counting, power spectra (naive binning, interlacing or direct summation) and multipoles, and <a href="corrfunc.php#PolyNew" style="display: inline">polyspectra</a> (bispectrum, trispectrum, ...) with dealiasing, selected configurations and sparse results, plus <a href="corrfunc.php#Connected" style="display: inline">connected periodic four-point statistics</a>.</li>
<li><a href="survey.php" style="display: inline">Survey clustering</a>: FKP/Yamamoto multipoles with a local line of sight, window-function multipoles and the window matrix, and BAO reconstruction (RecIso and RecSym).</li>
<li><a href="statistics.php" style="display: inline">Summary statistics</a>: kNN-CDFs and counts-in-cells, density-split and marked correlations, Minkowski functionals of excursion sets, and control variates (CARPool-type) for ensemble means.</li>
<li><a href="fof.php" style="display: inline">Friends of Friends</a> and relaxed FoF halos with spherical-overdensity masses, a <a href="phasespace.php" style="display: inline">phase-space halo and subhalo finder</a> with unbinding, and merger trees from particle-ID overlaps.</li>
<li><a href="halomodel.php#HOD" style="display: inline">HOD galaxy mocks</a> with decorated assembly bias and marginal satellite occupations and <a href="halomodel.php#Baryons" style="display: inline">baryonification</a> of gravity-only simulations.</li>
<li>FML's own <a href="tesselation.php" style="display: inline">Delaunay triangulation and periodic Voronoi tessellation</a> (2D/3D, exact predicates, MPI parallel for any particle distribution with results independent of the number of tasks, fast updates when the points move; no dependencies and 1.5-4 times faster than CGAL), the optional CGAL-based $\texttt{MPIPeriodicDelaunay}$, and the <a href="dtfe.php" style="display: inline">DTFE</a> for the density, velocity, divergence, vorticity and shear on a grid.</li>
<li><a href="watershed.php" style="display: inline">Watershed</a>, <a href="voidfinders.php" style="display: inline">void finders</a> (ZOBOV with zone merging, voxel watershed as in Revolver, spherical underdensities, also clusters) and <a href="cosmicweb.php" style="display: inline">cosmic web classification</a> (T-web, V-web, ORIGAMI).</li>
</ul>
<p><b>Inference</b></p>
<ul>
<li><a href="halomodel.php#Bacco" style="display: inline">baccoemu emulators</a>: linear and nonlinear matter power with neutrinos and $w_0w_a$, baryonic suppression of $P(k)$ and $B(k)$, and the Lagrangian bias expansion of galaxies in real and redshift space; <a href="halomodel.php#EMantis" style="display: inline">e-MANTIS</a> for $f(R)$ and wCDM.</li>
<li><a href="halomodel.php#NeuralNetwork" style="display: inline">Trainable neural-network emulators</a> with Jacobians and PyTorch export, and <a href="random.php#LatinHypercube" style="display: inline">Latin hypercube experiment designs</a>.</li>
<li><a href="inference.php" style="display: inline">MCMC</a>: adaptive Metropolis&ndash;Hastings with parallel chains, fast/slow parameters and checkpoints, an affine-invariant ensemble sampler as emcee, nested sampling for the Bayesian evidence (PolyChord-like slice sampling or MultiNest-like ellipsoids, with clustering and local evidences of the modes), importance reweighting of existing chains, a minimizer with profile likelihoods and Hessians, Gauss&ndash;Newton best fits from whitened likelihood residuals (a full-CMB fit in a few iterations), Hamiltonian Monte Carlo for millions of parameters, the microcanonical samplers MCLMC and MAMS, and rank-normalized $\hat R$ and bulk/tail ESS diagnostics.</li>
<li><a href="weaklensing.php#CosmicShear" style="display: inline">Tomographic cosmic shear</a>: NLA intrinsic alignments, photo-z and calibration nuisances, angular correlations and logarithmic COSEBIs, with optional scale-independent Sigma(z).</li>
<li><a href="inference.php#Fitting" style="display: inline">Cosmological parameter fits</a> with Pantheon+, DES-SN5YR, DES-Dovekie, Union3, DESI DR1/DR2 BAO, BOSS/eBOSS, DESI DR1 ShapeFit and full shape, KiDS-1000 cosmic shear, BBN, Planck distance priors, DESI DR2's compressed CMB, Planck 2018 plik_lite, low-$\ell$ and lensing, Planck PR4 CamSpec and CamSpec-NPIPE-lite, ACT DR6 lensing, and mock CMB likelihoods.</li>
<li><a href="fieldlevel.php" style="display: inline">Field-level inference</a> with periodic serial/MPI linear, 1LPT, 2LPT and <a href="fieldlevel.php#PM" style="display: inline">particle-mesh</a> models (on slabs or pencils), joint field/bias/noise inference, adjoint gradients, HMC/MAP, reconstruction products and same-rank checkpoint/restart; a separate BAO prototype has simulation-based calibration tests.</li>
</ul>
<p><b>Other things</b></p>
<ul>
<li><a href="gslwrapper.php" style="display: inline">Wrapper over GSL</a> to more easily solve ODEs and make 1D and 2D splines, and a <a href="fileutils.php" style="display: inline">wrapper over Lua</a> for reading parameterfiles.</li>
<li><a href="fileutils.php" style="display: inline">Reading and writing</a> common file-types: Gadget (binary and HDF5) and Ramses files, ascii files, etc.</li>
<li>A <a href="python.php" style="display: inline">Python package</a> for kNN and counts-in-cells statistics, and SWIG wrappers.</li>
<li><a href="other.php" style="display: inline">Units</a> and physical constants, a KD-tree, memory logging, timings, plots (Matplotlib) and <a href="other.php#Visualization" style="display: inline">pictures without Python</a> (projected slabs as PNG) and reproducible <a href="other.php#Performance" style="display: inline">performance cases</a>.</li>
</ul>

<p>
Most of these things are made for simulation data, but a lot of them work on survey data also (some things require some small adjustments). A few of the features above (like FFTLog <a href="https://jila.colorado.edu/~ajsh/FFTLog/" style="display: inline">[1]</a>,<a href="https://github.com/slosar/FFTLog" style="display: inline">[2]</a> and <a href="https://github.com/lava/matplotlib-cpp" style="display: inline">matplotlib-cpp</a>) are outright stolen from the web. For code that is taken from the web the header files should contain the proper acknowledgements and the appropriate licences should hopefully be included, but if you see anything missing please let me know.
</p>

