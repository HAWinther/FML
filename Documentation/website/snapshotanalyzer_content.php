<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p class="page-toc">
<a href="index.php">Back to the main page</a><br>
<a href="documentation.php">Back to the documentation</a><br>
<a href="#Overview">1. Overview</a><br>
<a href="#Analyses">2. Available analyses</a><br>
<a href="#Reference">3. Comparisons with a reference, corrections of PM runs</a><br>
<a href="#Usage">4. Usage</a><br>
<a href="#HybridBias">5. Hybrid bias input</a><br>
</p>
<header class="entry-header text-center">
  <h1 class="entry-title" id="Overview">SnapshotAnalyzer: analyse existing Gadget snapshots</h1>
</header>
<hr/>

<figure class="cinematic-figure" id="cinematic-12-one-universe-many-scales">
  <a href="images/cinematic/12-one-universe-many-scales.jpg" aria-label="View full-size illustration: One Universe, many scales">
    <img src="images/cinematic/12-one-universe-many-scales.jpg" width="1774" height="887" loading="lazy" decoding="async" alt="A conceptual zoom from a cosmic web through a cluster to a halo with bound substructure">
  </a>
  <figcaption><strong>One Universe, many scales.</strong> Conceptual journey across cosmic scales, from a large-volume web through a cluster to halo substructure; the continuous zoom compresses scale changes. <span class="cinematic-credit">AI-generated concept illustration.</span></figcaption>
</figure>

<p><tt>FML/SnapshotAnalyzer</tt> is a standalone post-processing executable for Gadget binary and HDF5 snapshots. It reads positions, velocities, IDs, types and masses, redistributes particles to their owning MPI slabs, and runs the library's analysis kernels without depending on SimulationCode. The default <tt>files_per_task</tt> reader reads each file once across the tasks; <tt>all_tasks</tt> is also available.</p>
<p>Lua and FFTW are required. MPI and OpenMP use the normal FML build configuration. HDF5 snapshots/catalogues need <tt>USE_HDF5=true</tt>; ZOBOV and the DTFE run on FML's own tessellation (<tt>zobov_tessellation</tt>, <tt>dtfe_tessellation</tt> <tt>= "native"</tt>, or <tt>"cgal"</tt> in a CGAL build). See <a href="https://github.com/HAWinther/FML/blob/master/FML/SnapshotAnalyzer/README.md" style="display: inline">the complete build and parameter guide</a>.</p><div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">make -C FML/SnapshotAnalyzer
mpirun -np 4 FML/SnapshotAnalyzer/snapshot_analyzer analysis.lua</pre></div></div>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Analyses">Available analyses</h1>
</header>
<hr/>

<div class="table-responsive"><table class="table table-striped table-condensed">
<thead><tr><th>Analysis</th><th>Settings / outputs</th></tr></thead><tbody>
<tr><td>Power, redshift-space multipoles and bispectrum</td><td><tt>pofk_*</tt>, <tt>pofk_multipole_*</tt>, <tt>bispectrum_*</tt>; mass weighting, assignment and interlacing options; the k-range of the bispectrum with <tt>bispectrum_kmin</tt> and <tt>bispectrum_kmax</tt>.</td></tr>
<tr><td>Standard or relaxed FoF and spherical overdensity</td><td><tt>fof_*</tt>, <tt>fof_relaxed</tt>, <tt>fof_so_definitions</tt>; catalogues, mass functions, overlap flags and halo counts (<tt>fof_count_npart</tt>). <tt>fof_so_clean_definitions</tt> cleans the masses of a low overdensity (100m) of halos inside a more massive one.</td></tr>
<tr><td>Halo spectra and profiles</td><td><tt>halopofk</tt>: $P_{hh}$ and $P_{hm}$ of samples in particle number or number density. <tt>haloprofile</tt>: stacked density, radial velocity and dispersion profiles. From the halos of this run or a catalogue (<tt>halo_catalogue</tt>).</td></tr>
<tr><td>Galaxy mocks</td><td><tt>hod_*</tt>: galaxies in the halos (<a href="halomodel.php#HOD" style="display: inline">HOD</a>), their $P(k)$ and redshift-space multipoles averaged over realisations; NFW or particle satellites, a fixed number density, masses by abundance matching.</td></tr>
<tr><td>T-web and Minkowski functionals</td><td><tt>cosmicweb_*</tt>, <tt>minkowski_*</tt>; web mass/volume fractions and excursion-set morphology with Gaussian-field predictions.</td></tr>
<tr><td>Hybrid Lagrangian bias spectra</td><td><tt>hybridbias_*</tt>; 15 advected operator cross-spectra with a supplied or recovered initial linear field, and with <tt>hybridbias_rsd</tt> their redshift-space multipoles.</td></tr>
<tr><td>Images</td><td><tt>images_*</tt>; PNG (and <tt>.npy</tt>) of a projected slab of the density and the velocity divergence, as in SimulationCode.</td></tr>
<tr><td>Voids, DTFE and baryonification</td><td>Voxel watershed, spherical underdensity and optional ZOBOV; optional DTFE density/velocity fields and spectra; position-only baryonification and optional corrected Gadget output.</td></tr>
</tbody></table></div>
<p>The shared <tt>FML::ANALYSIS</tt> headers provide the context, settings and measurement/output routines. Power, multipoles, bispectrum, FoF/SO and baryonification share algorithms and parameter names with SimulationCode. Extra standalone analyses and their requirements are documented here rather than implying that every option is wired into in-run analysis.</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Reference">Comparisons with a reference, corrections of PM runs</h1>
</header>
<hr/>

<p>A fast simulation is best tested against a better one from the same initial conditions. The two may have different particle numbers and file formats; the offset between their particle lattices is measured and subtracted.</p>
<div class="table-responsive"><table class="table table-striped table-condensed">
<thead><tr><th>Switch</th><th>What it does</th></tr></thead><tbody>
<tr><td><tt>compare</tt></td><td>$P/P_{\rm ref} - 1$, the cross spectrum and $1 - r^2$; with <tt>compare_particles</tt> also the displacements and velocities particle by particle. <tt>compare_use_reference_velocities</tt> gives every particle the velocity of its partner before all analyses, to separate errors of positions from those of velocities.</td></tr>
<tr><td><tt>halomatch</tt></td><td>Halos that are each other's nearest neighbour: counts, mass ratio, distance, velocity difference, and the mass calibration by abundance matching. The two catalogues can use different mass definitions (<tt>halomatch_reference_mass_definition</tt>).</td></tr>
<tr><td><tt>phasepair</tt></td><td>First- and second-order displacements and velocities from two runs with opposite initial fields, also against a reference pair.</td></tr>
<tr><td><tt>shotnoise</tt></td><td>The shot noise of particles that started on a lattice (far below $1/\bar n$ at early times).</td></tr>
<tr><td><tt>bulkvelocity</tt></td><td>$P_0, P_2, P_4$ without virial motions: particles in halos get the velocity of the halo (<a href="https://arxiv.org/abs/2109.08699" style="display: inline">Pellejero-Iba&ntilde;ez et al. 2022</a>), or all particles the smoothed velocity field; also for the hybrid bias spectra (<tt>hybridbias_rsd_bulkvelocity</tt>).</td></tr>
<tr><td><tt>pgd</tt>, <tt>velocity_kick</tt></td><td>Corrections of PM/COLA runs before all analyses: <a href="nbody.php#PGD" style="display: inline">potential gradient descent</a> and the <a href="nbody.php#VelocityKick" style="display: inline">velocity dispersion of the halos</a>.</td></tr>
<tr><td><tt>newtonian_gauge</tt></td><td>Moves the particles from the N-body gauge to the Newtonian gauge and measures $P(k)$; agrees with CLASS to 0.3% for $5\times10^{-4} &lt; k &lt; 2\times10^{-3}\,h$/Mpc (0.45% for the density at $z = 0$). With <tt>newtonian_gauge_first</tt> all other analyses see the new positions.</td></tr>
</tbody></table></div>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Usage">A small Lua parameter file</h1>
</header>
<hr/>

<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">snapshot_input = &quot;./snapshot_001/snapshot_001&quot;
snapshot_format = &quot;gadget&quot; -- gadget_hdf5 with USE_HDF5=true
snapshot_read_mode = &quot;files_per_task&quot;
particle_types = {}        -- all types; use {1} for type 1 only
snapshot_length_unit_mpch = 1.0
snapshot_mass_unit_msunh = 1e10
output_folder = &quot;.&quot;
pofk = true
pofk_nmesh = 256            -- divisible by the MPI rank count
pofk_interlacing = true
pofk_subtract_shotnoise = false
fof = false
cosmicweb = true
cosmicweb_nmesh = 128
cosmicweb_smoothing_scale_mpch = 5.0
minkowski = true
minkowski_nmesh = 128
minkowski_smoothing_scale_mpch = 5.0</pre></div></div>
<p>Set the snapshot length and mass units explicitly. The reader applies the Gadget velocity convention. The analysis background defaults to LCDM from the snapshot header, with optional radiation; a table of $a,H(a)/H_0$ can supply another expansion history. Selected-particle mass sets the mean density used for analysis. Outputs use the SimulationCode redshift naming convention, such as <tt>pofk_z0.000.txt</tt>.</p>

<p>
<b>Pencils.</b> <tt>make USE_PENCIL_GRID=true</tt> runs every analysis on <a href="pencilgrid.php" style="display: inline">pencils</a> (from <tt>FML_PENCILS="px py"</tt> or as square as possible); the meshes must then be divisible by <tt>px</tt> and <tt>py</tt> instead of the rank count. On slabs the outputs are the same as before.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="HybridBias">Recovering the linear field for hybrid bias</h1>
</header>
<hr/>

<p>The five Lagrangian operators are $1,\delta_L,\delta_L^2-\langle\delta_L^2\rangle,s^2-\langle s^2\rangle,\nabla^2\delta_L$. Their 15 cross-spectra require the initial lattice and particle identities. Use an early IC snapshot via <tt>hybridbias_ic_snapshot</tt>, with a 2LPT correction when appropriate, or provide a real-space lattice field through <tt>hybridbias_linear_field_source = "file"</tt> and <tt>hybridbias_linear_field_file</tt>. SimulationCode can write that field with <tt>hybridbias_output_linear_field = true</tt>. With <tt>hybridbias_rsd = true</tt> the operators are also assigned at the redshift-space positions of the particles (so the snapshot needs velocities) and the multipoles up to <tt>hybridbias_rsd_ellmax</tt> are written to <tt>hybridbias_rsd_z&lt;z&gt;.txt</tt>; on a SimulationCode run they equal the in-run ones to $10^{-5}$&ndash;$4\cdot 10^{-4}$.</p>
<p>IC positions must uniquely identify lattice points within half a cell. File input uses the documented ID-to-lattice mapping, or an IC snapshot for arbitrary IDs. Growth rescaling defaults to the analysis background's scale-independent ratio; use <tt>hybridbias_growth_ratio</tt> explicitly when this is inappropriate. See <a href="https://github.com/HAWinther/FML/blob/master/FML/SnapshotAnalyzer/README.md" style="display: inline">input formats, matching rules and validation</a>. For morphology, smooth over several cells and refine resolution; the painted density retains its assignment window.</p>

