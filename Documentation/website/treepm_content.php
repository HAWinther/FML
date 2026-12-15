<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p class="page-toc">
<a href="index.php">Back to the main page</a><br>
<a href="documentation.php">Back to the documentation</a><br>
<a href="#Overview">1. TreePMCode: a TreePM N-body code</a><br>
<a href="#Steps">2. Time stepping</a><br>
<a href="#Reference">3. Against SimulationCode's TreePM and EuclidEmulator2</a><br>
<a href="#Baryons">4. CDM and baryons: the partner softening</a><br>
<a href="#Limitations">5. Tests and limitations</a><br>
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Overview">TreePMCode: a TreePM N-body code</h1>
</header>
<hr/>

<p>
Method references: TreePM, <a href="https://arxiv.org/abs/astro-ph/9911025" style="display: inline">Bagla (2002)</a> and <a href="https://arxiv.org/abs/astro-ph/9912541" style="display: inline">Bode, Ostriker &amp; Xu (2000)</a>; the tree, <a href="https://doi.org/10.1038/324446a0" style="display: inline">Barnes &amp; Hut (1986)</a>; the force split, opening criterion, individual time steps and units as in <a href="https://arxiv.org/abs/astro-ph/0505010" style="display: inline">GADGET-2</a> and <a href="https://arxiv.org/abs/2010.03567" style="display: inline">GADGET-4 (Springel, Pakmor, Zier &amp; Reinecke 2021)</a>. It is FML's own code, not a port of GADGET.
</p>

<p>
The GADGET codes: <a href="https://arxiv.org/abs/astro-ph/0505010" style="display: inline">Springel (2005)</a>, <i>The cosmological simulation code GADGET-2</i>, MNRAS 364, 1105, with the code on the <a href="https://wwwmpa.mpa-garching.mpg.de/gadget/" style="display: inline">GADGET-2 page</a>; and <a href="https://arxiv.org/abs/2010.03567" style="display: inline">Springel, Pakmor, Zier &amp; Reinecke (2021)</a>, <i>Simulating cosmic structure formation with the GADGET-4 code</i>, MNRAS 506, 2871, with the code on <a href="https://gitlab.mpcdf.mpg.de/vrs/gadget4" style="display: inline">GitLab (vrs/gadget4)</a> and the documentation on the <a href="https://wwwmpa.mpa-garching.mpg.de/gadget4/" style="display: inline">GADGET-4 page</a>.
</p>


<p>
<a href="https://github.com/HAWinther/FML/tree/master/FML/TreePMCode" style="display: inline">FML/TreePMCode</a> is a simple TreePM N-body code for collisionless particles in the spirit of <a href="https://arxiv.org/abs/astro-ph/0505010" style="display: inline">GADGET-2</a>: CDM (or CDM and baryons as one set of particles), or CDM and baryons as two sets. There is no hydrodynamics. It is built from FML's building blocks and kept separate from <a href="amr.php#AMRCode" style="display: inline">AMRCode</a> (the RAMSES-like code) and <a href="nbodycode.php" style="display: inline">SimulationCode</a>.
</p>
<pre class="prettyprint">
cd FML/TreePMCode
make &amp;&amp; mpirun -np 4 ./treepm parameterfile.txt
cd tests &amp;&amp; make run
</pre>
<ul>
<li><b>Initial conditions</b>: 1LPT/2LPT from a linear $P(k)$ at $z = 0$ or from transfer functions (<tt>transfer_file</tt>, <tt>transfer_source = tables | camb | class</tt>), CDM and baryons from their own transfer functions (<tt>particle_baryons</tt>, <tt>baryon_lattice = same | offset</tt>), or the particles of a GADGET file (<tt>ic_gadget_file</tt>).</li>
<li><b>Domain</b>: the particles live on a Peano&ndash;Hilbert domain, rebuilt with equal particles per task every (PM) step.</li>
<li><b>Gravity</b>, split with a Gaussian of scale $r_s$ = <tt>asmth</tt> PM cells as in GADGET-2. The long range: the density deposited on the <tt>Nmesh</tt>$^3$ slab grid from the Hilbert domain, the filtered Poisson equation with the window deconvolved, and the force interpolated back by gathering the part of the grid each task needs. The short range, with the <a href="shortrange.php" style="display: inline">ShortRangeGravity</a> kernels, over the ghosts within the cutoff: the octree (<tt>backend = tree</tt>; <tt>opening_criterion = geometric</tt> with <tt>opening_angle</tt>, or <tt>relative</tt> as GADGET-2 with <tt>relative_tolerance</tt>) or the cell list (<tt>backend = cell</tt>). <tt>softening</tt> is Plummer-equivalent in units of the mean particle spacing. With CDM and baryons a particle and its partner (the particle of the other species from the same lattice point) interact with <tt>softening_bc</tt> instead (see <a href="#Baryons" style="display: inline">below</a>).</li>
<li><b>Models</b> (as AMRCode): $\Lambda$CDM, coupled quintessence and the Fading Dark Sector, and covariantised dark scattering. With two species the source is weighted by $f_c(a)$ and $f_b(a)$, and with coupled quintessence the CDM also feels $2\beta^2 f_c$ times the force of the CDM alone.</li>
<li><b>Outputs</b>: $P(k)$ (of every species with two), GADGET files and images at the output redshifts.</li>
</ul>
<pre class="prettyprint">
Npart_1D   = 256
box        = 256.0
Nmesh      = 512        # the number of tasks must divide it
asmth      = 1.25       # r_s in PM cells
softening  = 0.0333     # in units of the mean particle spacing
softening_bc = 0.5      # CDM and baryons: the partner pairs
backend    = tree
opening_criterion  = relative
relative_tolerance = 0.005
timestep_method    = gadget
output_redshifts   = 1, 0
</pre>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Steps">Time stepping</h1>
</header>
<hr/>

<p>
<tt>timestep_method = fixed</tt> is kick-drift-kick with a common step uniform in $\ln a$ (<tt>nsteps</tt>, or <tt>nsteps_between_outputs</tt>). <tt>timestep_method = gadget</tt> steps as GADGET-2 does. The PM step keeps the rms displacement below <tt>max_rms_displacement</tt> times min(mean spacing, $r_s$) and below <tt>max_dlna</tt>. The short-range force uses individual steps $\Delta t_i = \sqrt{2\eta\epsilon/|a_i|}$ (<tt>eta</tt>) in power-of-two bins of the PM step: half a long-range kick, kick-drift-kick sub-steps in which only the active particles get the short-range force, then the new domain, the PM force and the other half kick. For comparisons AMRCode has the same option with RAMSES' steps (<tt>timestep_method = ramses</tt>).
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Reference">Against SimulationCode's TreePM and EuclidEmulator2</h1>
</header>
<hr/>

<p>
SimulationCode's TreePM reference runs are frozen in <tt>ShortRangeGravity/tests/simcode_reference</tt> ($32^3$ particles in 64 Mpc/$h$ from $z = 19$). They were run without deconvolving the CIC window of the force (SimulationCode's default <tt>force_deconvolve_window = false</tt>). That suppresses the long-range force near $r_s$, so their result depends on the split. With <tt>deconvolve = false</tt> TreePMCode reproduces them to 0.3% at all $k$. With the window deconvolved, as in GADGET-2, the result no longer depends on the split: PM grids of $64^3$ and $256^3$ agree to 0.5%. Against SimulationCode run with the window deconvolved (1024 steps), max $|P/P_{\rm ref} - 1|$ is:
</p>
<div class="table-responsive">
<table class="table table-striped table-condensed">
<tr><th></th><th>$z = 1$, $k \leq 1\,h$/Mpc</th><th>$z = 0$, $k \leq 1\,h$/Mpc</th><th>$z = 0$, up to $k_{\rm Ny}$</th><th>time (2 cores)</th></tr>
<tr><td>TreePMCode, cell list</td><td>0.01%</td><td>0.11%</td><td>0.7%</td><td>8.7 min</td></tr>
<tr><td>TreePMCode, tree, relative criterion 0.002</td><td>0.08%</td><td>0.23%</td><td>0.9%</td><td>5.8 min</td></tr>
<tr><td>TreePMCode, tree, relative criterion 0.005</td><td>0.03%</td><td>0.16%</td><td>2.0%</td><td>5.3 min</td></tr>
<tr><td>The frozen reference (window not deconvolved)</td><td>7.2%</td><td>4.9%</td><td>6.6%</td><td></td></tr>
</table>
</div>
<p>
Against <a href="https://arxiv.org/abs/2010.11288" style="display: inline">EuclidEmulator2</a> ($64^3$ in 128 Mpc/$h$, $z = 0$), $P/P_{\rm EE2}$ at $k = 0.5$, 1 and $1.5\,h$/Mpc is 1.02, 0.89 and 0.86 with GADGET steps and 0.86, 0.54 and 0.33 with 40 common steps. For comparison it is 0.92, 0.73 and 0.63 for AMRCode with RAMSES steps, and 0.98, 0.78 and 0.62 for SimulationCode's PM on $128^3$. Above $k \sim 1\,h$/Mpc the mass resolution of $64^3$ particles limits every code. See the <a href="https://github.com/HAWinther/FML/blob/master/FML/TreePMCode/README.md" style="display: inline">TreePMCode README</a> for the details and timings.
</p>

<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title" id="Baryons">CDM and baryons: the partner softening</h1>
</header>
<hr/>

<p>
With <tt>baryon_lattice = same</tt> every baryon starts on top of its CDM partner, a few hundredths of a particle spacing $\Delta$ away. With a force that resolves the spacing (softening $\epsilon = \Delta/30$) the pair is a harmonic oscillator with $\omega^2 \sim G m/\epsilon^3$, about $(\Delta/\epsilon)^3 \sim 3\times 10^4$ times the restoring force $4\pi G\bar\rho$ of the fluid. Each baryon then locks onto its partner within a small fraction of a Hubble time: the baryon&ndash;CDM split is lost ($P_b/P_c = 1.000$ at $z = 3$ in $\Lambda$CDM, linear theory 0.97), the baryons catch up too early and the total $P(k)$ grows about 2% too much. With a fifth force on the CDM (coupled quintessence, the Fading Dark Sector) the split it builds up is suppressed as well.
</p>
<p>
TreePMCode therefore softens only the force between partners: every particle gets the force with <tt>softening</tt>, plus, for its partner, the difference between the pair force with <tt>softening_bc</tt> (default 0.5 spacing) and with <tt>softening</tt>. Softening all CDM&ndash;baryon pairs instead suppresses the baryons at $k \sim 1/\Delta$. Results:
</p>
<ul>
<li>Plane wave, coupled quintessence $\beta = 0.3$, softening 1/30: $D_b/D_c = 0.781$ against 0.785 from linear theory (without the partner softening the run is unstable).</li>
<li>$64^3$ in 512 Mpc/$h$: $P_b/P_c$ within 0.2% of linear theory for $\Lambda$CDM ($z = 3$&ndash;0) and for the Fading Dark Sector with $c' = 0.1$ at $z = 3$ and 1 (a 1% weaker split at $z = 0$); the total $P(k)$ equals a one-fluid run to 0.4%.</li>
<li>$256^3$ in 512 Mpc/$h$ ($\Lambda$CDM): $P_b/P_c$ equal to linear theory to $10^{-3}$ for $k &lt; 0.25\,h$/Mpc, and the total $P(k)$ equal to the one-fluid run to $10^{-4}$.</li>
</ul>

<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title" id="Limitations">Tests and limitations</h1>
</header>
<hr/>

<ul>
<li><b>Tests</b> (1, 2 and 4 tasks):
  <ul>
  <li>The force of a Gaussian blob against the exact periodic force: rms errors of 3.7% down to 0.4% (the particle noise).</li>
  <li>A Zel'dovich plane wave: 2.2% in $x$ and 2.5% in $v$, the same on 1, 2 and 4 tasks to 14 digits.</li>
  <li>The CDM&ndash;baryon growth with coupled quintessence and dark scattering against the linear two-fluid growth: within 0.1%, also with softening 1/30 and the partner softening (0.4%).</li>
  <li>GADGET steps against 160 common steps.</li>
  </ul></li>
<li><b>Limitations</b>:
  <ul>
  <li>The ghosts and the tree are rebuilt at every short-range sub-step (GADGET-2 drifts the tree nodes).</li>
  <li>The load is balanced by particle count, not by work.</li>
  <li>The number of tasks must divide <tt>Nmesh</tt>.</li>
  <li>The relative mode carried by displacements is still scrambled in collapsed regions (see SimulationCode's <a href="https://github.com/HAWinther/FML/blob/master/FML/SimulationCode/SPECIES.md" style="display: inline">SPECIES.md</a>).</li>
  <li>The code is built with OpenMP: with one MPI task per core set <tt>OMP_NUM_THREADS=1</tt>.</li>
  </ul></li>
</ul>
