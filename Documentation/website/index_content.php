<?php include_once(__DIR__ . '/pages.php'); ?>
<!-- ===== Front page (replaces the table of contents, the long feature list and the site map; those moved to
     start.php and features.php, and the site map is the Modules menu and the module index below) ===== -->
<style>
.fp-section{padding:44px 0 8px;}
/* the text column is max 920px; let the front page use the full container width (Bootstrap 3 container sizes) */
@media (min-width:768px){.fp-wide{width:720px;}}
@media (min-width:992px){.fp-wide{width:940px;}}
@media (min-width:1200px){.fp-wide{width:1140px;}}
.body-text-markup p.fp-kicker{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#ea580c;font-weight:600;margin:0 0 6px;}
.fp-section h2.fp-title{font-size:clamp(26px,2.6vw,36px);line-height:1.15;font-weight:700;margin:0 0 12px;color:#0f172a;letter-spacing:-.01em;}
.body-text-markup p.fp-intro{max-width:760px;color:#475569;font-size:17px;margin:0 0 30px;}
.fp-cards{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;}
.fp-card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;overflow:hidden;display:flex;flex-direction:column;transition:box-shadow .2s,transform .2s;}
@media (hover:hover){.fp-card:hover{box-shadow:0 10px 30px rgba(15,23,42,.10);transform:translateY(-2px);}}
.fp-art{aspect-ratio:16/9;background:#07040d center/cover no-repeat;}
.fp-copy{padding:22px 24px 24px;display:flex;flex-direction:column;flex:1;}
.fp-copy h3{margin:0 0 8px;font-size:22px;font-weight:700;}
.fp-copy h3 a{color:#0f172a;}
.fp-copy h3 a:hover{color:#ea580c;}
.body-text-markup .fp-copy p{color:#475569;font-size:15px;line-height:1.6;margin:0 0 18px;}
.fp-plot{width:100%;aspect-ratio:3/2;object-fit:contain;background:#fff;display:block;border:1px solid #f1f5f9;border-radius:6px;margin-top:auto;}
.body-text-markup p.fp-caption{font-size:13px;color:#64748b;margin:18px 0 0;}

/* the ideas: four short tiles */
.fp-ideas{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;}
.fp-idea{border-top:3px solid #ea580c;padding:14px 4px 0;}
.fp-idea h4{font-size:16px;font-weight:700;margin:0 0 6px;color:#0f172a;}
.body-text-markup .fp-idea p{font-size:14.5px;line-height:1.6;color:#475569;margin:0;}
.body-text-markup p.fp-more{margin:18px 0 0;font-size:15px;font-weight:600;}

/* quick start */
.fp-start{display:grid;grid-template-columns:1fr 1.25fr;gap:32px;align-items:start;}
.fp-steps{list-style:none;padding:0;margin:0;counter-reset:step;}
.fp-steps li{counter-increment:step;position:relative;padding:0 0 16px 44px;color:#334155;font-size:15px;line-height:1.6;}
.fp-steps li::before{content:counter(step);position:absolute;left:0;top:0;width:30px;height:30px;border-radius:50%;background:#0f172a;color:#fff;font-weight:700;font-size:14px;display:flex;align-items:center;justify-content:center;}
.fp-term{background:#0f172a;border-radius:10px;overflow:hidden;box-shadow:0 10px 30px rgba(15,23,42,.15);}
.fp-term .bar{padding:8px 14px;font:12px 'JetBrains Mono',Menlo,monospace;color:#94a3b8;border-bottom:1px solid #1e293b;}
.fp-term pre{margin:0;padding:14px 16px;background:none;border:0;color:#e2e8f0;font:13px/1.7 'JetBrains Mono',Menlo,monospace;white-space:pre;overflow-x:auto;}
.fp-term .c{color:#64748b;}
.fp-term .d{color:#fdba74;}

/* module index (the old site map), built from pages.php */
.fp-modules{column-count:4;column-gap:28px;}
.fp-group{break-inside:avoid;margin-bottom:24px;}
.fp-group h4{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#ea580c;font-weight:700;margin:0 0 8px;}
.fp-group ul{list-style:none;padding:0;margin:0;}
.fp-group li{font-size:14px;line-height:1.45;padding:4px 0;color:#64748b;}
.fp-group li a{display:inline !important;font-weight:600;}

/* about card and buttons */
.fp-about-card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;margin:44px 0 10px;padding:32px 40px 18px;}
.fp-about-card h2{font-size:26px;font-weight:700;margin:0 0 14px;color:#0f172a;}
.fp-about-btns{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;margin:22px 0 8px;}
.fp-about-btns a{display:inline-flex !important;align-items:center;gap:8px;padding:10px 22px;border-radius:999px;font-weight:600;font-size:15px;text-decoration:none;transition:background .15s,transform .15s;}
.fp-about-btns a:hover{transform:translateY(-1px);text-decoration:none;}
.fp-about-btns .primary{background:#0f172a;color:#fff !important;}
.fp-about-btns .primary:hover{background:#1e293b;}
.fp-about-btns .ghost{border:1px solid #cbd5e1;color:#0f172a !important;}
.fp-about-btns .ghost:hover{background:#f1f5f9;}
.fp-about-btns img{width:20px;height:20px;filter:invert(1);}

@media (max-width:991px){.fp-cards{grid-template-columns:1fr 1fr;}.fp-ideas{grid-template-columns:1fr 1fr;}.fp-modules{column-count:3;}.fp-start{grid-template-columns:1fr;}}
@media (max-width:640px){.fp-cards,.fp-ideas{grid-template-columns:1fr;}.fp-modules{column-count:2;column-gap:18px;}.fp-group .d{display:none;}.fp-term pre{font-size:12px;}.fp-term .c{display:none;}.fp-section{padding-top:28px;}.fp-about-card{padding:24px 20px 10px;}}
</style>

<section class="fp-section fp-wide">
  <p class="fp-kicker">What you can do with it</p>
  <h2 class="fp-title">From initial conditions to cosmological constraints</h2>
  <p class="fp-intro">Write an algorithm once and let the grids and particles take care of the parallelisation. On top of the building blocks FML has grown to cover the whole chain: run a simulation, analyse it like a survey, and fit the result to data.</p>

  <div class="fp-cards">
    <article class="fp-card">
      <div class="fp-art" style="background-image:url(images/card_simulate.jpg)" role="img" aria-label="Zoom on the largest halo in a SimulationCode run, with the filaments feeding it"></div>
      <div class="fp-copy">
        <h3><a href="nbodycode.php">Simulate</a></h3>
        <p>Initial conditions with LPT, then PM/COLA, adaptive-mesh or TreePM N-body codes, also with neutrinos, baryons, wave dark matter and some twenty gravity and dark-energy models.</p>
        <img class="fp-plot" src="images/simulation_images.png" loading="lazy" alt="Density, velocity divergence, baryons, neutrinos and f(R) fields drawn during a SimulationCode run">
      </div>
    </article>

    <article class="fp-card">
      <div class="fp-art" style="background-image:url(images/card_analyse.jpg)" role="img" aria-label="The same simulation with the Friends-of-Friends halos found by FML circled"></div>
      <div class="fp-copy">
        <h3><a href="snapshotanalyzer.php">Analyse</a></h3>
        <p>Power spectra and polyspectra, survey multipoles and windows, halos, subhalos and voids, tessellations, the cosmic web and summary statistics, for simulations and surveys alike.</p>
        <img class="fp-plot" src="images/delaunay-voronoi.svg" loading="lazy" alt="Sketch of a Delaunay triangulation and its dual Voronoi cells">
      </div>
    </article>

    <article class="fp-card">
      <div class="fp-art" style="background-image:url(images/card_infer.jpg)" role="img" aria-label="The same region at redshift 9 on the left turning into the cosmic web today on the right"></div>
      <div class="fp-copy">
        <h3><a href="inference.php">Infer</a></h3>
        <p>MCMC, nested sampling and HMC with likelihoods for supernovae, DESI BAO, Planck and cosmic shear, emulators, and field-level inference of the initial conditions.</p>
        <img class="fp-plot" src="images/fitting_w0wa.png" loading="lazy" alt="Triangle plot of w0, wa, Omega_m and H0 from DESI DR2 BAO, Planck and Pantheon+">
      </div>
    </article>
  </div>
  <p class="fp-caption">All the pictures come from one SimulationCode run (320<sup>3</sup> particles in 250&nbsp;Mpc/<i>h</i>): a zoom on its largest halo, the Friends-of-Friends halos FML finds around it, and the same region at <i>z</i>&nbsp;=&nbsp;9 turning into the web we see today. The plots are made with FML too (the tessellation is a sketch).</p>
</section>

<section class="fp-section fp-wide">
  <p class="fp-kicker">The ideas behind it</p>
  <h2 class="fp-title">Made so you don't have to build the tools first</h2>
  <div class="fp-ideas">
    <div class="fp-idea"><h4>Parallel without thinking about it</h4><p>Grids and particles know how they are split over the tasks. The same code runs in serial, with MPI, OpenMP or both, on slabs or pencils.</p></div>
    <div class="fp-idea"><h4>Your types, any dimension</h4><p>Templated on the particle type and the dimension. Any class with <tt>get_pos()</tt> is a particle, and most of the library is header-only.</p></div>
    <div class="fp-idea"><h4>Any cosmological model</h4><p>The background and gravity are written once and shared by the Boltzmann solver, LPT, the halo model and the simulations. A new model is one header.</p></div>
    <div class="fp-idea"><h4>Light and tested</h4><p>A C++17 compiler and make, with FFTW and GSL for most modules. About 200 tests against analytic results and other codes run on every push.</p></div>
  </div>
  <p class="fp-more"><a href="features.php">More on the design and everything FML can do &rarr;</a></p>
</section>

<section class="fp-section fp-wide" id="start">
  <p class="fp-kicker">Get started</p>
  <h2 class="fp-title">Running in a few minutes</h2>
  <div class="fp-start">
    <ol class="fp-steps">
      <li><b>Get the code.</b> FML 2.0 is the <tt>master</tt> branch on GitHub; FML 1.0 is the tag <tt>v1.0.0</tt>.</li>
      <li><b>Tell it about your machine.</b> Put the compiler and the paths to FFTW and GSL in <tt>FML/Makefile.local</tt>, or turn things off, e.g. <tt>make USE_MPI=false</tt>.</li>
      <li><b>Build, test and run.</b> The tests check the library on your machine, and the three quick-start programs show what working with it looks like.</li>
      <li><b>Pick a module.</b> Every module has a page here, a README, an example and tests. <a href="start.php" style="display:inline">The full guide &rarr;</a></li>
    </ol>
    <div class="fp-term">
      <div class="bar">terminal</div>
<pre><span class="d">$</span> git clone https://github.com/HAWinther/FML.git
<span class="d">$</span> cd FML
<span class="d">$</span> make -C FML test        <span class="c"># build and run the library tests</span>
<span class="d">$</span> cd FML/QuickStart/example
<span class="d">$</span> make run                <span class="c"># P(k), a PM simulation, ...</span>
<span class="d">$</span> mpirun -np 4 ./pm_simulation</pre>
    </div>
  </div>
</section>

<section class="fp-section fp-wide" id="modules">
  <p class="fp-kicker">All modules</p>
  <h2 class="fp-title">What's in the library</h2>
  <div class="fp-modules">
<?php foreach ($FML_PAGES as $group) {
  echo "    <div class=\"fp-group\">\n      <h4>" . $group[1] . "</h4>\n      <ul>\n";
  foreach ($group[2] as $page)
    echo "        <li><a href=\"" . $page[0] . "\">" . $page[2] . "</a><span class=\"d\"> &middot; " . $page[3] . "</span></li>\n";
  echo "      </ul>\n    </div>\n";
} ?>
  </div>
</section>

<section class="fp-about-card fp-wide" id="About">
  <h2>About FML</h2>
  <p>FML is a C++17 library for large-scale-structure cosmology. It started as a set of general building blocks for working in parallel: grids that do Fourier transforms, particle containers, mass assignment and PDE solvers, where the library takes care of the MPI and OpenMP parallelisation so that you can write an algorithm without thinking about how the data is split over tasks. On top of these it has grown to cover almost everything one needs in large-scale structure, and not only for &Lambda;CDM but for any cosmological model you add.</p>
  <p>The <a href="main.pdf" style="display: inline">FML book</a> (PDF) collects it all in one place: the equations each module solves, the algorithms, how to use them, how they are validated, and the references. FML is free software under the GPL v3 and is developed by Hans A. Winther, with help from Bartolomeo Fiorini, Guilherme Brando, Kazuya Koyama, Daniela Saadeh, Herman Sletmoen and Renate Mauland-Hus.</p>
</section>

<div class="fp-about-btns fp-wide">
  <a class="primary" href="https://github.com/HAWinther/FML/"><img src="images/github.png" alt="">FML on GitHub</a>
  <a class="ghost" href="main.pdf">Read the book (PDF)</a>
  <a class="ghost" href="documentation.php">Documentation</a>
  <a class="ghost" href="feedback.php">Feedback / ask a question</a>
</div>
