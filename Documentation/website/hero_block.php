<!-- ===== Front-page hero: a SimulationCode cosmic web with a few lines of FML on top =====
     Included by header.php on the front page only (index.php sets $front_page_hero = true). -->
<style>
.fml-hero{position:relative;overflow:hidden;background:#07040d;color:#fff;height:clamp(420px,40vw,580px);margin:0;width:100%;flex-shrink:0;isolation:isolate;}
.fml-hero-map{position:absolute;top:50%;right:0;height:118%;width:auto;transform:translateY(-50%);opacity:.9;z-index:0;
  -webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 32%,#000 100%);mask-image:linear-gradient(90deg,transparent 0%,#000 32%,#000 100%);
  animation:fmlHeroDrift 60s ease-in-out infinite alternate;}
@keyframes fmlHeroDrift{from{transform:translateY(-50%) scale(1)}to{transform:translateY(-50%) scale(1.05)}}
.fml-hero::after{content:"";position:absolute;inset:0;z-index:1;pointer-events:none;
  background:linear-gradient(90deg,rgba(7,4,13,.97) 0%,rgba(7,4,13,.85) 30%,rgba(7,4,13,.2) 58%,rgba(7,4,13,0) 75%),
             linear-gradient(0deg,rgba(7,4,13,.6) 0%,rgba(7,4,13,0) 40%);}
.fml-hero-text{position:absolute;z-index:3;left:max(24px,calc((100% - 1140px)/2 + 15px));top:50%;transform:translateY(-55%);max-width:min(520px,42%);}
.fml-hero-kicker{font-size:13px;letter-spacing:.14em;text-transform:uppercase;color:#fdba74;margin-bottom:10px;}
.fml-hero h1{font-size:clamp(40px,5.4vw,72px);line-height:1;margin:0 0 14px;font-weight:700;color:#fff;letter-spacing:-.01em;}
.fml-hero p{font-size:clamp(15px,1.35vw,18px);line-height:1.45;color:rgba(255,255,255,.86);margin:0 0 22px;}
.fml-hero-btns{display:flex;gap:10px;flex-wrap:wrap;}
.fml-hero-btns a{display:inline-block;padding:9px 18px;border-radius:999px;font-size:15px;font-weight:600;text-decoration:none;transition:transform .15s,background .15s;}
.fml-hero-btns a:hover{transform:translateY(-1px);text-decoration:none;}
.fml-hero-btns .primary{background:#ea580c;color:#fff;}
.fml-hero-btns .primary:hover{background:#f97316;color:#fff;}
.fml-hero-btns .ghost{border:1px solid rgba(255,255,255,.45);color:#fff;}
.fml-hero-btns .ghost:hover{background:rgba(255,255,255,.1);color:#fff;}
/* the code window floating over the simulation */
.fml-hero-code{position:absolute;z-index:3;right:max(24px,calc((100% - 1140px)/2 + 15px));bottom:9%;width:min(500px,44%);
  background:rgba(10,8,20,.78);border:1px solid rgba(255,255,255,.14);border-radius:10px;box-shadow:0 20px 50px rgba(0,0,0,.5);
  -webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);font-family:'JetBrains Mono','Fira Mono',Menlo,monospace;}
.fml-hero-code .bar{display:flex;align-items:center;gap:6px;padding:8px 12px;border-bottom:1px solid rgba(255,255,255,.1);font-size:11.5px;color:rgba(255,255,255,.55);}
.fml-hero-code .bar i{width:9px;height:9px;border-radius:50%;background:rgba(255,255,255,.22);display:inline-block;}
.fml-hero-code .bar span{margin-left:8px;}
.fml-hero-code pre{margin:0;padding:12px 14px 14px;background:none;border:0;color:#e2e8f0;font-size:12px;line-height:1.55;white-space:pre;overflow:hidden;}
.fml-hero-code pre > span{display:block;opacity:0;animation:fmlHeroLine .45s ease forwards;}
@keyframes fmlHeroLine{from{opacity:0;transform:translateX(-4px)}to{opacity:1;transform:none}}
.fml-hero-code .c{color:#8b8fa8;}
.fml-hero-code .k{color:#f472b6;}
.fml-hero-code .t{color:#fdba74;}
.fml-hero-code .f{color:#93c5fd;}
.fml-hero-code .s{color:#86efac;}
.fml-hero-code .p{color:#fbbf24;}
.fml-hero-credit{position:absolute;right:12px;bottom:8px;z-index:3;font-size:11px;color:rgba(255,255,255,.55);}
.fml-hero-credit a{color:inherit;text-decoration:underline;}
@media (max-width:991px){.fml-hero-code{display:none;}.fml-hero-text{max-width:min(560px,55%);}}
@media (max-width:760px){
  .fml-hero{height:auto;min-height:560px;}
  .fml-hero-map{right:-25%;height:75%;top:30%;}
  .fml-hero::after{background:linear-gradient(0deg,rgba(7,4,13,.97) 0%,rgba(7,4,13,.85) 50%,rgba(7,4,13,.15) 100%);}
  .fml-hero-text{top:auto;bottom:44px;transform:none;max-width:none;right:24px;}
  .fml-hero-credit{left:12px;right:12px;text-align:right;}
}
@media (prefers-reduced-motion:reduce){.fml-hero-map,.fml-hero-code pre > span{animation:none;opacity:1;}}
</style>
<section class="fml-hero" aria-label="FML: a C++ library for large-scale-structure cosmology">
  <img class="fml-hero-map" src="images/fml-hero-web.jpg" width="1400" height="1400" alt="Projected dark-matter density from a SimulationCode run: bright filaments and clusters around dark voids">
  <div class="fml-hero-text">
    <div class="fml-hero-kicker">C++17 &middot; MPI + OpenMP &middot; open source</div>
    <h1>FML</h1>
    <p>Parallel grids, particles and solvers for large-scale-structure cosmology, and everything built on them: simulations, an Einstein&ndash;Boltzmann solver, halo and void finders, clustering statistics and inference. For &Lambda;CDM and any model you add.</p>
    <div class="fml-hero-btns">
      <a class="primary" href="start.php">Get started</a>
      <a class="ghost" href="documentation.php">Documentation</a>
      <a class="ghost" href="main.pdf">The FML book (PDF)</a>
    </div>
  </div>
  <div class="fml-hero-code" aria-hidden="true">
    <div class="bar"><i></i><i></i><i></i><span>QuickStart/example/pofk.cpp, shortened</span></div>
<pre><span style="animation-delay:.3s"><span class="c">// Any type with get_pos() is a particle</span></span><span style="animation-delay:.5s"><span class="k">struct</span> <span class="t">Particle</span> {</span><span style="animation-delay:.7s">    <span class="k">double</span> x[<span class="p">3</span>];</span><span style="animation-delay:.9s">    <span class="k">double</span> * <span class="f">get_pos</span>() { <span class="k">return</span> x; }</span><span style="animation-delay:1.1s">};</span><span style="animation-delay:1.3s"> </span><span style="animation-delay:1.5s"><span class="c">// Spread the catalogue over the MPI tasks</span></span><span style="animation-delay:1.7s">FML::PARTICLE::<span class="t">MPIParticles</span>&lt;Particle&gt; part;</span><span style="animation-delay:1.9s">part.<span class="f">create</span>(catalogue, nalloc, Input::Replicated);</span><span style="animation-delay:2.1s"> </span><span style="animation-delay:2.3s"><span class="c">// P(k): cloud-in-cell with interlacing</span></span><span style="animation-delay:2.5s"><span class="t">PowerSpectrumBinning</span>&lt;<span class="p">3</span>&gt; pofk(Nmesh / <span class="p">2</span>);</span><span style="animation-delay:2.7s"><span class="f">compute_power_spectrum</span>&lt;<span class="p">3</span>&gt;(Nmesh, part.<span class="f">get_particles_ptr</span>(),</span><span style="animation-delay:2.9s">    part.<span class="f">get_npart</span>(), part.<span class="f">get_npart_total</span>(), pofk, <span class="s">"CIC"</span>, <span class="k">true</span>);</span><span style="animation-delay:3.3s"> </span><span style="animation-delay:3.5s"><span class="s">$</span> mpirun -np 4 ./pofk   <span class="c"># no MPI code above, any number of tasks</span></span></pre>
  </div>
  <div class="fml-hero-credit">Dark matter today in a 250&nbsp;Mpc/<i>h</i> <a href="nbodycode.php">SimulationCode</a> run</div>
</section>
