<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p class="page-toc">
<a href="index.php">Back to the main page</a><br>
<a href="documentation.php">Back to the documentation</a><br>
<a href="#Overview">1. Overview: Eulerian and Lagrangian perturbation theory</a><br>
<b>Tools</b><br>
<a href="#FFTLog">2. FFTLog: Hankel transforms</a><br>
<a href="#NoWiggle">3. Wiggle/no-wiggle splits</a><br>
<b>Eulerian perturbation theory</b><br>
<a href="#SPT">4. One-loop standard perturbation theory</a><br>
<a href="#Fast">5. The fast algorithm (FFTLog for $P_{22}$, FFT convolution for $P_{13}$)</a><br>
<a href="#Direct">6. Direct quadrature and custom kernels</a><br>
<a href="#Validation">7. Validation of one-loop SPT</a><br>
<a href="#MGOneLoop">8. One loop with kernels solved in time: modified gravity</a><br>
<a href="#RSD">9. TNS and EFTofLSS in redshift space</a><br>
<a href="#REPT">10. IR-resummed Eulerian perturbation theory (REPT)</a><br>
<b>Lagrangian perturbation theory</b><br>
<a href="#HybridBias">11. Zel'dovich and one-loop LPT (CLEFT): the hybrid-bias spectra</a><br>
<a href="#LPTRSD">12. One-loop LPT in redshift space</a><br>
<b>Configuration space and references</b><br>
<a href="#Correlation">13. Correlation multipoles and survey predictions</a><br>
<a href="#References">14. Method references and scope</a><br>
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Overview">Overview: perturbation theory for power spectra</h1>
</header>
<hr/>

<p>
This page covers the analytic predictions for the power spectrum (and, through FFTLog, the correlation function) of matter and biased tracers, mostly in <tt>FML/PerturbationTheory</tt> (namespace <tt>FML::PERTURBATION</tt>). There are two families. <b>Eulerian</b> perturbation theory expands the density and velocity in powers of the linear field; <b>Lagrangian</b> perturbation theory expands the displacement $\Psi$ of fluid elements, $\vec x = \vec q + \Psi(\vec q)$, and keeps the linear displacements in the exponent (resummed), which handles the BAO damping naturally. Both are one loop, i.e. to second order in the linear power spectrum, and the redshift dependence enters through the supplied linear $P_L(k,z)$.
</p>
<p>
Displacement fields on a grid (1LPT to 3LPT for initial conditions, COLA and reconstruction) are a different use of LPT and are on the <a href="lpt.php" style="display: inline">LPT displacement-field page</a>. Halo-model reactions, which use the modified-gravity one-loop spectrum below, are on the <a href="halomodel.php#Reaction" style="display: inline">halo-model page</a>.
</p>
<table class="table">
<tr><th>Model</th><th>Space</th><th>Tracers</th><th>Header</th></tr>
<tr><td><a href="#SPT" style="display: inline">One-loop SPT</a> (fast or direct, custom kernels)</td><td>real</td><td>matter</td><td><tt>FastOneLoop.h</tt>, <tt>OneLoop.h</tt></td></tr>
<tr><td><a href="#MGOneLoop" style="display: inline">SPT with kernels solved in time</a> (f(R), nDGP, any $\mu(k,a)$)</td><td>real</td><td>matter</td><td><tt>MGOneLoop.h</tt></td></tr>
<tr><td><a href="#RSD" style="display: inline">TNS</a></td><td>redshift</td><td>biased</td><td><tt>TNS.h</tt></td></tr>
<tr><td><a href="#RSD" style="display: inline">EFTofLSS, as CLASS-PT</a></td><td>redshift</td><td>biased</td><td><tt>EFTofLSS.h</tt></td></tr>
<tr><td><a href="#REPT" style="display: inline">IR-resummed EPT (REPT), as velocileptors</a></td><td>redshift</td><td>biased (Eulerian bias)</td><td><tt>EPTRedshiftSpace.h</tt></td></tr>
<tr><td><a href="#HybridBias" style="display: inline">Zel'dovich and one-loop CLEFT hybrid-bias spectra</a> (also modified gravity)</td><td>real and redshift</td><td>Lagrangian operators</td><td><tt>ComputePowerSpectra/HybridBias*.h</tt></td></tr>
<tr><td><a href="#LPTRSD" style="display: inline">One-loop LPT in redshift space, as velocileptors</a></td><td>redshift</td><td>biased (Lagrangian bias)</td><td><tt>LPTRedshiftSpace.h</tt></td></tr>
</table>
<p>
The DESI full-shape likelihood of the <a href="inference.php#Fitting" style="display: inline">cosmological parameter fits</a> uses the REPT model. Shared tools are FFTLog (<tt>FML/FFTLog</tt>), the wiggle/no-wiggle splits, and the correlation-function multipoles at the end of the page.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="FFTLog">FFTLog: Hankel transforms</h1>
</header>
<hr/>

<p>
FFTLog computes integrals of the form described by <a href="https://doi.org/10.1016/0021-9991(78)90107-9" style="display: inline">Talman (1978)</a> and <a href="https://arxiv.org/abs/astro-ph/9905191" style="display: inline">Hamilton (2000)</a>. FML's original FFTLog implementation is adapted from <a href="https://github.com/slosar/FFTLog" style="display: inline">Slosar's FFTLog</a>, based on <a href="https://github.com/jwgcarlson/Copter" style="display: inline">Copter</a>; the spherical-transform path documents its mcfit-style conventions in the code.
$$\tilde a(k) = \int_0^\infty a(r)\,(kr)^{q}J_\mu(kr)\,k\,dr$$
for $a$ sampled on a logarithmic grid. Writing $a(r)r^{-q}$ as a discrete Fourier series in $\ln r$, each Fourier mode $r^{i\omega}$ transforms analytically,
$$\int_0^\infty r^{i\omega}(kr)^qJ_\mu(kr)\,k\,dr = k^{-i\omega}\,2^{q+i\omega}\frac{\Gamma\left(\frac{\mu+1+q+i\omega}{2}\right)}{\Gamma\left(\frac{\mu+1-q-i\omega}{2}\right)},$$
so the transform is an FFT, a multiplication by these coefficients and an inverse FFT. The bias $q$ improves convergence for power-law tails and the choice of $k_cr_c$ removes ringing. With $\mu = \ell + 1/2$ this gives the multipole correlation functions
$$\xi_\ell^m(r) = \int\frac{k^2dk}{2\pi^2}\,k^m P(k)\,j_\ell(kr).$$
 For converting between $P(k)$ and $\xi(r)$ with the simple interface see the <a href="corrfunc.php#FFTLog" style="display: inline">correlation-function page</a>.</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/FFTLog/FFTLog.h&gt;
using namespace FML::SOLVERS::FFTLog;
Workspace workspace;                                          // keeps FFTW plans and coefficients
auto xi    = ComputeCorrelationFunction(k, pk, workspace);    // {r, xi(r)}
auto xi24  = ComputeXiLM(2, 4, k, pk, workspace, -1.0);       // ell = 2, k^4 weighting
auto back  = ComputePowerSpectrum(xi.first, xi.second, workspace);</pre>
  </div>
</div>
<p>
A workspace owns two aligned FFT buffers and two plans; repeated transforms of the same length reuse plans and the coefficient table. Use one workspace per thread.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="NoWiggle">Wiggle/no-wiggle splits</h1>
</header>
<hr/>

<p>
IR resummation and BAO templates need the smooth part $P_{\rm nw}$ of the linear spectrum, with the baryon acoustic oscillations removed ($P_{\rm w} = P - P_{\rm nw}$). <tt>NoWiggle.h</tt> offers the discrete sine transform method of Hamann et al. (2010) in the form of Wallisch (2018), which needs only $P(k)$ (the BAO bump in the DST of $\ln kP$ is cut out and interpolated over); a Gaussian smoothing of $P/P_{\rm ref}$ in $\ln k$ against an Eisenstein&ndash;Hu no-wiggle reference (cleanest when the cosmology is known); a Savitzky&ndash;Golay filter (velocileptors' REPT default); and CLASS-PT's own split, used by the EFTofLSS model.
</p>
<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/PerturbationTheory/NoWiggle.h&gt;
using namespace FML::PERTURBATION;
auto pnw_dst = nowiggle_dst(k, P);              // k in h/Mpc; no cosmology needed
EisensteinHuParameters eh;                      // Omega_m, Omega_b, h, TCMB, n_s
auto pnw_gauss = nowiggle_gaussian(k, P, eh);
auto pnw_sg = nowiggle_savgol(k, P);</pre></div></div>
<p>
For a CAMB spectrum the residual wiggles drop from 4.9% to 0.7% (DST, Savitzky&ndash;Golay) and 0.05% (Gaussian with Eisenstein&ndash;Hu). DST and Gaussian agree to 0.7% for $k = 0.15$&ndash;$2\,h$/Mpc but differ by up to 5% around the first wiggle, where the split is ill defined. The DST port reproduces velocileptors to $10^{-13}$, except for a more robust choice of where to cut.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="SPT">One-loop standard perturbation theory</h1>
</header>
<hr/>

<p>
In standard perturbation theory the density contrast is expanded in powers of the linear field,
$$\delta(\vec k) = \sum_n\int\frac{d^3q_1\cdots d^3q_n}{(2\pi)^{3(n-1)}}\delta_D(\vec k - \vec q_{1\cdots n})F_n(\vec q_1,\ldots,\vec q_n)\,\delta_L(\vec q_1)\cdots\delta_L(\vec q_n),$$
with the Einstein&ndash;de Sitter kernels, e.g.
$$F_2(\vec q,\vec p) = \frac{5}{7} + \frac{\mu}{2}\left(\frac{q}{p} + \frac{p}{q}\right) + \frac{2}{7}\mu^2,\qquad \mu = \hat q\cdot\hat p,$$
and $F_3$ from the standard recursion. The one-loop power spectrum is $P = P_L + P_{22} + P_{13}$ with
$$P_{22}(k) = 2\int\frac{d^3q}{(2\pi)^3}\,F_2^2(\vec q,\vec k - \vec q)\,P_L(q)P_L(|\vec k - \vec q|),\qquad P_{13}(k) = 6P_L(k)\int\frac{d^3q}{(2\pi)^3}\,F_3(\vec k,\vec q,-\vec q)\,P_L(q).$$
Redshift dependence enters only through the supplied $P_L(k,z)$ (the loops scale as its amplitude squared). These are plain SPT predictions without counterterms, bias, redshift-space terms or IR resummation.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Fast">The fast algorithm</h1>
</header>
<hr/>

<p>
<b>$P_{22}$</b> (Schmittfull, Vlah &amp; McDonald 2016; McEwen et al. 2016, FAST-PT). Expanding $F_2^2$ in Legendre polynomials turns the convolution into a sum of products of correlation-function-like integrals $X_\ell^n(r) = \int dq\,q^{n+2}P(q)j_\ell(qr)/(2\pi^2)$ in configuration space,
$$\xi_{22}(r) = \tfrac{1219}{735}(X_0^0)^2 + \tfrac{1}{3}X_0^{-2}X_0^2 - \tfrac{124}{35}X_1^{-1}X_1^1 + \tfrac{1342}{1029}(X_2^0)^2 + \tfrac{2}{3}X_2^{-2}X_2^2 - \tfrac{16}{35}X_3^{-1}X_3^1 + \tfrac{64}{1715}(X_4^0)^2,$$
followed by one more transform $P_{22}(k) = 4\pi\int dr\,r^2j_0(kr)\xi_{22}(r)$. All transforms use FFTLog on a common grid. The $X$'s of an abruptly truncated spectrum ring and $P_{22}$ is a cancellation among their products, so the spectrum is tapered smoothly to zero over the outer 10% of the logarithmic range with the FAST-PT window $x - \sin(2\pi x)/(2\pi)$ (without it $P_{22}$ was off by a factor ~5 at $k = 0.1\,h$/Mpc for an Eisenstein&ndash;Hu spectrum).
</p>
<p>
<b>$P_{13}$</b>. The angular integral of $F_3$ is analytic, leaving a one-dimensional kernel that depends only on $q/k$:
$$P_{13}(k) = \frac{k^2P_L(k)}{1008\pi^2}\int d\ln q\;q\,P_L(q)\,K(q/k),$$
with $K(1) = -88$, $K(0) = -168$ and $K(\infty) = -488/5$. On a logarithmic grid this is a convolution, evaluated with a zero-padded (linear, not circular) FFT. Every fast call also checks at least three output modes against direct quadrature and throws if they disagree.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/PerturbationTheory/FastOneLoop.h&gt;
using namespace FML::PERTURBATION;
FastEdS workspace;
FastOptions options;                 // taper, padding, reference checks
// k: strictly increasing, log-spaced, at least 64 samples
auto result = workspace.evaluate(k, P_linear, output_kmin, output_kmax, options);
// result.k, result.linear, result.p22, result.p13, result.loop, result.total
// result.max_reference_relative_error</pre>
  </div>
</div>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Direct">Direct quadrature and custom kernels</h1>
</header>
<hr/>

<p>
<tt>OneLoop.h</tt> (no FFTW needed) integrates $P_{22}$ directly over the triangle $(q,|\vec k - \vec q|)$ with composite logarithmic Gauss&ndash;Legendre quadrature and $P_{13}$ with an independent one-dimensional quadrature. It accepts any isotropic scalar kernels, e.g. for scale-dependent growth or modified gravity:
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/PerturbationTheory/OneLoop.h&gt;
DirectOptions integration;
integration.order = 12;          // Gauss-Legendre order
integration.log_step = 0.15;     // maximum log segment width
Spectrum P = [](double k) { return /* linear power */; };

Kernels model;
model.name = "my-model/z=1";
model.f2 = [](double q, double p, double mu_qp) { return /* symmetrized F2 */; };
model.f3_collapsed = [](double k, double q, double mu_kq) { return /* symmetrized F3(k, q, -q) */; };
auto prediction = direct_one_loop(output_k, P, qmin, qmax, integration, model);</pre>
  </div>
</div>
<p>
<tt>SPTKernels.h</tt> holds the symmetrized EdS kernels $F_n$, $G_n$ ($n\le3$) and the redshift-space kernels $Z_n$ of biased tracers, derived mechanically from the redshift-space mapping rather than typed in. <tt>LoopIntegrals.h</tt> is the quadrature engine behind TNS and EFTofLSS; its matter $P_{22}$ and $P_{13}$ agree with <tt>OneLoop.h</tt> to $10^{-5}$&ndash;$5\times10^{-5}$.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Validation">Validation of one-loop SPT</h1>
</header>
<hr/>

<p>
The direct quadrature agrees with FAST-PT (<tt>one_loop_dd</tt>, version 4.1.1) to $10^{-3}$ for an Eisenstein&ndash;Hu $\Lambda$CDM spectrum at $k = 0.02$&ndash;$1\,h$/Mpc ($4\cdot 10^{-4}$ for a CLASS spectrum), and the fast path agrees with the direct one to $2\cdot 10^{-4}$ for every mode in $0.02$&ndash;$1\,h$/Mpc. The custom-kernel path with the EdS $F_3$ from the standard recursion reproduces the analytic $P_{13}$ kernel; the tests also check the analytic $P_{22}\propto k^4$ and $P_{13}$ low-$k$ limits, amplitude scaling, plan reuse and thread safety.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="MGOneLoop">One loop with kernels solved in time: modified gravity</h1>
</header>
<hr/>

<p>
In modified gravity the EdS kernels no longer apply. <tt>MGOneLoop.h</tt> solves the SPT kernels $F_1$, $F_2$ and $F_3$ numerically in time (Taruya et al. 2014; Bose &amp; Koyama 2016) for a background $E(a)$, a linear modification $\mu(k,a)$ of the Poisson equation and the screening sources $\gamma_2$, $\gamma_3$, for every node of the loop integrals. Models: GR on any background, Hu&ndash;Sawicki $f(R)$ ($n=1$), normal-branch DGP, or any <tt>MGKernelModel</tt>. It supplies the matching scale of the <a href="halomodel.php#Reaction" style="display: inline">halo-model reaction</a>.
</p>
<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/PerturbationTheory/MGOneLoop.h&gt;
using namespace FML::PERTURBATION;
auto model = mg_hu_sawicki(1e-5, OmegaM, Omega_cb);    // or mg_ndgp(...), mg_lcdm(...)
std::vector&lt;double&gt; a = {1.0 / 3.0, 0.5, 1.0};          // increasing
auto P = [&amp;](double k, size_t i) { return P_lin_at_a_i(k); };
auto Ploop = mg_one_loop(model, 0.06, a, P);            // P_L + P22 + P13 at each a</pre></div></div>
<p>
With EdS it equals <tt>OneLoop.h</tt> to $6\times10^{-4}$ of the loop, and tiny $|f_{R0}|$ or $\Omega_{rc}$ give the GR loop. Against ReACT's one-loop spectrum it agrees to $4\times10^{-3}$; the remaining differences are traced to ReACT's angular quadrature and its $f(R)$ $\gamma_3$. About 1 s for one $k$ at four redshifts on four threads.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="RSD">TNS and EFTofLSS in redshift space</h1>
</header>
<hr/>

<p>
<tt>TNS.h</tt> computes one-loop density/velocity spectra, nonlinear bias terms and the TNS $A+B$ corrections. Growth, bias and Gaussian/Lorentzian fingers-of-God parameters can vary without rebuilding the loop tables. <tt>EFTofLSS.h</tt> supplies CLASS-PT-style biased-tracer multipoles, IR resummation, counterterms and stochastic terms, with separate bias-monomial tables. Wavenumbers and the counterterm conventions must match the chosen model.
</p><div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/PerturbationTheory/TNS.h&gt;
using namespace FML::PERTURBATION;
TNS tns(k_lin, P_lin, k_out);                 // all loop tables (bias and f independent) on k_out
TNS::Parameters p;                            // f, b1, b2, bs2, b3nl, sigma_v [Mpc/h], N, fog, AB
p.f = 0.76; p.b1 = 2.0; p.b2 = 0.5; p.bs2 = -4.0 / 7.0 * (p.b1 - 1); p.b3nl = 32.0 / 315.0 * (p.b1 - 1);
p.sigma_v = 4.0; p.fog = TNS::FoG::Lorentzian;  // or Gaussian, None
auto pkmu = tns.pkmu(0.5, p);                 // P(k, mu)
auto pell = tns.multipoles(p);                // P_0, P_2, P_4 (Gauss-Legendre in mu)
auto &amp; T = tns.tables();                      // P22/P13 of dd, dt, tt; bias terms; A_n, B_n by powers of mu</pre></div></div>
<p>These models return $P_0,P_2,P_4$. FAST-PT and CLASS-PT fixtures test selected loop terms and multipoles; they do not establish an observational fitting range. <a href="https://github.com/HAWinther/FML/blob/master/FML/PerturbationTheory/README.md#eftoflss-class-pt" style="display: inline">The EFTofLSS example</a> specifies the bias basis, no-wiggle split, resummation and units.</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="REPT">IR-resummed Eulerian perturbation theory (REPT)</h1>
</header>
<hr/>

<p>
<tt>EPTRedshiftSpace.h</tt> is a port of velocileptors' REPT (Chen, Vlah &amp; White 2020): the one-loop $P(k,\mu)$ of biased tracers built from the velocity moments up to the fourth, with Eulerian bias $b_1, b_2, b_s, b_3$, counterterms $(\alpha_0 + \alpha_2\mu^2 + \alpha_4\mu^4 + \alpha_6\mu^6)k^2P$ and stochastic terms $s_n + s_{n2}k^2\mu^2 + s_{n4}k^4\mu^4$. The wiggle part of every term is damped by
$$\exp\left[-\tfrac12 k^2\Sigma^2\left(1 + f(2+f)\mu^2\right)\right],\qquad \Sigma^2 = X(r_{\rm bao}) + \tfrac13 Y(r_{\rm bao}),$$
computed from the <a href="#NoWiggle" style="display: inline">no-wiggle spectrum</a>. The bias-independent tables (19 columns, with the Alcock&ndash;Paczynski parameters applied) are computed once, so fitting bias and nuisance parameters only recombines them. <tt>EPTVelocityMoments</tt> gives the unresummed EPT tables on their own.
</p>
<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/PerturbationTheory/EPTRedshiftSpace.h&gt;
using namespace FML::PERTURBATION;
EPTRedshiftSpace::Options opt;                   // output k grid
EPTRedshiftSpace rept(k, P_linear, {}, opt);     // {}: no-wiggle P by the DST method, or pass P_nw(k)
EPTRedshiftSpace::Bias b;                        // Eulerian b1, b2, bs, b3, alpha0..6, sn, sn2, sn4
b.b1 = 1.7; b.b2 = 0.3; b.alpha0 = 10; b.sn = 1000;
auto table = rept.multipole_components(f, apar, aperp);   // bias independent
auto pell = EPTRedshiftSpace::combine(table, b);          // P_0, P_2, P_4
auto pkmu = rept.pkmu(f, mu, b, apar, aperp, bFoG);       // P(k, mu)</pre></div></div>
<p>
The port reproduces velocileptors to about $10^{-8}$ for the same settings. With $f=0$, $b_1=1$ and no wiggles it equals one-loop SPT to $6\times10^{-5}$. velocileptors' internal $k$ grid is not converged (0.5% at $k = 0.5\,h$/Mpc), so the default grid is wider, and the default no-wiggle method is DST because the Savitzky&ndash;Golay filter changes the multipoles by up to 3%.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="HybridBias">Zel'dovich and one-loop LPT (CLEFT): the hybrid-bias spectra</h1>
</header>
<hr/>

<p>
In Lagrangian bias the tracer density is a functional of operators of the linear field at the initial position, $1,\ \delta_L,\ \delta_L^2-\langle\delta_L^2\rangle,\ s^2-\langle s^2\rangle,\ \nabla^2\delta_L$, advected with the displacement. The 15 cross-spectra $P_{ab}(k)$ of these operators form the basis of hybrid bias models, and FML both measures them in simulations (<a href="snapshotanalyzer.php#HybridBias" style="display: inline">SnapshotAnalyzer</a>, <a href="nbodycode.php" style="display: inline">SimulationCode</a>) and predicts them, in <tt>FML/ComputePowerSpectra</tt>:
</p>
<ul>
<li><b>Zel'dovich</b> (<tt>HybridBiasZeldovich.h</tt>: <tt>zeldovich_hybrid_bias_spectra</tt>, <tt>zeldovich_hybrid_bias_pkmu</tt>, <tt>zeldovich_hybrid_bias_multipoles</tt>). With $\Psi = i\vec k\delta_L/k^2$ everything is Gaussian and
$$P_{ab}(k) = \int d^3q\,e^{i\vec k\cdot\vec q}\,e^{-k_ik_jA_{ij}(\vec q)/2}\,F_{ab}(\vec k,\vec q),$$
with $A_{ij}$ the displacement correlator. In redshift space the displacement wavevector becomes $(1 + f\hat n\hat n)\vec k$.</li>
<li><b>One-loop CLEFT</b> (<tt>HybridBiasOneLoop.h</tt>: <tt>oneloop_hybrid_bias_spectra</tt>; Carlson, Reid &amp; White 2013; Vlah, Castorina &amp; White 2016; Chen, Vlah &amp; White 2020). $\Psi = \Psi^{(1)}+\Psi^{(2)}+\Psi^{(3)}$ with the linear $A_{ij}$ resummed and the rest expanded to one loop, following velocileptors term by term (to $10^{-6}$), plus the $\nabla^2\delta_L$ spectra at the same order, which velocileptors does not have. The loop integrals are done in $k$-space, so a sharp cut of $P(k)$ (the Nyquist frequency of a particle lattice) is handled exactly.</li>
<li><b>Modified gravity</b> (<tt>HybridBiasOneLoopMG.h</tt>: <tt>oneloop_hybrid_bias_spectra_mg</tt>) with the full scale- and time-dependent LPT kernels for a general $\mu(k,a)$, Hu&ndash;Sawicki $f(R)$ and nDGP, with or without screening. With EdS kernels it equals the GR result to $10^{-4}$, and the loop functions agree with mgpt to 0.1%.</li>
<li><b>Redshift space</b> (<tt>HybridBiasOneLoopRSD.h</tt>: class <tt>HybridBiasOneLoopRSD</tt>), the ten spectra without $\nabla^2\delta_L$ mapped from the <a href="#LPTRSD" style="display: inline">redshift-space LPT</a> below, the five with it at the same order. See <a href="https://github.com/HAWinther/FML/blob/master/FML/ComputePowerSpectra/HYBRID_BIAS_RSD.md" style="display: inline">the redshift-space notes</a>, which also explain why the $\nabla^2\delta_L$ spectra depend on the cutoff of the operator field.</li>
</ul>

<header class="entry-header text-center">
  <h1 class="entry-title" id="LPTRSD">One-loop LPT in redshift space</h1>
</header>
<hr/>

<p>
<tt>LPTRedshiftSpace.h</tt> is a port of velocileptors' LPT_RSD (Chen, Vlah, Castorina &amp; White 2021): $P(k,\mu)$ and $P_0, P_2, P_4$ of biased tracers in one-loop LPT with the long-wavelength displacements resummed. The bias is Lagrangian, $\delta_t = 1 + b_1\delta + \tfrac12 b_2\delta^2 + b_s s^2 + b_3O_3$ (the Eulerian linear bias is $1+b_1$), with the same counterterms and stochastic terms as REPT. <tt>LagrangianQFunctions.h</tt> holds the q-functions.
</p>
<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/PerturbationTheory/LPTRedshiftSpace.h&gt;
using namespace FML::PERTURBATION;
LPTRedshiftSpace lpt(k, P_linear);              // k [h/Mpc], P [(Mpc/h)^3] at the redshift
LPTRedshiftSpace::Bias b;                        // Lagrangian b1, b2, bs, b3, alpha0..6, sn, sn2, sn4
b.b1 = 0.7; b.b2 = 0.3; b.bs = -0.2; b.alpha0 = 10; b.sn = 1000;
auto table = lpt.multipole_components(f, kout, apar, aperp);   // bias independent
auto pell = LPTRedshiftSpace::combine(table, b);                // P_0, P_2, P_4
auto pkmu = lpt.pkmu(f, mu, kout, b);                           // P(k, mu)</pre></div></div>
<p>
It matches velocileptors to $7\times10^{-9}$ for the same settings, the redshift-space Zel'dovich limit against a direct integration to 0.1%, the real-space CLEFT above at $f=0$ to $2\times10^{-4}$, and the Kaiser limit on large scales. velocileptors' default angular series is not converged (0.8% in $P_0$ and 4% in $P_2$ at $k = 0.2\,h$/Mpc), so the defaults here are higher; about 0.8 s for the tables at 50 $k$. The velocileptors moment expansion is not ported.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Correlation">Correlation multipoles and survey predictions</h1>
</header>
<hr/>

<p>
<tt>CorrelationMultipoles.h</tt> transforms signed $P_0,P_2,P_4$ spectra with reusable FFTLog workspaces:
$$\xi_\ell(s)=\frac{i^\ell}{2\pi^2}\int_{k_\min}^{k_\max}dk\,k^2P_\ell(k)W(k)j_\ell(ks).$$
It includes the quadrupole sign, a configurable edge taper and optional Gaussian damping. It neither extrapolates the supplied spectrum nor removes finite-band ringing automatically. Refine the k range, sampling and taper for the separation interval of interest.
</p><p>For a survey power prediction, evaluate the model on the input bands of the <a href="survey.php#Window" style="display: inline">window matrix</a> and apply that matrix directly. It already includes the band-to-correlation and correlation-to-power operations. See <a href="https://github.com/HAWinther/FML/blob/master/FML/PerturbationTheory/CORRELATION_MULTIPOLES.md" style="display: inline">the transform guide</a> and <a href="https://github.com/HAWinther/FML/blob/master/FML/Survey/window_validation/README.md#applying-this-to-perturbative-theory" style="display: inline">the theory-to-survey recipe</a>.</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="References">Method references and scope</h1>
</header>
<hr/>

<p>
Public codes for comparison:
</p>
<ul>
<li><a href="https://github.com/sfschen/velocileptors" style="display: inline">velocileptors</a>: one-loop LPT and EPT in real and redshift space, the reference for our CLEFT and redshift-space LPT (<a href="https://arxiv.org/abs/2005.00523" style="display: inline">Chen, Vlah &amp; White 2020</a>; <a href="https://arxiv.org/abs/2012.04636" style="display: inline">Chen, Vlah, Castorina &amp; White 2021</a>).</li>
<li><a href="https://github.com/modichirag/CLEFT" style="display: inline">CLEFT</a>: the Convolution Lagrangian EFT power spectrum of biased tracers (<a href="https://arxiv.org/abs/1609.02908" style="display: inline">Vlah, Castorina &amp; White 2016</a>).</li>
<li><a href="https://github.com/sfschen/ZeNBu" style="display: inline">ZeNBu</a>: Zel&rsquo;dovich hybrid-bias spectra (<a href="https://arxiv.org/abs/2205.15327" style="display: inline">Kokron et al. 2022</a>).</li>
<li><a href="https://github.com/Michalychforever/CLASS-PT" style="display: inline">CLASS-PT</a>: EFTofLSS one-loop spectra in redshift space inside CLASS (<a href="https://arxiv.org/abs/2004.10607" style="display: inline">Chudaykin et al. 2020</a>).</li>
<li><a href="https://github.com/pierrexyz/pybird" style="display: inline">PyBird</a>: EFTofLSS in redshift space (<a href="https://arxiv.org/abs/2003.07956" style="display: inline">D&rsquo;Amico, Senatore &amp; Zhang 2021</a>).</li>
<li><a href="https://github.com/jablazek/FAST-PT" style="display: inline">FAST-PT</a>: one-loop integrals with FFTs (<a href="https://arxiv.org/abs/1603.04826" style="display: inline">McEwen et al. 2016</a>).</li>
<li><a href="https://github.com/henoriega/FOLPS-nu" style="display: inline">FOLPS&nu;</a>: one-loop spectra with massive neutrinos and scale-dependent growth (<a href="https://arxiv.org/abs/2208.02791" style="display: inline">Noriega et al. 2022</a>).</li>
<li><a href="https://github.com/nebblu/ACTio-ReACTio" style="display: inline">ReACT</a>: the halo-model reaction for beyond-&Lambda;CDM spectra, with its one-loop modified gravity PT (<a href="https://arxiv.org/abs/2005.12184" style="display: inline">Bose et al. 2020</a>).</li>
<li><a href="https://github.com/jwgcarlson/Copter" style="display: inline">Copter</a>: a collection of PT schemes (<a href="https://arxiv.org/abs/0905.0479" style="display: inline">Carlson, White &amp; Padmanabhan 2009</a>).</li>
<li><a href="https://github.com/eelregit/mcfit" style="display: inline">mcfit</a> and <a href="https://github.com/slosar/FFTLog" style="display: inline">FFTLog</a>: Hankel transforms with FFTLog.</li>
</ul>
<p>
The redshift-space TNS model follows <a href="https://arxiv.org/abs/1006.0699" style="display: inline">Taruya, Nishimichi &amp; Saito (2010)</a>. The one-loop EFTofLSS multipoles use the conventions of <a href="https://arxiv.org/abs/2004.10607" style="display: inline">Chudaykin et al. (2020), CLASS-PT</a>. FML implements these independently and compares selected terms with FAST-PT and CLASS-PT fixtures; the <a href="https://github.com/HAWinther/FML/blob/master/FML/PerturbationTheory/README.md" style="display: inline">module documentation</a> specifies bias, IR-resummation, noise and unit conventions. <tt>CorrelationMultipoles.h</tt> transforms these spectra using the FFTLog method of <a href="https://arxiv.org/abs/astro-ph/9905191" style="display: inline">Hamilton (2000)</a>; finite-band support and tapering remain numerical choices requiring convergence checks.
</p>
<p>
Eulerian bias in redshift space (REPT) and the Lagrangian models follow <a href="https://arxiv.org/abs/2005.00523" style="display: inline">Chen, Vlah &amp; White (2020)</a> and <a href="https://arxiv.org/abs/2012.04636" style="display: inline">Chen, Vlah, Castorina &amp; White (2021)</a>, and are ports of <a href="https://github.com/sfschen/velocileptors" style="display: inline">velocileptors</a> (MIT licence). CLEFT follows <a href="https://arxiv.org/abs/1209.0780" style="display: inline">Carlson, Reid &amp; White (2013)</a> and <a href="https://arxiv.org/abs/1609.02908" style="display: inline">Vlah, Castorina &amp; White (2016)</a>, with the loop integrals of <a href="https://arxiv.org/abs/0807.1733" style="display: inline">Matsubara (2008)</a>; the modified-gravity LPT kernels follow <a href="https://arxiv.org/abs/1705.10719" style="display: inline">Aviles &amp; Cervantes-Cota (2017)</a>. The time-dependent SPT kernels follow <a href="https://arxiv.org/abs/1408.4232" style="display: inline">Taruya et al. (2014)</a> and <a href="https://arxiv.org/abs/1606.02520" style="display: inline">Bose &amp; Koyama (2016)</a>, with <a href="https://github.com/nebblu/ACTio-ReACTio" style="display: inline">ReACT</a> as comparison. The no-wiggle splits follow <a href="https://arxiv.org/abs/1003.3999" style="display: inline">Hamann et al. (2010)</a> and <a href="https://arxiv.org/abs/1810.02800" style="display: inline">Wallisch (2018)</a>. All units, options and test tolerances are in the <a href="https://github.com/HAWinther/FML/blob/master/FML/PerturbationTheory/README.md" style="display: inline">module README</a>.
</p>
