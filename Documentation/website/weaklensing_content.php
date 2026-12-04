<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p class="page-toc">
<a href="index.php">Back to the main page</a><br>
<a href="documentation.php">Back to the documentation</a><br>
<a href="#Overview">1. Overview: weak lensing (FML::WEAKLENSING)</a><br>
<a href="#Kernels">2. Source bins and lensing kernels</a><br>
<a href="#Born">3. Streaming Born convergence maps</a><br>
<a href="#Shear">4. Periodic flat-sky shear</a><br>
<a href="#Limber">5. Angular spectra in the Limber approximation</a><br>
<a href="#GalaxyMatter">6. Projected galaxy&ndash;matter profiles</a><br>
<a href="#CosmicShear">7. Tomographic cosmic shear and COSEBIs</a><br>
<a href="#References">8. Validation, method references and scope</a><br>
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Overview">Overview: weak lensing</h1>
</header>
<hr/>

<p>
<tt>FML/WeakLensing</tt> projects a matter field or a matter power spectrum onto the sky: Born convergence maps for source bins, flat-sky shear, Limber angular spectra, projected galaxy&ndash;matter profiles and the tomographic cosmic-shear observables a KiDS- or DES-like likelihood needs. <tt>WeakLensing.h</tt> and <tt>CosmicShear.h</tt> are standalone header-only C++17 (no FFTW, GSL or MPI needed); <tt>FlatSky.h</tt> adds the shear from a distributed <tt>FFTWGrid&lt;2&gt;</tt> or <a href="pencilgrid.php" style="display: inline"><tt>PencilGrid&lt;2&gt;</tt></a>. Distances are comoving Mpc/$h$, $k$ is in $h$/Mpc and the geometry is flat. These are projection operators, not a ray tracer: there are no post-Born or reduced-shear corrections, and the caller supplies the background and the <em>total</em> matter field or power.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Kernels">Source bins and lensing kernels</h1>
</header>
<hr/>

<p>
Sources are planes with weights, or a normalized redshift or distance density (quadrature masses in the declared measure, so $n(z)$ carries its $dz$ weights). The lensing efficiency and the convergence kernel are
$$g(\chi) = \sum_{\chi_s>\chi} p_s\left(1-\frac{\chi}{\chi_s}\right),\qquad W_\kappa(\chi) = \frac{3\Omega_m}{2}\,\frac{\chi\,(1+z(\chi))\,g(\chi)}{(c/H_0)^2}.$$
</p>
<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/WeakLensing/WeakLensing.h&gt;
using namespace FML::WEAKLENSING;
auto sources = Sources::from_redshift_density(z_nodes, n_z, chi_of_z);
FlatGeometry geometry{Omega_m, 2997.92458, z_of_chi};
auto W = convergence_kernel(sources, geometry);</pre></div></div>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Born">Streaming Born convergence maps</h1>
</header>
<hr/>

<p>
A <tt>BornPlan</tt> holds the shell edges and the source bins; a <tt>BornAccumulator</tt> adds angular density-contrast maps shell by shell (for instance the onion shells of a <a href="nbodycode.php" style="display: inline">SimulationCode</a> lightcone), integrating $W_\kappa$ exactly over each shell and splitting at source planes. Only the output maps persist, so a shell can be released once added. Each MPI rank passes its own pixels in any common ordering; there are no collectives in the core.
</p>
<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">BornPlan plan(shell_edges, source_bins, geometry);
BornAccumulator maps(plan, local_pixel_count);
for (std::size_t j = 0; j &lt; plan.shells(); ++j)
    maps.add_shell(j, delta_shell.data(), delta_shell.size());
const auto &amp; kappa_bins = maps.maps();</pre></div></div>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Shear">Periodic flat-sky shear</h1>
</header>
<hr/>

<p>
<tt>shear_from_convergence</tt> (<tt>FlatSky.h</tt>, needs FFTW) gives the E-mode shear of a periodic convergence patch,
$\gamma_1(\vec\ell) = \frac{\ell_x^2-\ell_y^2}{\ell^2}\kappa(\vec\ell)$ and $\gamma_2(\vec\ell) = \frac{2\ell_x\ell_y}{\ell^2}\kappa(\vec\ell)$. The mean (a mass sheet) and the Nyquist lines are removed.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Limber">Angular spectra in the Limber approximation</h1>
</header>
<hr/>

<p>
<tt>limber_spectrum</tt> evaluates
$$C_\ell = \int d\chi\,\frac{W_a(\chi)W_b(\chi)}{\chi^2}\,P\!\left(\frac{\ell+1/2}{\chi},z(\chi)\right)$$
for any two windows: two convergence kernels with the total matter power, or a foreground galaxy window and a convergence kernel with the galaxy&ndash;matter cross power. Panels split at the supplied breakpoints and the Gauss order is chosen by the caller; querying the power outside its declared $k$ and $z$ range throws rather than extrapolating.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="GalaxyMatter">Projected galaxy&ndash;matter profiles</h1>
</header>
<hr/>

<p>
From an isotropic $\xi_{gm}(r)$ the module gives the projected correlation, the comoving excess surface density and the critical density for galaxy&ndash;galaxy lensing,
$$w_{gm}(R) = 2\int_0^{\Pi_{\rm max}}\xi_{gm}\!\left(\sqrt{R^2+\Pi^2}\right)d\Pi,\qquad \Delta\Sigma(R) = \bar\rho_m\left[\frac{2}{R^2}\int_0^R R'\,w_{gm}(R')\,dR' - w_{gm}(R)\right],$$
with $\gamma_t = \Delta\Sigma/\Sigma_{\rm crit}$ for a single lens plane.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="CosmicShear">Tomographic cosmic shear and COSEBIs</h1>
</header>
<hr/>

<p>
<tt>WeakLensing/CosmicShear.h</tt> adds tomographic GG, GI and II Limber spectra, nonlinear intrinsic alignments (NLA),
per-bin photo-z shifts and multiplicative shear calibration, flat-sky $\xi_\pm$ (also averaged over angular bins), and logarithmic COSEBIs.
The caller supplies total nonlinear matter power, including any baryonic feedback, and the growth factor; an optional scale-independent $\Sigma(z)$ multiplies each lensing kernel for modified gravity.
$$C_\ell^{ij} = \int\frac{d\chi}{\chi^2}\left[q_iq_j + (q_ip_j+p_iq_j)F + p_ip_jF^2\right]P\!\left(\tfrac{\ell+1/2}{\chi},z\right),\qquad F(z) = -A_{\rm IA}\frac{C_1\rho_{\rm crit}\Omega_m}{D(z)}\left(\frac{1+z}{1+z_{\rm pivot}}\right)^{\eta_{\rm IA}},$$
with $C_\ell^{ij}\to(1+m_i)(1+m_j)C_\ell^{ij}$ and $n_i(z)\to n_i(z-\Delta z_i)$. The correlation functions are $\xi_\pm(\theta) = \int\frac{\ell\,d\ell}{2\pi}C_\ell J_{0,4}(\ell\theta)$, and the COSEBIs $E_n = \int\frac{\ell\,d\ell}{2\pi}C_\ell W_n(\ell)$ use the logarithmic filters of Schneider, Eifler &amp; Krause, built in double precision from orthonormal polynomials.
</p>
<div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/WeakLensing/CosmicShear.h&gt;
using namespace FML::WEAKLENSING;
ShearModel model;
model.geometry = {Omega_m, 2997.92458, z_of_chi};
model.chi_of_z = chi_of_z;
model.power = {P_nl_of_k_z, k_min, k_max, 0, z_max};
model.growth = D_of_z;
ShearSystematics sys{delta_z, m, NLA{A_IA, eta_IA}};
auto cl = shear_spectra(nz_bins, model, sys, ells);
auto xi = shear_correlation_binned(cl, theta_edges);
LogCOSEBIs cosebis(0.5 * arcmin, 300 * arcmin, 5);
auto En = cosebis.E(cl);</pre></div></div>
<p>
The KiDS-1000 COSEBIs likelihood that uses this is part of the <a href="inference.php#Fitting" style="display: inline">cosmological parameter fits</a>.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="References">Validation, method references and scope</h1>
</header>
<hr/>

<p>
The tests compare the source efficiencies, shell integrals and Limber spectra with analytic and QUADPACK references, check the flat-sky shear for sign, aspect ratio, B modes, DC and Nyquist handling on slabs and pencils, and compare the cosmic-shear spectra with QUADPACK ($10^{-5}$) and <a href="https://github.com/LSSTDESC/CCL" style="display: inline">CCL</a> ($3\times10^{-4}$), $\xi_\pm$ with QUADPACK ($6\times10^{-8}$) and the COSEBI filters with 60-digit arithmetic ($10^{-14}$).
</p>
<p>
Method references: <a href="https://arxiv.org/abs/astro-ph/0406275v3" style="display: inline">Hirata &amp; Seljak (corrected alignment convention)</a>,
<a href="https://arxiv.org/abs/0705.0166" style="display: inline">Bridle &amp; King (NLA)</a>,
<a href="https://arxiv.org/abs/1002.2136" style="display: inline">Schneider, Eifler &amp; Krause (COSEBIs)</a>,
<a href="https://arxiv.org/abs/2007.15633" style="display: inline">Asgari et al. (KiDS-1000)</a>, and for the Born projections the <a href="https://doi.org/10.1093/mnras/stad2205" style="display: inline">MillenniumTNG lensing definitions</a>.
Conventions also follow the <a href="https://github.com/joezuntz/cosmosis-standard-library" style="display: inline">CosmoSIS standard library</a>; neither CCL nor CosmoSIS is ported.
Not included: full-sky or beyond-Limber corrections, post-Born terms, reduced shear, source clustering, masks, TATT alignments, a general $\Sigma(k,z)$, and 3$\times$2pt. The <a href="https://github.com/HAWinther/FML/blob/master/FML/WeakLensing/README.md" style="display: inline">module README</a> records units, finite integration ranges and test tolerances.
</p>
