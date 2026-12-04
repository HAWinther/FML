<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p class="page-toc">
<a href="index.php">Back to the main page</a><br>
<a href="documentation.php">Back to the documentation</a><br>
<a href="#Overview">1. Overview: Bayesian inference</a><br>
<a href="#Metropolis">2. Adaptive Metropolis&ndash;Hastings (FML::MCMC::Sampler)</a><br>
<a href="#Minimizer">3. Best fits, profile likelihoods and Hessians (FML::MCMC::Minimizer)</a><br>
<a href="#HMC">4. Hamiltonian Monte Carlo (FML::MCMC::run_hmc)</a><br>
<a href="#MCLMC">5. Microcanonical samplers: MCLMC and MAMS (FML::MCMC::run_mclmc)</a><br>
<a href="#Diagnostics">6. Convergence diagnostics</a><br>
<a href="#Fitting">7. Cosmological parameter fits (CosmologyFitting)</a><br>
<a href="#Emulator">8. The EuclidEmulator2</a><br>
<a href="#NeuralNetwork">9. Trainable neural-network emulators</a><br>
<a href="#CosmicShear">10. Tomographic cosmic shear and COSEBIs</a><br>
<a href="#References">11. Method references and scope</a><br>
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Overview">Overview: Bayesian inference</h1>
</header>
<hr/>

<p>
Given data $d$ and a model with parameters $\theta$, the posterior is $P(\theta|d)\propto\mathcal{L}(d|\theta)\pi(\theta)$. <tt>FML/MCMC</tt> (namespace FML::MCMC, nothing in it knows about cosmology) samples it with adaptive Metropolis&ndash;Hastings for a handful of expensive parameters, or with Hamiltonian Monte Carlo when the gradient is available and the number of parameters is large (up to millions, as in <a href="fieldlevel.php" style="display: inline">field-level inference</a>). It also finds best fits, profile likelihoods and Hessian covariances, and computes modern convergence diagnostics. <tt>FML/CosmologyFitting</tt> uses it with the <a href="cosmology.php" style="display: inline">Einstein&ndash;Boltzmann solver</a> as the theory to fit cosmological parameters to supernova, BAO and CMB data.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Metropolis">Adaptive Metropolis&ndash;Hastings</h1>
</header>
<hr/>

<p>
From the current point $\theta$ a proposal $\theta' = \theta + sL\vec z$ ($\vec z$ standard normal, $LL^T$ the proposal covariance, $s$ a scale) is accepted with probability $\min[1, P(\theta'|d)/P(\theta|d)]$. During the burn-in the covariance is adapted to the sample covariance of the chain (Haario et al. 2001) and the scale towards 25% acceptance; at the end of the burn-in the covariance pooled from all chains is frozen, so the sampling phase is an exact Markov chain. Several chains run in parallel (OpenMP threads and MPI processes) and the run stops when every chain has enough samples and the Gelman&ndash;Rubin statistic satisfies $R - 1 &lt; \epsilon$,
$$\hat R = \sqrt{\frac{\frac{n-1}{n}W + \frac{1}{n}B}{W}},$$
with $W$ the mean within-chain and $B/n$ the between-chain variance. Optional extra stopping criteria: the chains must agree on the tails (<tt>Rminus1_cl_stop</tt>, as Cobaya: the spread over the chains of the bounds of the central 95% interval in units of the posterior width), and the smallest bulk/tail effective sample size must reach <tt>min_ess</tt> (the stopping rule for a single chain). <tt>proposal = ProposalKind::RandomDirection</tt> gives the CosmoMC/Cobaya proposal (one direction of a cycling random basis, exponential/Gaussian length mixture), and <tt>hessian_covmat = true</tt> starts from the inverse Hessian at the best fit (as MontePython's inverse Fisher matrix). Fast/slow parameters (<a href="https://arxiv.org/abs/1304.4473" style="display: inline">Lewis 2013</a>; method reference <a href="https://github.com/cmbant/CosmoMC" style="display: inline">CosmoMC</a>): parameters that are cheap to vary (e.g. likelihood nuisance parameters, with the theory cached) are updated <tt>oversample_fast</tt> times per step along their conditional directions. The slow move draws only the slow Cholesky coordinates, moving fast parameters along their regression on the slow ones; its step scale depends on the slow dimension. Fast-only moves use the conditional covariance and a separately tuned scale. The full state of each chain is checkpointed, and a resumed run continues exactly as an uninterrupted one. Chains are written in GetDist format.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/MCMC/Sampler.h&gt;
using namespace FML::MCMC;
LikelihoodFunction like = [](const std::vector&lt;double&gt; &amp; x) {
  LikelihoodResult r;
  r.loglike = -0.5 * (x[0] * x[0] + (x[1] - 1.0) * (x[1] - 1.0) / 4.0);
  r.derived = {x[0] + x[1]};
  return r;
};
SampledParameter a{"a", "a"}, b{"b", "b"};
a.start = 0.0; a.min = -10; a.max = 10; a.proposal = 1.0;
b.start = 0.0; b.min = -10; b.max = 10; b.proposal = 2.0;
Posterior post({a, b}, {"a_plus_b"}, {"a+b"}, like);
SamplerOptions opt;
opt.output_root = "chains/toy";      // GetDist chains, .paramnames, .ranges, .covmat, .summary.txt
Sampler mc(post, opt);
mc.run();                            // mc.mean(), mc.stddev(), mc.covariance(), mc.best_fit(), mc.Rminus1()</pre>
  </div>
</div>

<p><b>Ensemble sampler.</b> <tt>MCMC/EnsembleSampler.h</tt> (<tt>run_ensemble</tt>) is the affine-invariant ensemble sampler of <a href="https://doi.org/10.2140/camcos.2010.5.65" style="display: inline">Goodman &amp; Weare (2010)</a> as in <a href="https://doi.org/10.1086/670067" style="display: inline">emcee</a>: walkers move using each other, so no proposal covariance is needed and correlated or badly scaled parameters cost nothing extra. Moves: stretch, walk, differential evolution, DE-snooker and a kernel-density proposal, in weighted mixtures. The run stops after 50 integrated autocorrelation times. In <tt>./mcmc</tt>: <tt>sampler = ensemble</tt>, e.g. with <tt>ensemble_moves = de:0.8,snooker:0.2</tt>.</p>

<p><b>Nested sampling.</b> <tt>MCMC/NestedSampler.h</tt> (<tt>run_nested</tt>) computes the Bayesian evidence $Z = \int L\,\pi\,d\theta$ for model comparison (<a href="https://doi.org/10.1214/06-BA127" style="display: inline">Skilling 2006</a>). Live points drawn from the prior are replaced one shell at a time by points of higher likelihood, found as in <a href="https://doi.org/10.1093/mnras/stv1911" style="display: inline">PolyChord</a> by slice sampling along directions whitened by the live points. Several points per iteration run in parallel over MPI processes and threads; the error of $\ln Z$ comes from simulating the volume shrinkage and matches the scatter over seeds. The weighted dead points are the posterior. In <tt>./mcmc</tt>: <tt>sampler = nested</tt>.</p>

<p><b>Importance reweighting.</b> <tt>MCMC/Importance.h</tt> gives the samples of an existing run new weights for a changed posterior instead of sampling again (as Cobaya's post-processing): each row gets $w\,P_{\rm new}/P_{\rm old}$, from a new posterior (<tt>importance_reweight</tt>) or an extra likelihood term (<tt>importance_add</tt>), with new derived parameters, one evaluation per distinct sample over MPI processes and threads. Kish's effective sample size before and after shows how much is left. <tt>MCMC/Chains.h</tt> reads and writes GetDist chains with weighted statistics. In <tt>./mcmc</tt>: <tt>importance_chains = chains/desi</tt>.</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Minimizer">Best fits, profile likelihoods and Hessians</h1>
</header>
<hr/>

<p>
The minimizer maximizes the posterior with an adaptive Nelder&ndash;Mead simplex (Gao &amp; Han 2012) in coordinates whitened by a covariance, so the first simplex has the size of the posterior in every direction; it needs no derivatives and tolerates the small numerical noise of a Boltzmann code. It restarts around the best point until a restart gains less than the tolerance, runs several starts in parallel (their spread shows whether the minimum is global), and supports fast/slow parameters. A profile likelihood fixes one parameter on a grid and minimizes over the rest,
$$-2\ln\mathcal{L}_{\rm prof}(\theta_i) = \min_{\theta_{j\ne i}}\left[-2\ln\mathcal{L}(\theta)\right],$$
which, unlike the marginalized posterior, is free of prior-volume effects. The Hessian of $-\ln P$ by central differences (with steps adapted to 1.5 conditional $\sigma$) gives a covariance, e.g. as the proposal of a following MCMC.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="HMC">Hamiltonian Monte Carlo</h1>
</header>
<hr/>

<p>
HMC (Duane et al. 1987, Neal 2011) introduces momenta $\vec p$ with a mass matrix $M$ and the Hamiltonian
$$H(\vec x,\vec p) = U(\vec x) + \frac{1}{2}\vec p^TM^{-1}\vec p,\qquad U = -\ln P(\vec x|d),$$
draws $\vec p\sim\mathcal{N}(0,M)$, integrates Hamilton's equations with the leapfrog scheme
$$\vec p_{1/2} = \vec p - \frac{\epsilon}{2}\nabla U(\vec x),\qquad \vec x' = \vec x + \epsilon M^{-1}\vec p_{1/2},\qquad \vec p' = \vec p_{1/2} - \frac{\epsilon}{2}\nabla U(\vec x'),$$
and accepts the end point with probability $\min[1,e^{H_0 - H_1}]$. Because the trajectories follow the posterior, the acceptance stays high in very many dimensions. <tt>HMC.h</tt> (header-only) splits the state into a large block whose mass is given as operators (e.g. a Fourier-diagonal filter for a field, nothing of it stored per step) and a set of parameters with a diagonal mass, adapted during warmup in Stan's windows. The step size is tuned by dual averaging (Hoffman &amp; Gelman 2014), the number of leapfrog steps is jittered, bounded parameters reflect at the bounds, and divergent trajectories are counted.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/MCMC/HMC.h&gt;
using namespace FML::MCMC;
HMCPotential U = [](const std::vector&lt;double&gt; &amp; x, std::vector&lt;double&gt; &amp; grad) {
  grad = {x[0], 4 * x[1]};
  return 0.5 * x[0] * x[0] + 2 * x[1] * x[1];
};
HMCOptions opt;                  // warmup, samples, n_leapfrog, target_acceptance, seed
opt.lower = {-10, 0};            // optional bounds (reflection)
opt.upper = {10, 5};
HMCResult r = run_hmc(U, {0.1, 0.1}, HMCMass{}, opt);
auto x0 = recorded_column(r, 0); // post-warmup samples of parameter 0</pre>
  </div>
</div>

<p>The generic HMC engine now exposes <tt>HMCState</tt> and <tt>HMCRunControl</tt> for bounded runs and exact continuation at trajectory boundaries, with a versioned state codec in <tt>HMCCheckpoint.h</tt>. Applications supply their target identity and storage policy. The <a href="fieldlevel.php#Outputs" style="display: inline">field-level wrapper</a> adds collective per-rank checkpoint files and restart validation; see the <a href="https://github.com/HAWinther/FML/blob/master/FML/MCMC/README.md#hmc-checkpoint-state" style="display: inline">HMC state contract</a>.</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="MCLMC">Microcanonical samplers: MCLMC and MAMS</h1>
</header>
<hr/>

<p>
<tt>MCLMC.h</tt> (header-only, same potential, recorder and MPI hooks as <tt>run_hmc</tt>) provides the microcanonical samplers of Robnik et al. Instead of drawing a momentum from a Gaussian, the velocity $\vec u$ has unit length and follows the isokinetic dynamics
$$\dot{\vec x} = \vec u,\qquad \dot{\vec u} = -\frac{1}{d-1}\left(I - \vec u\vec u^T\right)\nabla U,$$
integrated with the minimal-norm (McLachlan) scheme, two gradients per step, and a closed-form velocity update whose kinetic-energy change enters the energy error $\Delta E$ of a step. Two variants:
</p>
<ul>
<li><b>MCLMC</b> (Robnik, De Luca, Silverstein &amp; Seljak 2023, <a href="https://arxiv.org/abs/2212.08549" style="display: inline">arXiv:2212.08549</a>; Robnik &amp; Seljak 2024, <a href="https://arxiv.org/abs/2303.18221" style="display: inline">arXiv:2303.18221</a>): after every step the velocity is partially refreshed, $\vec u\to(\vec u + \nu\vec\xi)/|\cdot|$ with $\nu = \sqrt{(e^{2\epsilon/L}-1)/d}$, and there is no accept/reject. The step size is tuned so that the mean energy-error variance per dimension $\langle\Delta E^2\rangle/d$ equals a target; the stationary distribution is biased by an amount that shrinks with the step.</li>
<li><b>MAMS</b> (Robnik, Cohn-Gordon &amp; Seljak 2025, <a href="https://arxiv.org/abs/2503.01707" style="display: inline">arXiv:2503.01707</a>): every trajectory starts with a full velocity refresh, runs $n\approx L/\epsilon$ steps (jittered) and is accepted with probability $\min[1, e^{-\Delta E}]$, which makes it exact. The step size is tuned by dual averaging towards an acceptance of 0.9.</li>
</ul>
<p>
The trajectory (MAMS) or momentum-decoherence (MCLMC) length $L$ defaults to $\sqrt d$ and is set at the end of warmup to $\sqrt{\sum_i{\rm Var}\,z_i}$. Preconditioning is a fixed linear change of variables: an operator $M^{-1/2}$ on a large block (e.g. a Fourier-diagonal filter for a field) and a diagonal on the parameters. Bounded parameters reflect at the bounds.
</p>
<p>
<b>Caution with the unadjusted sampler.</b> The per-dimension energy error is an average, and it can hide a large error in a few slow directions. In a 262 144-dimensional field-level problem, MCLMC tuned to $\langle\Delta E^2\rangle/d = 10^{-5}$ (and $10^{-6}$) biased the amplitude parameter by about 30%, while MAMS and MCLMC with a four times smaller fixed step agreed with a Gibbs sampler. Prefer MAMS unless an unadjusted result has been checked.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/MCMC/MCLMC.h&gt;
using namespace FML::MCMC;
MCLMCOptions opt;
opt.adjustment = MCLMCAdjustment::Metropolis; // MAMS; Unadjusted = MCLMC
opt.warmup = 300;                             // trajectories (MAMS) or steps (MCLMC)
opt.samples = 2000;
opt.lower = {-10, 0};                         // optional bounds (reflection)
opt.upper = {10, 5};
MCLMCResult r = run_mclmc(U, {0.1, 0.1}, MCLMCPreconditioner{}, opt); // U as for run_hmc</pre>
  </div>
</div>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Diagnostics">Convergence diagnostics</h1>
</header>
<hr/>

<p>
<tt>Diagnostics.h</tt> implements the rank-normalized split-$\hat R$ (and its folded version) and the bulk and tail effective sample sizes of Vehtari et al. (2021), as in Stan and ArviZ: the draws are replaced by normal scores of their ranks, each chain is split in two, and the ESS uses multi-chain autocovariances (by FFT) truncated with Geyer's initial positive and monotone sequence,
$$S_{\rm eff} = \frac{NM}{\hat\tau},\qquad \hat\tau = -1 + 2\sum_{t'=0}^{K}\hat P_{t'},\qquad \hat P_{t'} = \hat\rho_{2t'} + \hat\rho_{2t'+1}.$$
The tail ESS uses the indicators of the 5% and 95% quantiles. Degenerate input (too few chains or draws, a frozen chain, non-finite values) is reported with an explicit status instead of a misleading number. The numbers are checked against fixtures generated with ArviZ.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/MCMC/Diagnostics.h&gt;
const auto d = FML::MCMC::diagnose_chains(chains);          // chains[chain][draw]
if (d.valid()) std::cout &lt;&lt; d.rhat &lt;&lt; " " &lt;&lt; d.ess_bulk &lt;&lt; " " &lt;&lt; d.ess_tail &lt;&lt; "\n";
const auto hmc = FML::MCMC::diagnose_hmc_chains(runs, 0);    // several HMCResult runs, column 0</pre>
  </div>
</div>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Fitting">Cosmological parameter fits</h1>
</header>
<hr/>

<p>
<tt>./mcmc</tt> in <tt>FML/CosmologyFitting</tt> samples (or minimizes, profiles, or computes the Hessian of) the posterior of any parameter of the Einstein&ndash;Boltzmann solver, including the parameters of the models beyond $\Lambda$CDM, from a parameter file in the same format as <tt>./cmb</tt>. The theory is computed only as far as the likelihoods need (supernovae need only the background, BAO also the recombination history). Available likelihoods:
</p>
<ul>
<li>Supernovae: Pantheon+, DES-SN5YR, DES-Dovekie (DES-SN5YR recalibrated) and Union3 (absolute magnitude marginalized analytically), and binned JLA.</li>
<li>BAO and RSD: DESI DR1 and DR2 with their full covariance; BOSS DR12 (BAO and full shape) and eBOSS DR16 LRG and quasars; BBN prior on $\omega_b$.</li>
<li>Galaxy clustering: DESI DR1 ShapeFit, and the DESI DR1 full-shape power spectra as DESI's own likelihood (velocileptors' REPT, the physical bias basis, analytic marginalization of the counterterms and stochastic terms; equal to DESI's code path to $10^{-7}$ in $\ln L$).</li>
<li>Weak lensing: KiDS-1000 cosmic shear (COSEBIs).</li>
<li>CMB: Planck 2018 distance priors, Planck 2018 plik_lite TT/TE/EE (+ low-$\ell$ TT), Planck 2018 low-$\ell$ TT (Commander) and EE (SimAll), the high-$\ell$ Planck PR4 CamSpec (NPIPE) TTTEEE likelihood, Planck 2018 lensing (also CMB-marginalized), ACT DR6 (+ Planck PR4) lensing, and an exact Gaussian mock CMB likelihood for forecasts. The ported likelihoods equal the reference codes (Cobaya, act_dr6_lenslike) to $10^{-8}$-$10^{-14}$.</li>
</ul>
<p>
The fits of the <a href="https://arxiv.org/abs/2611.17422" style="display: inline">Fading Dark Sector</a> paper (CamSpec PR4 + low-$\ell$ + ACT DR6 lensing + DESI DR2 BAO + DES-Dovekie, with or without the DESI DR1 full shape) are ready as parameter files. A check with exact-time two-fluid loop kernels (CDM with the fifth force and drag, baryons without) shows that the EdS kernels used by the full-shape likelihood change $\chi^2$ by only 0.001 after refitting the nuisance parameters, and the nonlinear spectra can use <tt>nonlinear = react</tt>, which now supports the coupled dark matter (<a href="halomodel.php#Reaction" style="display: inline">halo model</a>).
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
cd FML/CosmologyFitting
make
python3 python/fetch_sn_data.py               # Pantheon+, DES-SN5YR and DES-Dovekie data (once)
python3 python/fetch_planck_data.py           # CamSpec PR4 and the Planck 2018 low-ell data (once)
./mcmc params/mcmc_lcdm.ini                     # flat LCDM: DESI DR2 + Planck distance priors + Pantheon+
./mcmc params/mcmc_w0wa.ini                     # w0-wa dark energy
./mcmc params/mcmc_w0wa.ini sampler=minimize minimize_profile=w0,-1.05,-0.65,9 minimize_hessian=true
./mcmc params/mcmc_planck_lite_lcdm.ini         # Planck 2018 plik_lite (use precision = fast)
./mcmc params/mcmc_lcdm_desi_fs_bbn.ini         # DESI DR1 full shape + BBN
./mcmc params/mcmc_fds_cmb_desi_dovekie.ini     # the Fading Dark Sector: CMB + DESI DR2 BAO + DES-Dovekie
python3 python/plot_chains.py chains/lcdm_desi_planckdp_pantheonplus

# params/mcmc_w0wa.ini: any ./cmb parameter fixes a value; sample_* = start, min, max, step
likelihoods = desi_dr2, planck_dp, pantheonplus
model = w0wa
m_nu = 0.06
sample_H0        = 68.0,  50.0, 90.0, 0.5
sample_omega_b   = 0.0224, 0.018, 0.027, 0.0002
sample_omega_cdm = 0.119, 0.09, 0.15, 0.001
sample_w0        = -0.9, -2.0, 0.0, 0.05
sample_wa        = -0.3, -3.0, 2.0, 0.2
mcmc_chains = 4</pre>
  </div>
</div>
<p>
Results: DESI DR2 + BBN gives $\Omega_m = 0.2975\pm 0.0085$ and $H_0 = 68.53\pm 0.60$ as in the DESI DR2 analysis; DESI DR2 + Planck distance priors + Pantheon+ gives $w_0 = -0.848\pm 0.054$, $w_a = -0.55\pm 0.22$ with $\Delta\chi^2 = -7.6$ relative to $\Lambda$CDM (close to the DESI DR2 result with the full CMB likelihoods). The plik_lite likelihood reproduces planck-lite-py to $10^{-13}$ in $\ln\mathcal{L}$ and the lensing likelihood Cobaya to $10^{-14}$; the Planck plik_lite + lensing best fit agrees with Planck 2018 ($\omega_b = 0.022397$, $\omega_c = 0.11982$, $n_s = 0.9670$, $H_0 = 67.49$, $\sigma_8 = 0.8129$).
</p>
<p style="text-align: center">
<img src="images/fitting_w0wa.png" alt="w0-wa constraints" style="max-width: 450px; width: 100%;"><br/>
<i>$w_0$&ndash;$w_a$ dark energy from DESI DR2 BAO, Planck distance priors and Pantheon+ supernovae.</i>
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Emulator">The EuclidEmulator2</h1>
</header>
<hr/>

<p>
<tt>FML/Emulator</tt> contains the minimal code to evaluate the EuclidEmulator2 (Knabenhans et al. 2021, GPL), which predicts the non-linear boost $B(k,z) = P_{\rm NL}/P_{\rm L}$ for $w_0w_a$CDM cosmologies with massive neutrinos to about 1% for $k\le 10\,h$/Mpc from a principal-component and polynomial-chaos expansion trained on N-body simulations.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="NeuralNetwork">Trainable neural-network emulators</h1>
</header>
<hr/>

<p>
<tt>Emulator/NeuralNetwork</tt> provides a native header-only multilayer perceptron for training and evaluation, with optional OpenMP batch evaluation. It supports several activations, MSE/L1/Huber losses, standardized inputs and outputs, Adam with L2 weight decay, gradient clipping, validation-loss scheduling, early stopping and stochastic weight averaging. The model exposes input Jacobians and saves to a portable text format. Accuracy depends on the training domain and held-out data.
</p><div style="text-align: center"><div style="max-width:800px;display:inline-block;text-align:left;width:100%"><pre class="prettyprint">#include &lt;FML/Emulator/NeuralNetwork/NeuralNetwork.h&gt;
using namespace FML::EMULATOR::NEURALNETWORK;
TrainingOptions opt;
opt.hidden_layers = {64, 64};
opt.activation = Activation::gelu;
TrainingHistory history;
auto net = train(X_train, Y_train, X_val, Y_val, opt, &amp;history);
auto prediction = net(x);
auto jacobian = net.jacobian(x);
net.save(&quot;emulator.txt&quot;);
auto restored = NeuralNetwork::load(&quot;emulator.txt&quot;);</pre></div></div>
<p>Networks trained with Sesame's PyTorch Lightning emulator can be exported with <tt>export_lightning_emulator.py</tt> and loaded in C++; export needs PyTorch, evaluation does not. See <a href="https://github.com/HAWinther/FML/blob/master/FML/Emulator/NeuralNetwork/README.md" style="display: inline">the training and export guide</a>. The <a href="random.php#LatinHypercube" style="display: inline">Latin hypercube sampler</a> supplies training designs. This trainable module is separate from the fixed EuclidEmulator2 cosmology emulator.</p>

<header class="entry-header text-center"><h1 class="entry-title" id="CosmicShear">Tomographic cosmic shear and COSEBIs</h1></header>
<p><tt>WeakLensing/CosmicShear.h</tt> adds tomographic GG, GI and II Limber spectra, nonlinear intrinsic alignments,
per-bin photo-z shifts and multiplicative shear calibration, flat-sky xi_+/xi_- (including angular bins), and logarithmic COSEBIs.
The caller supplies total nonlinear matter power and growth; an optional scale-independent Sigma(z) multiplies each lensing kernel.
The basic streaming Born maps keep their existing GR density kernel. This API does not add general Sigma(k,z), TATT or beyond-Limber corrections.</p>
<p>Method references: <a href="https://arxiv.org/abs/astro-ph/0406275v3">Hirata &amp; Seljak (corrected alignment convention)</a>,
<a href="https://arxiv.org/abs/0705.0166">Bridle &amp; King (NLA)</a>,
<a href="https://arxiv.org/abs/1002.2136">Schneider, Eifler &amp; Krause (COSEBIs)</a>, and
<a href="https://arxiv.org/abs/2007.15633">Asgari et al. (KiDS-1000)</a>.
Independent numerical comparisons use <a href="https://github.com/LSSTDESC/CCL">CCL</a> and QUADPACK;
conventions also follow <a href="https://github.com/joezuntz/cosmosis-standard-library">CosmoSIS</a>.
The <a href="https://github.com/HAWinther/FML/blob/master/FML/WeakLensing/README.md">module documentation</a>
records API examples, units, finite integration ranges and test tolerances. KiDS likelihood data and theory integration belong to CosmologyFitting.</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="References">Method references and scope</h1>
</header>
<hr/>

<p>
The native neural-network emulator (<tt>Emulator/NeuralNetwork</tt>) follows the <a href="https://github.com/renmau/Sesame_pipeline/blob/main/Pipeline/neural_network_emulator/Emulator.py" style="display: inline">Sesame pipeline training recipe</a>, using <a href="https://arxiv.org/abs/1412.6980" style="display: inline">Kingma &amp; Ba, Adam</a>, <a href="https://arxiv.org/abs/1803.05407" style="display: inline">Izmailov et al., stochastic weight averaging</a>, and <a href="https://proceedings.mlr.press/v9/glorot10a.html" style="display: inline">Glorot &amp; Bengio (2010) initialization</a>. The C++ implementation is independent; PyTorch supplies comparison fixtures and exportable checkpoints. Input/output standardization and initialization differ from Sesame defaults, as documented in the <a href="https://github.com/HAWinther/FML/blob/master/FML/Emulator/NeuralNetwork/README.md" style="display: inline">module README</a>.
</p>
