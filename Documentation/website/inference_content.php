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
<a href="#GaussNewton">4. Gauss&ndash;Newton best fits (FML::MCMC::GaussNewton)</a><br>
<a href="#HMC">5. Hamiltonian Monte Carlo (FML::MCMC::run_hmc)</a><br>
<a href="#MCLMC">6. Microcanonical samplers: MCLMC and MAMS (FML::MCMC::run_mclmc)</a><br>
<a href="#Ensemble">7. Affine-invariant ensemble sampler, as emcee (FML::MCMC::run_ensemble)</a><br>
<a href="#Nested">8. Nested sampling and the Bayesian evidence (FML::MCMC::run_nested)</a><br>
<a href="#Importance">9. Importance reweighting and chain files (FML::MCMC::importance_reweight)</a><br>
<a href="#Which">10. Which sampler to use</a><br>
<a href="#Diagnostics">11. Convergence diagnostics</a><br>
<a href="#Fitting">12. Cosmological parameter fits (CosmologyFitting)</a><br>
<a href="#References">13. Method references and scope</a><br>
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
with $W$ the mean within-chain and $B/n$ the between-chain variance. Fast/slow parameters (<a href="https://arxiv.org/abs/1304.4473" style="display: inline">Lewis 2013</a>; method reference <a href="https://github.com/cmbant/CosmoMC" style="display: inline">CosmoMC</a>): parameters that are cheap to vary (e.g. likelihood nuisance parameters, with the theory cached) are updated <tt>oversample_fast</tt> times per step along their conditional directions. The slow move draws only the slow Cholesky coordinates, moving fast parameters along their regression on the slow ones; its step scale depends on the slow dimension. Fast-only moves use the conditional covariance and a separately tuned scale. The full state of each chain is checkpointed, and a resumed run continues exactly as an uninterrupted one. Chains are written in GetDist format; the parameter names are written when the run starts, so an interrupted run can be read too.
</p>
<p>
Options, all off by default:
</p>
<ul>
<li><b>Convergence of the tails</b> (<tt>Rminus1_cl_stop</tt>, <tt>Rminus1_cl_level</tt>, as in Cobaya): the chains must also agree on the bounds of the central 95% interval, to a fraction of the posterior width. $R-1$ on the means is often reached long before: on a test posterior $R - 1 &lt; 0.05$ after 500 samples per chain, the tails after 19&nbsp;000.</li>
<li><b>Effective sample size</b> (<tt>min_ess</tt>): the smallest bulk/tail ESS of the sampled parameters (see <a href="#Diagnostics" style="display: inline">diagnostics</a>) must reach a target. With a single chain this is the stopping rule.</li>
<li><b>Random-direction proposal</b> (<tt>proposal = ProposalKind::RandomDirection</tt>): the CosmoMC/Cobaya proposal, one direction of a cycling random basis per step with an exponential/Gaussian mixture for the length. With our adapted scale it was not more efficient than the Gaussian in tests, so the Gaussian stays the default.</li>
<li><b>Initial proposal from the Hessian</b> (<tt>hessian_covmat = true</tt>, as MontePython's inverse Fisher matrix): the sampler first finds the best fit and starts from the inverse Hessian there.</li>
<li><b>Speed blocks</b> (<tt>speed_block</tt>): any number of speeds, each block with its own oversampling and step size. <tt>measure_speeds = true</tt> times evaluations that change one block only and updates block $b$ $(t_0/t_b)^{0.4}$ times per step, as Cobaya (Planck plik_lite with A_planck: 50 fast updates per step).</li>
<li><b>Dragging</b> (<tt>drag = true</tt>, <a href="https://arxiv.org/abs/math/0502099" style="display: inline">Neal 2005</a>, as CosmoMC/Cobaya): the fast parameters are dragged along each slow proposal through a sequence of interpolated posteriors. It pays when the fast parameters depend nonlinearly on the slow ones (2.6 times the effective samples per slow evaluation in a test); for a linear dependence the regression of the fast on the slow parameters already does the job.</li>
<li><b>Monitoring</b>: a <tt>.progress</tt> file with one line per round, a <tt>callback</tt> after every round that can stop the run, and a test for stuck chains (<tt>max_tries</tt>); an error in one chain stops every MPI process cleanly.</li>
<li><b>Covmats matched by name</b>, also under CosmoMC, Cobaya and Planck names (<tt>omegabh2</tt>, <tt>omch2</tt>, <tt>theta</tt>, <tt>tau</tt>, <tt>ns</tt>, ...), with a report of what matched and checks of the matrix.</li>
</ul>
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
opt.Rminus1_cl_stop = 0.2;           // optional: tails must agree (Cobaya)
opt.min_ess = 1000;                  // optional: >= 1000 effective samples
opt.hessian_covmat = true;           // optional: covmat from the Hessian
Sampler mc(post, opt);
mc.run();                            // mc.mean(), mc.stddev(), mc.covariance(), mc.best_fit(), mc.Rminus1()</pre>
  </div>
</div>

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
  <h1 class="entry-title" id="GaussNewton">Gauss&ndash;Newton best fits</h1>
</header>
<hr/>

<p>
Most cosmological likelihoods are Gaussian in a model vector with a fixed covariance $C = LL^T$. Each of these returns its whitened residuals $ec r = L^{-1}(ec d - ec m)$, so that $-2\ln\mathcal{L} = |ec r|^2 + s$, where $s$ collects the likelihoods that are not of this form (the Planck low-$\ell$ ones). <tt>FML::MCMC::GaussNewton</tt> then finds the best fit with a damped Gauss&ndash;Newton (Levenberg&ndash;Marquardt) iteration: the Jacobian $J = \partialec r/\partial	heta$ and the gradient and diagonal curvature of $s$ by finite differences, and the step
$$\left(A + \lambda D
ight)\Delta	heta = -ec g,\qquad A = J^TJ + 	frac{1}{2}H_s,\qquad ec g = J^Tec r + 	frac{1}{2}
abla s,$$
with $\lambda = 0$ until a step fails to lower $-2\ln P$. The fast (nuisance) parameters are differenced on the cached theory, the slow points of an iteration are spread over the MPI processes (with $2n_{
m slow}+1$ processes an iteration costs about two theory evaluations of wall time), parameters at a prior bound are held there as an active set, and $A^{-1}$ at the best fit is the covariance at no extra cost. From a reasonable start it converges in 2&ndash;5 iterations: a $\Lambda$CDM fit to plik_lite in 26 theory evaluations instead of Nelder&ndash;Mead's 117, and CamSpec PR4 + low $\ell$ + DESI DR2 + DES-Dovekie (15 parameters) in 65, where Nelder&ndash;Mead had not converged after 25 minutes. In <tt>./mcmc</tt>: <tt>sampler = gauss_newton</tt> (<tt>gn_tol</tt>, <tt>gn_fd_step</tt>, <tt>gn_differences</tt>, <tt>gn_max_iterations</tt>). It is a local method: Nelder&ndash;Mead remains the robust choice far from the peak or where the posterior is far from Gaussian in the parameters.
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
  <h1 class="entry-title" id="Ensemble">Affine-invariant ensemble sampler</h1>
</header>
<hr/>

<p>
<tt>EnsembleSampler.h</tt> (<tt>run_ensemble</tt>) is the ensemble sampler of <a href="https://doi.org/10.2140/camcos.2010.5.65" style="display: inline">Goodman &amp; Weare (2010)</a> as implemented in <a href="https://doi.org/10.1086/670067" style="display: inline">emcee</a>. A set of walkers explores the posterior, each moved using the positions of the others, so there is no proposal covariance to tune, and linear rescalings or correlations of the parameters do not change the efficiency (on a test posterior with widths from $10^{-3}$ to $10^3$ and correlation 0.95 no covmat is needed). The stretch move, for example, proposes
$$\theta' = \theta_c + z\,(\theta - \theta_c),\qquad g(z)\propto z^{-1/2}\ {\rm on}\ [1/a, a],$$
with $\theta_c$ another walker, and accepts with probability $\min[1, z^{d-1}P(\theta')/P(\theta)]$. Every step the walkers are split at random into two halves that are updated from each other, in parallel over MPI processes and threads. The moves are those of emcee, in any weighted mixture:
</p>
<ul>
<li><b>Stretch</b> (default, $a = 2$) and <b>Walk</b> (a Gaussian step with the covariance of a few other walkers; <tt>walk_subset = 3</tt> works better than emcee's default of all of them);</li>
<li><b>DE</b>, differential evolution, $\theta' = \theta + \gamma(\theta_1 - \theta_2)$ with $\gamma = 2.38/\sqrt{2d}$ (<a href="https://doi.org/10.1007/s11222-006-8769-1" style="display: inline">ter Braak 2006</a>), and <b>DESnooker</b> (<a href="https://doi.org/10.1007/s11222-008-9104-9" style="display: inline">ter Braak &amp; Vrugt 2008</a>);</li>
<li><b>KDE</b>, an independent proposal from a Gaussian kernel density estimate of the other walkers.</li>
</ul>
<p>
The run stops as recommended for emcee: when it is longer than 50 integrated autocorrelation times $\tau$ (the autocorrelation function averaged over walkers, with Sokal's window) and $\tau$ has settled to 1%; $3\tau$ steps are discarded as burn-in. The random numbers depend only on the seed, the step and the walker, so a run gives the same result for any number of MPI processes and threads and can resume exactly. Every move is checked on a skewed target, where a wrong acceptance factor would show as a bias.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/MCMC/EnsembleSampler.h&gt;
EnsembleOptions eo;                    // walkers = max(4 d, 16)
eo.moves = {{EnsembleMove::DE, 0.8}, {EnsembleMove::DESnooker, 0.2}};
eo.output_root = "chains/toy_ens";     // one GetDist chain, all walkers
EnsembleResult r = run_ensemble(post, eo);   // post as for Sampler
// r.posterior, r.tau, r.mean_acceptance(), r.effective_samples()</pre>
  </div>
</div>
<p>
On DESI DR2 BAO + BBN ($\Lambda$CDM, 16 walkers) the stretch move has $\tau = 47$ and needed 216k evaluations, the DE + snooker mixture $\tau = 12$ and 80k evaluations; both give $H_0 = 68.58\pm0.60$, as the Metropolis&ndash;Hastings sampler. The ensemble sampler has no fast/slow split, so for CMB likelihoods with many nuisance parameters the Metropolis&ndash;Hastings sampler is cheaper.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Nested">Nested sampling and the Bayesian evidence</h1>
</header>
<hr/>

<p>
<tt>NestedSampler.h</tt> (<tt>run_nested</tt>) computes the Bayesian evidence
$$Z = \int L(\theta)\,\pi(\theta)\,d\theta,$$
the normalization of the posterior, which compares models: the ratio of evidences (the Bayes factor) weighs how well each model fits against how much prior volume it spends. Nested sampling (<a href="https://doi.org/10.1214/06-BA127" style="display: inline">Skilling 2006</a>) draws $n$ live points from the prior and repeatedly replaces the one with the lowest likelihood $L_i$ by a new prior point with a higher likelihood. The prior volume $X$ inside the likelihood contour then shrinks on average by $e^{-1/n}$ per step, and
$$Z \approx \sum_i L_i\,(X_{i-1} - X_i),\qquad X_i \approx e^{-i/n}.$$
New points are found as in <a href="https://doi.org/10.1093/mnras/stv1911" style="display: inline">PolyChord</a>, by slice sampling in the unit hypercube of the prior along directions whitened by the covariance of the live points. Several points are replaced per iteration, so that MPI processes and threads work in parallel; the varying number of live points is in the volume bookkeeping. The error of $\ln Z$ comes from simulating the random shrinkage factors; over 200 seeds it equals the actual scatter ($\chi^2/n = 1.00$). The removed points, weighted by $L_i(X_{i-1} - X_i)/Z$, are the posterior. The priors are the flat ranges and the Gaussian priors of the <tt>Posterior</tt>, normalized.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/MCMC/NestedSampler.h&gt;
NestedOptions no;                      // n_live = 25 d, num_repeats = 5 d
no.output_root = "chains/toy_ns";      // posterior chain, .evidence.txt
// no.method = "ellipsoid";            // MultiNest-like bounds instead of slice sampling
NestedResult r = run_nested(post, no); // also r.information, r.posterior
std::cout &lt;&lt; r.logZ &lt;&lt; " +- " &lt;&lt; r.logZ_err &lt;&lt; "\n";</pre>
  </div>
</div>
<p>
On DESI DR2 BAO + BBN: $\ln Z = -13.63\pm0.30$ for $\Lambda$CDM (2.8 minutes on 2 cores) and $-14.61\pm0.27$ for $w_0w_a$CDM with $w_0\in[-2,0]$, $w_a\in[-3,2]$, so $\ln B = -0.98\pm0.40$: the better fit ($\Delta\chi^2\approx-2.9$) does not pay for the larger prior volume. The evidence depends on the prior ranges, so compare models with priors you mean. The live points are clustered as in PolyChord: separated modes become separate clusters with their own volumes and whitening, new points go to each cluster in proportion to its volume, and every mode gets its own (local) evidence. For two modes holding 0.3 and 0.7 of the mass the split happens in every run, the local evidences are unbiased, and the error of $\ln Z$ stays calibrated (without clustering it was 26% too small in 2D).
</p>
<p>
With <tt>method = "ellipsoid"</tt> new points are drawn instead as in <a href="https://arxiv.org/abs/0809.3437" style="display: inline">MultiNest</a> (<a href="https://arxiv.org/abs/0704.3704" style="display: inline">Feroz &amp; Hobson 2008</a>; method only): uniformly from a union of ellipsoids around each cluster's live points in the unit hypercube, split recursively by 2-means, never smaller than their expected volume and enlarged by a factor (<tt>enlargement</tt>, 1.5), rejecting points below the threshold. The bounds are rebuilt every <tt>update_every</tt> dead points and kept in the checkpoint, so clustering, local evidences, MPI and exact resume work as with slice sampling, and <tt>evidence_tolerance</tt> stops as MultiNest, when $\ln(Z + \sum_c X_c L_{\max,c}) - \ln Z$ falls below it. Ellipsoids are far cheaper in a few to about 15 dimensions with roughly Gaussian posteriors: an 11-dimensional correlated Gaussian, as in a BACCO $P(k)$ fit, needs 100 times fewer likelihood evaluations, and the DESI BAO + BBN $\Lambda$CDM evidence above takes 5 seconds instead of 2.8 minutes ($\ln Z = -13.47\pm0.29$). Slice sampling remains the default because it scales better with dimension and handles curved degeneracies. In <tt>./mcmc</tt>: <tt>nested_method</tt>, <tt>nested_evidence_tolerance</tt>, <tt>nested_enlargement</tt>; the settings of the Beyond-2pt BACCO fit are <tt>ellipsoid</tt>, 1200 live points and tolerance 0.08.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Importance">Importance reweighting and chain files</h1>
</header>
<hr/>

<p>
<tt>Importance.h</tt> gives the samples of an existing run new weights for a changed posterior instead of sampling again, as Cobaya's post-processing or MontePython's importance sampling: a sample with weight $w$ gets
$$w' = w\,\frac{P_{\rm new}(\theta)}{P_{\rm old}(\theta)},$$
from a new posterior (<tt>importance_reweight</tt>, for adding or replacing likelihoods or changing priors) or an extra likelihood term (<tt>importance_add</tt>, also for chains of other codes), with new derived parameters. It costs one evaluation per distinct sample, spread over MPI processes and threads. It only works while the new posterior lies within the old one: Kish's effective sample size $(\sum w)^2/\sum w^2$ before and after shows how many samples are left, and the report warns below 10%. <tt>Chains.h</tt> reads and writes GetDist chains (with GetDist's burn-in removal and thinning) and gives weighted means, covariances and quantiles.
</p>
<div style="text-align: center">
  <div style="width:700px;display: inline-block;text-align: left">
    <pre class="prettyprint">
#include &lt;FML/MCMC/Chains.h&gt;
#include &lt;FML/MCMC/Importance.h&gt;
auto chains = read_chains("chains/desi");  // GetDist: _*.txt, .paramnames
// x = the columns named in importance_add, here omega_b
LikelihoodFunction bbn = [](const std::vector&lt;double&gt; &amp; x) {
  LikelihoodResult r;
  r.loglike = -0.5 * std::pow((x[0] - 0.02218) / 0.00055, 2);
  return r;
};
auto res = importance_add(chains, {"omega_b"}, bbn);
// or: importance_reweight(chains, new_posterior)
std::cout &lt;&lt; importance_report(res);       // effective samples left
write_chains("chains/desi_bbn", res.chains);</pre>
  </div>
</div>
<p>
Adding BBN to DESI DR2 BAO chains this way took 1.6 minutes instead of 16 for a new run, left 24% of the effective samples, and gives $H_0 = 68.56\pm0.60$ against $68.58\pm0.60$ from sampling the combination directly.
</p>

<header class="entry-header text-center">
  <h1 class="entry-title" id="Which">Which sampler to use</h1>
</header>
<hr/>

<table style="margin: auto; border-collapse: collapse;">
<tr><th style="text-align:left; padding: 4px 12px;">Method</th><th style="text-align:left; padding: 4px 12px;">Use for</th><th style="text-align:left; padding: 4px 12px;">In <tt>./mcmc</tt></th></tr>
<tr><td style="padding: 4px 12px;"><tt>Sampler</tt></td><td style="padding: 4px 12px;">the default; expensive likelihoods with fast nuisance parameters, a covmat at hand</td><td style="padding: 4px 12px;"><tt>sampler = mcmc</tt></td></tr>
<tr><td style="padding: 4px 12px;"><tt>run_ensemble</tt></td><td style="padding: 4px 12px;">cheap likelihoods, correlated or badly scaled parameters, no covmat</td><td style="padding: 4px 12px;"><tt>sampler = ensemble</tt></td></tr>
<tr><td style="padding: 4px 12px;"><tt>run_nested</tt></td><td style="padding: 4px 12px;">the evidence for model comparison; multimodal posteriors (slice sampling, or ellipsoids in a few dimensions)</td><td style="padding: 4px 12px;"><tt>sampler = nested</tt></td></tr>
<tr><td style="padding: 4px 12px;">importance reweighting</td><td style="padding: 4px 12px;">adding or changing a likelihood or prior without sampling again</td><td style="padding: 4px 12px;"><tt>importance_chains</tt></td></tr>
<tr><td style="padding: 4px 12px;"><tt>run_hmc</tt>, <tt>run_mclmc</tt></td><td style="padding: 4px 12px;">many parameters with gradients (field-level inference)</td><td style="padding: 4px 12px;">&mdash;</td></tr>
<tr><td style="padding: 4px 12px;"><tt>Minimizer</tt></td><td style="padding: 4px 12px;">best fits, profile likelihoods, Hessian covariances</td><td style="padding: 4px 12px;"><tt>sampler = minimize</tt>, <tt>hessian</tt></td></tr>
<tr><td style="padding: 4px 12px;"><tt>GaussNewton</tt></td><td style="padding: 4px 12px;">fast best fits (and a covariance) for Gaussian likelihoods from a good start</td><td style="padding: 4px 12px;"><tt>sampler = gauss_newton</tt></td></tr>
<tr><td style="padding: 4px 12px;">evaluation</td><td style="padding: 4px 12px;">one point: the &chi;<sup>2</sup> and time of each likelihood, the speeds of the parameters</td><td style="padding: 4px 12px;"><tt>sampler = evaluate</tt></td></tr>
</table>
<p>
All of them write GetDist chains, run in parallel over MPI processes and OpenMP threads, and can resume from checkpoints. Further planned capabilities (general priors, parallel tempering, NUTS, fast/slow parameters and dynamic nested sampling, more minimizers, ...) are listed in <a href="https://github.com/HAWinther/FML/blob/master/FML/MCMC/Plan.md" style="display: inline">MCMC/Plan.md</a>.
</p>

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
<tt>./mcmc</tt> in <tt>FML/CosmologyFitting</tt> samples (with any of the samplers above: <tt>sampler = mcmc</tt>, <tt>ensemble</tt> or <tt>nested</tt>; or minimizes, profiles, computes the Hessian of, or importance-reweights chains with) the posterior of any parameter of the Einstein&ndash;Boltzmann solver, including the parameters of the models beyond $\Lambda$CDM, from a parameter file in the same format as <tt>./cmb</tt>. The theory is computed only as far as the likelihoods need (supernovae need only the background, BAO also the recombination history). Available likelihoods:
</p>
<ul>
<li>Supernovae: Pantheon+, DES-SN5YR, DES-Dovekie (DES-SN5YR recalibrated) and Union3 (absolute magnitude marginalized analytically), and binned JLA.</li>
<li>BAO and RSD: DESI DR1 and DR2 with their full covariance; BOSS DR12 (BAO and full shape) and eBOSS DR16 LRG and quasars; BBN prior on $\omega_b$.</li>
<li>Galaxy clustering: DESI DR1 ShapeFit, and the DESI DR1 full-shape power spectra as DESI's own likelihood (velocileptors' <a href="perturbationtheory.php#REPT" style="display: inline">REPT</a>, the physical bias basis, analytic marginalization of the counterterms and stochastic terms; equal to DESI's code path to $10^{-7}$ in $\ln L$).</li>
<li>Weak lensing: KiDS-1000 cosmic shear (COSEBIs), with the theory from the <a href="weaklensing.php#CosmicShear" style="display: inline">weak-lensing module</a>.</li>
<li>CMB: Planck 2018 distance priors, DESI DR2's compressed CMB ($\theta_*$, $\omega_b$, $\omega_{bc}$ from Planck PR4 CamSpec; <tt>desi_cmb</tt>: with DESI DR2 BAO it gives $\Delta\chi^2 = -7.8$ for $w_0w_a$ against $\Lambda$CDM, as DESI's $-8.0$), Planck 2018 plik_lite TT/TE/EE (+ low-$\ell$ TT), Planck 2018 low-$\ell$ TT (Commander) and EE (SimAll), the high-$\ell$ Planck PR4 CamSpec (NPIPE) TTTEEE likelihood and its foreground-marginalized compression CamSpec-NPIPE-lite (<a href="https://arxiv.org/abs/2510.09430" style="display: inline">Jense et al. 2025</a>; only calibrations as nuisance parameters, as fast as plik_lite), Planck 2018 lensing (also CMB-marginalized), ACT DR6 (+ Planck PR4) lensing, and an exact Gaussian mock CMB likelihood for forecasts. The ported likelihoods equal the reference codes (Cobaya, act_dr6_lenslike) to $10^{-8}$-$10^{-14}$.</li>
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
./mcmc params/mcmc_planck_lite_lcdm.ini sampler=evaluate   # chi^2, timings, speeds
./mcmc params/mcmc_desi_bbn.ini sampler=nested  # the evidence ln Z
./mcmc params/mcmc_desi_bbn.ini sampler=ensemble \
       ensemble_moves=de:0.8,snooker:0.2        # emcee-like ensemble
./mcmc params/mcmc_desi_bbn.ini importance_chains=chains/desi \
       mcmc_output=chains/desi_bbn              # reweight earlier chains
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
  <h1 class="entry-title" id="References">Method references and scope</h1>
</header>
<hr/>

<p>
Samplers: adaptive Metropolis (<a href="https://doi.org/10.2307/3318737" style="display: inline">Haario, Saksman &amp; Tamminen 2001</a>), the Gelman&ndash;Rubin statistic (<a href="https://doi.org/10.1214/ss/1177011136" style="display: inline">Gelman &amp; Rubin 1992</a>), fast/slow parameters (<a href="https://arxiv.org/abs/1304.4473" style="display: inline">Lewis 2013</a>) and dragging (<a href="https://arxiv.org/abs/math/0502099" style="display: inline">Neal 2005</a>), the affine-invariant ensemble sampler (<a href="https://doi.org/10.2140/camcos.2010.5.65" style="display: inline">Goodman &amp; Weare 2010</a>; <a href="https://doi.org/10.1086/670067" style="display: inline">emcee</a>), differential-evolution moves (<a href="https://doi.org/10.1007/s11222-006-8769-1" style="display: inline">ter Braak 2006</a>; <a href="https://doi.org/10.1007/s11222-008-9104-9" style="display: inline">ter Braak &amp; Vrugt 2008</a>), nested sampling (<a href="https://doi.org/10.1214/06-BA127" style="display: inline">Skilling 2006</a>; <a href="https://doi.org/10.1093/mnras/stv1911" style="display: inline">PolyChord</a>; <a href="https://arxiv.org/abs/0809.3437" style="display: inline">MultiNest</a>), rank-normalized $\hat R$ and ESS (<a href="https://doi.org/10.1214/20-BA1221" style="display: inline">Vehtari et al. 2021</a>). Options and conventions follow <a href="https://arxiv.org/abs/2005.05290" style="display: inline">Cobaya</a>, <a href="https://arxiv.org/abs/1804.07261" style="display: inline">MontePython 3</a> and emcee where they overlap; the planned additions are in <a href="https://github.com/HAWinther/FML/blob/master/FML/MCMC/Plan.md" style="display: inline">MCMC/Plan.md</a>.
</p>

<p>
Code repositories of the samplers and codes above: <a href="https://github.com/dfm/emcee" style="display: inline">emcee</a>, <a href="https://github.com/PolyChord/PolyChordLite" style="display: inline">PolyChord (PolyChordLite)</a>, <a href="https://github.com/JohannesBuchner/MultiNest" style="display: inline">MultiNest</a> (the MultiNest release with a CMake build), <a href="https://github.com/CobayaSampler/cobaya" style="display: inline">Cobaya</a>, <a href="https://github.com/brinckmann/montepython_public" style="display: inline">MontePython 3</a>, <a href="https://github.com/cmbant/CosmoMC" style="display: inline">CosmoMC</a>, <a href="https://github.com/cmbant/getdist" style="display: inline">GetDist</a> (the chain format and plots), <a href="https://github.com/stan-dev/stan" style="display: inline">Stan</a> (the warmup windows) and <a href="https://github.com/blackjax-devs/blackjax" style="display: inline">BlackJAX</a>, which has the MCLMC and MAMS samplers of Robnik, Seljak and collaborators.
</p>
