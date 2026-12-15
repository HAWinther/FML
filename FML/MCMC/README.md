# MCMC (FML/MCMC)

Samplers for any posterior given as a likelihood function of a parameter vector, in namespace `FML::MCMC`. Nothing
here knows about cosmology: `FML/CosmologyFitting` uses it for the cosmological fits (`./mcmc`), with the
Einstein–Boltzmann solver of `FML/Cosmology` as the theory.

| File | Contents |
|---|---|
| `Posterior.h/.cpp` | `Posterior` (speed blocks, `measure_block_speeds`; covmats matched by name and aliases, `CovmatMatch`): the sampled parameters (`SampledParameter`: start, flat prior [min, max], step, optional Gaussian prior, fast flag), the derived parameters and the likelihood function (`LikelihoodFunction`: x → ln L and derived values); `evaluate`, `log_prior`; GetDist `.paramnames`/`.ranges`; covmat files and small linear algebra (`cholesky`, `spd_inverse`, `read_covmat`, `write_covmat`) |
| `Sampler.h/.cpp` | `Sampler` (options `SamplerOptions`): adaptive Metropolis–Hastings with several chains in parallel (OpenMP threads and MPI processes), fast/slow parameters and any number of speed blocks with measured speeds and dragging, Gaussian or random-direction proposal, initial proposal from the Hessian at the best fit, Gelman–Rubin convergence (means and, optionally, confidence limits) and an optional ESS stopping rule, a progress file, callback and stuck-chain detection, checkpoints and resume, GetDist output |
| `Minimizer.h/.cpp` | `Minimizer` (options `MinimizerOptions`): maximum of the posterior (Nelder–Mead with restarts, fast/slow split, several starts), profile likelihoods, Hessian covariance |
| `GaussNewton.h/.cpp` | `GaussNewton` (options `GaussNewtonOptions`): maximum of the posterior by damped Gauss–Newton (Levenberg–Marquardt) for likelihoods given as whitened residuals plus a non-Gaussian remainder (`ResidualFunction`: x → r, s with −2 ln L = \|r\|² + s); finite-difference Jacobian (central or forward; fast parameters reuse the cached point), the slow points of an iteration spread over MPI processes, Gaussian priors as residuals, prior box, the covariance (JᵀJ + H_s/2)⁻¹ at the best fit |
| `Chains.h/.cpp` | `WeightedChains`: GetDist chains read (`read_chains`, with GetDist's `skip`/`thin`) and written (`write_chains`, `write_chain_summary`); weighted mean, standard deviation, covariance, quantiles, Kish effective samples |
| `EnsembleSampler.h/.cpp` | Affine-invariant ensemble sampler as emcee (`run_ensemble`, `EnsembleOptions`, `EnsembleResult`, `integrated_autocorr_time`): stretch, walk, DE, DE-snooker and KDE moves with weights, autocorrelation stopping rule; see [Ensemble sampler](#ensemble-sampler) |
| `NestedSampler.h/.cpp` | Nested sampling (`run_nested`, `NestedOptions`, `NestedResult`, `prior_transform`): Bayesian evidence ln Z with a calibrated error, and weighted posterior samples; PolyChord-like slice sampling and clustering with local evidences of the modes; see [Nested sampling](#nested-sampling) |
| `Importance.h/.cpp` | Importance reweighting of existing chains: `importance_reweight` (a new posterior) and `importance_add` (an extra likelihood term), with new derived parameters; see [Importance reweighting](#importance-reweighting) |
| `HMC.h` | Header-only Hamiltonian Monte Carlo for gradient-based posteriors of any dimension (`run_hmc`, `HMCOptions`, `HMCMass`), plus `integrated_autocorrelation_time` and `gelman_rubin`; see [HMC](#hmc) |
| `MCLMC.h` | Header-only microcanonical samplers: unadjusted MCLMC and Metropolis-adjusted MAMS (`run_mclmc`, `MCLMCOptions`, `MCLMCPreconditioner`), same execution hooks as `run_hmc`; see [MCLMC and MAMS](#mclmc-and-mams) |
| `Parallel.h/.cpp` | The MPI operations the samplers need, on FML's MPI setup (`Global`); trivial without `USE_MPI` |
| `example/` | A correlated 2D Gaussian: sampling, best fit, Hessian and a profile |
| `Plan.md` | Capabilities still to add (from a comparison with Cobaya, MontePython and emcee), with status |
| `tests/` | `test_sampler` also: covmats by name and aliases, monitoring (progress file, callback, stuck chains, exceptions), three speed blocks, measured speeds, dragging, exact resume with blocks and dragging; `test_nested` also: clustering and local evidences of two modes, resume across a split; `test_ensemble` (τ of AR(1) and white noise; every move and a mixture on a skewed Gamma target; affine invariance (bitwise); a Gaussian over 6 decades of scale; a prior bound; the stopping rule and burn-in; reproducibility; exact resume; output; errors), `test_nested` (prior transform incl. a truncated Gaussian in the tail; correlated Gaussians in 2D and 6D with exact ln Z; error calibration over seeds for batch 1 and 8; two modes; a Gaussian prior; a failing likelihood; reproducibility over threads; exact resume; output), `test_importance` (reading Sampler chains, skip/thin with multiplicities, weighted statistics, write/read; an extra Gaussian likelihood with the exact result, the same as a full new posterior, a narrower prior, the identity, new/replaced/dropped derived columns, errors), `test_sampler` (Cholesky, correlated Gaussian, priors, rejected regions, GetDist output, fast/slow, checkpoint/resume, confidence-limit and ESS stopping, random-direction proposal, Hessian proposal), `test_mclmc` (MAMS and MCLMC moments on a 60-dimensional Gaussian with operator and diagonal preconditioners, no preconditioner, a reflected half-normal parameter, EEVPD tuning, reproducibility), `test_hmc` (diagonal mass adaptation over 6 decades of variance, an operator mass block coupled to parameters, reflection at bounds, Gelman–Rubin), `test_minimizer` (Gaussian with prior, Rosenbrock, prior boundary, two peaks, fast/slow, profile, Hessian), `test_gauss_newton` (linear least squares with a Gaussian prior: exact solution and covariance in one step; Rosenbrock residuals; residuals + a non-Gaussian term against Nelder–Mead; fast/slow theory counts; prior boundary; forward differences) |

## Usage

```cpp
#include <FML/MCMC/Sampler.h>
#include <FML/MCMC/Minimizer.h>
using namespace FML::MCMC;

LikelihoodFunction like = [](const std::vector<double>& x) {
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
opt.output_root = "chains/toy";   // GetDist chains chains/toy_<i>.txt, .paramnames, .ranges, .covmat, .summary.txt
Sampler mc(post, opt);
mc.run();                         // mc.mean(), mc.stddev(), mc.covariance(), mc.best_fit(), mc.Rminus1()

Minimizer mz(post);
MinimizerResult best = mz.run();  // best.x, best.logpost, best.loglike, best.derived
std::vector<double> h = {1.0, 2.0};
std::vector<std::vector<double>> C;
Minimizer::covariance(mz.hessian(best.x, h), h, C);
```

A complete program is in `example/` (`make && ./mcmc`). Link `Posterior.o Sampler.o Minimizer.o Parallel.o
Global.o` (FML modules `MCMC Global`, see `example/Makefile`), and `Chains.o Importance.o NestedSampler.o
EnsembleSampler.o` for chain files, importance reweighting, nested sampling and the ensemble sampler.
With MPI (`USE_MPI=true`) FML initializes MPI; the chains (and minimizer starts, profile points) are spread over
the processes and every process gets all results.

## Sampler

- During the burn-in the proposal covariance and scale adapt (Haario et al. 2001) towards 25% acceptance; at the
  end of the burn-in the covariance pooled from all chains is frozen, so the sampling phase is an exact Markov chain.
- The run stops once every chain has `min_samples` samples and R−1 < `Rminus1_stop`, or after `max_steps` (then
  with a warning, and `converged()` is false). R−1 is the Gelman–Rubin statistic as computed by CosmoMC and
  Cobaya: the largest eigenvalue of W⁻¹B (W the mean of the chain covariances, B the covariance of the chain means),
  which also catches unconverged combinations of parameters. One chain has no R−1 and always runs to `max_steps`.
- A point where the likelihood throws or is not finite, or that is outside the prior, is rejected.
- Fast/slow (Lewis 2013, as CosmoMC): fast parameters (cheap to vary, e.g. likelihood nuisance parameters when the
  likelihood caches the rest) come last. Each step is a slow update followed by `oversample_fast` updates that move
  only the fast parameters (the proposal L z with z_slow = 0, L the Cholesky factor, i.e. their conditional
  covariance), with their own scale. The slow update draws only the slow coordinates (z_fast = 0: the fast
  parameters follow their regression on the slow ones), so its step size is set by the number of slow parameters.
  With 6 slow and 27 fast parameters (a CMB + DESI full-shape posterior) this gives 7-9 times the effective sample
  size of drawing all 33 coordinates in the slow step (`test_sampler`: 2 slow + 24 fast, ESS 2600 against 280).
- Extra stopping criteria (all enabled ones must hold, besides `min_samples` and R−1):
  - `Rminus1_cl_stop` (with `Rminus1_cl_level`, default 0.95), as Cobaya: per chain the bounds of the central
    interval of every sampled parameter; the standard deviation of each bound over the chains, in units of the
    parameter's standard deviation (square root of the mean chain variance), must be below the threshold. R−1 on
    the means is often reached long before the tails agree: on the 2D test posterior R−1 < 0.05 after 500 samples
    per chain, R−1(cl) < 0.05 after 19000. Off by default (≤ 0); Cobaya uses 0.2.
  - `min_ess`: the smallest bulk/tail ESS (`Diagnostics.h`, all chains together) over the sampled parameters. With
    one chain (no R−1) this is the stopping rule: the chain's two halves are compared. Off by default.
  - `Rminus1_cl()` and `min_ess()` give the values at the last check; both are in the progress line and the summary.
- Proposal (`proposal`): `ProposalKind::Gaussian` (default) or `ProposalKind::RandomDirection`, the CosmoMC/Cobaya
  proposal: one direction per step, cycling through a random orthonormal basis (separate bases for slow and fast
  updates), with a length that is exponential with probability 1/3 and else the norm of a 2D Gaussian, normalized
  so that the scale means the same as for the Gaussian. The burn-in tunes it to 35% acceptance
  (`target_acceptance`). Measured on Gaussians (d = 2–20, ESS per step): with an adapted covariance it is as
  efficient as the Gaussian in 2D and 15–20% less efficient in 6D and 20D; with a frozen covariance it is better only when the overall step is too
  large (×2: 28 against 20 per 1000 steps in 6D), not when single directions are wrong by ×4–10. Since our burn-in
  adapts the scale, Gaussian stays the default.
- Initial proposal from the Hessian (`hessian_covmat = true`, MontePython's inverse Fisher matrix): before the
  burn-in a `Minimizer` (options `hessian_minimizer`, one start by default) finds the best fit, and the inverse of
  the Hessian of −ln P there (`Minimizer::hessian`, steps adapted to 1.5 conditional σ) is the initial proposal,
  written to `<root>.hessian.covmat`; `hessian_best_fit()` returns the best fit. A Hessian that is not positive
  definite gives its diagonal, with a warning. Exclusive with `initial_covmat`; skipped when resuming. Costs one
  minimization plus 2d² + 1 evaluations (spread over the MPI processes).
- The new criteria and proposal give identical results with 1–4 MPI processes (4 chains), and the
  random-direction basis is part of the checkpoint.
- Speed blocks (more than two speeds): `SampledParameter::speed_block` (0 the slowest, non-decreasing along the
  parameters; −1, the default, takes `fast` as block 1). `oversample[b]` updates of block b per step (empty:
  `oversample_fast` for every faster block). An update of block b draws z in b only, so the parameters of b move with
  their covariance and the faster ones along their regression; each block's scale is tuned in the burn-in. Test:
  three blocks of a 7D Gaussian correlated across the blocks, exactly 1 + 2 + 3 evaluations per step, covariance to
  0.06 in correlation units.
- `measure_speeds = true`: before the burn-in, `measure_block_speeds` times evaluations that change one block only
  (the likelihood can cache the rest) and sets `oversample[b] = max(1, round((t_0/t_b)^oversample_power))` (power 0.4,
  as Cobaya). `./mcmc sampler=evaluate` on Planck plik_lite: 8.25 s per theory, 0.47 ms for A_planck → 50 fast
  updates per step. `oversampling()` and `block_seconds()` give the choice.
- `drag = true` (Neal 2005, as CosmoMC/Cobaya's dragging): a slow proposal y + v is accepted with the mean of
  ln π(y_i + v) − ln π(y_i) along `drag_steps` − 1 fast updates under π(y)^(1−i/n) π(y + v)^(i/n), and replaces the
  separate fast updates (two evaluations per drag step, at the old and the new slow point: a likelihood that caches
  two theories, as `./mcmc`, makes both cheap). Measured (2 slow, 3 fast parameters; 4 chains of 50000 steps): when
  the fast parameters depend nonlinearly on the slow ones (f ≈ a + 0.5 a²), dragging with 10 steps gives 2.6 times
  the effective samples of the slow parameters per slow evaluation of 10 fast updates (R−1 0.011 against 0.049); for
  a linear dependence it gains nothing, as the regression of the fast parameters on the slow ones already follows
  it. Validated on a curved Gamma target (moments within 4 standard errors).
- Covmats (`read_covmat` with a `CovmatMatch` and aliases): parameters are matched by name, also under other codes'
  names (`./mcmc` maps CosmoMC/Cobaya/Planck `omegabh2`, `ombh2`, `omegach2`, `omch2`, `theta`, `tau`, `ns`, `mnu`,
  `nnu`, `omegak`, `omk`, `omegam`, `w`, `calPlanck`); missing parameters get their proposal width, extra ones are
  ignored, and the report says which. Duplicate names, non-finite or asymmetric matrices and a singular result are
  refused with the reason.
- Monitoring: `<root>.progress` (one line per round: steps, samples, acceptance, R−1, R−1(cl), min ESS, seconds);
  `callback(SamplerProgress)` on every process after every round, returning false to stop (`stopped_by_callback()`);
  `max_tries`: after the burn-in a chain rejecting more slow proposals in a row is stuck and the run stops with an
  error naming it and its position (default max(1000, 40 d): Cobaya's 40 d is too tight for our whole-vector
  proposals, which at 10% acceptance reject 40 in a row now and then; −1 off). An exception in a chain (other than
  the likelihood's, which is a rejection) stops every MPI process with its message instead of terminating.
- Checkpoint format 3 (speed blocks, dragging, measured oversampling); formats 1 and 2 (two speeds) still resume.
- Checkpoints: after every round the chains and the full state of each chain (position, proposal, scales,
  counters, burn-in history, random generator) are written; with `resume = true` a run continues exactly as an
  uninterrupted one (with any number of MPI processes).

## HMC

HMC: [Duane et al. (1987)](https://doi.org/10.1016/0370-2693(87)91197-X), [Neal (2011)](https://arxiv.org/abs/1206.1901); dual averaging: Hoffman & Gelman (2014).

`HMC.h` is independent of `Posterior`/`Sampler`: it needs U = −ln posterior *and its gradient*, and is meant for
problems with many parameters (field-level inference, `FML/FieldLevel`), where Metropolis does not scale and where
storing every state is impossible. Header only, no FML dependencies.

```cpp
#include <FML/MCMC/HMC.h>
using namespace FML::MCMC;
HMCPotential U = [](const std::vector<double>& x, std::vector<double>& grad) {
  grad = {x[0], 4 * x[1]};
  return 0.5 * x[0] * x[0] + 2 * x[1] * x[1];
};
HMCOptions opt;           // warmup, samples, n_leapfrog, target_acceptance, lower/upper, seed, ...
opt.lower = {-10, 0};     // optional bounds (reflection)
opt.upper = {10, 5};
HMCResult r = run_hmc(U, {0.1, 0.1}, HMCMass{}, opt);
auto x0 = recorded_column(r, 0);              // post-warmup samples of parameter 0
double tau = integrated_autocorrelation_time(x0);
```

- State = [custom block | parameters]. The custom block (`HMCMass::n_custom` leading coordinates, e.g. a field)
  has a mass given as two operators, `apply_sqrt` (white noise → M^{1/2} noise) and `apply_inverse`; nothing of it
  is recorded. The parameters have a diagonal mass, adapted during warmup (Stan's windows: 15% initial buffer,
  windows of 25, 50, 100, ..., 10% final buffer; regularised variance), may have bounds and are recorded each step
  (or pass a recorder function to record anything else).
- Leapfrog with a jittered number of steps in [n/2, n]; the step size is adapted by dual averaging
  (Hoffman & Gelman 2014) towards `target_acceptance` and restarted after each mass window. Bounds are handled by
  reflection, which is exact for the diagonal-mass parameters. A non-finite potential rejects the trajectory;
  `divergences` counts trajectories with H1 − H0 > `divergence_threshold` in the sampling phase.
- One chain per call: run several with different seeds and starts, then use `diagnose_hmc_chains` on recorded columns. Each concurrent chain needs its own model/workspace when the potential uses mutable scratch.

## MCLMC and MAMS

`MCLMC.h` provides the microcanonical samplers of Robnik et al.: unadjusted MCLMC (Robnik, De Luca, Silverstein &
Seljak 2023, JMLR 24, 311, arXiv:2212.08549; Robnik & Seljak 2024, PMLR 253, 111, arXiv:2303.18221) and the
Metropolis-adjusted MAMS (Robnik, Cohn-Gordon & Seljak 2025, NeurIPS, arXiv:2503.01707).
Like `HMC.h` it needs U = −ln posterior and its gradient, is header only and has no FML dependencies.

```cpp
#include <FML/MCMC/MCLMC.h>
using namespace FML::MCMC;
MCLMCOptions opt;
opt.adjustment = MCLMCAdjustment::Metropolis; // MAMS (exact); Unadjusted = MCLMC
opt.warmup = 300;                             // trajectories (MAMS) or steps (MCLMC)
opt.samples = 2000;
opt.lower = {-10, 0};                         // optional bounds of the parameter block (reflection)
opt.upper = {10, 5};
MCLMCResult r = run_mclmc(U, {0.1, 0.1}, MCLMCPreconditioner{}, opt);
```

- Isokinetic dynamics (unit-speed velocity), minimal-norm (McLachlan) integrator with two gradients per step; the
  energy error dE of a step includes the kinetic term of the velocity updates.
- MAMS: full velocity refresh per trajectory, n ≈ L/step steps (jittered in [n/2, 3n/2]), accept with
  min(1, e^−dE). Step size by dual averaging towards `target_acceptance` (0.9 recommended).
- MCLMC: partial velocity refresh after every step, no accept/reject. The step size is tuned so that the mean
  energy-error variance per dimension equals `target_eevpd`; the result is biased by an amount that shrinks with the
  step. **Check it**: the per-dimension average can hide a large error in a few slow directions. In a 262k-dimensional
  field-level problem, EEVPD 1e-5 (and 1e-6) biased the amplitude parameter by about 30%, while MAMS and a 4× smaller
  fixed step agreed with Gibbs. Prefer MAMS unless the unadjusted result has been validated.
- L (MAMS trajectory length, MCLMC momentum decoherence length) defaults to √d; with `adapt_L` it is set at the end
  of warmup to √(Σ Var zᵢ) from the second half of warmup.
- Preconditioning is a fixed linear change of variables x = T z: an operator T = M^−1/2 on the custom block
  (`apply_inverse_sqrt`, symmetric; `apply_sqrt` maps the start) and T = diag(m)^−1/2 on the parameters. The
  potential, the recorder, the bounds and the returned state are in x.
- Distributed custom blocks: the `HMCExecution` hooks as for `run_hmc` (`sum_custom`, `draw_custom`, required with
  more than one rank, `all_valid`). No checkpoint/restart yet.

## Convergence diagnostics

`Diagnostics.h` is a standalone C++17 header, with no FFTW, MPI or Python dependency.
It implements rank-normalized split-Rhat, folded rank-normalized split-Rhat, their
maximum `rhat`, and bulk/tail effective sample sizes. ESS uses multi-chain variance,
FFT autocovariances and Geyer's initial positive/monotone sequence; anticorrelation
can give ESS above the draw count (bounded by S log10(S)). Tail ESS is the minimum
of the 5% and 95% quantile-indicator ESS values, also returned separately.
Definitions follow [Stan's posterior analysis guide](https://mc-stan.org/docs/reference-manual/analysis.html)
and [Vehtari et al.](https://doi.org/10.1214/20-BA1221).

```cpp
#include <FML/MCMC/Diagnostics.h>
// chains[chain][draw]: one scalar, equal-weight post-warmup draws
const auto d = FML::MCMC::diagnose_chains(chains);
if (!d.valid()) {
    std::cerr << FML::MCMC::diagnostic_status_name(d.status) << "\n";
} else {
    std::cout << d.rhat << " " << d.ess_bulk << " " << d.ess_tail << "\n";
}
// Existing Metropolis sampler, after run(): includes sampled/derived column j.
const auto parameter = mc.diagnostics(j);
// Independent HMCResult objects; j selects a recorded column (beta is column 0 in FieldLevel).
const auto hmc_parameter = FML::MCMC::diagnose_hmc_chains(runs, j);
```

The API requires at least two independent chains with eight draws each. Warmup
must already be removed. Keep every rejected-step repeat; compressed GetDist
weights must be expanded into chronological repetitions, not treated as draws or
arbitrary importance weights. Do not concatenate independent chains or label
successive chunks of one chain as independent runs. Ragged lengths throw rather
than silently truncate. Odd-length chains drop their middle draw when split;
tail quantiles use the original pooled draws, matching the reference convention.
Ranks use average ties and Blom scores `(rank - 3/8)/(S + 1/4)`.

`status` distinguishes insufficient chains/draws, nonfinite input, an original
chain frozen at one value, and undefined numerical estimates. Initial invalid
results have NaN metrics; a numerical-failure result may retain defined component
metrics but `valid()` is false. `valid()` means estimates are defined, **not**
that chains converged. `draws_used` counts retained split draws. A constant
folded trace carries no scale information and contributes folded Rhat=1; an
original constant chain is instead invalid. If a tail indicator has no pooled
variation its ESS is undefined, not the sample count. These explicit degeneracy
policies are intentionally more conservative than ArviZ's constant-ESS shortcut.

Run several dispersed chains (four is a useful default) and examine scientifically
relevant parameters and field summaries, not just one nuisance parameter. Rhat
below 1.01 and bulk/tail ESS above roughly 100 per chain are useful screening
criteria, not guarantees of posterior accuracy. Inspect trace behavior and HMC
divergences as well. The two-chain FieldLevel unit check uses looser bounds as a
regression smoke check; it does not certify joint-field convergence or coverage.

`Sampler::Rminus1()` and its automatic stopping threshold are the CosmoMC/Cobaya
multivariate Gelman–Rubin statistic (largest eigenvalue of W⁻¹B, see above). Modern diagnostics are explicit post-run calculations over
retained samples; they do not change transitions, adaptation, checkpoints or the
stopping statistic. The legacy stopping code now fails closed on zero/nonfinite
within-chain variance. The legacy HMC helpers also fail closed: short, frozen or
nonfinite scalar series have infinite IAT (implied ESS=0); degenerate legacy
Gelman-Rubin returns infinity. New code should use the modern multi-chain API.
This work does not implement sample streaming or online moments (backlog #16).

Native tests include checked-in numerical fixtures generated with ArviZ 0.21.0,
so normal builds/CI need no Python packages. Optional reference regeneration and
broader checks:

```sh
c++ -std=c++17 -O2 -I/path/to/FML tests/diagnostics_driver.cpp -o /tmp/diagnostics_driver
# In a separate Python environment with arviz==0.21.0 and numpy:
python tests/check_diagnostics_reference.py --driver /tmp/diagnostics_driver
# Add --write-header tests/DiagnosticsReference.h only to deliberately regenerate fixtures.
```

## Ensemble sampler

```cpp
#include <FML/MCMC/EnsembleSampler.h>
EnsembleOptions o;                                    // walkers = max(4 d, 16), stretch move
o.moves = {{EnsembleMove::DE, 0.8}, {EnsembleMove::DESnooker, 0.2}};
o.output_root = "chains/lcdm_ens";
EnsembleResult r = run_ensemble(post, o);             // r.posterior, r.tau, r.mean_acceptance(), r.effective_samples()
```

- emcee's algorithm (Goodman & Weare 2010; Foreman-Mackey et al. 2013): every step the walkers are split at
  random into two halves, each updated from the other (in parallel over MPI processes and OpenMP threads). Moves:
  `Stretch` (default, a = 2), `Walk` (`walk_subset` helpers; emcee's default of all of them gives a low acceptance,
  3 is better), `DE` (γ = 2.38/√(2d)), `DESnooker` (γ = 1.7), `KDE` (Gaussian KDE of the complement), in any
  weighted mixture. All are affine invariant except the jitter of DE and the KDE bandwidth: no proposal covariance
  is needed, and badly scaled posteriors cost nothing extra (`test_ensemble`: σ from 10⁻³ to 10³ with ρ = 0.95).
- Stopping as recommended for emcee: every `check_every` steps the integrated autocorrelation time τ of each
  parameter (`integrated_autocorr_time`: the autocorrelation function averaged over walkers, Sokal's window c = 5);
  stop when the steps used exceed `tau_factor` (50) × max τ and τ changed by < `tau_rtol` (1%) since the last
  check. Burn-in `burn_in` steps, or 3τ (default). `effective_samples()` = walkers × steps / τ.
- Random numbers depend only on (seed, step, walker): bitwise identical results for any number of processes and
  threads; resume (`<root>.ensemble_checkpoint` + `<root>.ensemble_walkers.txt`) continues exactly.
- Every move is checked on a skewed target (three Gamma(2) parameters) to 4 standard errors, so a wrong Hastings
  factor would show; over 8 seeds DE, stretch and snooker are unbiased to ~0.1% in mean and variance.
- DESI DR2 BAO + BBN (ΛCDM, `mcmc_sound_horizon = fit`, 16 walkers): stretch τ = 47, 216k evaluations for ~4600
  effective samples (the 1% τ criterion took 290 τ); DE 0.8 + snooker 0.2: τ = 12, 80k evaluations for ~6900;
  both H0 = 68.58 ± 0.60 against 68.57 ± 0.58 from `Sampler`. For such posteriors, prefer the DE mixture.
- Use for cheap likelihoods, strongly correlated or badly scaled posteriors without a covmat, few parameters. With
  more than ~20–50 parameters, or an expensive likelihood and a good covmat, `Sampler` (fast/slow) or HMC do better.

## Nested sampling

```cpp
#include <FML/MCMC/NestedSampler.h>
NestedOptions o;                       // n_live = 25 d, num_repeats = 5 d, precision 0.001 by default
// o.method = "ellipsoid";             // MultiNest-like bounds instead of slice sampling
// o.evidence_tolerance = 0.08;        // MultiNest's stopping rule
o.output_root = "chains/lcdm";         // <root>_1.txt (weighted posterior), .evidence.txt, .summary.txt, ...
NestedResult r = run_nested(post, o);  // r.logZ, r.logZ_err, r.information, r.posterior (WeightedChains)
```

- The evidence is for the `Posterior`'s priors, normalized: flat on [min, max], or the Gaussian prior truncated to
  [min, max]. Sampling is in the unit hypercube of the prior (`prior_transform`). A likelihood that fails or is
  not finite counts as L = 0.
- New live points as in PolyChord: from a random live point above the threshold, `num_repeats` slice-sampling steps
  (stepping out and shrinking) along directions L R e_k, with L the Cholesky factor of the live points' covariance
  and R a random rotation. `batch` points are replaced per iteration (default: MPI processes × threads), which the
  volume bookkeeping takes into account (n_live, n_live − 1, ... live points).
- The error of ln Z comes from simulating the volume shrinkage (`n_sims`). Calibration over seeds (4D correlated
  Gaussian, n_live = 100): mean ln Z − exact = 0.006 (batch 1) and 0.08 (batch 8) with a scatter of 0.37 and 0.31,
  reported errors 0.34; over 200 seeds χ²/n = 1.00 for both batches. Errors agree with √(H/n_live).
- Clustering (default, as PolyChord): every n_live/batch iterations each cluster's live points are split into the
  components of their k-nearest-neighbour graph (whitened by the cluster; kept if k = max(5, d+1) and 2k agree and
  every piece has ≥ max(d+2, 5) points). Each cluster has its own volume X_c (children get X_c m_j/n_c), new points
  go to a cluster with probability ∝ X_c and use its whitening, and the simulated errors draw per-cluster shrinkage
  and Dirichlet fractions at splits. `cluster_logZ`/`cluster_logZ_err` are the local evidences of the leaf clusters
  (also those that die out when their mode's peak falls below the threshold); dead points of a parent are given to
  the descendant leaf of their nearest neighbour, so the local evidences add up to Z. `posterior_cluster` labels
  every posterior row. Two modes with 0.3/0.7 of the mass (40 seeds): split in every run; without clustering the
  ln Z error was underestimated by 26% in 2D (scatter 0.180, reported 0.143), with it 0.135 against 0.151; local
  ln Z unbiased in 2D (χ²/n 1.25, 1.05) and 5D (−0.04 ± 0.05, −0.02 ± 0.05; χ²/n 1.3, 1.8). A unimodal posterior is
  not split (the result is then identical with `clustering = false`). No fast/slow hierarchy yet.
- The random numbers of a point depend only on (seed, iteration, index in the batch): the same `batch` gives a
  bitwise identical result for any number of MPI processes and threads, and a resumed run
  (`<root>.nested_checkpoint`, `resume = true`) continues exactly.
- The posterior chain has `-ln P = -(ln L + ln prior)` like `Sampler`'s, so it can be importance reweighted.
- `method = "ellipsoid"`: new points as MultiNest (Feroz & Hobson 2008; Feroz, Hobson & Bridges 2009; method only),
  uniform in a union of ellipsoids bounding each cluster's live points in the unit hypercube, rejecting those below
  the threshold. One ellipsoid (the live points' covariance scaled to enclose them all) is split recursively by
  2-means while the children have less than half the parent's volume (`aggressive_split`: MultiNest's rule); no
  ellipsoid is smaller than its expected volume, and each is enlarged by `enlargement` (1.5, MultiNest's 1/efr).
  Overlaps are corrected exactly; while the bounds are no smaller than the cube (one cluster), the cube is used.
  Bounds are rebuilt every `update_every` dead points (n_live/20) and when the clusters change, and are stored in
  the checkpoint, so resume, MPI/thread independence and clustering with local evidences work as for slice
  sampling (a cluster with < d + 2 points uses slice steps). `evidence_tolerance > 0` stops as MultiNest:
  ln(Z + Σ_c X_c L_max,c) − ln Z < tolerance. The settings of the Beyond-2pt BACCO fit (Krause et al. 2024) are
  `n_live = 1200`, `evidence_tolerance = 0.08`. Gaussian priors stay normalized priors (MultiNest pipelines that put
  them in the likelihood differ by their norm).
- Ellipsoid tests (`tests/test_nested_ellipsoid.cpp`, the checks of the proposed MultiNest-style sampler): 5D unit
  Gaussian in [−10, 10]^5 (5 seeds, mean ln Z − exact = 0.01, σ to 1%); two modes 0.7/0.3 (weights 0.30/0.28,
  local ln Z within 1σ); 11D Gaussian correlated along a chain (ρ = 0.9, widths 0.003–0.023 of the box): ln Z 2σ,
  all σ within 3%, ρ = 0.903, with 141k evaluations against 14.6M for slice sampling (100× fewer); 30 seeds of a 2D
  correlated Gaussian: no bias, scatter/error 1.2; bitwise equal for 1 and 4 threads (also under 2 MPI processes, where
  all checks pass), and across a resume. DESI DR2 BAO + BBN, ΛCDM (75 live points): ln Z = −13.47 ± 0.29 (slice: −13.63 ± 0.30),
  H0 = 68.65 ± 0.60, with 2,277 evaluations in 5 s against 110k in 2.8 min. Ellipsoids are best in a few to ~15
  dimensions with roughly Gaussian or well separated regions; slice sampling for curved degeneracies and many
  parameters.
- DESI DR2 BAO + BBN (`./mcmc`, `mcmc_sound_horizon = fit`), ΛCDM: ln Z = −13.63 ± 0.30 with 75 live points
  (110k evaluations, 2.8 min on 2 cores); H0 = 68.56 ± 0.63, ω_c = 0.1170 ± 0.0050 against 68.57 ± 0.58,
  0.1172 ± 0.0048 from `Sampler`. w0waCDM (w0 ∈ [−2, 0], wa ∈ [−3, 2]; 125 live points, 334k evaluations): ln Z = −14.61 ± 0.27, so
  ln B(w0wa/ΛCDM) = −0.98 ± 0.40: the better fit (mean χ² lower by 2.9) does not pay for the prior volume.

## Importance reweighting

Give the samples of a finished (or interrupted) run new weights for a changed posterior instead of sampling again
(Cobaya's post-processing, MontePython's `-m IS`):

```cpp
#include <FML/MCMC/Chains.h>
#include <FML/MCMC/Importance.h>
auto chains = read_chains("chains/desi");                // GetDist: <root>_*.txt + .paramnames (+ .ranges)
LikelihoodFunction bbn = [](const std::vector<double> & x) {  // e.g. a Gaussian prior on omega_b
    LikelihoodResult r;
    r.loglike = -0.5 * std::pow((x[0] - 0.02218) / 0.00055, 2);
    return r;
};
auto res = importance_add(chains, {"omega_b"}, bbn);     // or importance_reweight(chains, new_posterior)
std::cout << importance_report(res);                     // rows, rejected, Kish ESS before/after, ...
write_chains("chains/desi_bbn", res.chains);             // on process 0
write_chain_summary("chains/desi_bbn", res.chains);
```

- `importance_reweight(chains, post)`: the weight of each row becomes w·exp(ln P_new + m), with m the old
  "−ln posterior" column; `post`'s sampled parameters are read from the columns of that name. For adding or
  replacing likelihoods and changing priors. `importance_add(chains, inputs, delta)`: w·exp(Δ ln L) with only the
  new term computed, also for chains of other codes.
- Rows where the new posterior is zero (outside its prior, the likelihood fails) are dropped. Derived parameters of
  the new posterior/term replace columns of the same name or are appended (`keep_old_derived = false` drops the
  other derived columns). The weights are scaled to the old total.
- One evaluation per row (a row is a distinct sample with its multiplicity), round robin over the MPI processes
  and dynamic over OpenMP threads (`threads`); every process gets the result; results are identical for any
  number of processes. Writing is left to the caller (process 0, as above).
- Reliability: `ess_after` against `ess_before` (Kish's (Σw)²/Σw²) is the number of samples left; the report warns
  below 10% or 100. A large `delta_std` (spread of the log-weight change) only means the new posterior is much
  narrower. Adding BBN to DESI DR2 BAO chains: ESS 2445 → 584, δ spread 10.6, ω_b 0.0229 ± 0.0026 → 0.02220 ±
  0.00054, H0 69.1 ± 2.2 → 68.56 ± 0.60 (`./mcmc`, CosmologyFitting README). If the ESS collapses, sample the new
  posterior, starting from the reweighted `.covmat`.
- `read_chains` options: `skip` < 1 a fraction of each chain's weight, ≥ 1 a number of rows (our chains have no
  burn-in rows); `thin` every n-th step counting multiplicities. Statistics use weights normalized to their sum
  (no N−1 correction), quantiles the weighted empirical CDF.
- `Sampler` writes `.paramnames` and `.ranges` when it starts, so the chains of an interrupted run can be read.

## Minimizer

- Nelder–Mead simplex (adaptive coefficients, Gao & Han 2012) in coordinates whitened by a covariance (the
  proposal covmat, else the steps), so the first simplex has the size of the posterior in every direction. It needs
  no derivatives and tolerates small numerical noise. Once the simplex spread in −2 ln P is < `tol` it restarts
  around the best point, until a restart gains < `tol`.
- Fast/slow: the simplex runs over the slow parameters; at each slow point an inner simplex minimizes the fast ones.
- `starts` independent minimizations (the first from the start values, the others scattered by the covariance),
  over MPI processes and OpenMP threads; their spread shows whether the minimum is global.
- The objective is −2 ln posterior: Gaussian priors count as data, flat priors only bound the parameters.
- `profile(i, values, from)`: minimum over the other parameters at fixed values of parameter i.
- `hessian(x, h)`: central differences of −ln P (2d² + 1 evaluations over the MPI processes), with the steps first
  adapted to 1.5 conditional σ; `covariance()` inverts it.

Tests: `cd tests && make run`.

## HMC checkpoint state

`HMCState` holds the complete chain state at a trajectory boundary, including
cached potential/gradient, RNG engine and distribution cache, adaptation moments
and masses. Pass it through the optional final `HMCRunControl` argument:

```cpp
HMCState state;
HMCRunControl run;
run.state = &state;
run.max_iterations = 100;
auto first = run_hmc(U, initial, mass, options, recorder, {}, run);
// Preserve state; next call resumes from it with the original planned options.
auto next = run_hmc(U, state.position, mass, options, recorder, {}, run);
```

The custom mass/potential/recorder functions are rebuilt by the caller. They must
have the same semantics. Resuming validates controls, dimensions and a fresh
potential/gradient, then retains the saved force for exact continuation. Sampling
history is not in the state. Result rows/potentials contain only the current
suffix, while `completed_iterations`, `completed_samples`, acceptance and
divergences are cumulative. `checkpoint_every` and a boundary callback can publish
states periodically; changing `max_iterations` does not change the planned schedule.

`HMCCheckpoint.h` provides bounded, versioned, checksummed binary encoding of state
and exact RNG/distribution round trips using the standard library's stream format.
It requires compatible IEEE double/build/standard-library state. Its `save/load`
functions are low-level file codecs, not an atomic multi-file commit protocol.
The field-level [checkpoint layer](../FieldLevel/docs/FRAMEWORK.md#checkpointrestart-stage-4e-13-november-2026)
adds target identity, frozen field metric, MPI shards and manifest publication.
No function objects or MPI handles are serialized; the HMC core/codec remain
independent of FML's MPI runtime. These are trusted application checkpoints,
not an authenticated or general untrusted-file interchange format. Zero divergence thresholds and legacy negative
(silent) logging values remain supported.
