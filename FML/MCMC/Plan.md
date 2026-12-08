# MCMC plan (FML/MCMC)

Capabilities to add to `FML/MCMC`, from a comparison with Cobaya, MontePython 3 and emcee (December 2026).
What we already have: adaptive Metropolis–Hastings over several chains (OpenMP + MPI), fast/slow oversampling,
eigenvalue Gelman–Rubin R−1, checkpoint/resume, GetDist output, flat/Gaussian priors and derived parameters,
Nelder–Mead minimizer with profiles and Hessian, HMC (+ checkpoint), MCLMC/MAMS, split-Rhat and bulk/tail ESS.

Status: `[ ]` open, `[x]` done (with the date).

## 1. Upgrades to `Sampler`

- [x] **1.1 Convergence of confidence limits.** (done 2026-12-04) R−1 of the chain-to-chain spread of the lower/upper bounds of the
  `Rminus1_cl_level` interval, relative to the posterior width (Cobaya `Rminus1_cl_stop`, `Rminus1_cl_level`).
- [x] **1.2 ESS / autocorrelation stopping rule.** (done 2026-12-04) Stop when the minimum bulk (and tail) ESS over parameters
  reaches a target; works for a single chain (emcee: chain longer than ~50 τ).
- [x] **1.3 Robust proposal.** (done 2026-12-04) Cobaya/CosmoMC mixture: a Gaussian mixed with an exponential along random
  directions, more tolerant of a misestimated covariance. Opt-in (`ProposalKind::RandomDirection`): with our
  adapted scale it was not more efficient than the Gaussian in tests (README).
- [x] **1.4 Dragging and several speed levels.** (done 2026-12-04; dragging pays for nonlinear slow-fast dependences) Lewis (2013) dragging of fast parameters along slow
  degeneracies; more than two speed blocks with oversampling per block; automatic speed measurement.
- [ ] **1.5 Optional covariance learning after burn-in.** Cobaya `learn_proposal` / MontePython superupdate,
  gated on R−1; opt-in since the chain is then not strictly Markov.
- [x] **1.6 Hessian/Fisher starting proposal.** (done 2026-12-04) Inverse Hessian at the best fit as the initial covmat
  (MontePython inverse Fisher), using `Minimizer::hessian`.
- [x] **1.7 Covmats matched by parameter name.** (done 2026-12-04; aliases for CosmoMC/Cobaya/Planck names, validation) Read a covmat with a header of names; missing parameters fall
  back to their proposal widths; extra ones are ignored.
- [ ] **1.8 General priors.** Arbitrary log-prior functions, priors on derived parameters/combinations, start
  points drawn from a reference distribution.
- [x] **1.9 Robustness and monitoring.** (done 2026-12-04; stuck default max(1000, 40 d)) Progress file (acceptance, R−1), user callback every N steps,
  stuck-chain detection (`max_tries`), failure in one MPI chain propagated to the others at the next checkpoint.
- [ ] **1.10 Streaming output and moments.** Backlog item 16: running moments, batched output, multiplicities.
- [ ] **1.11 Tempered sampling.** Sample P^(1/T) and reweight back to the posterior.

## 2. New samplers

- [x] **2.1 Affine-invariant ensemble sampler (emcee).** (done 2026-12-04) `EnsembleSampler.h`: stretch, walk, DE,
  DE-snooker and KDE moves, weighted mixtures, red-blue updates over MPI/threads, autocorrelation stopping rule.
- [ ] **2.1a Ensemble slice sampling (zeus)** as a further ensemble move.
- [x] **2.2 Nested sampling.** (done 2026-12-04) `NestedSampler.h`: own PolyChord-like implementation (slice sampling
  along whitened directions, batch replacement over MPI/threads, simulated ln Z errors, exact resume).
- [x] **2.2a Clustering of the live points** (done 2026-12-04; local evidences of the modes) (as PolyChord/MultiNest): per-cluster volumes and whitening, so separated
  modes keep the right share of live points (now unbiased on average but with ~2x the scatter of the mode masses).
- [x] **2.2d MultiNest-style ellipsoidal bounds** (done 2026-12-08; from mcmc_nested_sampler_20261208.patch, merged into
  `run_nested` as `method = "ellipsoid"`, per cluster, with the evidence-tolerance stopping rule).
- [ ] **2.2b Fast/slow parameters in nested sampling** (PolyChord's grade_frac): more slice steps in fast directions.
- [ ] **2.2c Dynamic nested sampling** (more live points where the posterior mass is), for better posteriors.
- [ ] **2.3 Parallel tempering with thermodynamic integration** (ptemcee-style); evidence + multimodality.
- [ ] **2.4 NUTS** next to HMC and MCLMC/MAMS.
- [ ] **2.5 SMC with normalizing-flow preconditioning** (pocoMC-style), long term.

## 3. Post-processing and workflow

- [x] **3.1 Importance reweighting** (done 2026-12-04) of existing chains with a new likelihood/prior (Cobaya post, MontePython `-m IS`).
- [x] **3.2 Derived parameters added to existing chains** (done 2026-12-04) (Cobaya post, MontePython `-m Der`).
- [x] **3.3 Evaluate-only mode** (done 2026-12-04; ./mcmc sampler = evaluate, measure_block_speeds) with per-likelihood timings (Cobaya `evaluate`); needed for 1.4 speed measurement.
- [ ] **3.4 Batched likelihood calls** (emcee `vectorize`), for emulators and ensemble samplers.
- [ ] **3.5 More minimizers:** BOBYQA (as in Cobaya); L-BFGS for posteriors with gradients.
- [x] **3.6 Chain loading:** (done 2026-12-04) read GetDist chains back, combine, skip burn-in, thin (Cobaya `load_samples`).

## Order

~~1.1, 1.2, 1.3, 1.6~~ → ~~3.1 (with 3.2, 3.6)~~ → ~~2.2~~ → ~~2.1~~ → ~~1.7, 1.9, 3.3, 1.4, 2.2a~~ → the rest.
