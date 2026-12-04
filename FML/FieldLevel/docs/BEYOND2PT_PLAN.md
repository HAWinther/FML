# beyond2pt: periodic galaxy inference

Started 17 November 2026. The reusable Eulerian operators are now composed with unbiased LPT matter, an explicit fixed-noise likelihood and fixed/free-field prior policies. The separate joint-proposal synthetic fixed-IC pilot passes its declared scalar mixing and bounded numerical-refinement gates; the original failed pilot remains preserved. Application to the actual catalog and the real-data amplitude result remain open. No galaxy-catalog posterior has been computed. See [current implementation](EULERIAN_BIAS.md) and [data audit](beyond2pt/catalog-manifest.json).

## Current overall status (19 November 2026)

Priority changed on 19 November 2026: freeze further sampler campaigns and
finish the concrete fixed-IC application. Existing experimental kernels and every
failed study remain; no production-default or converged-posterior claim is added.

Latest delivered application step: [real Box-1 observed data](beyond2pt/BOX1_RESULTS.md).
The pinned public catalog contains 3,591,859 galaxies. Its cubic density modes are
prepared for kmax=0.08/0.10/0.12 h/Mpc using two observation meshes; full-catalog
direct sums and mesh comparisons pass. The descriptive galaxy map and power
spectrum are saved. No new sampler chains were run.

The actual fixed-IC likelihood/posterior is blocked by matching Box-1 phases and
a verified reference spectrum/non-amplitude cosmology. This external dependency
was already recorded in the original audit; the current public repository tree
still does not supply those files. Do not substitute a random realization or a
field reconstructed from the catalog. The [application entry point](../example/beyond2pt/README.md)
emits an explicit missing-input contract.

On 22 November 2026 [b1*sigma8 reparametrization and exact analytic bias
marginalization](validation/studies/reparametrization/RESULTS.md) were tested on the
joint-pilot target: all gates fail because chains lock into separate posterior modes
(field/b_delta sign and same-sign field configurations), not because of a b1-sigma8
ridge; marginalization improves within-mode mixing. The most recent [donor experiment](validation/studies/donor_jumps/RESULTS.md)
improves physical-field ESS provisionally, but all eighteen coordinate checks
and transport still fail. Marginalized-IC inference remains a focused algorithm
redesign task after the fixed-IC dependency is resolved, not another incremental
sampler campaign.

This status concerns backlog #52 and its first periodic-galaxy sigma8 application;
it does not mark the rest of the FML backlog complete. The current scientific priority and external-data dependency are recorded above.

The goal remains sigma8 inference from a periodic galaxy catalog, first conditional
on known ICs, then marginalized over ICs and galaxy bias. No actual-catalog posterior
or reproduction of the published challenge result has yet been computed.

Implemented foundation:

- General forward/likelihood/prior/posterior composition, MAP/HMC, normalized Gaussian
  targets and Cartesian Gaussian/Poisson survey observations.
- Differentiable linear, ZA/2LPT and separate PM evolution; FFTWGrid slabs and
  PencilGrid pencils, distributed adjoints and same-layout inference checkpoints.
- For the galaxy application: Eulerian density/quadratic/tidal/Laplacian bias,
  amplitude-only spectrum and explicit fixed noise, compact latent/padded product
  meshes, NUFFT catalog observations/deposition/position adjoints, cached bias
  conditionals, field metrics, blocked scalar updates and interweaving.
- Serial likelihood-tempering validation, complete-ensemble replay, prior-refresh
  transport accounting, independent truth/noise/initial seed domains, fixed budgets,
  measured gradients and retained failure reports. This serial orchestration is
  distinct from the distributed model/MPI inference support.

Validation achieved:

- Small synthetic fixed-IC amplitude/bias inference passes mixing and bounded
  numerical-refinement tests.
- A selected longer four-chain free-IC study and two fresh fixed-truth mocks pass
  their original computational gates; numerical and prior-sensitivity screens are
  recorded. These are conditional same-model successes, not broad calibration.
- The stronger eight prior-predictive-dataset stress pilot completed all 32 chains
  but only 2/8 datasets pass all twelve-coordinate/transport/divergence requirements.
  The prior draws expose difficult targets hidden by earlier examples. No failed
  cases have been discarded or extended until pass.
- Dataset 204's paired 256/512 comparison eliminates 1417 observed divergences with
  half steps, but still fails eleven coordinate gates and transport. Sigma8 alone
  passes; joint field mixing remains inadequate. Dataset 203 has no divergences
  but weak cold-end transport and weak/varying curvature. The present ladder study
  tests one specific remedy, not the entire sampler problem.

Remaining major gates, in order:

1. Obtain the exact Box-1 initial field and verified reference spectrum/background
   assignment; document Fourier normalization, species/epoch/growth, intermediate
   filters and derivative-bias conventions. Observed catalog modes are now ready.
2. Compute the fixed-IC amplitude likelihood and bias-marginalized posterior on
   that catalog. Produce prediction/residual plots and separate forward-model
   resolution and EFT-cutoff comparisons. No published-result claim before input
   conventions match.
3. Redesign joint field/bias exploration around one stated structural hypothesis,
   one bounded budget and a decision criterion. Further incremental sampler pilots
   are frozen; existing failed outcomes and optional kernels remain unchanged.
4. Revalidate a chosen joint sampler on all declared prior-predictive mocks and
   an independent set; distinguish mixing, coverage and physical model validity.
5. Establish larger-field work/memory costs and MPI replica orchestration, then
   marginalized-IC catalog inference. Only after one-box success proceed to the
   ten-box comparison and extended bias/noise models.

There is substantial engineering already available, but the scientific deliverable
is several validation/scaling/application stages away. A defensible production
runtime estimate needs larger-target block timings and measured mixing. It would
be misleading to quote a completion percentage or treat the next toy pilot as the
final real-catalog run. The separate deferred N32 PM study is not a prerequisite
for this perturbative LPT galaxy project.

## Scientific objective

Deliver an FML analysis of periodic galaxy catalogs that infers sigma8 while marginalizing the initial density field and galaxy-bias parameters. Produce an explicitly labeled reproduction configuration and a separate robustness configuration. Keep other cosmological parameters fixed initially. This is an application of the general FieldLevel framework, with reusable additions to that framework.

The first reviewable scientific deliverable should be a **one-box, fixed-IC sigma8 posterior with Eulerian bias and numerical-convergence plots**. Full free-IC sampling follows only after this passes. Continue the perturbative LPT route for this project; additional PM accuracy campaigns are not prerequisites for it.

## Reference specification to freeze

The primary reference is [2405.02252v2, sections 5.3 and 6.3](https://arxiv.org/html/2405.02252v2), the current version behind the supplied PDF. Its real-space analysis uses z=1 periodic boxes, 2LPT, filtered Eulerian bias, and alpha=sigma8/sigma8_fid with other cosmological parameters fixed. The baseline uses four operators, a cubic likelihood cutoff kmax=0.1 h/Mpc with Lambda=1.4 kmax, fixed Poisson stochasticity, and bounded uniform priors. It first fixes ICs in box 1 and then samples ICs for the ten boxes independently. Extended modeling adds cubic bias and scale-dependent stochasticity. These configurations must remain distinct; the model assumptions affect reported precision.

Use [2403.03220v3, Appendix A](https://arxiv.org/html/2403.03220v3#S5) as a supporting implementation reference, not an interchangeable challenge configuration: its filters, priors and bias marginalization differ. Consult [2409.10937v2](https://arxiv.org/html/2409.10937v2) for numerical-convergence methodology. No numerical error bars or claimed information gain are targets to tune toward.

The [official challenge repository](https://github.com/ANSalcedo/Beyond2ptMock) provides the public catalogs. Its README describes ten real-space boxes of side 2000 Mpc/h, with number density about 4.5e-4 (h/Mpc)^3. Public availability of the exact box-1 IC file, non-amplitude cosmology and reference linear spectrum has **not** been verified. Those are initial data dependencies. Do not assume the organizers' special IC release is included with the catalogs, and do not use the companion paper's halo datasets as substitutes for these galaxy catalogs.

## Verified FML starting point

| Component | Present | Project-specific work |
|---|---|---|
| Spectrum and priors | `Framework.h`: P(k) callback, explicit d ln P derivatives, bounded Gaussian/uniform scalar priors | Add an amplitude-only spectrum provider and import the actual reference spectrum |
| LPT | `DistributedLPT.h`: differentiable ZA/EdS-like 2LPT, grid-templated execution | Expose an unbiased evolved-matter component and separate latent/product/output resolutions |
| Tracers | Current LPT model deposits **advected Lagrangian weights** | Add **Eulerian** operators after evolving/filtering matter; coefficient names alone do not make the models equivalent |
| Filtering | Separate initial/bias/likelihood cutoffs, currently radial selections in the relevant paths | Add shared, explicit spherical/cubic selection descriptors and apply them consistently |
| Gaussian target | Fourier normalization and Hermitian weights; log-noise normalization | Fixed-noise/free-parameter layout and later a k-dependent covariance with derivatives |
| Posterior plumbing | Generic posterior; current Gaussian path uses `p.back()` for noise | Make noise configuration explicit instead of disguising a fixed parameter as an almost-zero-width prior |
| NUFFT | `NUFFT.h` has grid-templated particle type-1/type-2 operations and position-force machinery | Catalog adapter, reusable workspaces and an independently verified FieldLevel position adjoint |
| MPI | Slab/pencil frontends and distributed model contracts | Preserve both in each new component; avoid replicated full fields or active-coefficient all-gathers |
| Checkpoints | Generic framework has trajectory-boundary checkpoint/restart | Extend to the selected blocked field/scalar sampler and application identities; recent PM pilot does not expose mid-chain restart |
| High-order LPT | `ArbitraryOrder.h` supplies forward machinery | Do not assume it supplies an inference adjoint; it is not a prerequisite for cubic **bias** with 2LPT |

Source pointers: [Framework.h](/Users/hansw/Claude/FML/FML/FieldLevel/Framework.h), [DistributedLPT.h](/Users/hansw/Claude/FML/FML/FieldLevel/DistributedLPT.h), [Frontend.h](/Users/hansw/Claude/FML/FML/FieldLevel/Frontend.h), [Checkpoint.h](/Users/hansw/Claude/FML/FML/FieldLevel/Checkpoint.h), [NUFFT.h](/Users/hansw/Claude/FML/FML/NUFFT/NUFFT.h), [ArbitraryOrder.h](/Users/hansw/Claude/FML/FML/LPT/ArbitraryOrder.h).

The three recent PM mocks establish bounded same-model evidence for 122 active coefficients. They do not validate a galaxy model, full-band inference, or this catalog analysis. Their dense fixed metric and hard-coded two-scalar target are validation prototypes, not production components for this project.

## Mathematical contracts

Use normalized Fourier-series coefficients internally. For a white field s and a fixed reference spectrum at the analysis epoch, construct delta_L=alpha L_fid s and set P_L(k;alpha)=alpha^2 P_fid(k). The existing spectrum interface then uses d ln P/d alpha=2/alpha.

If retaining the earlier log-power coordinate A, **A=2 ln alpha**. A uniform prior in alpha is not uniform or Gaussian in A: include the coordinate Jacobian. In whitened coordinates the unit Gaussian field prior requires no extra power-spectrum determinant. A physical-field parameterization needs its own field-measure factor; do not reuse the 122-mode Jacobian with a new active dimension.

Proposed pipeline:

```
white ICs -> reference-spectrum/amplitude map -> initial filter
          -> padded 2LPT -> displaced matter -> NUFFT density
          -> Eulerian matter filter -> Eulerian operator columns
          -> linear combination with bias coefficients -> likelihood selection
          -> normalized Fourier likelihood + declared priors
```

Start with operator columns delta, centered delta^2, centered K_ij K_ij and laplacian(delta). Compute them from the evolved filtered matter field. Specify the b2 convention, tidal normalization, physical derivative units and all mean subtractions. Copying prior endpoints before matching these conventions is unsafe. The third-order option must include the full chosen cubic basis, including its nonlocal tidal operator, with verified reverse paths; adding delta^3 alone is insufficient. Supporting operator definitions and alternative bias bases are documented in [the companion's Appendix A](https://arxiv.org/html/2403.03220v3).

For independent retained modes, express the target as

```
U = 0.5 sum_k w_k [ |d_k-m_k|^2 / C_k + log(C_k) ]
    + 0.5 ||s||^2 + scalar prior penalties,
C_k = P_epsilon(k) / V.
```

Handle the zero mode, Hermitian boundary planes and Nyquist exclusions explicitly. The baseline Poisson power is derived from the actual catalog number density and transform normalization. Never subtract shot noise from the observed density field. For weighted catalogs, derive the effective shot-noise normalization separately.

For the extended noise option, preserve the distinction between **noise standard deviation** and **noise power**: squaring a k-dependent amplitude changes the covariance. Register positivity/support over all retained modes and differentiate both the residual weighting and the log determinant.

## Implementation sequence and gates

### 0. Analysis contract and data audit

- Pin paper/configuration versions, catalog identifiers/checksums, coordinate origin, periodic wrapping, redshift, Fourier sign/normalization, spectrum/growth convention and sigma8 reporting epoch.
- Obtain the box-1 ICs and required non-amplitude background parameters, if available. If not, use an independently generated known-IC validation dataset for the fixed-IC milestone; label that as methodological validation rather than reproduction of their box-1 result.
- Record the initial filter, Eulerian operator filter and likelihood mask independently. Verify the challenge-specific intermediate filter prescription; do not import the companion's different cutoff ratios without checking.
- Freeze the prior table, including units of higher-derivative coefficients. Audit whether the reference spectrum and growth approximation match the simulation's neutrino/transfer convention.
- Stream catalog ingestion and compute density modes once, with delta_k=Ngal^-1 sum exp(-ik.x) for nonzero unweighted modes in our convention. Compare a small catalog to direct summation; compare power and counts with supplied diagnostics if available.

**Gate:** one manifest and a reproducible data vector. No large catalog download or contacts with authors are performed as part of this planning task.

### 1. Minimal Eulerian forward model and adjoint

- Factor reusable unbiased matter evolution out of the current LPT path while preserving existing Lagrangian-bias behavior as a separate model choice.
- Add grid-generic Eulerian operator evaluation and reverse operations through filtering, products, mean subtraction, tidal projections and matter deposition.
- Introduce explicit immutable filter/noise/parameter-layout descriptors. Preserve current default interfaces behind compatibility adapters.
- Begin with conservative resolved meshes. Test against direct particle Fourier sums and small direct convolutions, analytic single-/two-mode inputs, field/scalar directional derivatives and adjoint inner products.
- Run serial and slab/pencil 1/2/4-rank comparisons from this first component increment.

**Gate:** correct second-order forward/adjoint and baseline fixed-noise target on small meshes. This is the recommended first coding increment.

### 2. Resolution, padding and reusable NUFFT execution

- Separate IC sampling, LPT source/product, displaced-particle and final operator meshes. Existing half-Nyquist restrictions cannot just be removed.
- Implement normalized resampling and its adjoint, plus sufficiently padded polynomial products. The [numerical LEFTfield study](https://arxiv.org/html/2409.10937v2) motivates starting resolutions, but does not replace convergence checks on our implementation.
- Test particle-lattice density, NUFFT tolerance, intermediate filters and all relevant meshes independently at fixed physical cutoffs. Verify positions as well as density/parameter derivatives; a type-2 transform alone is not a position derivative.
- Cache FFT plans, assignment workspaces and kernels within each chain. Preserve bounded communication and slab/pencil ownership for every grid.

**Gate:** numerical changes are small in noise-weighted residuals and produce a predeclared subdominant shift in inferred amplitude on a fixed-IC test. Proposed numerical budget: less than 0.1 posterior SD in the amplitude mean, with Monte Carlo uncertainty accounted for. This is our acceptance target, not a result already achieved.

### 3. First scientific deliverable: fixed-IC one-box analysis

- Infer amplitude and the four baseline bias coefficients while holding the supplied IC realization fixed. Keep the reference Poisson noise fixed in this compatibility configuration.
- Cache operator columns whenever the evolved matter field is unchanged. Bias updates should use their small Gram matrix rather than recompute the forward model.
- Use known-parameter synthetic checks first, then the actual catalog. Inspect bias/amplitude degeneracies and stability under numerical refinement.
- Report a fully marginalized amplitude posterior; a coordinate-dependent joint MAP is an initializer/diagnostic, not the cosmological estimate.

**Deliverable:** amplitude/bias corner plot, traces, data/model/residual fields, residual spectra and a numerical-refinement plot for one box.

### 4. Model robustness while ICs are still fixed

- Add complete cubic Eulerian bias and scale-dependent noise as independent switches, retaining the compatibility configuration unchanged.
- Scan kmax and the three filter roles, separating numerical convergence from changes to the EFT model. Test wrong/simplified models as negative controls on independently generated higher-resolution/N-body tracer mocks.
- Document any informative noise prior and test sensitivity to it; do not silently impose a lower bound to cure poor sampling.
- Retain explicit bias sampling for the challenge's bounded uniform-prior configuration. Analytic Gaussian-prior marginalization is a separate option. A profiled best fit omits determinant/prior-volume terms and is not a substitute for marginalization.

**Gate:** choose and freeze the science configuration and scale-cut rule using validation data. The extension is not validated merely because its interval contains truth or becomes wider.

### 5. Scalable sampler, outputs and restart

- Replace the small dense metric with an FFT-diagonal or otherwise O(D)-memory preconditioner, tested against small exact-reference problems.
- Use field HMC with cached scalar updates. Compare whitened, physical and optional interweaved parameterizations under the same target and actual forward/adjoint cost before choosing a production kernel. Do not assume the PM pilot's cheapest amplitude conditional implies the fastest large-field mixing.
- Extend existing checkpoint machinery to the complete block state: field/scalars, HMC/adaptation state, scalar RNG streams, frozen metric and progress. Rebuild deterministic caches with identity checks.
- Support a wall-time limit and graceful checkpoint at a complete block/trajectory boundary. Test separate-process interruption/restart, including warmup, and reproduce the uninterrupted result at the supported same layout. Changed rank-count/backend restart remains a separate feature.
- Stream scalar diagnostics and predetermined field diagnostics at every retained draw; save full fields/predictive snapshots sparsely under an explicit output budget. Do not thin diagnostic sequences. At this scale it is impractical to copy the 122-coordinate pilot's full-storage strategy blindly.

**Gate:** restart demonstrated before multi-hour chains; no dense D-by-D object, repeated full-grid allocation per force evaluation, or unbounded full-field replication.

### 6. Free-IC one-box posterior

- Validate on smaller independently periodic synthetic volumes, then on low-cutoff pilots in the actual full challenge box. Cropping a periodic catalog does not produce a smaller periodic simulation.
- Increase resolution at fixed physical cutoffs when testing numerical convergence. A lower-cutoff pilot changes the statistical target and is not evidence for final-cutoff mixing.
- Benchmark one full-sized forward/adjoint pair and an entire HMC block before setting production resources. Roughly 0.7 million field degrees of freedom require a different resource plan from the 122-coordinate pilot.
- Start dispersed chains without access to the true field. Monitor amplitude/bias/noise marginals, energy/divergences, selected Fourier coefficients, band powers and fixed field projections. Predeclare production diagnostics; do not claim every field coordinate is validated from a few projections.
- Proposed science gate: rank Rhat<1.01 for the reported scalar parameters, bulk ESS>400, tail ESS>200, no unexplained retained divergences, and amplitude-mean Monte Carlo error below 0.05 posterior SD. Field-diagnostic criteria and run budgets must be frozen before the final run; no extension-until-pass policy.

**Deliverable:** one converged, checkpointable free-IC amplitude posterior with reconstruction and predictive plots, plus numerical/model-sensitivity evidence.

### 7. Ten-box application and final comparison

- Run each eligible box independently with the frozen configuration, preserving unsuccessful runs and declared budgets.
- Report per-box posteriors and scatter, and reproduce the reference's stated ensemble reporting convention. Averaging marginalized posteriors is not the same as multiplying likelihoods or pooling chains into one convergence calculation.
- Keep baseline/extended model comparisons visible. Larger nuisance freedom can change both central values and uncertainty; a narrow interval is not itself a scientific success.
- Any power-spectrum/bispectrum information comparison must match volume, Fourier modes, noise assumptions and nuisance priors. Treat that as a follow-up rather than a prerequisite for the first galaxy-field result.

**Final plots:** per-box amplitude intervals, bias/amplitude corner plots, scale-cut and operator-order stability, initial-field reconstruction/uncertainty, posterior predictive density/residuals and mode-dependent residual spectra. Distinguish same-model calibration from robustness to N-body/HOD mismatch. A ten-box recovery study is useful but not a precise 95% coverage measurement.

## Scale, resources and priorities

Our own dimensional estimate for L=2000 Mpc/h and a cubic Lambda=0.14 h/Mpc band is of order 7e5 independent real nonzero-mode degrees of freedom. The exact count depends on strict boundary/Nyquist conventions. A dense double-precision square matrix would require roughly 4 TB before factorization/workspace. It is ruled out for the production metric.

A minimally resolved latent grid is around 90--96 cells per side; product/evolution grids must be larger and independently converged. Applying the current half-Nyquist restriction by enlarging the *latent* grid alone would waste most sampled dimensions. Separate compact latent storage from padded numerical workspaces. Fixed-basis linear dependence tests, buffer lifetime accounting and cheap scalar updates are higher priorities than adding gravity orders initially.

This is a multi-week development/validation project, not a small follow-on to the laptop PM pilot. Production runtime and hardware requests should be based on measured final-cutoff forward/gradient/block timings and mixing, not on extrapolating the toy wall time. Parallelize independent chains/boxes as well as distributed FFTs once memory/runtime measurements support it.

The immediate order is **contract/data audit -> differentiable Eulerian model -> fixed-IC result and convergence -> robust model/sampler/restart -> free ICs -> ensemble**. RSD, lightcones, survey selection and full cosmological-shape inference remain later applications. The new evolution/tracer/filter/noise/sampler components should be reusable for them.

## Decisions still requiring project information

1. Exact catalog/IC/spectrum files and permission/access to any non-public validation products.
2. Whether an external LEFTfield forward-output comparison is available; it is valuable but not assumed.
3. Available cluster/node memory and intended production wall-time budget, to be set after profiling.
4. Whether the first publication-level target is challenge compatibility, a more flexible amplitude analysis, or a later full-cosmology extension. Recommendation: deliver compatibility first, but assess precision with the robustness configuration.

The initial implementation record below is historical. The current application status and catalog download are recorded above. No galaxy-catalog posterior has been computed. The preceding folder cleanup was committed separately.

## Initial implementation status (17 November 2026)

- Done: periodic catalog Git-tree audit pinned in `beyond2pt/catalog-manifest.json`; no full catalog downloaded.
- Done: grid-generic Eulerian density, centered density squared, centered tidal squared and physical Laplacian, with reverse derivatives in `EulerianBias.h`.
- Done: explicit spherical/cubic matter-band geometry and conservative product-resolution guard. These bands do not yet replace framework mode enumeration.
- Done: analytic field and per-column derivative tests, serial and slab/pencil 1/2/4-rank validation.
- Done: [composed Eulerian LPT model](EULERIAN_LPT.md), amplitude-only spectrum, fixed-noise target with explicit scalar layout and conditional/free-field prior policies. Small Gaussian tracer-field mocks validate the full field/scalar reverse path; they are not discrete galaxy mocks or posterior calibration.
- Done: reusable exact linear-bias likelihood cache and amplitude/bias sampler, independent quadrature/MPI tests, and a [three-mesh fixed-IC pilot](validation/studies/galaxy_fixed_ic/RESULTS.md). Its bulk ESS fails the frozen gate; numerical mean-shift uncertainty does not yet certify the 0.1 SD refinement budget.
- Done: [joint amplitude/bias proposal and separate campaign](validation/studies/galaxy_fixed_ic_joint/RESULTS.md), preserving the original failed pilot. All three small configurations pass scalar mixing and their bounded refinement check, with 1.75–2.40 times the alpha ESS per forward call.
- Done: [streaming periodic catalog/NUFFT observation adapter](PERIODIC_CATALOG.md), weighted/unweighted density and Poisson normalization, internal owner routing, same-layout model mode export, and CSV/HDF5 file conversion. Small direct-sum and slab/pencil MPI verification is recorded separately.
- Done: [PSWF NUFFT matter deposition and matched position adjoint](NUFFT_MATTER.md), with independent particle derivative tests and complete 1LPT/2LPT field/scalar checks on slabs and pencils. The smooth assignment remains the default; stencil-boundary approximation and production tolerance convergence are explicit.
- Done: [compact latent and padded product meshes](COMPACT_MESHES.md), with isometric white-field transfer and its Euclidean transpose, compact observation mode indices and short MPI HMC checks against a fixed padded reference. This reduces sampler field coordinates; total RSS and production mixing are not measured.
- Done: [Eulerian HMC checkpoint/restart adapter](EULERIAN_RESTART.md), fresh-process exact joint/field-only continuation and indexed draw output replay on small slab/pencil fixtures. Existing checkpoint formats retain compatibility.
- Done: [bounded synthetic numerical/resource screen](NUMERICAL_SCREEN.md) at frozen physical cutoffs, with all 17 serial/MPI cases passing their declared screen gates. This does not establish posterior-mean convergence or real-catalog fidelity.
- Done: [FL-7 posterior-aware field metric](EULERIAN_METRIC.md), independent linear-limit/compact/MPI/restart checks and a fixed-budget old/new field-only probe with improved projection diagnostics. Its maximum corrected Rhat=1.023 still needs longer mixing validation.
- Done: [bounded joint field/scalar pilot](validation/studies/joint_pilot/RESULTS.md), four chains with 256 warmup and 1024 retained draws and exact 64-draw restart replay. Its frozen mixing gate is **FAIL**; sampler/coupling diagnosis is required before scaling or claiming marginalized sigma8 convergence. Exact catalog IC/spectrum inputs and initial cubic filtering remain open; real-data and scientifically validated free-IC milestones are not complete.
- Open: exact challenge IC/spectrum/cosmology inputs and intermediate-filter/prior-unit details. Fixed-IC synthetic validation can proceed independently.

The milestones above remain gates. The small forward/adjoint and fixed-noise target checks are implemented. The improved synthetic fixed-IC pilot passes its bounded scalar-mixing/refinement checks. The catalog-to-mode data path is now implemented on small fixtures; application to the actual catalog, catalog-specific numerical/model validation and the real-data/free-IC deliverables remain open.

### Blocked sampler comparison (18 November 2026)

The [blocked field/cached-scalar pilot](validation/studies/blocked_pilot/RESULTS.md)
uses the same synthetic target, four dispersed starts and retained budget; its
frozen eleven-coordinate mixing gate is **FAIL**. Cached/full-target and
finite-difference checks, independent scalar quadrature and exact fresh-process
continuation pass. Further joint exploration work is required before scaling or claiming marginalized sigma8 convergence.
The original failed joint pilot is retained; production MPI blocked-driver support
and real-data/free-IC scientific validation are not established by this experiment.

### Amplitude/field interweaving comparison (18 November 2026)

The [separate interweaving pilot](validation/studies/interweave_pilot/RESULTS.md) adds full-field amplitude rescaling with the correct 64-real-coordinate Jacobian to the unchanged blocked kernels. The frozen eleven-coordinate gate is **FAIL**. Analytic-marginal/unused-direction and shared/compact 1LPT/2LPT tests pass, together with exact restart. Joint mixing remains open; diagnose remaining chain-dependent configurations before scaling.

### Geometry audit (18 November 2026)

[The deterministic geometry audit](validation/studies/geometry_audit/RESULTS.md) finds 124–141 point-potential barriers on nine selected routes after exact bounded-bias profiling. Thirty-two actual-endpoint field/scalar finite differences pass. Likelihood tempering reduces these sampled barriers; next is a separately validated replica-exchange connectivity pilot, not a claim of converged marginalized sigma8.

### Replica-exchange connectivity (18 November 2026)

[The separate likelihood-tempering connectivity pilot](validation/studies/tempering_connectivity/RESULTS.md) uses two six-replica ensembles and 64/256 discarded/measured sweeps. Frozen connectivity gate: **FAIL**; not a posterior-convergence claim. Analytic-Gaussian/prior/target tests and full-ensemble exact restart pass. Next: diagnose ladder overlap and freeze a separate refinement test before a posterior campaign.

### Configurable prior-bridge refinement (18 November 2026)

[The separate configurable prior-bridge test](validation/studies/tempering_bridge/RESULTS.md) runs eleven replicas with four exchange passes and actual-prior-refresh-qualified transport. Frozen connectivity gate: **PASS**. Legacy six-level native continuation and analysis remain byte/statistic-identical; changed layouts reject checkpoints. Next: a separately frozen four-cold-chain posterior campaign.

### Four-cold-chain posterior validation (18 November 2026)

[The separate frozen posterior campaign](validation/studies/tempering_posterior/RESULTS.md) completes four 256/1024 chains with eleven replicas. Posterior gate: **FAIL** (2/11 coordinate gates fail); connectivity: **PASS**. Complete replay, legacy continuation, pause/SIGTERM/stale-summary and exclusive-writer checks pass. Numerical posterior stability, independent-mock calibration and real-catalog scientific validation remain separate.

### Longer four-cold-chain posterior validation (18 November 2026)

[The separate frozen posterior campaign](validation/studies/tempering_long/RESULTS.md) completes four 256/2048 chains with eleven replicas. Posterior gate: **PASS** (0/11 coordinate gates fail); connectivity: **PASS**. Complete replay, legacy continuation, pause/SIGTERM/stale-summary and exclusive-writer checks pass. Numerical posterior stability, independent-mock calibration and real-catalog scientific validation remain separate.

### Posterior numerical-refinement check (18 November 2026)

[The frozen six-case posterior sensitivity check](validation/studies/posterior_refinement/RESULTS.md) is **PASS** on all 8192 existing cold states. Same latent coordinates, data, priors, noise and physical bands. Max paired mean-shift bound: 1.62e-07 posterior SD; max sampled model distance: 1.58e-05. Importance overlap remains adequate; this is not new refined-target MCMC or independent-mock calibration. Source checkpoints are unchanged. Next: independently frozen mock recovery/calibration.

### Independent fixed-truth mock recovery (18 November 2026)

[Both predeclared independent-mock budgets](validation/studies/independent_mocks/RESULTS.md) complete four fresh 256/2048 chains. Computational gate: **PASS**; all outcomes and interval misses preserved. Exact namespace, legacy, data-seed, whole-study pause and eight-chain final checkpoint checks pass. Recovery/interval ranks are descriptive; two fixed-truth mocks are not prior-predictive SBC or coverage calibration.

### Bounded prior sensitivity (18 November 2026)

[Four frozen prior cases on all three completed datasets](validation/studies/prior_sensitivity/RESULTS.md)
pass every overlap/mean-shift precision screen. Amplitude mean shifts are -0.23 to
-0.27 baseline SD for log-amplitude priors, +0.12 to +0.41 SD for nonlinear-bias
regularization. Source chains/checkpoints are unchanged. This measures prior
sensitivity, not coverage; prior-predictive truth controls and a separately frozen
calibration campaign are next.

### Prior-predictive truth controls (18 November 2026)

[Opt-in prior-predictive generation controls](validation/studies/prior_predictive_controls/RESULTS.md)
pass independent scalar/white/noise references, actual Fourier noise/target checks,
three-layout byte-exact legacy trajectories, actual completed-checkpoint reloads
and a four-chain 64-sweep pause/replay smoke. Analytic SBC controls include a
data-ignoring counterexample detected by a likelihood quantity. No long nonlinear
SBC campaign is started; campaign orchestration/Q diagnostics and frozen budgets
are next. No production MPI orchestration or coverage claim.

### Bounded calibration orchestration (18 November 2026)

[Study orchestration and likelihood-Q diagnostics](validation/studies/calibration_runner/RESULTS.md)
pass fresh two-dataset 4x48 controls, actual SIGTERM/lock/resume, immutable identity
and crash/time-budget checks. Both short datasets retain all twelve failed mixing
gates and provisional ranks. The full eight-dataset four-chain 256/2048 pilot is
frozen with a cumulative 16-hour sampling cap, but is **not started**. Next: run
that exact pilot; no nonlinear calibration or production MPI claim yet.

### Completed calibration pilot and stability diagnosis (19 November 2026)

[Eight-dataset pilot](validation/studies/calibration_pilot/RESULTS.md): all fixed
budgets complete; **2/8** pass all twelve-coordinate/transport/divergence gates.
All failures and provisional ranks remain. [Local stability probes](validation/studies/stability_probe/RESULTS.md)
pass derivative/native controls on 96 states. Half step at matched integration
time removes observed local divergences; the current-scalar linear metric alone
worsens dataset 204. Production defaults remain unchanged. Next: separately frozen
half-step chain comparison and further nonlinear-metric/transport diagnosis.

### Paired integrator comparison and mixing audit (19 November 2026)

[The fixed dataset-204 comparison](validation/studies/integrator_comparison/RESULTS.md)
completes two four-chain 256/512 cohorts with actual field-gradient counters and
unchanged target, mass and integration time. Half step removes observed divergences;
all coordinate/cost/transport results and failed gates are retained. Baseline records
exactly replay the original prefix. [Dataset 203's audit](validation/studies/mixing_audit/RESULTS.md)
finds weak cold-end exchange, incomplete refreshed-state returns, selected path
barriers and weak/varying curvature, without evidence for local full-period resonance
at inspected states. Next: separately freeze a bounded cold-end ladder refinement;
no full calibration, real-catalog or production MPI replica claim.

### Cold-end ladder comparison (19 November 2026)

[The separately frozen dataset-203 comparison](validation/studies/ladder_comparison/RESULTS.md)
completes both four-chain 256/512 budgets, with eleven versus thirteen replicas
and stable half-step HMC on both. Failed coordinate gates: 12/12 baseline,
12/12 refined; transport gates fail for both.
All measured work, target identities, replays, failed outcomes and provisional
summaries are retained. This is targeted diagnosis, not nonlinear calibration
or real-catalog validation; production defaults remain unchanged.

### Frozen nonlinear field metric (19 November 2026)

[The rank-eighteen Gauss-Newton local probe](validation/studies/gauss_newton_probe/RESULTS.md)
passes independent operator/adjoint/harmonic controls and its fixed 192-trajectory
screen, with zero divergences and geometric-mean projection jump/call gain 1.23.
[The separate fresh four-chain 256/512 test](validation/studies/metric_comparison/RESULTS.md)
compares against the unchanged cached refined-ladder baseline. Candidate failed
coordinates: 12/12; transport gate: FAIL;
measured divergences: 0. All failures and cost-normalized
outcomes remain. Local jumps are not chain ESS; broader calibration, distributed
metric construction, larger fields and real-catalog application remain open.

### Exact initial-support interweaving (19 November 2026)

[The exact-support coupled move](validation/studies/support_interweave/RESULTS.md)
passes independent analytic-marginal/negative-control, global-rank, prediction/prior,
projector and slab/pencil controls (121 serial; 225 at each 1/2/4 MPI ranks), plus
native identity/restart and real runner controls. The fresh four-chain 256/512
candidate keeps the full 64-coordinate prior and original field metric; only the
rescaling support and matching global-rank Jacobian change. Candidate coordinate
failures: 12/12; transport PASS;
measured divergences 0. Full baseline/target/cost identities
and every failed outcome remain. Wider calibration, larger-field validation and
real-catalog inference remain open.

### Frozen-donor joint field/scalar jumps (19 November 2026)

[The fixed-pool joint kernel](validation/studies/donor_jumps/RESULTS.md)
passes 30 independent native controls, frozen model feasibility, native identity/restart
and real four-chain runner checks. Fresh fixed 256/512 comparison retains the exact-support
rescaling, original field metric and target. Candidate failures: 12/12
original coordinates and 6/6 additional predeclared physical
initial-mode checks; transport False; divergences 0.
Extra donor value evaluations are explicitly counted. All failures and source records remain.
No independent calibration or production-catalog claim follows from this selected-data study.

### Free-IC sampler on the 1000 Mpc/h HOD-model mock (4 December 2026)

Mock generated by the model from known ICs (`example/fixed_ic`, `data=mock`, cubic bias, `bprior=scaled`, kmax 0.1,
Lambda 0.14, mesh 64, d = 262145), so this tests the sampler, not the model. The target is (white field, alpha) with
the eight biases marginalized exactly. The obstacle is the alpha-field ridge: the likelihood sees only alpha s, so at
fixed field alpha has a width of ~0.016, against a posterior width of 0.25.

- **Collapsed Gibbs** (8 chains): alpha = 0.94 +- 0.25, split Rhat 1.35, tau 220-530 iterations.
- **MAMS** (`sample_bias_marginalized_mclmc`, alpha scale 0.02, step 41, acceptance 0.9): the rms change of alpha per
  trajectory grows proportionally to L up to L = 2048 = 4 sqrt(d). Four chains of ~790 trajectories at L = 2048 from
  dispersed Gibbs states gave alpha = 1.02 +- 0.24, split Rhat 1.05, tau 72-86 trajectories, about 4x the ESS per
  CPU-hour of Gibbs (euclid28/31 against euclid21, so the factor is approximate). At L = sqrt(d) it had not mixed
  (Rhat 1.85).
- **Unadjusted MCLMC** with a tuned step (EEVPD 1e-5 to 1e-6) biased alpha by ~30%. Not usable here.
- **Reparametrizations that failed:** s -> alpha^c s, a linear-response shift w = -H_ss^-1 d_alpha grad_s U, and a
  path through fixed-alpha MAPs. All three leave the fixed-field width of alpha at 0.01-0.016. The ridge direction
  depends on the state (|w| = 32-108, pairwise cosines 0.2-0.3 between three states), so no fixed map follows it.

Decision: MAMS with a long trajectory is the free-IC sampler for now. Open: run_mclmc has no checkpoint/restart (the
chains above were continued from their last snapshot with a new seed; with a full velocity refresh per trajectory
that is a valid continuation), only one mock, and no calibration over prior-predictive mocks.
