#ifndef FML_MCMC_ENSEMBLESAMPLER_H
#define FML_MCMC_ENSEMBLESAMPLER_H

// =============================================================================
// Affine-invariant ensemble sampler (Goodman & Weare 2010) as in emcee (Foreman-Mackey et al. 2013), for a
// Posterior (Posterior.h). No proposal covariance to tune: walkers move using the positions of the other walkers.
//
//   * Red-blue updates: every step the walkers are split at random into two halves; each half is updated in
//     parallel (MPI processes and OpenMP threads) using the other half (the complement) as it was, so the ensemble
//     is an exact Markov chain. A move is chosen per walker and step with the given weights (emcee's move mixtures):
//       Stretch    y = c + z (x - c), c a complementary walker, z ~ g(z) ∝ 1/sqrt(z) on [1/a, a]; factor z^(d-1)
//       Walk       y = x + sum_k N_k (c_k - mean c), over walk_subset complementary walkers (0: all)
//       DE         y = x + gamma (c_1 - c_2) + sigma N(0, 1) (differential evolution, ter Braak 2006),
//                  gamma = 2.38 / sqrt(2 d) by default
//       DESnooker  y = x + gamma u (u.(c_1 - c_2)), u the unit vector from c_3 to x (ter Braak & Vrugt 2008);
//                  factor (|y - c_3| / |x - c_3|)^(d-1)
//       KDE        y drawn from a Gaussian kernel density estimate of the complement (Scott's bandwidth),
//                  factor KDE(x) / KDE(y)
//     Points outside the prior or where the likelihood fails are rejected.
//   * Stopping (emcee's recommendation): every check_every steps the integrated autocorrelation time tau of every
//     sampled parameter is estimated (emcee's estimator: the autocorrelation function averaged over walkers,
//     Sokal's window with c = 5); the run stops when the number of steps used is > tau_factor * max tau and every
//     tau changed by < tau_rtol since the last check, or at max_steps (converged() false). burn_in < 0 (default)
//     discards burn_tau * max tau steps at the start (the autocorrelation time is then estimated on all steps),
//     burn_in >= 0 a fixed number.
//   * Start: walkers drawn around the start values from N(start, init_scale^2 C), C = initial_covmat or the
//     diagonal proposal^2, within the prior.
//   * Reproducibility: the random numbers depend only on (seed, step, walker), so a run gives the same result for
//     any number of MPI processes and threads, and a resumed run continues exactly.
//   * Output (output_root, process 0): <root>_1.txt, all walkers after the burn-in in one chain (thinned by thin),
//     .paramnames, .ranges, .summary.txt, .covmat; while running <root>.ensemble_checkpoint (exact walker state) and
//     <root>.ensemble_walkers.txt (every step of every walker) for resume.
//   * Use: many cheap evaluations, strongly correlated or badly scaled posteriors (affine invariance), no covmat at
//     hand. In more than ~20-50 dimensions, or for expensive likelihoods with a good covmat, Sampler/HMC do better.
// =============================================================================

#include <FML/MCMC/Chains.h>
#include <FML/MCMC/Posterior.h>

#include <cstdint>
#include <string>
#include <vector>

namespace FML::MCMC {

    enum class EnsembleMove { Stretch, Walk, DE, DESnooker, KDE };

    struct EnsembleMoveWeight {
        EnsembleMove move = EnsembleMove::Stretch;
        double weight = 1.0;
    };

    struct EnsembleOptions {
        int walkers = 0; // even, >= 2 d (0: max(4 d, 16), rounded up to even)
        std::vector<EnsembleMoveWeight> moves = {{EnsembleMove::Stretch, 1.0}};
        double stretch_a = 2.0;
        int walk_subset = 0;        // 0: all complementary walkers
        double de_gamma = 0.0;      // 0: 2.38 / sqrt(2 d)
        double de_sigma = 1e-5;     // small Gaussian jitter of DE (in parameter units)
        double snooker_gamma = 1.7; // ter Braak & Vrugt
        double kde_bw_factor = 1.0; // times Scott's bandwidth n^(-1/(d+4))

        long max_steps = 100000;  // steps per walker
        int check_every = 500;    // steps between autocorrelation checks
        double tau_factor = 50.0; // stop when steps used > tau_factor * max tau ...
        double tau_rtol = 0.01;   // ... and every tau changed by less than this (relative) since the last check
        long burn_in = -1;        // < 0: burn_tau * max tau; >= 0: fixed number of steps
        double burn_tau = 3.0;
        int thin = 1; // output every thin-th step

        std::vector<std::vector<double>> initial_covmat; // shape of the starting ball (empty: diagonal proposal^2)
        double init_scale = 0.1;                         // size of the starting ball in units of that covariance

        std::uint64_t seed = 1;
        int threads = 0;         // OpenMP threads per process (0: OpenMP's maximum)
        std::string output_root; // empty: no files
        bool checkpoint = true;  // at every check (needs output_root)
        bool resume = false;
        bool verbose = true;
    };

    struct EnsembleResult {
        WeightedChains walkers;         // after the burn-in, one chain per walker (weights 1), not thinned
        WeightedChains posterior;       // all walkers together in one chain, thinned
        std::vector<double> tau;        // autocorrelation time of each sampled parameter (steps)
        std::vector<double> acceptance; // per walker
        long steps = 0;                 // steps per walker
        long burn_in = 0;               // steps discarded
        long n_like = 0;                // likelihood evaluations (all processes)
        bool converged = false;
        double mean_acceptance() const;
        double max_tau() const;
        double effective_samples() const; // walkers * (steps - burn_in) / max tau
    };

    EnsembleResult run_ensemble(const Posterior & post, const EnsembleOptions & options = EnsembleOptions());

    // emcee's integrated autocorrelation time of one parameter: series[walker][step], the normalized
    // autocorrelation function averaged over walkers, tau = 1 + 2 sum_{t=1}^{M} rho(t) with M the smallest window
    // with M >= c tau(M) (Sokal)
    double integrated_autocorr_time(const std::vector<std::vector<double>> & series, double c = 5.0);

} // namespace FML::MCMC

#endif
