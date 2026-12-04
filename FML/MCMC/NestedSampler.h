#ifndef FML_MCMC_NESTEDSAMPLER_H
#define FML_MCMC_NESTEDSAMPLER_H

// =============================================================================
// Nested sampling (Skilling 2006) for the Bayesian evidence Z = int L(x) pi(x) dx and posterior samples, for a
// Posterior (Posterior.h). New live points are drawn as in PolyChord (Handley, Hobson & Lasenby 2015): slice sampling
// in the unit hypercube of the prior, along directions whitened by the covariance of the live points.
//
//   * Prior: the Posterior's priors, normalized: flat on [min, max], or a Gaussian truncated to [min, max]
//     (gaussian_prior). Sampling works in the unit hypercube u, x = prior_transform(u) (inverse CDF per parameter),
//     so Z is the evidence for exactly these priors. The likelihood is Posterior::likelihood() (ln L; a failing or
//     non-finite likelihood counts as L = 0).
//   * Algorithm: n_live points drawn from the prior. Each iteration removes the batch lowest-L live points (their
//     shells have ln X shrinking by 1/n for n live points at the time, n = n_live, n_live - 1, ...) and draws batch
//     new points with L above the highest removed one: each starts at a random live point above it and makes
//     num_repeats slice-sampling steps (Neal 2003: stepping out and shrinking) along the columns of L R, with L the
//     Cholesky factor of the live points' covariance and R a random rotation cycled through. Several points per
//     iteration let MPI processes and OpenMP threads work in parallel; the varying number of live points is in the
//     volume bookkeeping, so the result is unbiased for any batch (batch << n_live keeps the steps efficient).
//   * Stopping: when the evidence still in the live points (X times their mean L) is below precision times the
//     evidence so far; the live points are then added as the last shells (n_live, ..., 1).
//   * Errors: ln Z and its error from n_sims simulations of the volume shrinkage (t ~ Beta(n, 1) per shell),
//     which includes the varying number of live points; the information H = int P ln(P/pi) is also given
//     (sqrt(H / n_live) is Skilling's estimate of the error).
//   * Reproducibility: the random numbers of a new point depend only on (seed, iteration, index in the batch), so a
//     run gives the same result for any number of MPI processes and threads with the same batch, and a resumed run
//     continues exactly as an uninterrupted one.
//   * Output (output_root, process 0): <root>_1.txt, the posterior as one weighted GetDist chain (dead and final
//     live points; weights p_i = L_i dX_i / Z scaled to a maximum of 1; -ln P = -(ln L + ln prior) as Sampler, so
//     the chain can be reweighted, Importance.h), <root>.paramnames, .ranges, .summary.txt, .covmat, and
//     <root>.evidence.txt (ln Z, its error, H, numbers of points and evaluations). Checkpoints
//     <root>.nested_checkpoint.
//   * Clustering (as PolyChord, on by default): every n_live / batch iterations the live points of each cluster are
//     split into the connected components of their k-nearest-neighbour graph (in coordinates whitened by the
//     cluster), if k = max(5, d + 1) and 2k give the same partition and no piece has fewer than cluster_min points.
//     Every cluster keeps its own expected volume X_c (shrinking by 1/n_c per death in it; at a split the children
//     get X_c m_j / n_c); a new point goes to a cluster with probability X_c / sum X (uniform sampling of the
//     constrained prior), starts from one of its live points and uses its whitening. Separated modes then keep the
//     right share of live points, and every final cluster has its own (local) evidence. The simulated errors draw
//     the shrinkage per cluster and Dirichlet(m_1, ...) volume fractions at the splits.
//   * Limits: no fast/slow speed hierarchy. Defaults as PolyChord: n_live = 25 d, num_repeats = 5 d, precision 0.001.
// =============================================================================

#include <FML/MCMC/Chains.h>
#include <FML/MCMC/Posterior.h>

#include <cstdint>
#include <string>
#include <vector>

namespace FML::MCMC {

    struct NestedOptions {
        int n_live = 0;          // 0: 25 d
        int num_repeats = 0;     // slice-sampling steps per new point (0: 5 d)
        double precision = 1e-3; // stop when the evidence in the live points is below precision * Z
        int batch = 0;           // points replaced per iteration (0: MPI processes x threads, at most n_live / 10)
        int threads = 0;         // OpenMP threads per process (0: OpenMP's maximum)
        std::uint64_t seed = 1;
        int n_sims = 200;         // simulations of the volume shrinkage for the error of ln Z
        long max_iterations = 0;  // 0: no limit (else stop there, converged = false)
        std::string output_root;  // empty: no files
        bool checkpoint = true;   // write <root>.nested_checkpoint (needs output_root)
        int checkpoint_every = 0; // iterations between checkpoints (0: about n_live / batch)
        bool resume = false;      // continue from <root>.nested_checkpoint if present
        bool verbose = true;      // progress on process 0
        int print_every = 0;      // iterations between progress lines (0: about n_live / batch)
        bool clustering = true;   // cluster the live points (see the header); false: one cluster
        int cluster_min = 0;      // smallest cluster that may split off (0: max(d + 2, 5) live points)
    };

    struct NestedResult {
        double logZ = 0.0;        // ln evidence (expected shrinkage)
        double logZ_err = 0.0;    // standard deviation over the simulated shrinkages
        double information = 0.0; // H = sum p ln(L / Z), in nats
        long iterations = 0;      // batches
        long n_dead = 0;          // points removed before the final live points
        long n_like = 0;          // likelihood evaluations (all processes)
        bool converged = false;   // the precision criterion was met (not max_iterations)
        WeightedChains posterior; // one weighted chain: sampled parameters then derived
        // Clusters: the leaves of the splits (clusters never split, also those that died out when their mode's
        // likelihood stayed below the threshold), their ln Z (local evidences, adding up to Z) with errors, the number
        // of splits, and the cluster of every row of posterior (e.g. to separate the modes)
        int n_clusters = 1, n_splits = 0;
        std::vector<int> cluster_ids;
        std::vector<double> cluster_logZ, cluster_logZ_err;
        std::vector<int> posterior_cluster;
    };

    // Unit hypercube -> parameters: flat on [min, max] or the Gaussian prior truncated to [min, max]
    std::vector<double> prior_transform(const Posterior & post, const std::vector<double> & u);

    NestedResult run_nested(const Posterior & post, const NestedOptions & options = NestedOptions());

} // namespace FML::MCMC

#endif
