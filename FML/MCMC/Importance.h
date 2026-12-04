#ifndef FML_MCMC_IMPORTANCE_H
#define FML_MCMC_IMPORTANCE_H

// =============================================================================
// Importance reweighting of existing chains (Cobaya's post-processing, MontePython's -m IS): the samples of a run
// are given new weights for a changed posterior, without sampling again, and new derived parameters can be added.
//
//   * importance_reweight(chains, post): post is the new posterior. Every row x gets weight w exp(ln P_new(x) +
//     m(x)), with m the "-ln(posterior)" column of the input (that of the old run, on the same convention: Sampler
//     writes ln prior + ln L with flat priors contributing 0, so constants cancel anyway). Its sampled parameters
//     are read from the columns of the same name. Use it to add or replace a likelihood, or change a prior.
//   * importance_add(chains, inputs, delta, ...): the new posterior is the old one times exp(delta(x).loglike),
//     with x the columns named in inputs. Only the new term is computed, and the "-ln(posterior)" column is not
//     used for the weights (it is updated to m - delta). Use it for an extra likelihood or prior, also on chains
//     of other codes. A non-finite delta (or an exception) means zero weight.
//   * Both: rows where the new posterior is zero (outside its prior, likelihood fails) are dropped; derived
//     parameters returned by the new posterior/term replace input columns of the same name or are appended
//     (keep_old_derived = false drops the other derived columns). The new weights are scaled to the old total.
//     One evaluation per row (repeated steps are one row with a weight); rows are spread over the MPI processes
//     (round robin) and OpenMP threads, and every process gets the whole result. The function must be thread
//     safe if threads > 1.
//   * Reliability: the weights only work if the new posterior lies within the old one and is not much narrower.
//     ess_after (Kish's (sum w)^2 / sum w^2) against ess_before shows how many samples are left; the report warns
//     below 10% (or 100). delta_std, the spread of the log-weight change over the old posterior, is large when the
//     new posterior is much narrower (adding BBN to DESI BAO: 10.6, with 24% of the ESS left, still fine). If the
//     ESS collapses, sample the new posterior instead (the reweighted .covmat makes a good proposal).
// =============================================================================

#include <FML/MCMC/Chains.h>
#include <FML/MCMC/Posterior.h>

#include <cstddef>
#include <string>
#include <vector>

namespace FML::MCMC {

    struct ImportanceOptions {
        int threads = 0;              // OpenMP threads per process (0: OpenMP's maximum)
        bool keep_old_derived = true; // keep derived columns of the input that are not recomputed
        bool verbose = true;          // summary on process 0
        int progress_every = 0;       // > 0: report every this many rows evaluated on process 0
    };

    struct ImportanceResult {
        WeightedChains chains;          // reweighted; rows with zero weight removed
        double ess_before = 0.0;        // Kish effective samples of the input
        double ess_after = 0.0;         // ... of the result
        std::size_t evaluated = 0;      // rows evaluated (input rows with weight > 0)
        std::size_t rejected = 0;       // of these, rows where the new posterior is zero
        double delta_mean = 0.0;        // mean of the log-weight change (old weights, accepted rows)
        double delta_std = 0.0;         // its standard deviation
        double weight_fraction_max = 0; // largest single new weight / total new weight
    };

    ImportanceResult importance_reweight(const WeightedChains & chains,
                                         const Posterior & posterior,
                                         const ImportanceOptions & options = ImportanceOptions());

    ImportanceResult importance_add(const WeightedChains & chains,
                                    const std::vector<std::string> & inputs,
                                    const LikelihoodFunction & delta,
                                    const std::vector<std::string> & derived_names = {},
                                    const std::vector<std::string> & derived_labels = {},
                                    const ImportanceOptions & options = ImportanceOptions());

    // One line per quantity on the stream: rows, rejected, ESS before/after, delta mean/std, largest weight
    std::string importance_report(const ImportanceResult & r);

} // namespace FML::MCMC

#endif
