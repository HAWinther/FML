#ifndef FML_MCMC_CHAINS_H
#define FML_MCMC_CHAINS_H

// =============================================================================
// Weighted MCMC chains in the GetDist format: reading, statistics and writing.
//
//   * Files: <root>_1.txt, <root>_2.txt, ... (or a single <root>.txt) with rows "weight -ln(posterior) values...",
//     <root>.paramnames ("name<TAB>label" per column, derived names with a trailing *) and, optionally,
//     <root>.ranges ("name min max", N for no bound). This is what Sampler writes, and what CosmoMC, Cobaya and
//     MontePython (after conversion) write.
//   * Weights may be non-integer (importance-reweighted chains). Rows with zero weight are kept when read.
//   * read_chains: skip removes the start of every chain (GetDist's ignore_rows): skip < 1 is a fraction of the
//     chain's total weight, skip >= 1 a number of rows. thin keeps every thin-th step counting multiplicities
//     (GetDist's thin; integer weights only).
//   * Statistics are over all chains together, weighted: mean, standard deviation, covariance, quantiles (the
//     weighted empirical CDF, linear between rows) and Kish's effective number of samples (sum w)^2 / sum w^2.
//   * write_chains writes the chain files, .paramnames and .ranges; write_chain_summary writes <root>.summary.txt
//     (as Sampler: mean, std, 68% limits per column) and <root>.covmat (non-derived columns).
// =============================================================================

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace FML::MCMC {

    struct ChainColumn {
        std::string name, label;
        bool derived = false;
        double min = std::numeric_limits<double>::quiet_NaN(); // NaN: no bound (".ranges": N)
        double max = std::numeric_limits<double>::quiet_NaN();
    };

    struct ChainReadOptions {
        double skip = 0.0; // < 1: fraction of each chain's weight; >= 1: number of rows (per chain)
        int thin = 1;      // keep every thin-th step, counting multiplicities (integer weights only)
    };

    class WeightedChains {
      public:
        static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

        std::vector<ChainColumn> columns;
        // Per chain c and row k: weight[c][k], minuslogpost[c][k] and values[c][k][column]
        std::vector<std::vector<double>> weight, minuslogpost;
        std::vector<std::vector<std::vector<double>>> values;

        std::size_t n_chains() const { return values.size(); }
        std::size_t n_rows() const;                         // all chains
        std::size_t column(const std::string & name) const; // npos if absent
        void add_chain() {
            weight.emplace_back();
            minuslogpost.emplace_back();
            values.emplace_back();
        }
        void check() const; // consistent sizes; throws otherwise

        double total_weight() const;
        double kish_ess() const; // (sum w)^2 / sum w^2
        std::vector<double> mean() const;
        std::vector<double> stddev() const;
        std::vector<std::vector<double>> covariance(const std::vector<std::size_t> & cols) const;
        double quantile(std::size_t col, double q) const;
    };

    WeightedChains read_chains(const std::string & root, const ChainReadOptions & options = ChainReadOptions());

    // <root>_<i>.txt for every chain, <root>.paramnames and <root>.ranges
    void write_chains(const std::string & root, const WeightedChains & chains);

    // <root>.summary.txt (header lines first, each written after "# ") and <root>.covmat (non-derived columns)
    void write_chain_summary(const std::string & root,
                             const WeightedChains & chains,
                             const std::vector<std::string> & header = {});

} // namespace FML::MCMC

#endif
