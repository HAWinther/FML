#ifndef FML_MCMC_POSTERIOR_H
#define FML_MCMC_POSTERIOR_H

// =============================================================================
// The posterior shared by the sampler (Sampler.h) and the minimizer (Minimizer.h): the sampled parameters with their
// priors, the derived parameters and the likelihood function.
//
//   * Priors: flat within [min, max] for every sampled parameter, optionally times a Gaussian.
//   * Fast/slow parameters: parameters marked fast (likelihood nuisance parameters, cheap to vary because the theory
//     is cached by the likelihood function) must come last; n_slow() is the number of slow ones (all parameters if
//     none or all are fast).
//   * Speed blocks (more than two speeds): speed_block >= 0 puts a parameter in that block (0 the slowest; -1, the
//     default, means 1 if fast and 0 otherwise). Blocks must not decrease along the parameters, and are numbered
//     0 .. n_blocks()-1 in that order (gaps removed); n_slow() = the size of block 0.
//   * measure_block_speeds: the time of an evaluation when only the parameters of one block change (the likelihood
//     can cache what depends on the slower ones), for the oversampling of the samplers and ./mcmc's evaluate.
//   * evaluate(x): ln posterior = ln prior + ln L and the derived parameters; a point outside the prior, or where the
//     likelihood throws or is not finite, has ln posterior = -inf.
//   * GetDist headers: <root>.paramnames (derived names with a *) and <root>.ranges; covmat files in the GetDist
//     format ("# name1 name2 ..." + matrix).
// =============================================================================

#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace FML::MCMC {

    struct SampledParameter {
        std::string name, label;                                  // label: LaTeX for GetDist (without $)
        double start = 0.0, min = 0.0, max = 0.0, proposal = 0.0; // proposal: initial step size (1 sigma)
        bool gaussian_prior = false;
        double prior_mean = 0.0, prior_sigma = 0.0;
        bool fast = false;    // see the header comment (fast parameters must come last)
        int speed_block = -1; // -1: from fast (0 or 1); else the block (0 = slowest; non-decreasing along par)
    };

    // The likelihood part of the posterior: ln L and the derived parameters for a point
    struct LikelihoodResult {
        double loglike = -std::numeric_limits<double>::infinity();
        std::vector<double> derived;
    };
    using LikelihoodFunction = std::function<LikelihoodResult(const std::vector<double> &)>;

    class Posterior {
      public:
        Posterior(std::vector<SampledParameter> params,
                  std::vector<std::string> derived_names,
                  std::vector<std::string> derived_labels,
                  LikelihoodFunction like);

        struct Point {
            double logpost = -std::numeric_limits<double>::infinity();
            double loglike = -std::numeric_limits<double>::infinity();
            std::vector<double> derived;
            bool valid() const { return logpost > -std::numeric_limits<double>::infinity(); }
        };
        Point evaluate(const std::vector<double> & x) const;
        double log_prior(const std::vector<double> & x) const; // -inf outside the box

        size_t dim() const { return par.size(); }
        size_t n_slow() const { return nslow; }
        size_t n_blocks() const { return bstart.size() - 1; }
        size_t block_begin(size_t b) const { return bstart.at(b); } // first parameter of block b
        size_t block_end(size_t b) const { return bstart.at(b + 1); }
        size_t block_of(size_t i) const;
        const std::vector<SampledParameter> & params() const { return par; }
        const std::vector<std::string> & derived_names() const { return dnames; }
        const std::vector<std::string> & derived_labels() const { return dlabels; }
        const std::vector<std::string> & names() const { return all_names; } // sampled then derived
        std::vector<double> start() const;
        std::vector<std::vector<double>> diagonal_covariance() const; // proposal^2 on the diagonal
        const LikelihoodFunction & likelihood() const { return like; }

        void write_paramnames(const std::string & root) const; // <root>.paramnames and <root>.ranges

      private:
        std::vector<SampledParameter> par;
        std::vector<std::string> dnames, dlabels, all_names;
        LikelihoodFunction like;
        size_t nslow = 0;
        std::vector<size_t> bstart; // block b = parameters bstart[b] .. bstart[b+1]-1
    };

    // Seconds per evaluation of post near x when only the parameters of block b change (n evaluations per block, steps
    // of 1e-3 proposal widths within the prior, after one evaluation at x); the first entry is the slowest block
    std::vector<double> measure_block_speeds(const Posterior & post, const std::vector<double> & x, int n = 5);

    // Cholesky factor L (lower) of a symmetric positive-definite matrix; returns false if not positive definite
    bool cholesky(const std::vector<std::vector<double>> & A, std::vector<std::vector<double>> & L);
    // Inverse of a symmetric positive-definite matrix (false if not positive definite)
    bool spd_inverse(const std::vector<std::vector<double>> & A, std::vector<std::vector<double>> & inv);
    // GetDist .covmat ("# name1 name2 ..." + matrix) for the parameters par, matched by name: entries of parameters
    // not in the file are zero except the diagonal proposal^2 (their names in missing); parameters of the file that
    // are not sampled are ignored.
    std::vector<std::vector<double>> read_covmat(const std::string & file,
                                                 const std::vector<SampledParameter> & par,
                                                 std::vector<std::string> & missing);

    // The same with other names for the parameters (aliases: name in the file -> our name, e.g. CosmoMC/Cobaya's
    // omegabh2 -> omega_b; an exact name in the file wins over an alias) and a report of the matching. Checks: no
    // name twice, a square, finite, symmetric matrix (to 1e-6 relative; symmetrized), and a positive-definite
    // result (else std::runtime_error saying which parameters make it singular).
    struct CovmatMatch {
        std::vector<std::string> matched;                         // our names found in the file (directly or by alias)
        std::vector<std::pair<std::string, std::string>> aliased; // (name in the file, our name)
        std::vector<std::string> missing;                         // ours not in the file (diagonal proposal^2)
        std::vector<std::string> ignored;                         // in the file, not sampled
    };
    std::vector<std::vector<double>> read_covmat(const std::string & file,
                                                 const std::vector<SampledParameter> & par,
                                                 CovmatMatch & match,
                                                 const std::vector<std::pair<std::string, std::string>> & aliases = {});
    void write_covmat(const std::string & file,
                      const std::vector<SampledParameter> & par,
                      const std::vector<std::vector<double>> & C);

} // namespace FML::MCMC

#endif
