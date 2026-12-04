#ifndef FML_MCMC_SAMPLER_H
#define FML_MCMC_SAMPLER_H

// =============================================================================
// Adaptive Metropolis-Hastings sampler with several chains and a Gelman-Rubin convergence test.
//
//   * Posterior (priors, likelihood, derived parameters, fast/slow split): Posterior.h.
//   * Proposal: multivariate Gaussian, or (options.proposal = RandomDirection) the CosmoMC/Cobaya mixture along
//     random directions (ProposalKind). During the burn-in it adapts (Haario, Saksman & Tamminen 2001): every
//     adapt_every steps the covariance is re-estimated from the chain so far, scaled by (2.38^2/d) s, and the
//     scale s is tuned towards an acceptance rate of 0.25 (Roberts & Rosenthal; 0.35 for RandomDirection,
//     options.target_acceptance). At the end of the burn-in the
//     covariance of all chains together is frozen, so the sampling phase is an exact Markov chain.
//   * Initial proposal: diagonal with the given step sizes, or options.initial_covmat (e.g. the .covmat of an
//     earlier run, or one from a Fisher/Hessian estimate), which makes the burn-in much shorter. With
//     hessian_covmat the sampler finds the best fit (Minimizer.h) and uses the inverse Hessian there.
//   * MPI (make USE_MPI=true, mpirun -np N): the chains are distributed over the processes (chain i on process
//     i mod N, N <= chains); the burn-in covariance, R-1 and the results are combined over all processes,
//     and after run() every process holds all chains. Only process 0 writes files and prints.
//   * The chains of a process advance in rounds of check_every steps, in parallel (OpenMP). After each round of the
//     sampling phase the Gelman-Rubin statistic R-1 is computed from the post-burn-in samples as CosmoMC and
//     Cobaya do (the largest eigenvalue of W^-1 B, W the mean of the chain covariances, B the covariance of the
//     chain means; 1 chain: infinite); the run stops when R-1 < Rminus1_stop and every chain has min_samples
//     samples (converged() is then true), or after max_steps steps per chain (with a warning). Optional extra
//     criteria: Rminus1_cl_stop (the chains agree on the tails, as Cobaya) and min_ess (effective sample size,
//     Diagnostics.h; the stopping rule for a single chain).
//   * Fast/slow method: Lewis (2013), https://arxiv.org/abs/1304.4473;
//     reference implementation https://github.com/cmbant/CosmoMC (method reference, not a code port).
//   * Fast/slow parameters (Lewis 2013, as CosmoMC): parameters marked fast (likelihood nuisance parameters, cheap
//     to vary because the theory is cached) come last. Each step is one slow update followed by oversample_fast
//     updates of the fast ones only. The slow update draws only the slow coordinates (L z with z_fast = 0, L the
//     lower-triangular Cholesky factor of the proposal covariance: the slow parameters move with their covariance
//     and the fast ones along their regression on them), so its step size is set by the number of slow
//     parameters, not by all of them; the fast updates use z_slow = 0 (the fast parameters with their
//     conditional covariance given the slow ones) and have their own scale. Both scales are tuned to 25%
//     acceptance in the burn-in. One row per step is stored.
//   * Checkpoints (output_root set): after every round each chain writes <root>_<i>.txt (its samples so far) and
//     <root>_<i>.checkpoint (its full state: position, proposal, scales, counters, burn-in history, random
//     generator); with resume = true a run continues from these (any number of MPI processes).
//   * A point where the posterior cannot be evaluated (exception, NaN, outside the prior) is rejected.
//   * Output (GetDist format): <root>_<i>.txt with "weight -ln(posterior) params derived" per distinct sample
//     of chain i after the burn-in, <root>.paramnames, <root>.ranges, <root>.covmat (covariance of the samples) and a
//     summary <root>.summary.txt (means, standard deviations, 68% limits, best fit, acceptance, R-1). The
//     .paramnames and .ranges are written when the run starts, so the chains of an interrupted run can be read.
// =============================================================================

#include <FML/MCMC/Posterior.h>
#include <FML/MCMC/Diagnostics.h>
#include <FML/MCMC/Minimizer.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace FML::MCMC {

    // Shape of the Metropolis-Hastings proposal y = x + sqrt(scale) L z (L: Cholesky factor of the proposal covariance)
    //   Gaussian:        z ~ N(0, 1) in the coordinates being updated.
    //   RandomDirection: as CosmoMC/Cobaya, z = r u: u cycles through the columns of a random orthonormal basis
    //                    (a new basis every n steps, n the number of coordinates updated) and the length r is an
    //                    exponential with probability 1/3, else sqrt(chi^2_min(n,2)) (heavier tail and more mass
    //                    near zero, so more robust to a misestimated proposal width). r is normalized so that
    //                    E|z|^2 = n as for the Gaussian, so scale and covariance mean the same for both.
    enum class ProposalKind { Gaussian, RandomDirection };

    // State of a run after a round of check_every steps, for SamplerOptions::callback and the .progress file
    struct SamplerProgress {
        bool burn_in = false;    // still in the burn-in
        long steps = 0;          // steps per chain so far (including the burn-in)
        long samples = 0;        // post-burn-in steps per chain
        double acceptance = 0.0; // of the slow updates (burn-in: so far; sampling: of the sampling phase)
        double Rminus1 = 0.0;    // inf during the burn-in and with one chain
        double Rminus1_cl = 0.0; // NaN unless Rminus1_cl_stop > 0
        double min_ess = 0.0;    // NaN unless min_ess > 0
        double seconds = 0.0;    // since run() started
    };

    struct SamplerOptions {
        int chains = 4;
        int threads = 0;    // 0: one per chain (bounded by OpenMP's maximum)
        int burn_in = 2000; // steps per chain with adaptation, discarded
        int adapt_every = 100;
        int check_every = 1000; // steps per chain between convergence checks
        int min_samples = 4000; // post-burn-in steps per chain before the run may stop
        int max_steps = 100000; // total steps per chain (including the burn-in)
        double Rminus1_stop = 0.01;
        std::uint64_t seed = 1;
        std::string output_root; // empty: no files
        bool verbose = true;
        std::vector<std::vector<double>> initial_covmat; // d x d proposal covariance at the start (empty: diagonal)
        int oversample_fast = 4;                         // fast-only updates per step (if there are fast parameters)

        // Speed blocks (Posterior: SampledParameter::fast / speed_block) and dragging (Lewis 2013, Neal 2005)
        //   oversample: updates per step of each block (entry 0, the slowest block, is ignored: 1); empty:
        //   oversample_fast for every faster block. An update of block b draws the coordinates of b in L z only, so
        //   the parameters of b move with their covariance and the faster ones along their regression on them; a
        //   block with 0 updates is drawn together with the slower one before it.
        //   measure_speeds: before the burn-in, time evaluations that change one block only
        //   (measure_block_speeds) and set oversample[b] = max(1, round((t_0 / t_b)^oversample_power)) (as Cobaya).
        //   drag: each slow proposal y = x + v (v = L z with z in the slow block) is dragged: drag_steps - 1 updates
        //   of all faster parameters under pi_i(y) ~ pi(y)^(1 - i/n) pi(y + v)^(i/n), then the proposal (y_n + v) is
        //   accepted with exp of the mean of ln pi(y_i + v) - ln pi(y_i) along the path (Neal 2005). Two
        //   evaluations per intermediate step (old and new slow point: a likelihood caching two theories makes both
        //   cheap); no separate fast updates. drag_steps 0: max(2, oversample of block 1).
        std::vector<int> oversample;
        bool measure_speeds = false;
        double oversample_power = 0.4;
        bool drag = false;
        int drag_steps = 0;
        bool checkpoint = true; // write chains and checkpoints after every round (needs output_root)
        bool resume = false;    // continue from <output_root>_<i>.checkpoint if present for every chain

        // Extra stopping criteria (all that are enabled must hold, together with min_samples and R-1)
        // Tails, as Cobaya's Rminus1_cl_stop/Rminus1_cl_level: for every sampled parameter, the standard deviation
        // over the chains of the lower and of the upper bound of the central Rminus1_cl_level interval, divided by
        // the parameter's standard deviation (sqrt of the mean of the chain variances), must be < Rminus1_cl_stop.
        // <= 0: not checked (Cobaya's default is 0.2). Needs at least 2 chains.
        double Rminus1_cl_stop = 0.0;
        double Rminus1_cl_level = 0.95;
        // Effective sample size: the smallest of the bulk and tail ESS (Diagnostics.h, all chains together) over
        // the sampled parameters must be >= min_ess. <= 0: not checked. With a single chain (no R-1) this is the
        // stopping rule: R-1 and Rminus1_cl are then skipped and the chain's two halves are compared.
        double min_ess = 0.0;

        // Proposal shape (see ProposalKind) and the acceptance rate the burn-in tunes the scales to
        // (<= 0: 0.25 for Gaussian, 0.35 for RandomDirection)
        ProposalKind proposal = ProposalKind::Gaussian;
        double target_acceptance = 0.0;

        // Initial proposal from the curvature at the maximum (MontePython's inverse Fisher matrix): before the
        // burn-in, find the best fit with a Minimizer (hessian_minimizer options) and use the inverse of the Hessian
        // of -ln P there as initial_covmat (written to <output_root>.hessian.covmat). If the Hessian is not positive
        // definite its diagonal is used, with a warning. Not with initial_covmat; skipped when resuming.
        // Monitoring and robustness
        //   progress_file: <output_root>.progress, one line per round (as Cobaya's): steps, samples, acceptance,
        //   R-1, R-1(cl), min ESS, seconds. callback: called on every process after every round (burn-in and
        //   sampling) with the same SamplerProgress; returning false on any process stops the run (converged() is
        //   then false). max_tries: in the sampling phase a chain that rejects more than this many slow proposals in
        //   a row is stuck (e.g. on a spike of the posterior), and the run stops with an error naming it
        //   (0: max(1000, 40 d); Cobaya's 40 d is too tight for whole-vector Gaussian proposals, which at 10%
        //   acceptance reject 40 in a row now and then; < 0: never). An exception in a chain (not one of the
        //   likelihood, which counts as a rejection) stops every process with that message instead of terminating.
        bool progress_file = true;
        std::function<bool(const SamplerProgress &)> callback;
        long max_tries = 0;

        bool hessian_covmat = false;
        MinimizerOptions hessian_minimizer = [] {
            MinimizerOptions m;
            m.starts = 1;
            return m;
        }();
    };

    class Sampler {
      public:
        explicit Sampler(Posterior posterior, SamplerOptions options = SamplerOptions());
        Sampler(std::vector<SampledParameter> params,
                std::vector<std::string> derived_names,
                std::vector<std::string> derived_labels,
                LikelihoodFunction like,
                SamplerOptions options = SamplerOptions())
            : Sampler(
                  Posterior(std::move(params), std::move(derived_names), std::move(derived_labels), std::move(like)),
                  options) {}
        Sampler(const Sampler &) = delete; // par refers to post
        Sampler & operator=(const Sampler &) = delete;
        void run();

        // Results (post-burn-in samples of all chains, equal weights per step)
        std::vector<double> mean() const; // sampled then derived
        std::vector<double> stddev() const;
        std::vector<std::vector<double>> covariance() const; // sampled parameters only
        double Rminus1() const { return R1; }
        // Tail convergence (see SamplerOptions::Rminus1_cl_stop) and smallest bulk/tail ESS of the sampled
        // parameters at the last check (NaN if the criterion was not enabled)
        double Rminus1_cl() const { return R1cl; }
        double min_ess() const { return ess_min; }
        // The best fit found for options.hessian_covmat (empty x otherwise)
        const MinimizerResult & hessian_best_fit() const { return hessian_fit; }
        // Explicit post-run rank-normalized diagnostics; sampled and derived columns.
        ChainDiagnostics diagnostics(std::size_t column) const;
        bool converged() const { return converged_flag; } // R-1 < Rminus1_stop with min_samples (not max_steps)
        bool stopped_by_callback() const { return callback_stop; }
        // Updates per step of each speed block (after measure_speeds: the measured choice) and the measured seconds
        // per evaluation of each block (empty without measure_speeds)
        const std::vector<int> & oversampling() const { return over; }
        const std::vector<double> & block_seconds() const { return tblock; }
        double acceptance() const;
        std::vector<double> best_fit() const { return best; } // sampled then derived
        double best_loglike() const { return best_ll; }
        double best_logpost() const { return best_lp; }
        long n_samples() const; // post-burn-in steps, all chains
        const std::vector<std::string> & names() const { return post.names(); }
        // Equal-weight samples (rows: sampled then derived) of chain i
        const std::vector<std::vector<double>> & samples(int chain) const { return chains[chain].rows; }
        double log_prior(const std::vector<double> & x) const { return post.log_prior(x); } // -inf outside the box
        const Posterior & posterior() const { return post; }

      private:
        struct Chain {
            int index = 0; // global chain number (0 .. chains-1)
            std::vector<double> x, derived;
            double lp = 0.0, ll = 0.0;
            std::vector<std::vector<double>> history; // all states (sampled params), for adaptation
            std::vector<std::vector<double>> rows;    // post-burn-in states incl. derived
            std::vector<double> rows_lp;
            long steps = 0, accepted = 0, accepted_sampling = 0, steps_sampling = 0, accepted_window = 0;
            // blocks 1 .. nb-1 (index b - 1): scale, updates, accepted, accepted since the last adaptation
            std::vector<double> bscale;
            std::vector<long> bsteps, baccepted, bwindow;
            long reject_streak = 0, max_streak = 0; // consecutive rejected slow proposals (sampling phase)
            double scale = 1.0;                     // of the slow (block 0) updates
            bool frozen = false;                    // burn-in over, proposal frozen
            std::vector<std::vector<double>> L;     // Cholesky factor of the proposal covariance
            std::mt19937_64 rng;
            // RandomDirection proposal: current orthonormal basis (rows: coordinates, columns: directions) and the
            // next column, for the main (slow or all parameters) and the fast-only updates
            std::vector<std::vector<std::vector<double>>> basis; // per block
            std::vector<std::size_t> basis_next;
            std::vector<double> best_x, best_derived;
            double best_lp = -std::numeric_limits<double>::infinity(), best_ll = 0.0;
        };

        Posterior post;
        const std::vector<SampledParameter> & par; // post.params()
        SamplerOptions opt;
        std::vector<Chain> chains;
        double R1 = std::numeric_limits<double>::infinity();
        double R1cl = std::numeric_limits<double>::quiet_NaN();
        double ess_min = std::numeric_limits<double>::quiet_NaN();
        MinimizerResult hessian_fit;
        bool converged_flag = false, callback_stop = false;
        std::vector<double> best;
        double best_ll = -std::numeric_limits<double>::infinity(), best_lp = -std::numeric_limits<double>::infinity();

        void init_chain(Chain & c, int index);
        void advance(Chain & c, int n_steps, bool burn);
        void adapt(Chain & c) const;
        void set_proposal(Chain & c, const std::vector<std::vector<double>> & cov) const;
        double gelman_rubin() const;
        double gelman_rubin_cl() const; // tail criterion (Rminus1_cl_stop)
        double smallest_ess() const;    // min over sampled parameters of min(bulk, tail) ESS
        void update_convergence();      // R1, R1cl, ess_min from the samples so far (collective)
        bool stop_ok(long samples_per_chain) const;
        double target_acceptance() const;
        void hessian_proposal(); // options.hessian_covmat (collective)
        void write_output() const;
        void gather_chains(); // MPI: every process gets all chains (in global order)
        bool is_root() const;
        size_t n_slow = 0;                       // parameters 0..n_slow-1 are slow, the rest fast
        size_t nb = 1;                           // speed blocks
        std::vector<int> over;                   // updates per step of each block
        std::vector<double> tblock;              // measured seconds per evaluation of each block
        int drag_n = 0;                          // interpolation steps of dragging (0: no dragging)
        bool mh_update(Chain & c, size_t block); // one Metropolis-Hastings update of a block; true if accepted
        bool drag_update(Chain & c);             // a dragged slow update; true if accepted
        size_t z_end(size_t block) const;        // coordinates drawn by an update of block: block_begin .. z_end
        void init_blocks(Chain & c) const;
        void write_chain_file(const Chain & c, const std::string & file) const;
        void write_checkpoint(const Chain & c) const;
        bool load_checkpoint(Chain & c, int index); // sets over from the checkpoint
    };

} // namespace FML::MCMC

#endif
