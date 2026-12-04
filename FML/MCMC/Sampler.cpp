#include <FML/MCMC/Sampler.h>
#include <FML/MCMC/Parallel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace FML::MCMC {

    namespace {
        constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

        std::vector<std::vector<double>>
        sample_cov(const std::vector<std::vector<double>> & xs, size_t from, size_t d) {
            std::vector<double> m(d, 0.0);
            const size_t n = xs.size() - from;
            for (size_t k = from; k < xs.size(); k++)
                for (size_t i = 0; i < d; i++)
                    m[i] += xs[k][i] / n;
            std::vector<std::vector<double>> c(d, std::vector<double>(d, 0.0));
            for (size_t k = from; k < xs.size(); k++)
                for (size_t i = 0; i < d; i++)
                    for (size_t j = 0; j < d; j++)
                        c[i][j] += (xs[k][i] - m[i]) * (xs[k][j] - m[j]) / (n - 1);
            return c;
        }

        // Random orthonormal n x n matrix (Gram-Schmidt of Gaussian columns: every column is uniform on the sphere)
        std::vector<std::vector<double>> random_rotation(std::size_t n, std::mt19937_64 & rng) {
            std::normal_distribution<double> N(0.0, 1.0);
            std::vector<std::vector<double>> Q(n, std::vector<double>(n));
            for (std::size_t k = 0; k < n; k++) {
                for (int attempt = 0;; attempt++) {
                    for (std::size_t i = 0; i < n; i++)
                        Q[i][k] = N(rng);
                    for (int pass = 0; pass < 2; pass++) // twice: modified Gram-Schmidt with reorthogonalization
                        for (std::size_t j = 0; j < k; j++) {
                            double dot = 0.0;
                            for (std::size_t i = 0; i < n; i++)
                                dot += Q[i][j] * Q[i][k];
                            for (std::size_t i = 0; i < n; i++)
                                Q[i][k] -= dot * Q[i][j];
                        }
                    double norm = 0.0;
                    for (std::size_t i = 0; i < n; i++)
                        norm += Q[i][k] * Q[i][k];
                    norm = std::sqrt(norm);
                    if (norm > 1e-8 || attempt > 100) {
                        for (std::size_t i = 0; i < n; i++)
                            Q[i][k] /= norm;
                        break;
                    }
                }
            }
            return Q;
        }

        // Length of a RandomDirection step: exponential with probability 0.33 (as CosmoMC/Cobaya), else
        // sqrt(chi^2) with min(n, 2) degrees of freedom; normalized to E[r^2] = n
        double random_direction_length(std::size_t n, std::mt19937_64 & rng) {
            std::uniform_real_distribution<double> U(0.0, 1.0);
            const double k = double(std::min<std::size_t>(n, 2));
            const double r = U(rng) < 0.33 ? std::exponential_distribution<double>(1.0)(rng) :
                                             std::sqrt(std::chi_squared_distribution<double>(k)(rng));
            return r * std::sqrt(double(n) / (0.33 * 2.0 + 0.67 * k));
        }

        // Quantile of sorted values (linear interpolation between order statistics)
        double sorted_quantile(const std::vector<double> & v, double q) {
            if (v.empty())
                return 0.0;
            const double pos = q * double(v.size() - 1);
            const std::size_t i = std::size_t(std::floor(pos));
            if (i + 1 >= v.size())
                return v.back();
            return v[i] + (pos - double(i)) * (v[i + 1] - v[i]);
        }
    } // namespace

    Sampler::Sampler(Posterior posterior, SamplerOptions options)
        : post(std::move(posterior)), par(post.params()), opt(options) {
        if (opt.chains < 1 || opt.burn_in < 0 || opt.check_every < 1 || opt.adapt_every < 1)
            throw std::invalid_argument("Sampler: invalid options");
        if (opt.max_steps <= opt.burn_in)
            throw std::invalid_argument("Sampler: max_steps must be larger than burn_in (no samples otherwise)");
        if (opt.chains < Parallel::size())
            throw std::invalid_argument("Sampler: fewer chains than MPI processes");
        n_slow = post.n_slow();
        nb = post.n_blocks();
        if (opt.oversample_fast < 0)
            throw std::invalid_argument("Sampler: oversample_fast must be >= 0");
        if (!opt.oversample.empty() && opt.oversample.size() != nb)
            throw std::invalid_argument("Sampler: oversample needs one entry per speed block (" + std::to_string(nb) +
                                        ")");
        over.assign(nb, opt.oversample_fast);
        over[0] = 1;
        for (size_t b = 1; b < nb && !opt.oversample.empty(); b++) {
            if (opt.oversample[b] < 0)
                throw std::invalid_argument("Sampler: oversample must be >= 0");
            over[b] = opt.oversample[b];
        }
        if (!(opt.oversample_power >= 0.0))
            throw std::invalid_argument("Sampler: oversample_power must be >= 0");
        if (opt.drag) {
            if (nb < 2)
                throw std::invalid_argument("Sampler: drag needs fast parameters (a second speed block)");
            if (opt.drag_steps < 0)
                throw std::invalid_argument("Sampler: drag_steps must be >= 0");
            drag_n = opt.drag_steps > 0 ? opt.drag_steps : std::max(2, over[1]);
        }
        if (opt.resume && opt.output_root.empty())
            throw std::invalid_argument("Sampler: resume needs output_root");
        if (opt.Rminus1_cl_stop > 0.0 && !(opt.Rminus1_cl_level > 0.0 && opt.Rminus1_cl_level < 1.0))
            throw std::invalid_argument("Sampler: Rminus1_cl_level must be in (0, 1)");
        if (opt.target_acceptance >= 1.0)
            throw std::invalid_argument("Sampler: target_acceptance must be < 1");
        if (opt.hessian_covmat && !opt.initial_covmat.empty())
            throw std::invalid_argument("Sampler: hessian_covmat and initial_covmat are exclusive");
        if (!opt.initial_covmat.empty()) {
            std::vector<std::vector<double>> L;
            bool ok = opt.initial_covmat.size() == par.size();
            for (const auto & r : opt.initial_covmat)
                ok = ok && r.size() == par.size();
            if (!ok || !cholesky(opt.initial_covmat, L))
                throw std::invalid_argument("Sampler: initial_covmat must be a positive-definite d x d matrix");
        }
    }

    bool Sampler::is_root() const { return Parallel::rank() == 0; }

    double Sampler::target_acceptance() const {
        if (opt.target_acceptance > 0.0)
            return opt.target_acceptance;
        return opt.proposal == ProposalKind::RandomDirection ? 0.35 : 0.25;
    }

    void Sampler::set_proposal(Chain & c, const std::vector<std::vector<double>> & cov) const {
        std::vector<std::vector<double>> L;
        if (cholesky(cov, L))
            c.L = L; // otherwise keep the previous proposal
    }

    void Sampler::init_chain(Chain & c, int index) {
        const size_t d = par.size();
        std::seed_seq seq{opt.seed, std::uint64_t(index), std::uint64_t(0x9e3779b97f4a7c15ULL)};
        c.rng.seed(seq);
        init_blocks(c);
        std::normal_distribution<double> N(0.0, 1.0);
        c.index = index;
        std::vector<std::vector<double>> cov(d, std::vector<double>(d, 0.0));
        for (size_t i = 0; i < d; i++)
            cov[i][i] = par[i].proposal * par[i].proposal;
        if (!opt.initial_covmat.empty())
            cov = opt.initial_covmat;
        set_proposal(c, cov);
        for (int tries = 0; tries < 1000; tries++) {
            std::vector<double> x(d);
            for (size_t i = 0; i < d; i++)
                x[i] = std::clamp(par[i].start + 0.5 * par[i].proposal * N(c.rng), par[i].min, par[i].max);
            const auto pt = post.evaluate(x);
            if (!pt.valid())
                continue;
            c.x = x;
            c.derived = pt.derived;
            c.ll = pt.loglike;
            c.lp = pt.logpost;
            c.best_x = x;
            c.best_derived = pt.derived;
            c.best_lp = c.lp;
            c.best_ll = c.ll;
            return;
        }
        throw std::runtime_error("Sampler: no valid starting point found near the start values");
    }

    void Sampler::adapt(Chain & c) const {
        const size_t d = par.size();
        const double rate = double(c.accepted_window) / opt.adapt_every;
        c.accepted_window = 0;
        const double target = target_acceptance();
        c.scale *= std::exp(2.0 * (rate - target));
        c.scale = std::clamp(c.scale, 1e-3, 1e3);
        for (size_t b = 1; b < nb; b++) { // faster blocks: updates per step over[b], or the drag steps
            const long per_step = drag_n > 0 ? (b == 1 ? drag_n - 1 : 0) : over[b];
            if (per_step <= 0)
                continue;
            const double rf = double(c.bwindow[b - 1]) / (double(opt.adapt_every) * double(per_step));
            c.bwindow[b - 1] = 0;
            c.bscale[b - 1] = std::clamp(c.bscale[b - 1] * std::exp(2.0 * (rf - target)), 1e-3, 1e3);
        }
        const size_t n = c.history.size();
        if (n < std::max<size_t>(10 * d, 200))
            return;
        auto cov = sample_cov(c.history, n / 5, d); // drop the first 20% (the approach to the typical set)
        const double f = 2.38 * 2.38 / d;
        for (size_t i = 0; i < d; i++) {
            for (size_t j = 0; j < d; j++)
                cov[i][j] *= f;
            cov[i][i] += 1e-12 * par[i].proposal * par[i].proposal;
        }
        set_proposal(c, cov);
    }

    // An update of block b draws z in block b (and in the following blocks with no updates of their own); with
    // y - x = L z (L lower triangular, slowest first) the parameters of b move with their covariance and the faster
    // ones along their regression on them, as CosmoMC/Cobaya. Drawing the faster coordinates as well would only add
    // a random fast move, which their own updates do anyway, and force a smaller step for the slow ones
    size_t Sampler::z_end(size_t b) const {
        size_t e = b + 1;
        while (e < nb && (drag_n > 0 ? false : over[e] == 0))
            e++;
        return e < nb ? post.block_begin(e) : par.size();
    }

    void Sampler::init_blocks(Chain & c) const {
        c.bscale.assign(nb - 1, 1.0);
        c.bsteps.assign(nb - 1, 0);
        c.baccepted.assign(nb - 1, 0);
        c.bwindow.assign(nb - 1, 0);
        c.basis.assign(nb, {});
        c.basis_next.assign(nb, 0);
    }

    namespace {
        // z in [z_begin, z_end): Gaussian, or a random direction (cycling basis of the block) with its length
        void draw_z(ProposalKind kind,
                    std::vector<double> & z,
                    size_t z_begin,
                    size_t z_end,
                    std::vector<std::vector<double>> & B,
                    size_t & next,
                    std::mt19937_64 & rng) {
            std::fill(z.begin(), z.end(), 0.0);
            if (kind == ProposalKind::Gaussian) {
                std::normal_distribution<double> N(0.0, 1.0);
                for (size_t i = z_begin; i < z_end; i++)
                    z[i] = N(rng);
                return;
            }
            const size_t n = z_end - z_begin;
            if (B.size() != n || next >= n) {
                B = random_rotation(n, rng);
                next = 0;
            }
            const size_t k = next++;
            const double r = random_direction_length(n, rng);
            for (size_t i = 0; i < n; i++)
                z[z_begin + i] = r * B[i][k];
        }
        // L z for z nonzero in [z_begin, z_end) (rows from z_begin)
        void lower_times(const std::vector<std::vector<double>> & L,
                         const std::vector<double> & z,
                         size_t z_begin,
                         size_t z_end,
                         double sq,
                         std::vector<double> & v) {
            const size_t d = z.size();
            for (size_t i = 0; i < d; i++) {
                double s = 0.0;
                for (size_t j = z_begin; j < z_end && j <= i; j++)
                    s += L[i][j] * z[j];
                v[i] = sq * s;
            }
        }
    } // namespace

    bool Sampler::mh_update(Chain & c, size_t b) {
        const size_t d = par.size();
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::vector<double> z(d, 0.0), y(d), v(d);
        const size_t zb = post.block_begin(b), ze = z_end(b);
        draw_z(opt.proposal, z, zb, ze, c.basis[b], c.basis_next[b], c.rng);
        lower_times(c.L, z, zb, ze, std::sqrt(b == 0 ? c.scale : c.bscale[b - 1]), v);
        for (size_t i = 0; i < d; i++)
            y[i] = c.x[i] + v[i];
        auto pt = post.evaluate(y);
        if (!pt.valid())
            return false;
        const double lp = pt.logpost;
        if (!(std::log(U(c.rng)) < lp - c.lp))
            return false;
        c.x = y;
        c.derived = std::move(pt.derived);
        c.lp = lp;
        c.ll = pt.loglike;
        if (lp > c.best_lp) {
            c.best_lp = lp;
            c.best_ll = c.ll;
            c.best_x = y;
            c.best_derived = c.derived;
        }
        return true;
    }

    // Neal (2005) dragging: see SamplerOptions::drag
    bool Sampler::drag_update(Chain & c) {
        const size_t d = par.size(), ns = n_slow;
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::vector<double> z(d, 0.0), v(d), w(d), y = c.x, yv(d), y2(d), y2v(d);
        draw_z(opt.proposal, z, 0, ns, c.basis[0], c.basis_next[0], c.rng);
        lower_times(c.L, z, 0, ns, std::sqrt(c.scale), v); // the slow move, the faster ones along their regression
        for (size_t i = 0; i < d; i++)
            yv[i] = y[i] + v[i];
        auto pb = post.evaluate(yv);
        if (!pb.valid())
            return false;
        double a = c.lp, b = pb.logpost;
        double S = b - a;
        const int n = drag_n;
        const double sqf = std::sqrt(c.bscale[0]);
        for (int i = 1; i < n; i++) {
            const double beta = double(i) / double(n);
            draw_z(opt.proposal, z, ns, d, c.basis[1], c.basis_next[1], c.rng);
            lower_times(c.L, z, ns, d, sqf, w);
            for (size_t k = 0; k < d; k++) {
                y2[k] = y[k] + w[k];
                y2v[k] = y2[k] + v[k];
            }
            c.bsteps[0]++;
            const auto qa = post.evaluate(y2);
            if (qa.valid()) {
                auto qb = post.evaluate(y2v);
                if (qb.valid() && std::log(U(c.rng)) < (1.0 - beta) * (qa.logpost - a) + beta * (qb.logpost - b)) {
                    y = y2;
                    a = qa.logpost;
                    b = qb.logpost;
                    pb = std::move(qb);
                    c.baccepted[0]++;
                    c.bwindow[0]++;
                }
            }
            S += b - a;
        }
        if (!(std::log(U(c.rng)) < S / double(n)))
            return false;
        for (size_t k = 0; k < d; k++)
            c.x[k] = y[k] + v[k];
        c.lp = b;
        c.ll = pb.loglike;
        c.derived = std::move(pb.derived);
        if (c.lp > c.best_lp) {
            c.best_lp = c.lp;
            c.best_ll = c.ll;
            c.best_x = c.x;
            c.best_derived = c.derived;
        }
        return true;
    }

    void Sampler::advance(Chain & c, int n_steps, bool burn) {
        for (int s = 0; s < n_steps; s++) {
            const bool acc = drag_n > 0 ? drag_update(c) : mh_update(c, 0);
            for (size_t b = 1; b < nb && drag_n == 0; b++)
                for (int f = 0; f < over[b]; f++) {
                    const bool af = mh_update(c, b);
                    c.bsteps[b - 1]++;
                    if (af) {
                        c.baccepted[b - 1]++;
                        c.bwindow[b - 1]++;
                    }
                }
            c.steps++;
            if (acc) {
                c.accepted++;
                c.accepted_window++;
                c.reject_streak = 0;
            } else if (!burn) {
                c.reject_streak++;
                c.max_streak = std::max(c.max_streak, c.reject_streak);
            }
            if (burn) {
                c.history.push_back(c.x);
                if (c.steps % opt.adapt_every == 0)
                    adapt(c);
            } else {
                c.steps_sampling++;
                if (acc)
                    c.accepted_sampling++;
                std::vector<double> row = c.x;
                row.insert(row.end(), c.derived.begin(), c.derived.end());
                c.rows.push_back(std::move(row));
                c.rows_lp.push_back(c.lp);
            }
        }
    }

    // R-1 as CosmoMC/Cobaya: the largest eigenvalue of W^-1 B, with W the mean of the chains' covariance matrices
    // and B the covariance of the chain means (over the parameter directions, not only the parameters themselves).
    // Per chain: n, means and covariance of the sampled parameters, gathered over the MPI processes
    double Sampler::gelman_rubin() const {
        const size_t d = par.size();
        std::vector<double> local;
        for (const auto & c : chains) {
            const size_t n = c.rows.size();
            local.push_back(double(n));
            std::vector<double> mean(d, 0.0), cov(d * d, 0.0);
            for (size_t k = 0; k < n; k++)
                for (size_t p = 0; p < d; p++)
                    mean[p] += c.rows[k][p] / n;
            for (size_t k = 0; k < n; k++)
                for (size_t p = 0; p < d; p++)
                    for (size_t q = 0; q < d; q++)
                        cov[p * d + q] += (c.rows[k][p] - mean[p]) * (c.rows[k][q] - mean[q]) / (n - 1.0);
            for (size_t p = 0; p < d && n > 0; ++p)
                if (std::all_of(c.rows.begin(), c.rows.end(), [&](const auto & row) {
                        return row[p] == c.rows.front()[p];
                    }))
                    cov[p * d + p] = 0; // exact frozen-chain detection, independent of mean rounding
            local.insert(local.end(), mean.begin(), mean.end());
            local.insert(local.end(), cov.begin(), cov.end());
        }
        const auto all = Parallel::allgather(local);
        const size_t stride = 1 + d + d * d, m = all.size() / stride;
        if (m < 2)
            return std::numeric_limits<double>::infinity();
        const double n = all[0];
        if (n < 10)
            return std::numeric_limits<double>::infinity();
        // A chain frozen in a parameter (zero or non-finite variance) has not converged
        for (size_t c = 0; c < m; c++)
            for (size_t p = 0; p < d; p++) {
                const double variance = all[c * stride + 1 + d + p * d + p];
                if (!(variance > 0) || !std::isfinite(variance))
                    return std::numeric_limits<double>::infinity();
            }
        std::vector<std::vector<double>> W(d, std::vector<double>(d, 0.0)), B(d, std::vector<double>(d, 0.0));
        std::vector<double> gm(d, 0.0);
        for (size_t c = 0; c < m; c++)
            for (size_t p = 0; p < d; p++) {
                gm[p] += all[c * stride + 1 + p] / m;
                for (size_t q = 0; q < d; q++)
                    W[p][q] += all[c * stride + 1 + d + p * d + q] / m;
            }
        for (size_t c = 0; c < m; c++)
            for (size_t p = 0; p < d; p++)
                for (size_t q = 0; q < d; q++)
                    B[p][q] += (all[c * stride + 1 + p] - gm[p]) * (all[c * stride + 1 + q] - gm[q]) / (m - 1.0);
        // M = L^-1 B L^-T with W = L L^T; its eigenvalues are those of W^-1 B
        std::vector<std::vector<double>> L;
        if (!cholesky(W, L))
            return std::numeric_limits<double>::infinity();
        auto solve_lower = [&](std::vector<double> v) { // L^-1 v
            for (size_t i = 0; i < d; i++) {
                for (size_t k = 0; k < i; k++)
                    v[i] -= L[i][k] * v[k];
                v[i] /= L[i][i];
            }
            return v;
        };
        std::vector<std::vector<double>> X(d, std::vector<double>(d)), M(d, std::vector<double>(d));
        for (size_t q = 0; q < d; q++) { // columns of L^-1 B
            std::vector<double> col(d);
            for (size_t p = 0; p < d; p++)
                col[p] = B[p][q];
            col = solve_lower(col);
            for (size_t p = 0; p < d; p++)
                X[p][q] = col[p];
        }
        for (size_t p = 0; p < d; p++) { // M = (L^-1 (L^-1 B)^T)^T, symmetric
            const auto row = solve_lower(X[p]);
            for (size_t q = 0; q < d; q++)
                M[q][p] = row[q];
        }
        // Largest eigenvalue of the symmetric M (cyclic Jacobi)
        for (size_t p = 0; p < d; p++)
            for (size_t q = 0; q < p; q++)
                M[p][q] = M[q][p] = 0.5 * (M[p][q] + M[q][p]);
        for (int sweep = 0; sweep < 100; sweep++) {
            double off = 0.0;
            for (size_t p = 0; p < d; p++)
                for (size_t q = p + 1; q < d; q++)
                    off += M[p][q] * M[p][q];
            if (off < 1e-30)
                break;
            for (size_t p = 0; p < d; p++)
                for (size_t q = p + 1; q < d; q++) {
                    if (M[p][q] == 0.0)
                        continue;
                    const double theta = 0.5 * (M[q][q] - M[p][p]) / M[p][q];
                    const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                    const double cs = 1.0 / std::sqrt(t * t + 1.0), sn = t * cs;
                    for (size_t k = 0; k < d; k++) { // columns p, q
                        const double a = M[k][p], b = M[k][q];
                        M[k][p] = cs * a - sn * b;
                        M[k][q] = sn * a + cs * b;
                    }
                    for (size_t k = 0; k < d; k++) { // rows p, q
                        const double a = M[p][k], b = M[q][k];
                        M[p][k] = cs * a - sn * b;
                        M[q][k] = sn * a + cs * b;
                    }
                }
        }
        double worst = 0.0;
        for (size_t p = 0; p < d; p++)
            worst = std::max(worst, std::fabs(M[p][p]));
        return worst;
    }

    // Tail convergence as Cobaya: per chain the bounds of the central Rminus1_cl_level interval of each sampled
    // parameter; the largest (over parameters and the two bounds) standard deviation of a bound over the chains,
    // in units of the parameter's standard deviation (square root of the mean of the chain variances)
    double Sampler::gelman_rubin_cl() const {
        const size_t d = par.size();
        const double a = 0.5 * (1.0 - opt.Rminus1_cl_level);
        std::vector<double> local;
        for (const auto & c : chains) {
            const size_t n = c.rows.size();
            local.push_back(double(n));
            std::vector<double> lo(d), hi(d), var(d);
            for (size_t p = 0; p < d; p++) {
                std::vector<double> v(n);
                double m = 0.0;
                for (size_t k = 0; k < n; k++) {
                    v[k] = c.rows[k][p];
                    m += v[k] / double(n);
                }
                double s = 0.0;
                for (double x : v)
                    s += (x - m) * (x - m);
                var[p] = n > 1 ? s / double(n - 1) : 0.0;
                std::sort(v.begin(), v.end());
                lo[p] = sorted_quantile(v, a);
                hi[p] = sorted_quantile(v, 1.0 - a);
            }
            local.insert(local.end(), lo.begin(), lo.end());
            local.insert(local.end(), hi.begin(), hi.end());
            local.insert(local.end(), var.begin(), var.end());
        }
        const auto all = Parallel::allgather(local);
        const size_t stride = 1 + 3 * d, m = all.size() / stride;
        if (m < 2 || all[0] < 10)
            return std::numeric_limits<double>::infinity();
        double worst = 0.0;
        for (size_t p = 0; p < d; p++) {
            double W = 0.0;
            for (size_t c = 0; c < m; c++)
                W += all[c * stride + 1 + 2 * d + p] / double(m);
            if (!(W > 0.0) || !std::isfinite(W))
                return std::numeric_limits<double>::infinity();
            for (size_t b = 0; b < 2; b++) {
                double mean = 0.0, s = 0.0;
                for (size_t c = 0; c < m; c++)
                    mean += all[c * stride + 1 + b * d + p] / double(m);
                for (size_t c = 0; c < m; c++) {
                    const double x = all[c * stride + 1 + b * d + p] - mean;
                    s += x * x / double(m); // population standard deviation over the chains, as Cobaya (numpy.std)
                }
                worst = std::max(worst, std::sqrt(s / W));
            }
        }
        return worst;
    }

    // Smallest bulk/tail ESS (Diagnostics.h) over the sampled parameters, all chains gathered over the MPI processes.
    // One chain: its two halves are passed as two chains. 0 if the diagnostics are not available (too few draws,
    // a constant chain, ...)
    double Sampler::smallest_ess() const {
        const size_t d = par.size();
        std::vector<double> local;
        for (const auto & c : chains) {
            local.push_back(double(c.rows.size()));
            for (const auto & r : c.rows)
                local.insert(local.end(), r.begin(), r.begin() + long(d));
        }
        const auto all = Parallel::allgather(local);
        std::vector<std::vector<std::vector<double>>> cols(d); // [parameter][chain][draw]
        size_t nmin = std::numeric_limits<size_t>::max();
        for (size_t k = 0; k < all.size();) {
            const size_t n = size_t(all[k++]);
            nmin = std::min(nmin, n);
            for (size_t p = 0; p < d; p++) {
                cols[p].emplace_back(n);
                for (size_t r = 0; r < n; r++)
                    cols[p].back()[r] = all[k + r * d + p];
            }
            k += n * d;
        }
        if (cols.empty() || cols[0].empty() || nmin < 16)
            return 0.0;
        double worst = std::numeric_limits<double>::infinity();
        for (size_t p = 0; p < d; p++) {
            auto & ch = cols[p];
            for (auto & c : ch)
                c.resize(nmin); // lockstep chains have equal lengths; guard anyway
            if (ch.size() == 1) {
                const size_t h = nmin / 2;
                std::vector<double> first(ch[0].begin(), ch[0].begin() + long(h)),
                    second(ch[0].end() - long(h), ch[0].end());
                ch = {first, second};
            }
            const auto dg = diagnose_chains(ch);
            if (!dg.valid())
                return 0.0;
            worst = std::min(worst, std::min(dg.ess_bulk, dg.ess_tail));
        }
        return worst;
    }

    void Sampler::update_convergence() {
        R1 = gelman_rubin();
        if (opt.Rminus1_cl_stop > 0.0)
            R1cl = gelman_rubin_cl();
        if (opt.min_ess > 0.0)
            ess_min = smallest_ess();
    }

    bool Sampler::stop_ok(long samples_per_chain) const {
        if (samples_per_chain < opt.min_samples)
            return false;
        const bool ess_rule = opt.min_ess > 0.0;
        if (opt.chains == 1) {
            if (!ess_rule)
                return false; // no R-1 with one chain: run to max_steps
        } else {
            if (!(R1 < opt.Rminus1_stop))
                return false;
            if (opt.Rminus1_cl_stop > 0.0 && !(R1cl < opt.Rminus1_cl_stop))
                return false;
        }
        return !ess_rule || ess_min >= opt.min_ess;
    }

    void Sampler::hessian_proposal() {
        const bool talk = opt.verbose && is_root();
        const size_t d = par.size();
        MinimizerOptions mo = opt.hessian_minimizer;
        mo.verbose = mo.verbose && opt.verbose;
        Minimizer mz(post, mo);
        if (talk)
            std::cout << "  hessian_covmat: finding the best fit\n" << std::flush;
        hessian_fit = mz.run();
        if (hessian_fit.x.size() != d || !std::isfinite(hessian_fit.logpost) || hessian_fit.logpost <= -1e299)
            throw std::runtime_error("Sampler: hessian_covmat: the minimizer found no valid best fit");
        std::vector<double> h(d);
        for (size_t i = 0; i < d; i++)
            h[i] = par[i].proposal > 0.0 ? par[i].proposal : 1e-2 * (par[i].max - par[i].min);
        const auto H = mz.hessian(hessian_fit.x, h);
        std::vector<std::vector<double>> C, L;
        const bool pd = Minimizer::covariance(H, h, C);
        if (!cholesky(C, L)) {
            C = post.diagonal_covariance();
            if (talk)
                std::cout << "  WARNING: hessian_covmat: no usable Hessian, using the diagonal proposal widths\n";
        } else if (!pd && talk) {
            std::cout << "  WARNING: hessian_covmat: the Hessian is not positive definite at the best fit; using its "
                         "diagonal\n";
        }
        opt.initial_covmat = C;
        if (talk) {
            std::cout << "  hessian_covmat: -2 ln P = " << -2.0 * hessian_fit.logpost << " at the best fit; sigma =";
            for (size_t i = 0; i < d; i++)
                std::cout << " " << std::sqrt(C[i][i]);
            std::cout << "\n" << std::flush;
        }
        if (!opt.output_root.empty() && is_root())
            write_covmat(opt.output_root + ".hessian.covmat", par, C);
    }

    void Sampler::run() {
        const int rank = Parallel::rank(), nproc = Parallel::size();
        std::vector<int> mine; // global indices of the chains of this process
        for (int i = rank; i < opt.chains; i += nproc)
            mine.push_back(i);
        chains.clear();
        chains.resize(mine.size());
        int nt = opt.threads > 0 ? opt.threads : int(mine.size());
#ifdef _OPENMP
        nt = std::max(1, std::min(nt, omp_get_max_threads()));
#else
        nt = 1;
#endif
        const int nc = int(chains.size());
        const bool talk = opt.verbose && is_root();
        // acceptance of the chains so far (all processes)
        auto mean_acceptance = [&](bool sampling) {
            std::vector<double> v(2, 0.0);
            for (const auto & c : chains) {
                v[0] += sampling ? c.accepted_sampling : c.accepted;
                v[1] += sampling ? c.steps_sampling : c.steps;
            }
            Parallel::allreduce_sum(v);
            return v[1] > 0 ? v[0] / v[1] : 0.0;
        };
        // Start, or resume from the checkpoints (all chains or none)
        bool resumed = false;
        if (opt.resume) {
            std::vector<double> got(2, 0.0); // [chains loaded, processes with an error]
            std::string error;
            try {
                for (int i = 0; i < nc; i++)
                    got[0] += load_checkpoint(chains[i], mine[i]) ? 1.0 : 0.0;
            } catch (const std::exception & e) {
                error = e.what();
                got[1] = 1.0;
            }
            Parallel::allreduce_sum(got);
            if (got[1] > 0.0)
                throw std::runtime_error(error.empty() ? "Sampler: a checkpoint could not be read on another process" :
                                                         error);
            if (int(got[0]) == opt.chains)
                resumed = true;
            else if (got[0] > 0.0)
                throw std::runtime_error("Sampler: checkpoints found for only some of the chains");
        }
        if (!resumed && opt.hessian_covmat)
            hessian_proposal(); // sets opt.initial_covmat before the chains start
        if (!resumed) {
            // An exception must not leave the OpenMP region (std::terminate), and every process must throw
            std::string error;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (int i = 0; i < nc; i++) {
                try {
                    init_chain(chains[i], mine[i]);
                } catch (const std::exception & e) {
#pragma omp critical(sampler_init_error)
                    error = e.what();
                }
            }
            std::vector<double> failed(1, error.empty() ? 0.0 : 1.0);
            Parallel::allreduce_sum(failed);
            if (failed[0] > 0.0)
                throw std::runtime_error(error.empty() ? "Sampler: no valid starting point on another process" : error);
            // Speeds of the blocks (process 0, which has chain 0) -> updates per step
            if (opt.measure_speeds && nb > 1) {
                std::vector<double> t(nb, 0.0);
                if (rank == 0)
                    t = measure_block_speeds(post, chains[0].x);
                Parallel::allreduce_sum(t);
                tblock = t;
                for (size_t b = 1; b < nb; b++)
                    over[b] = t[b] > 0.0 ? std::max(1, int(std::lround(std::pow(t[0] / t[b], opt.oversample_power)))) :
                                           over[b];
                if (opt.drag && opt.drag_steps == 0)
                    drag_n = std::max(2, over[1]);
                if (talk) {
                    std::cout << "  speeds (seconds per evaluation, updates per step):";
                    for (size_t b = 0; b < nb; b++)
                        std::cout << " block " << b << " " << std::setprecision(3) << t[b] << " s x" << over[b];
                    if (drag_n > 0)
                        std::cout << "; dragging with " << drag_n << " steps";
                    std::cout << "\n" << std::flush;
                }
            }
        }
        // the column names now, so that the chains of an interrupted run can be read (GetDist, read_chains)
        if (!opt.output_root.empty() && is_root())
            post.write_paramnames(opt.output_root);
        // Monitoring: the .progress file (process 0), the callback and the stuck-chain test after every round
        const auto t_start = std::chrono::steady_clock::now();
        const bool progress = opt.progress_file && !opt.output_root.empty() && is_root();
        if (progress) {
            std::ofstream f(opt.output_root + ".progress", resumed ? std::ios::app : std::ios::trunc);
            if (!resumed)
                f << "# steps samples acceptance R-1 R-1(cl) min_ESS seconds (one line per round of check_every "
                     "steps per chain; samples = 0 in the burn-in)\n";
        }
        const long max_tries = opt.max_tries == 0 ? std::max(1000L, 40 * long(par.size())) : opt.max_tries;
        // false: stop (callback); throws if a chain is stuck
        auto monitor = [&](bool burn, long steps_now, long samples_now, double acc) {
            SamplerProgress pr;
            pr.burn_in = burn;
            pr.steps = steps_now;
            pr.samples = samples_now;
            pr.acceptance = acc;
            pr.Rminus1 = burn ? std::numeric_limits<double>::infinity() : R1;
            pr.Rminus1_cl = burn ? std::numeric_limits<double>::quiet_NaN() : R1cl;
            pr.min_ess = burn ? std::numeric_limits<double>::quiet_NaN() : ess_min;
            pr.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (progress) {
                std::ofstream f(opt.output_root + ".progress", std::ios::app);
                f << std::setprecision(6) << pr.steps << " " << pr.samples << " " << pr.acceptance << " " << pr.Rminus1
                  << " " << pr.Rminus1_cl << " " << pr.min_ess << " " << pr.seconds << "\n";
            }
            if (!burn && max_tries > 0) { // stuck chains (all processes)
                std::vector<double> loc;
                for (const auto & c : chains)
                    if (c.max_streak > max_tries) {
                        loc.push_back(double(c.index));
                        loc.insert(loc.end(), c.x.begin(), c.x.end());
                    }
                const auto all = Parallel::allgather(loc);
                if (!all.empty()) {
                    std::ostringstream msg;
                    msg << "Sampler: chain " << int(all[0]) + 1 << " rejected more than " << max_tries
                        << " proposals in a row (stuck) at";
                    for (size_t i = 0; i < par.size(); i++)
                        msg << " " << par[i].name << " = " << all[1 + i];
                    msg << "; a spike in the posterior or a too wide proposal (max_tries < 0 disables this)";
                    throw std::runtime_error(msg.str());
                }
            }
            bool go = true;
            if (opt.callback)
                go = opt.callback(pr);
            std::vector<double> stop(1, go ? 0.0 : 1.0);
            Parallel::allreduce_sum(stop);
            if (stop[0] > 0.0) {
                callback_stop = true;
                if (talk)
                    std::cout << "  stopped by the callback\n" << std::flush;
            }
            return !callback_stop;
        };
        // all chains advance in lockstep: the progress is the (common) step count
        std::vector<double> st(1, nc > 0 ? double(chains[0].steps) : 0.0);
        Parallel::allreduce_sum(st);
        const long steps0 = long(st[0] / nproc + 0.5);
        if (resumed && talk)
            std::cout << "  resumed from " << opt.output_root << "_*.checkpoint at step " << steps0 << " per chain\n"
                      << std::flush;
        // Advance all chains of this process by n steps; an exception in any chain stops every process with it
        auto advance_all = [&](int n, bool burn) {
            std::string error;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (int i = 0; i < nc; i++) {
                try {
                    advance(chains[i], n, burn);
                } catch (const std::exception & e) {
#pragma omp critical(sampler_advance_error)
                    error = "Sampler: chain " + std::to_string(chains[i].index + 1) + ": " + e.what();
                } catch (...) {
#pragma omp critical(sampler_advance_error)
                    error = "Sampler: chain " + std::to_string(chains[i].index + 1) + ": unknown exception";
                }
            }
            std::vector<double> failed(1, error.empty() ? 0.0 : 1.0);
            Parallel::allreduce_sum(failed);
            if (failed[0] > 0.0)
                throw std::runtime_error(error.empty() ? "Sampler: a chain failed on another MPI process" : error);
        };
        const bool ckpt = opt.checkpoint && !opt.output_root.empty();
        auto checkpoint = [&]() {
            if (!ckpt)
                return;
            for (const auto & c : chains)
                write_checkpoint(c);
        };

        // Burn-in with adaptation
        int done = int(std::min<long>(steps0, opt.burn_in));
        while (done < opt.burn_in) {
            const int n = std::min(opt.check_every, opt.burn_in - done);
            advance_all(n, true);
            done += n;
            const double acc = mean_acceptance(false);
            if (talk)
                std::cout << "  burn-in " << done << "/" << opt.burn_in << " steps per chain, acceptance "
                          << std::setprecision(3) << acc << "\n"
                          << std::flush;
            if (done < opt.burn_in)
                checkpoint();
            if (!monitor(true, done, 0, acc))
                break;
        }
        if (callback_stop) { // stopped in the burn-in: no samples, no output
            gather_chains();
            Parallel::barrier();
            return;
        }
        // Freeze the proposal: covariance of the second half of the burn-in of all chains together
        const size_t d = par.size();
        if (opt.burn_in > 0 && !(nc > 0 && chains[0].frozen)) {
            // sums over all processes: [count, sum x (d), sum x x^T (d^2), sum scale of each block (nb)]
            const size_t o = 1 + d + d * d;
            std::vector<double> S(o + nb, 0.0);
            for (const auto & c : chains) {
                S[o] += c.scale;
                for (size_t b = 1; b < nb; b++)
                    S[o + b] += c.bscale[b - 1];
                for (size_t k = c.history.size() / 2; k < c.history.size(); k++) {
                    const auto & x = c.history[k];
                    S[0] += 1.0;
                    for (size_t i = 0; i < d; i++) {
                        S[1 + i] += x[i];
                        for (size_t j = 0; j < d; j++)
                            S[1 + d + i * d + j] += x[i] * x[j];
                    }
                }
            }
            Parallel::allreduce_sum(S);
            const double N = S[0];
            for (auto & c : chains) {
                c.scale = S[o] / opt.chains;
                for (size_t b = 1; b < nb; b++)
                    c.bscale[b - 1] = S[o + b] / opt.chains;
            }
            if (N > 2.0 * d + 2.0) {
                std::vector<std::vector<double>> cov(d, std::vector<double>(d));
                const double f = 2.38 * 2.38 / d;
                for (size_t i = 0; i < d; i++)
                    for (size_t j = 0; j < d; j++)
                        cov[i][j] = f * (S[1 + d + i * d + j] - S[1 + i] * S[1 + j] / N) / (N - 1.0);
                for (size_t i = 0; i < d; i++)
                    cov[i][i] += 1e-12 * par[i].proposal * par[i].proposal;
                for (auto & c : chains)
                    set_proposal(c, cov);
            }
        }
        for (auto & c : chains) {
            c.frozen = true;
            c.history.clear();
            c.history.shrink_to_fit();
        }
        checkpoint();

        // Sampling
        long steps = std::max<long>(steps0, opt.burn_in);
        if (resumed && steps > opt.burn_in) {
            update_convergence();
            if (stop_ok(steps - opt.burn_in))
                steps = opt.max_steps; // already done
        }
        while (true) {
            const int n = int(std::min<long>(opt.check_every, opt.max_steps - steps));
            if (n <= 0)
                break;
            advance_all(n, false);
            steps += n;
            update_convergence();
            const double acc = mean_acceptance(true);
            checkpoint();
            double acc_fast = -1.0;
            if (nb > 1) {
                std::vector<double> v(2, 0.0);
                for (const auto & c : chains)
                    for (size_t b = 1; b < nb; b++) {
                        v[0] += double(c.baccepted[b - 1]);
                        v[1] += double(c.bsteps[b - 1]);
                    }
                Parallel::allreduce_sum(v);
                acc_fast = v[1] > 0 ? v[0] / v[1] : 0.0;
            }
            if (talk) {
                std::cout << "  " << steps - opt.burn_in << " samples per chain, acceptance " << std::setprecision(3)
                          << acc;
                if (acc_fast >= 0.0)
                    std::cout << " (fast " << acc_fast << ")";
                std::cout << ", R-1 = " << R1;
                if (opt.Rminus1_cl_stop > 0.0)
                    std::cout << ", R-1(cl) = " << R1cl;
                if (opt.min_ess > 0.0)
                    std::cout << ", min ESS = " << ess_min;
                std::cout << "\n" << std::flush;
            }
            if (!monitor(false, steps, steps - opt.burn_in, acc))
                break;
            if (stop_ok(steps - opt.burn_in))
                break;
        }
        converged_flag = !callback_stop && stop_ok(steps - opt.burn_in);
        if (!converged_flag && !callback_stop && talk) {
            std::cout << "  WARNING: stopped at max_steps = " << opt.max_steps << " without convergence (R-1 = " << R1
                      << ", stop at " << opt.Rminus1_stop;
            if (opt.Rminus1_cl_stop > 0.0)
                std::cout << "; R-1(cl) = " << R1cl << ", stop at " << opt.Rminus1_cl_stop;
            if (opt.min_ess > 0.0)
                std::cout << "; min ESS = " << ess_min << ", needed " << opt.min_ess;
            std::cout << "): the results may be biased; run longer, or start from a better covariance\n" << std::flush;
        }
        gather_chains();
        // Best fit over all chains
        for (const auto & c : chains)
            if (c.best_lp > best_lp) {
                best_lp = c.best_lp;
                best_ll = c.best_ll;
                best = c.best_x;
                best.insert(best.end(), c.best_derived.begin(), c.best_derived.end());
            }
        if (!opt.output_root.empty() && is_root())
            write_output();
        Parallel::barrier();
    }

    // Every process gets all chains: [index, steps, accepted, steps_sampling, accepted_sampling, best_lp, best_ll,
    // n_rows, best_x (d), best_derived (nd), rows (n_rows (d + nd)), rows_lp (n_rows)] per chain
    void Sampler::gather_chains() {
        if (Parallel::size() == 1)
            return;
        const size_t d = par.size(), nd = post.derived_names().size(), w = d + nd;
        std::vector<double> local;
        for (const auto & c : chains) {
            local.insert(local.end(),
                         {double(c.index),
                          double(c.steps),
                          double(c.accepted),
                          double(c.steps_sampling),
                          double(c.accepted_sampling),
                          c.best_lp,
                          c.best_ll,
                          double(c.rows.size())});
            std::vector<double> bx = c.best_x, bd = c.best_derived;
            bx.resize(d, 0.0);
            bd.resize(nd, 0.0);
            local.insert(local.end(), bx.begin(), bx.end());
            local.insert(local.end(), bd.begin(), bd.end());
            for (const auto & r : c.rows) {
                if (r.size() != w)
                    throw std::runtime_error("Sampler: inconsistent row length");
                local.insert(local.end(), r.begin(), r.end());
            }
            local.insert(local.end(), c.rows_lp.begin(), c.rows_lp.end());
        }
        const auto all = Parallel::allgather(local);
        std::vector<Chain> out(opt.chains);
        size_t k = 0;
        while (k < all.size()) {
            const int idx = int(all[k]);
            Chain & c = out.at(idx);
            c.index = idx;
            c.steps = long(all[k + 1]);
            c.accepted = long(all[k + 2]);
            c.steps_sampling = long(all[k + 3]);
            c.accepted_sampling = long(all[k + 4]);
            c.best_lp = all[k + 5];
            c.best_ll = all[k + 6];
            const size_t nr = size_t(all[k + 7]);
            k += 8;
            c.best_x.assign(all.begin() + k, all.begin() + k + d);
            k += d;
            c.best_derived.assign(all.begin() + k, all.begin() + k + nd);
            k += nd;
            c.rows.resize(nr);
            for (size_t r = 0; r < nr; r++, k += w)
                c.rows[r].assign(all.begin() + k, all.begin() + k + w);
            c.rows_lp.assign(all.begin() + k, all.begin() + k + nr);
            k += nr;
        }
        chains = std::move(out);
    }

    double Sampler::acceptance() const {
        long a = 0, n = 0;
        for (const auto & c : chains) {
            a += c.accepted_sampling;
            n += c.steps_sampling;
        }
        return n > 0 ? double(a) / n : 0.0;
    }

    ChainDiagnostics Sampler::diagnostics(std::size_t column) const {
        if (column >= post.names().size())
            throw std::out_of_range("Sampler diagnostic column");
        std::vector<std::vector<double>> values;
        for (const auto & chain : chains) {
            values.emplace_back();
            values.back().reserve(chain.rows.size());
            for (const auto & row : chain.rows)
                values.back().push_back(row.at(column));
        }
        return diagnose_chains(values);
    }

    long Sampler::n_samples() const {
        long n = 0;
        for (const auto & c : chains)
            n += long(c.rows.size());
        return n;
    }

    std::vector<double> Sampler::mean() const {
        const size_t np = post.names().size();
        std::vector<double> m(np, 0.0);
        const double N = double(n_samples());
        for (const auto & c : chains)
            for (const auto & r : c.rows)
                for (size_t i = 0; i < np; i++)
                    m[i] += r[i] / N;
        return m;
    }

    std::vector<double> Sampler::stddev() const {
        const auto m = mean();
        const size_t np = post.names().size();
        std::vector<double> v(np, 0.0);
        const double N = double(n_samples());
        for (const auto & c : chains)
            for (const auto & r : c.rows)
                for (size_t i = 0; i < np; i++)
                    v[i] += (r[i] - m[i]) * (r[i] - m[i]) / (N - 1.0);
        for (auto & x : v)
            x = std::sqrt(x);
        return v;
    }

    std::vector<std::vector<double>> Sampler::covariance() const {
        std::vector<std::vector<double>> all;
        for (const auto & c : chains)
            all.insert(all.end(), c.rows.begin(), c.rows.end());
        return sample_cov(all, 0, par.size());
    }

    // GetDist chain: "weight -ln(posterior) params derived", repeated rows merged into weights
    void Sampler::write_chain_file(const Chain & c, const std::string & file) const {
        const std::string tmp = file + ".tmp";
        {
            std::ofstream f(tmp);
            if (!f)
                throw std::runtime_error("Sampler: cannot write " + tmp);
            f << std::setprecision(12);
            const auto & rows = c.rows;
            for (size_t k = 0; k < rows.size();) {
                size_t w = 1;
                while (k + w < rows.size() && rows[k + w] == rows[k])
                    w++;
                f << w << " " << -c.rows_lp[k];
                for (double v : rows[k])
                    f << " " << v;
                f << "\n";
                k += w;
            }
        }
        std::rename(tmp.c_str(), file.c_str());
    }

    // Checkpoint: the state of one chain (text, full precision; the samples are in <root>_<i>.txt)
    void Sampler::write_checkpoint(const Chain & c) const {
        const std::string base = opt.output_root + "_" + std::to_string(c.index + 1);
        write_chain_file(c, base + ".txt");
        const std::string tmp = base + ".checkpoint.tmp";
        {
            std::ofstream f(tmp);
            if (!f)
                throw std::runtime_error("Sampler: cannot write " + tmp);
            const size_t d = par.size();
            f << std::setprecision(17);
            f << "mcmc_checkpoint 3\n" << c.index << " " << d << " " << post.derived_names().size() << "\n";
            f << c.steps << " " << c.accepted << " " << c.steps_sampling << " " << c.accepted_sampling << " "
              << c.accepted_window << " " << (c.frozen ? 1 : 0) << "\n";
            f << c.scale << " " << c.lp << " " << c.ll << " " << c.best_lp << " " << c.best_ll << "\n";
            f << nb << " " << drag_n; // speed blocks: updates per step, then scale and counters of the faster ones
            for (int o : over)
                f << " " << o;
            f << "\n";
            for (size_t b = 1; b < nb; b++)
                f << c.bscale[b - 1] << " " << c.bsteps[b - 1] << " " << c.baccepted[b - 1] << " " << c.bwindow[b - 1]
                  << "\n";
            auto vec = [&](const std::vector<double> & v) {
                for (double x : v)
                    f << x << " ";
                f << "\n";
            };
            vec(c.x);
            vec(c.derived);
            vec(c.best_x);
            vec(c.best_derived);
            for (const auto & r : c.L)
                vec(r);
            f << c.history.size() << "\n";
            for (const auto & r : c.history)
                vec(r);
            f << c.rows.size() << "\n"; // for a consistency check of <root>_<i>.txt
            f << c.rng << "\n";
            for (size_t b = 0; b < nb; b++) { // RandomDirection basis of each block
                f << c.basis[b].size() << " " << c.basis_next[b] << "\n";
                for (const auto & r : c.basis[b])
                    vec(r);
            }
        }
        std::rename(tmp.c_str(), (base + ".checkpoint").c_str());
    }

    bool Sampler::load_checkpoint(Chain & c, int index) {
        const std::string base = opt.output_root + "_" + std::to_string(index + 1);
        std::ifstream f(base + ".checkpoint");
        if (!f)
            return false;
        const size_t d = par.size(), nd = post.derived_names().size();
        std::string tag;
        int version = 0, idx = -1;
        size_t dd = 0, ndd = 0;
        f >> tag >> version >> idx >> dd >> ndd;
        if (tag != "mcmc_checkpoint" || version < 1 || version > 3 || idx != index || dd != d || ndd != nd)
            throw std::runtime_error("Sampler: " + base + ".checkpoint does not match this run (parameters or chain)");
        init_blocks(c);
        int frozen = 0;
        if (version < 3) { // two speeds: slow and fast
            long sf = 0, af = 0, wf = 0;
            double scf = 1.0;
            f >> c.steps >> c.accepted >> c.steps_sampling >> c.accepted_sampling >> c.accepted_window >> sf >> af >>
                wf >> frozen;
            f >> c.scale >> scf >> c.lp >> c.ll >> c.best_lp >> c.best_ll;
            if (nb > 2 || drag_n > 0)
                throw std::runtime_error("Sampler: " + base + ".checkpoint (version " + std::to_string(version) +
                                         ") has two speeds; this run has more speed blocks or drags");
            if (nb == 2) {
                c.bscale[0] = scf;
                c.bsteps[0] = sf;
                c.baccepted[0] = af;
                c.bwindow[0] = wf;
            }
        } else {
            f >> c.steps >> c.accepted >> c.steps_sampling >> c.accepted_sampling >> c.accepted_window >> frozen;
            f >> c.scale >> c.lp >> c.ll >> c.best_lp >> c.best_ll;
            size_t cnb = 0;
            int cdrag = 0;
            f >> cnb >> cdrag;
            if (cnb != nb || opt.drag != (cdrag > 0) || (opt.drag_steps > 0 && cdrag != opt.drag_steps))
                throw std::runtime_error("Sampler: " + base + ".checkpoint has other speed blocks or dragging");
            drag_n = cdrag; // may come from measured speeds
            for (auto & o : over)
                f >> o; // e.g. measured by measure_speeds
            for (size_t b = 1; b < nb; b++)
                f >> c.bscale[b - 1] >> c.bsteps[b - 1] >> c.baccepted[b - 1] >> c.bwindow[b - 1];
        }
        c.frozen = frozen != 0;
        auto vec = [&](std::vector<double> & v, size_t n) {
            v.assign(n, 0.0);
            for (auto & x : v)
                f >> x;
        };
        vec(c.x, d);
        vec(c.derived, nd);
        vec(c.best_x, d);
        vec(c.best_derived, nd);
        c.L.assign(d, {});
        for (auto & r : c.L)
            vec(r, d);
        size_t nh = 0;
        f >> nh;
        c.history.assign(nh, {});
        for (auto & r : c.history)
            vec(r, d);
        size_t nrows = 0;
        f >> nrows >> c.rng;
        const size_t n_basis = version < 2 ? 0 : (version == 2 ? 2 : nb);
        for (size_t b = 0; b < n_basis; b++) {
            size_t n = 0, next = 0;
            f >> n >> next;
            if (n > d)
                throw std::runtime_error("Sampler: " + base + ".checkpoint has an invalid proposal basis");
            std::vector<std::vector<double>> B(n);
            for (auto & r : B)
                vec(r, n);
            if (b < nb) {
                c.basis[b] = std::move(B);
                c.basis_next[b] = next;
            }
        }
        if (!f)
            throw std::runtime_error("Sampler: cannot read " + base + ".checkpoint");
        c.index = index;
        // samples from the chain file (weights expanded)
        c.rows.clear();
        c.rows_lp.clear();
        std::ifstream ch(base + ".txt");
        std::string line;
        while (std::getline(ch, line)) {
            std::istringstream is(line);
            double w, mlp;
            if (!(is >> w >> mlp))
                continue;
            std::vector<double> r(d + nd);
            for (auto & v : r)
                is >> v;
            for (int k = 0; k < int(std::lround(w)); k++) {
                c.rows.push_back(r);
                c.rows_lp.push_back(-mlp);
            }
        }
        if (c.rows.size() != nrows)
            throw std::runtime_error("Sampler: " + base + ".txt has " + std::to_string(c.rows.size()) +
                                     " samples, the checkpoint " + std::to_string(nrows));
        return true;
    }

    void Sampler::write_output() const {
        const std::string & root = opt.output_root;
        for (const auto & c : chains)
            write_chain_file(c, root + "_" + std::to_string(c.index + 1) + ".txt");
        post.write_paramnames(root);
        write_covmat(root + ".covmat", par, covariance());
        {
            std::ofstream f(root + ".summary.txt");
            const auto m = mean(), s = stddev();
            f << "# " << chains.size() << " chains, " << n_samples() << " samples after burn-in, acceptance "
              << acceptance() << ", R-1 = " << R1;
            if (opt.Rminus1_cl_stop > 0.0)
                f << ", R-1(cl " << opt.Rminus1_cl_level << ") = " << R1cl;
            if (opt.min_ess > 0.0)
                f << ", min ESS = " << ess_min;
            f << "\n";
            f << "# best fit: -2 ln L = " << -2.0 * best_ll << ", -2 ln posterior = " << -2.0 * best_lp << "\n";
            f << "# name  mean  std  lower68  upper68  best_fit\n";
            for (size_t i = 0; i < post.names().size(); i++) {
                std::vector<double> v;
                for (const auto & c : chains)
                    for (const auto & r : c.rows)
                        v.push_back(r[i]);
                std::sort(v.begin(), v.end());
                auto q = [&](double p) { return v.empty() ? 0.0 : v[std::min(v.size() - 1, size_t(p * v.size()))]; };
                f << std::setprecision(8) << post.names()[i] << " " << m[i] << " " << s[i] << " " << q(0.15865) << " "
                  << q(0.84135) << " " << (best.empty() ? 0.0 : best[i]) << "\n";
            }
        }
    }

} // namespace FML::MCMC
