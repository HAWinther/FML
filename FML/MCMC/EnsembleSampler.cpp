#include <FML/MCMC/EnsembleSampler.h>
#include <FML/MCMC/Diagnostics.h>
#include <FML/MCMC/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace FML::MCMC {

    namespace {
        constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

        std::mt19937_64 make_rng(std::uint64_t seed, std::uint64_t a, std::uint64_t b, std::uint64_t tag) {
            std::seed_seq s{seed, a, b, tag};
            return std::mt19937_64(s);
        }

        struct Walker {
            std::vector<double> x, derived;
            double lp = NEG_INF, ll = NEG_INF;
        };

        // Gaussian KDE of the complement: kernels N(c_k, B), B = (factor)^2 cov(C)
        struct KDE {
            std::vector<std::vector<double>> centres, L; // L: Cholesky factor of B
            double log_norm = 0.0;                       // -ln n - (d/2) ln 2 pi - ln det L
            bool ok = false;
            double logpdf(const std::vector<double> & y) const {
                const std::size_t d = y.size();
                double s = NEG_INF;
                std::vector<double> z(d);
                for (const auto & c : centres) {
                    for (std::size_t i = 0; i < d; i++) { // solve L z = y - c
                        double v = y[i] - c[i];
                        for (std::size_t j = 0; j < i; j++)
                            v -= L[i][j] * z[j];
                        z[i] = v / L[i][i];
                    }
                    double q = 0.0;
                    for (double v : z)
                        q += v * v;
                    const double t = -0.5 * q;
                    s = s == NEG_INF ? t : std::max(s, t) + std::log1p(std::exp(-std::fabs(s - t)));
                }
                return s + log_norm;
            }
        };

        KDE make_kde(const std::vector<std::vector<double>> & C, double bw_factor) {
            KDE k;
            const std::size_t n = C.size(), d = C.empty() ? 0 : C[0].size();
            k.centres = C;
            if (n < d + 1)
                return k;
            std::vector<double> m(d, 0.0);
            for (const auto & c : C)
                for (std::size_t i = 0; i < d; i++)
                    m[i] += c[i] / double(n);
            std::vector<std::vector<double>> B(d, std::vector<double>(d, 0.0));
            const double f = bw_factor * std::pow(double(n), -1.0 / (double(d) + 4.0));
            for (const auto & c : C)
                for (std::size_t i = 0; i < d; i++)
                    for (std::size_t j = 0; j < d; j++)
                        B[i][j] += (c[i] - m[i]) * (c[j] - m[j]) / (double(n) - 1.0) * f * f;
            if (!cholesky(B, k.L))
                return k;
            double logdet = 0.0;
            for (std::size_t i = 0; i < d; i++)
                logdet += std::log(k.L[i][i]);
            k.log_norm = -std::log(double(n)) - 0.5 * double(d) * std::log(2.0 * M_PI) - logdet;
            k.ok = true;
            return k;
        }

        std::vector<std::size_t> distinct(std::size_t n, std::size_t k, std::mt19937_64 & rng) {
            std::vector<std::size_t> idx(n);
            std::iota(idx.begin(), idx.end(), 0);
            for (std::size_t i = 0; i < k; i++) { // partial Fisher-Yates
                std::uniform_int_distribution<std::size_t> pick(i, n - 1);
                std::swap(idx[i], idx[pick(rng)]);
            }
            idx.resize(k);
            return idx;
        }

        void write_number(std::ostream & f, double v) {
            if (std::isinf(v))
                f << (v < 0 ? "-inf" : "inf");
            else
                f << v;
        }
    } // namespace

    double EnsembleResult::mean_acceptance() const {
        if (acceptance.empty())
            return 0.0;
        return std::accumulate(acceptance.begin(), acceptance.end(), 0.0) / double(acceptance.size());
    }
    double EnsembleResult::max_tau() const { return tau.empty() ? 0.0 : *std::max_element(tau.begin(), tau.end()); }
    double EnsembleResult::effective_samples() const {
        const double t = max_tau();
        return t > 0.0 ? double(acceptance.size()) * double(steps - burn_in) / t : 0.0;
    }

    double integrated_autocorr_time(const std::vector<std::vector<double>> & series, double c) {
        if (series.empty() || series[0].size() < 2)
            return std::numeric_limits<double>::quiet_NaN();
        const std::size_t n = series[0].size();
        std::vector<double> f(n, 0.0);
        std::size_t used = 0;
        for (const auto & s : series) {
            if (s.size() != n)
                throw std::invalid_argument("integrated_autocorr_time: walkers of different lengths");
            const auto acov = diagnostic_detail::autocovariance(s);
            if (!(acov[0] > 0.0))
                continue; // a frozen walker carries no information
            for (std::size_t t = 0; t < n; t++)
                f[t] += acov[t] / acov[0];
            used++;
        }
        if (used == 0)
            return std::numeric_limits<double>::infinity();
        for (auto & v : f)
            v /= double(used);
        double tau = 1.0; // 2 cumsum(f) - 1, f[0] = 1
        for (std::size_t m = 1; m < n; m++) {
            tau += 2.0 * f[m];
            if (double(m) >= c * tau)
                return tau;
        }
        return tau;
    }

    EnsembleResult run_ensemble(const Posterior & post, const EnsembleOptions & options) {
        const EnsembleOptions & opt = options;
        const std::size_t d = post.dim(), nd = post.derived_names().size();
        int K = opt.walkers > 0 ? opt.walkers : std::max<int>(4 * int(d), 16);
        if (opt.walkers <= 0)
            K += K % 2;
        if (K % 2 != 0 || K < int(2 * d) || K < 4)
            throw std::invalid_argument("run_ensemble: walkers must be even and at least max(2 d, 4)");
        if (opt.moves.empty())
            throw std::invalid_argument("run_ensemble: no moves");
        double wsum = 0.0;
        for (const auto & m : opt.moves) {
            if (!(m.weight >= 0.0))
                throw std::invalid_argument("run_ensemble: negative move weight");
            wsum += m.weight;
            if (m.move == EnsembleMove::DESnooker && K / 2 < 3)
                throw std::invalid_argument("run_ensemble: DESnooker needs at least 6 walkers");
            if (m.move == EnsembleMove::KDE && K / 2 < int(d) + 2)
                throw std::invalid_argument("run_ensemble: KDE needs at least 2 (d + 2) walkers");
        }
        if (!(wsum > 0.0))
            throw std::invalid_argument("run_ensemble: the move weights sum to zero");
        if (!(opt.stretch_a > 1.0) || opt.check_every < 1 || opt.max_steps < 1 || opt.thin < 1)
            throw std::invalid_argument(
                "run_ensemble: need stretch_a > 1, check_every >= 1, max_steps >= 1, thin >= 1");
        if (opt.resume && opt.output_root.empty())
            throw std::invalid_argument("run_ensemble: resume needs output_root");
        const double de_gamma = opt.de_gamma > 0.0 ? opt.de_gamma : 2.38 / std::sqrt(2.0 * double(d));
        const int rank = Parallel::rank(), nproc = Parallel::size();
        int nt = 1;
#ifdef _OPENMP
        nt = opt.threads > 0 ? std::min(opt.threads, omp_get_max_threads()) : omp_get_max_threads();
#endif
        const bool talk = opt.verbose && rank == 0;
        const bool files = !opt.output_root.empty();
        const std::string ckpt_file = opt.output_root + ".ensemble_checkpoint";
        const std::string walk_file = opt.output_root + ".ensemble_walkers.txt";

        std::vector<Walker> W(static_cast<std::size_t>(K));
        std::vector<long> accepted(static_cast<std::size_t>(K), 0);
        // samples[walker][step]: sampled then derived; lp[walker][step]
        std::vector<std::vector<std::vector<double>>> samples(static_cast<std::size_t>(K));
        std::vector<std::vector<double>> samples_lp(static_cast<std::size_t>(K));
        long step = 0, n_like = 0, written_steps = 0;
        std::vector<double> tau_prev;

        // Runs task(i, rng-free) for the walkers in idx over processes and threads; gathers walker states on all
        // processes. task returns {walker, accepted, evaluations}
        struct Update {
            Walker w;
            bool acc = false;
            long evals = 0;
        };
        auto parallel_update = [&](const std::vector<std::size_t> & idx, const auto & task) {
            std::vector<std::size_t> mine;
            for (std::size_t j = std::size_t(rank); j < idx.size(); j += std::size_t(nproc))
                mine.push_back(j);
            std::vector<Update> local(mine.size());
            std::string error;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (long t = 0; t < long(mine.size()); t++) {
                try {
                    local[std::size_t(t)] = task(idx[mine[std::size_t(t)]]);
                } catch (const std::exception & e) {
#pragma omp critical(ensemble_error)
                    error = e.what();
                }
            }
            std::vector<double> failed(1, error.empty() ? 0.0 : 1.0);
            Parallel::allreduce_sum(failed);
            if (failed[0] > 0.0)
                throw std::runtime_error(error.empty() ? "run_ensemble: a walker failed on another process" : error);
            const std::size_t stride = 5 + d + nd;
            std::vector<double> pack;
            for (std::size_t t = 0; t < mine.size(); t++) {
                const auto & u = local[t];
                pack.push_back(double(idx[mine[t]]));
                pack.push_back(u.acc ? 1.0 : 0.0);
                pack.push_back(double(u.evals));
                pack.push_back(u.w.lp);
                pack.push_back(u.w.ll);
                pack.insert(pack.end(), u.w.x.begin(), u.w.x.end());
                std::vector<double> dv = u.w.derived;
                dv.resize(nd, 0.0);
                pack.insert(pack.end(), dv.begin(), dv.end());
            }
            const auto all = Parallel::allgather(pack);
            for (std::size_t k = 0; k + stride <= all.size(); k += stride) {
                const std::size_t i = std::size_t(all[k]);
                if (all[k + 1] != 0.0)
                    accepted[i]++;
                n_like += long(all[k + 2]);
                W[i].lp = all[k + 3];
                W[i].ll = all[k + 4];
                W[i].x.assign(all.begin() + long(k + 5), all.begin() + long(k + 5 + d));
                W[i].derived.assign(all.begin() + long(k + 5 + d), all.begin() + long(k + stride));
            }
        };

        // ---- resume or start
        bool resumed = false;
        if (opt.resume) {
            std::ifstream f(ckpt_file);
            if (f) {
                std::vector<std::string> tok;
                for (std::string t; f >> t;)
                    tok.push_back(t);
                std::size_t k = 0;
                auto num = [&]() {
                    if (k >= tok.size())
                        throw std::runtime_error("run_ensemble: truncated " + ckpt_file);
                    return std::stod(tok[k++]);
                };
                if (tok.size() < 2 || tok[0] != "ensemble_checkpoint" || tok[1] != "1")
                    throw std::runtime_error("run_ensemble: " + ckpt_file + " is not an ensemble checkpoint");
                k = 2;
                const double sd = num(), snd = num(), sK = num(), ss = num();
                if (std::size_t(sd) != d || std::size_t(snd) != nd || int(sK) != K ||
                    std::uint64_t(ss) != (opt.seed & 0xffffffffffffULL))
                    throw std::runtime_error("run_ensemble: " + ckpt_file +
                                             " is from a run with other settings (parameters, walkers or seed)");
                step = long(num());
                n_like = long(num());
                tau_prev.resize(std::size_t(num()));
                for (auto & t : tau_prev)
                    t = num();
                for (int i = 0; i < K; i++) {
                    auto & w = W[std::size_t(i)];
                    accepted[std::size_t(i)] = long(num());
                    w.lp = num();
                    w.ll = num();
                    w.x.resize(d);
                    w.derived.resize(nd);
                    for (auto & v : w.x)
                        v = num();
                    for (auto & v : w.derived)
                        v = num();
                }
                // the samples so far
                std::ifstream s(walk_file);
                std::string line;
                while (std::getline(s, line)) {
                    std::istringstream is(line);
                    long st = 0;
                    int i = 0;
                    double mlp = 0.0;
                    if (!(is >> st >> i >> mlp))
                        continue;
                    if (st >= step || i < 0 || i >= K)
                        continue; // written after the checkpoint
                    std::vector<double> r(d + nd);
                    for (auto & v : r)
                        is >> v;
                    samples[std::size_t(i)].push_back(std::move(r));
                    samples_lp[std::size_t(i)].push_back(-mlp);
                }
                for (int i = 0; i < K; i++)
                    if (long(samples[std::size_t(i)].size()) != step)
                        throw std::runtime_error("run_ensemble: " + walk_file + " does not match the checkpoint");
                written_steps = 0; // rewrite the walker file at the next checkpoint (drops steps after it)
                resumed = true;
                if (talk)
                    std::cout << "  ensemble: resumed from " << ckpt_file << " at step " << step << "\n" << std::flush;
            }
        }
        if (!resumed) {
            std::vector<std::vector<double>> C =
                opt.initial_covmat.empty() ? post.diagonal_covariance() : opt.initial_covmat;
            std::vector<std::vector<double>> L;
            if (C.size() != d || !cholesky(C, L))
                throw std::invalid_argument("run_ensemble: initial_covmat must be a positive-definite d x d matrix");
            std::vector<std::size_t> all(static_cast<std::size_t>(K));
            std::iota(all.begin(), all.end(), 0);
            const auto x0 = post.start();
            parallel_update(all, [&](std::size_t i) {
                auto rng = make_rng(opt.seed, 0xba11, i, 0x656e);
                std::normal_distribution<double> N(0.0, 1.0);
                Update u;
                for (int tries = 0; tries < 10000; tries++) {
                    std::vector<double> z(d), x(d);
                    for (auto & v : z)
                        v = N(rng);
                    for (std::size_t a = 0; a < d; a++) {
                        x[a] = x0[a];
                        for (std::size_t b = 0; b <= a; b++)
                            x[a] += opt.init_scale * L[a][b] * z[b];
                    }
                    const auto p = post.evaluate(x);
                    u.evals++;
                    if (!p.valid())
                        continue;
                    u.w.x = x;
                    u.w.lp = p.logpost;
                    u.w.ll = p.loglike;
                    u.w.derived = p.derived;
                    if (u.w.derived.size() != nd)
                        throw std::runtime_error("run_ensemble: wrong number of derived parameters");
                    return u;
                }
                throw std::runtime_error("run_ensemble: no valid starting point for a walker near the start values");
            });
            std::fill(accepted.begin(), accepted.end(), 0);
            if (talk)
                std::cout << "  ensemble: " << d << " parameters, " << K << " walkers\n" << std::flush;
        }
        if (files && rank == 0)
            post.write_paramnames(opt.output_root);

        auto write_state = [&]() {
            if (!files || !opt.checkpoint || rank != 0)
                return;
            { // append the steps not written yet
                std::ofstream s(walk_file, written_steps == 0 ? std::ios::trunc : std::ios::app);
                s << std::setprecision(12);
                for (long st = written_steps; st < step; st++)
                    for (int i = 0; i < K; i++) {
                        s << st << " " << i << " " << -samples_lp[std::size_t(i)][std::size_t(st)];
                        for (double v : samples[std::size_t(i)][std::size_t(st)])
                            s << " " << v;
                        s << "\n";
                    }
            }
            written_steps = step;
            const std::string tmp = ckpt_file + ".tmp";
            {
                std::ofstream f(tmp);
                f << std::setprecision(17) << "ensemble_checkpoint 1\n"
                  << d << " " << nd << " " << K << " " << (opt.seed & 0xffffffffffffULL) << "\n"
                  << step << " " << n_like << "\n"
                  << tau_prev.size();
                for (double t : tau_prev) {
                    f << " ";
                    write_number(f, t);
                }
                f << "\n";
                for (int i = 0; i < K; i++) {
                    const auto & w = W[std::size_t(i)];
                    f << accepted[std::size_t(i)] << " ";
                    write_number(f, w.lp);
                    f << " ";
                    write_number(f, w.ll);
                    for (double v : w.x)
                        f << " " << v;
                    for (double v : w.derived)
                        f << " " << v;
                    f << "\n";
                }
            }
            std::rename(tmp.c_str(), ckpt_file.c_str());
        };
        if (!resumed)
            write_state();

        // cumulative move weights
        std::vector<double> cum;
        for (const auto & m : opt.moves)
            cum.push_back((cum.empty() ? 0.0 : cum.back()) + m.weight / wsum);
        const bool need_kde =
            std::any_of(opt.moves.begin(), opt.moves.end(), [](const auto & m) { return m.move == EnsembleMove::KDE; });

        auto tau_now = [&](long from) {
            std::vector<double> t(d);
            for (std::size_t p = 0; p < d; p++) {
                std::vector<std::vector<double>> s(static_cast<std::size_t>(K));
                for (int i = 0; i < K; i++)
                    for (long st = from; st < step; st++)
                        s[std::size_t(i)].push_back(samples[std::size_t(i)][std::size_t(st)][p]);
                t[p] = integrated_autocorr_time(s);
            }
            return t;
        };

        // ---- steps
        bool converged = false;
        long burn = opt.burn_in >= 0 ? opt.burn_in : 0;
        std::vector<double> tau;
        while (step < opt.max_steps) {
            // random split into two halves (the same on every process)
            std::vector<std::size_t> perm(static_cast<std::size_t>(K));
            std::iota(perm.begin(), perm.end(), 0);
            {
                auto rng = make_rng(opt.seed, std::uint64_t(step), 0x5711, 0x7370);
                std::shuffle(perm.begin(), perm.end(), rng);
            }
            for (int half = 0; half < 2; half++) {
                std::vector<std::size_t> active(perm.begin() + half * (K / 2), perm.begin() + (half + 1) * (K / 2));
                std::vector<std::size_t> other(perm.begin() + (1 - half) * (K / 2),
                                               perm.begin() + (2 - half) * (K / 2));
                std::vector<std::vector<double>> C;
                for (auto j : other)
                    C.push_back(W[j].x);
                const KDE kde = need_kde ? make_kde(C, opt.kde_bw_factor) : KDE();
                const std::size_t nc = C.size();
                parallel_update(active, [&](std::size_t i) {
                    auto rng = make_rng(opt.seed, std::uint64_t(step), std::uint64_t(i), 0x6d76);
                    std::uniform_real_distribution<double> U(0.0, 1.0);
                    std::normal_distribution<double> N(0.0, 1.0);
                    Update u;
                    u.w = W[i];
                    const auto & x = W[i].x;
                    const double r = U(rng);
                    std::size_t mi = 0;
                    while (mi + 1 < cum.size() && r >= cum[mi])
                        mi++;
                    std::vector<double> y(d);
                    double log_factor = 0.0;
                    switch (opt.moves[mi].move) {
                        case EnsembleMove::Stretch: {
                            const auto & c = C[std::uniform_int_distribution<std::size_t>(0, nc - 1)(rng)];
                            const double a = opt.stretch_a;
                            const double z = std::pow((a - 1.0) * U(rng) + 1.0, 2) / a;
                            for (std::size_t k = 0; k < d; k++)
                                y[k] = c[k] + z * (x[k] - c[k]);
                            log_factor = (double(d) - 1.0) * std::log(z);
                            break;
                        }
                        case EnsembleMove::Walk: {
                            const std::size_t s = opt.walk_subset > 0 ? std::min<std::size_t>(nc, opt.walk_subset) : nc;
                            const auto idx = distinct(nc, s, rng);
                            std::vector<double> m(d, 0.0);
                            for (auto j : idx)
                                for (std::size_t k = 0; k < d; k++)
                                    m[k] += C[j][k] / double(s);
                            y = x;
                            for (auto j : idx) {
                                const double g = N(rng);
                                for (std::size_t k = 0; k < d; k++)
                                    y[k] += g * (C[j][k] - m[k]);
                            }
                            break;
                        }
                        case EnsembleMove::DE: {
                            const auto idx = distinct(nc, 2, rng);
                            for (std::size_t k = 0; k < d; k++)
                                y[k] = x[k] + de_gamma * (C[idx[0]][k] - C[idx[1]][k]) + opt.de_sigma * N(rng);
                            break;
                        }
                        case EnsembleMove::DESnooker: {
                            const auto idx = distinct(nc, 3, rng);
                            const auto & z = C[idx[0]];
                            std::vector<double> e(d);
                            double norm = 0.0;
                            for (std::size_t k = 0; k < d; k++) {
                                e[k] = x[k] - z[k];
                                norm += e[k] * e[k];
                            }
                            norm = std::sqrt(norm);
                            if (!(norm > 0.0))
                                return u; // x on z: no move
                            double proj = 0.0;
                            for (std::size_t k = 0; k < d; k++) {
                                e[k] /= norm;
                                proj += e[k] * (C[idx[1]][k] - C[idx[2]][k]);
                            }
                            double norm_y = 0.0;
                            for (std::size_t k = 0; k < d; k++) {
                                y[k] = x[k] + opt.snooker_gamma * proj * e[k];
                                norm_y += (y[k] - z[k]) * (y[k] - z[k]);
                            }
                            if (!(norm_y > 0.0))
                                return u;
                            log_factor = (double(d) - 1.0) * (0.5 * std::log(norm_y) - std::log(norm));
                            break;
                        }
                        case EnsembleMove::KDE: {
                            if (!kde.ok)
                                return u; // degenerate complement: no move
                            const auto & c = C[std::uniform_int_distribution<std::size_t>(0, nc - 1)(rng)];
                            std::vector<double> g(d);
                            for (auto & v : g)
                                v = N(rng);
                            for (std::size_t k = 0; k < d; k++) {
                                y[k] = c[k];
                                for (std::size_t j = 0; j <= k; j++)
                                    y[k] += kde.L[k][j] * g[j];
                            }
                            log_factor = kde.logpdf(x) - kde.logpdf(y);
                            break;
                        }
                    }
                    const auto p = post.evaluate(y);
                    u.evals = 1;
                    if (!p.valid())
                        return u;
                    if (std::log(U(rng)) < log_factor + p.logpost - W[i].lp) {
                        if (p.derived.size() != nd)
                            throw std::runtime_error("run_ensemble: wrong number of derived parameters");
                        u.w.x = y;
                        u.w.lp = p.logpost;
                        u.w.ll = p.loglike;
                        u.w.derived = p.derived;
                        u.acc = true;
                    }
                    return u;
                });
            }
            for (int i = 0; i < K; i++) {
                const auto & w = W[std::size_t(i)];
                std::vector<double> row = w.x;
                row.insert(row.end(), w.derived.begin(), w.derived.end());
                samples[std::size_t(i)].push_back(std::move(row));
                samples_lp[std::size_t(i)].push_back(w.lp);
            }
            step++;
            if (step % opt.check_every == 0 || step == opt.max_steps) {
                const long from = opt.burn_in >= 0 ? std::min(opt.burn_in, step) : 0;
                const long used = step - from;
                tau = used >= 20 ? tau_now(from) : std::vector<double>(d, std::numeric_limits<double>::infinity());
                const double tmax = *std::max_element(tau.begin(), tau.end());
                bool stable = tau_prev.size() == d;
                for (std::size_t p = 0; stable && p < d; p++)
                    stable = std::fabs(tau[p] - tau_prev[p]) < opt.tau_rtol * tau[p];
                tau_prev = tau;
                double acc = 0.0;
                for (long a : accepted)
                    acc += double(a) / double(step) / K;
                if (talk)
                    std::cout << "  ensemble: step " << step << ", acceptance " << std::setprecision(3) << acc
                              << ", max tau = " << tmax << ", steps / tau = " << double(used) / tmax << "\n"
                              << std::flush;
                write_state();
                if (std::isfinite(tmax) && double(used) > opt.tau_factor * tmax && stable) {
                    converged = true;
                    break;
                }
            }
        }
        if (tau.empty()) { // resumed at the end, or max_steps reached before a check
            const long from = opt.burn_in >= 0 ? std::min(opt.burn_in, step) : 0;
            tau = step - from >= 20 ? tau_now(from) : std::vector<double>(d, std::numeric_limits<double>::infinity());
        }
        const double tmax = *std::max_element(tau.begin(), tau.end());
        if (opt.burn_in < 0)
            burn = std::isfinite(tmax) ? std::min<long>(step - 1, long(std::ceil(opt.burn_tau * tmax))) : step / 2;
        burn = std::min(burn, step);

        EnsembleResult res;
        res.tau = tau;
        res.steps = step;
        res.burn_in = burn;
        res.n_like = n_like;
        res.converged = converged;
        for (int i = 0; i < K; i++)
            res.acceptance.push_back(step > 0 ? double(accepted[std::size_t(i)]) / double(step) : 0.0);
        auto columns = [&]() {
            std::vector<ChainColumn> cols;
            for (const auto & p : post.params()) {
                ChainColumn c;
                c.name = p.name;
                c.label = p.label.empty() ? p.name : p.label;
                c.min = p.min;
                c.max = p.max;
                cols.push_back(c);
            }
            for (std::size_t i = 0; i < nd; i++) {
                ChainColumn c;
                c.name = post.derived_names()[i];
                c.label = post.derived_labels()[i];
                c.derived = true;
                cols.push_back(c);
            }
            return cols;
        };
        res.walkers.columns = res.posterior.columns = columns();
        res.posterior.add_chain();
        for (int i = 0; i < K; i++) {
            res.walkers.add_chain();
            for (long st = burn; st < step; st++) {
                res.walkers.weight.back().push_back(1.0);
                res.walkers.minuslogpost.back().push_back(-samples_lp[std::size_t(i)][std::size_t(st)]);
                res.walkers.values.back().push_back(samples[std::size_t(i)][std::size_t(st)]);
            }
        }
        for (long st = burn; st < step; st += opt.thin)
            for (int i = 0; i < K; i++) {
                res.posterior.weight[0].push_back(1.0);
                res.posterior.minuslogpost[0].push_back(-samples_lp[std::size_t(i)][std::size_t(st)]);
                res.posterior.values[0].push_back(samples[std::size_t(i)][std::size_t(st)]);
            }
        if (talk) {
            std::cout << "  ensemble " << (converged ? "converged" : "stopped at max_steps (not converged)") << ": "
                      << step << " steps, burn-in " << burn << ", acceptance " << std::setprecision(3)
                      << res.mean_acceptance() << ", max tau " << tmax << ", ~" << res.effective_samples()
                      << " effective samples, " << n_like << " likelihood evaluations\n"
                      << std::flush;
            if (res.mean_acceptance() < 0.15 || res.mean_acceptance() > 0.6)
                std::cout << "  WARNING: acceptance outside 0.15-0.6; consider other moves or stretch_a\n";
        }
        if (files && rank == 0) {
            write_chains(opt.output_root, res.posterior);
            std::ostringstream h1;
            h1 << "ensemble sampler: " << K << " walkers, " << step << " steps, burn-in " << burn << ", acceptance "
               << res.mean_acceptance() << ", max tau " << tmax << ", ~" << res.effective_samples()
               << " effective samples" << (converged ? "" : " (not converged)");
            write_chain_summary(opt.output_root, res.posterior, {h1.str()});
        }
        Parallel::barrier();
        return res;
    }

} // namespace FML::MCMC
