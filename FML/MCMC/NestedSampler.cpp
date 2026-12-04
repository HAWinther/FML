#include <FML/MCMC/NestedSampler.h>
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

        double log_add(double a, double b) {
            if (a == NEG_INF)
                return b;
            if (b == NEG_INF)
                return a;
            return std::max(a, b) + std::log1p(std::exp(-std::fabs(a - b)));
        }

        double norm_cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }

        // Inverse of the standard normal CDF: Acklam's rational approximation and one Halley step (~1e-15)
        double norm_quantile(double p) {
            p = std::clamp(p, 1e-300, 1.0 - 1e-16);
            static const double a[] = {-3.969683028665376e+01,
                                       2.209460984245205e+02,
                                       -2.759285104469687e+02,
                                       1.383577518672690e+02,
                                       -3.066479806614716e+01,
                                       2.506628277459239e+00};
            static const double b[] = {-5.447609879822406e+01,
                                       1.615858368580409e+02,
                                       -1.556989798598866e+02,
                                       6.680131188771972e+01,
                                       -1.328068155288572e+01};
            static const double c[] = {-7.784894002430293e-03,
                                       -3.223964580411365e-01,
                                       -2.400758277161838e+00,
                                       -2.549732539343734e+00,
                                       4.374664141464968e+00,
                                       2.938163982698783e+00};
            static const double d[] = {7.784695709041462e-03,
                                       3.224671290700398e-01,
                                       2.445134137142996e+00,
                                       3.754408661907416e+00};
            const double plow = 0.02425;
            double x;
            if (p < plow) {
                const double q = std::sqrt(-2.0 * std::log(p));
                x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
            } else if (p <= 1.0 - plow) {
                const double q = p - 0.5, r = q * q;
                x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
                    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
            } else {
                const double q = std::sqrt(-2.0 * std::log1p(-p));
                x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
            }
            const double e = norm_cdf(x) - p;
            const double u = e * std::sqrt(2.0 * M_PI) * std::exp(0.5 * x * x);
            return x - u / (1.0 + 0.5 * x * u);
        }

        // Random orthonormal n x n matrix (columns uniform on the sphere)
        std::vector<std::vector<double>> random_basis(std::size_t n, std::mt19937_64 & rng) {
            std::normal_distribution<double> N(0.0, 1.0);
            std::vector<std::vector<double>> Q(n, std::vector<double>(n));
            for (std::size_t k = 0; k < n; k++)
                for (;;) {
                    for (std::size_t i = 0; i < n; i++)
                        Q[i][k] = N(rng);
                    for (int pass = 0; pass < 2; pass++)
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
                    if (norm > 1e-8) {
                        for (std::size_t i = 0; i < n; i++)
                            Q[i][k] /= norm;
                        break;
                    }
                }
            return Q;
        }

        struct LivePoint {
            std::vector<double> u, x, derived;
            double logL = NEG_INF;
        };
        struct DeadPoint {
            std::vector<double> x, derived;
            double logL = NEG_INF;
            int n = 0; // live points when it was removed
        };

        // A point of the unit hypercube: parameters, ln L, derived (zeros if L = 0); counts the evaluation
        LivePoint evaluate_unit(const Posterior & post, const std::vector<double> & u, long & evals) {
            LivePoint p;
            p.u = u;
            p.x = prior_transform(post, u);
            const auto r = post.evaluate(p.x); // catches exceptions; invalid: loglike = -inf
            evals++;
            p.logL = r.valid() && std::isfinite(r.loglike) ? r.loglike : NEG_INF;
            p.derived = r.derived;
            if (!(p.logL > NEG_INF) || p.derived.size() != post.derived_names().size()) {
                if (p.logL > NEG_INF)
                    throw std::runtime_error("nested sampling: the likelihood returned " +
                                             std::to_string(p.derived.size()) + " derived parameters, expected " +
                                             std::to_string(post.derived_names().size()));
                p.derived.assign(post.derived_names().size(), 0.0);
            }
            return p;
        }

        bool in_cube(const std::vector<double> & u) {
            for (double v : u)
                if (!(v > 0.0 && v < 1.0))
                    return false;
            return true;
        }

        // num_repeats slice-sampling steps from start under the constraint ln L > threshold (Neal 2003), along the
        // columns of Lc R (R a random rotation, cycled through)
        LivePoint new_point(const Posterior & post,
                            const LivePoint & start,
                            double threshold,
                            const std::vector<std::vector<double>> & Lc,
                            int num_repeats,
                            std::mt19937_64 & rng,
                            long & evals) {
            const std::size_t d = start.u.size();
            std::uniform_real_distribution<double> U(0.0, 1.0);
            LivePoint cur = start;
            std::vector<std::vector<double>> R;
            std::size_t k = d;
            std::vector<double> v(d), y(d);
            auto at = [&](double t) {
                for (std::size_t i = 0; i < d; i++)
                    y[i] = cur.u[i] + t * v[i];
                return y;
            };
            auto inside = [&](double t) { // in the cube and above the threshold
                at(t);
                if (!in_cube(y))
                    return false;
                return evaluate_unit(post, y, evals).logL > threshold;
            };
            for (int rep = 0; rep < num_repeats; rep++) {
                if (k == d) {
                    R = random_basis(d, rng);
                    k = 0;
                }
                for (std::size_t i = 0; i < d; i++) {
                    v[i] = 0.0;
                    for (std::size_t j = 0; j <= i; j++)
                        v[i] += Lc[i][j] * R[j][k];
                }
                k++;
                const double r = U(rng);
                double left = -r, right = 1.0 - r;
                for (int s = 0; s < 100 && inside(left); s++)
                    left -= 1.0;
                for (int s = 0; s < 100 && inside(right); s++)
                    right += 1.0;
                for (int s = 0; s < 200; s++) {
                    const double t = left + U(rng) * (right - left);
                    at(t);
                    if (in_cube(y)) {
                        auto p = evaluate_unit(post, y, evals);
                        if (p.logL > threshold) {
                            cur = std::move(p);
                            break;
                        }
                    }
                    if (t < 0.0)
                        left = t;
                    else
                        right = t;
                    if (right - left < 1e-12)
                        break; // stay at the current point
                }
            }
            return cur;
        }

        // Lower Cholesky factor of the covariance of the live points (unit-cube coordinates)
        std::vector<std::vector<double>> live_cholesky(const std::vector<LivePoint> & live, std::size_t d) {
            std::vector<double> m(d, 0.0);
            const double n = double(live.size());
            for (const auto & p : live)
                for (std::size_t i = 0; i < d; i++)
                    m[i] += p.u[i] / n;
            std::vector<std::vector<double>> C(d, std::vector<double>(d, 0.0)), L;
            for (const auto & p : live)
                for (std::size_t i = 0; i < d; i++)
                    for (std::size_t j = 0; j <= i; j++)
                        C[i][j] += (p.u[i] - m[i]) * (p.u[j] - m[j]) / std::max(1.0, n - 1.0);
            for (std::size_t i = 0; i < d; i++)
                for (std::size_t j = 0; j < i; j++)
                    C[j][i] = C[i][j];
            for (double jitter = 0.0; jitter < 1.0; jitter = jitter == 0.0 ? 1e-14 : jitter * 100.0) {
                auto Cj = C;
                for (std::size_t i = 0; i < d; i++)
                    Cj[i][i] += jitter + 1e-300;
                if (cholesky(Cj, L))
                    return L;
            }
            L.assign(d, std::vector<double>(d, 0.0)); // degenerate: steps of 1e-3 of the cube
            for (std::size_t i = 0; i < d; i++)
                L[i][i] = 1e-3;
            return L;
        }

        // Tasks i = 0..n-1 spread over MPI processes (round robin) and OpenMP threads; task(i, evals) -> point.
        // Returns all points in task order on every process and adds the evaluations of all processes to n_like
        template <class F>
        std::vector<LivePoint>
        parallel_points(int n, std::size_t d, std::size_t nd, int threads, long & n_like, F task) {
            const int rank = Parallel::rank(), nproc = Parallel::size();
            std::vector<int> mine;
            for (int i = rank; i < n; i += nproc)
                mine.push_back(i);
            std::vector<LivePoint> local(mine.size());
            std::vector<long> evals(mine.size(), 0);
            std::string error;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int t = 0; t < int(mine.size()); t++) {
                try {
                    local[std::size_t(t)] = task(mine[std::size_t(t)], evals[std::size_t(t)]);
                } catch (const std::exception & e) {
#pragma omp critical(nested_error)
                    error = e.what();
                }
            }
            std::vector<double> failed(1, error.empty() ? 0.0 : 1.0);
            Parallel::allreduce_sum(failed);
            if (failed[0] > 0.0)
                throw std::runtime_error(error.empty() ? "nested sampling: a point failed on another process" : error);
            const std::size_t stride = 3 + 2 * d + nd;
            std::vector<double> pack;
            for (std::size_t t = 0; t < mine.size(); t++) {
                const auto & p = local[t];
                pack.push_back(double(mine[t]));
                pack.push_back(double(evals[t]));
                pack.push_back(p.logL);
                pack.insert(pack.end(), p.u.begin(), p.u.end());
                pack.insert(pack.end(), p.x.begin(), p.x.end());
                pack.insert(pack.end(), p.derived.begin(), p.derived.end());
            }
            const auto all = Parallel::allgather(pack);
            std::vector<LivePoint> out(static_cast<std::size_t>(n));
            for (std::size_t k = 0; k + stride <= all.size(); k += stride) {
                auto & p = out[std::size_t(all[k])];
                n_like += long(all[k + 1]);
                p.logL = all[k + 2];
                p.u.assign(all.begin() + long(k + 3), all.begin() + long(k + 3 + d));
                p.x.assign(all.begin() + long(k + 3 + d), all.begin() + long(k + 3 + 2 * d));
                p.derived.assign(all.begin() + long(k + 3 + 2 * d), all.begin() + long(k + stride));
            }
            return out;
        }

        std::mt19937_64 task_rng(std::uint64_t seed, std::uint64_t a, std::uint64_t b, std::uint64_t tag) {
            std::seed_seq s{seed, a, b, tag};
            return std::mt19937_64(s);
        }

        void write_number(std::ostream & f, double v) {
            if (std::isinf(v))
                f << (v < 0 ? "-inf" : "inf");
            else
                f << v;
        }
    } // namespace

    std::vector<double> prior_transform(const Posterior & post, const std::vector<double> & u) {
        const auto & par = post.params();
        if (u.size() != par.size())
            throw std::invalid_argument("prior_transform: wrong dimension");
        std::vector<double> x(par.size());
        for (std::size_t i = 0; i < par.size(); i++) {
            const auto & p = par[i];
            if (!p.gaussian_prior) {
                x[i] = p.min + u[i] * (p.max - p.min);
                continue;
            }
            const double a = (p.min - p.prior_mean) / p.prior_sigma, b = (p.max - p.prior_mean) / p.prior_sigma;
            double z;
            if (a > 0.0) { // interval in the upper tail: reflect for precision
                const double Fa = norm_cdf(-a), Fb = norm_cdf(-b);
                z = -norm_quantile(Fa - u[i] * (Fa - Fb));
            } else {
                const double Fa = norm_cdf(a), Fb = norm_cdf(b);
                z = norm_quantile(Fa + u[i] * (Fb - Fa));
            }
            x[i] = std::clamp(p.prior_mean + p.prior_sigma * z, p.min, p.max);
        }
        return x;
    }

    NestedResult run_nested(const Posterior & post, const NestedOptions & options) {
        NestedOptions opt = options;
        const std::size_t d = post.dim(), nd = post.derived_names().size();
        if (d == 0)
            throw std::invalid_argument("run_nested: no sampled parameters");
        for (const auto & p : post.params())
            if (!(p.max > p.min) || !std::isfinite(p.min) || !std::isfinite(p.max) ||
                (p.gaussian_prior && !(p.prior_sigma > 0.0)))
                throw std::invalid_argument("run_nested: parameter " + p.name +
                                            " needs a finite prior range min < max (and prior_sigma > 0)");
        const int n = opt.n_live > 0 ? opt.n_live : int(25 * d);
        const int nrep = opt.num_repeats > 0 ? opt.num_repeats : int(5 * d);
        const int rank = Parallel::rank(), nproc = Parallel::size();
        int nt = 1;
#ifdef _OPENMP
        nt = opt.threads > 0 ? std::min(opt.threads, omp_get_max_threads()) : omp_get_max_threads();
#endif
        const int batch = opt.batch > 0 ? opt.batch : std::clamp(nproc * nt, 1, std::max(1, n / 10));
        if (n < 2 || batch >= n)
            throw std::invalid_argument("run_nested: need n_live >= 2 and batch < n_live");
        if (!(opt.precision > 0.0) || opt.n_sims < 2)
            throw std::invalid_argument("run_nested: need precision > 0 and n_sims >= 2");
        const int every = std::max(1, n / batch);
        const int ckpt_every = opt.checkpoint_every > 0 ? opt.checkpoint_every : every;
        const int print_every = opt.print_every > 0 ? opt.print_every : every;
        const bool talk = opt.verbose && rank == 0;
        const bool files = !opt.output_root.empty();
        const std::string ckpt_file = opt.output_root + ".nested_checkpoint";

        std::vector<LivePoint> live;
        std::vector<DeadPoint> dead;
        long iteration = 0, n_like = 0;
        double logX = 0.0, logZ = NEG_INF; // expected ln X and running ln Z of the dead points

        // ---- resume or start
        bool resumed = false;
        if (opt.resume) {
            if (!files)
                throw std::invalid_argument("run_nested: resume needs output_root");
            std::ifstream f(ckpt_file);
            if (f) {
                std::vector<std::string> tok;
                std::string t;
                while (f >> t)
                    tok.push_back(t);
                std::size_t k = 0;
                auto num = [&]() {
                    if (k >= tok.size())
                        throw std::runtime_error("run_nested: truncated " + ckpt_file);
                    return std::stod(tok[k++]);
                };
                if (tok.size() < 2 || tok[0] != "nested_checkpoint" || tok[1] != "1")
                    throw std::runtime_error("run_nested: " + ckpt_file + " is not a nested-sampling checkpoint");
                k = 2;
                const double sd = num(), snd = num(), sn = num(), sb = num(), sr = num(), ss = num();
                if (std::size_t(sd) != d || std::size_t(snd) != nd || int(sn) != n || int(sb) != batch ||
                    int(sr) != nrep || std::uint64_t(ss) != (opt.seed & 0xffffffffffffULL))
                    throw std::runtime_error("run_nested: " + ckpt_file +
                                             " is from a run with other settings (parameters, n_live, batch, "
                                             "num_repeats or seed)");
                iteration = long(num());
                n_like = long(num());
                logX = num();
                logZ = num();
                live.resize(std::size_t(n));
                for (auto & p : live) {
                    p.logL = num();
                    p.u.resize(d);
                    p.x.resize(d);
                    p.derived.resize(nd);
                    for (auto & v : p.u)
                        v = num();
                    for (auto & v : p.x)
                        v = num();
                    for (auto & v : p.derived)
                        v = num();
                }
                dead.resize(std::size_t(num()));
                for (auto & p : dead) {
                    p.n = int(num());
                    p.logL = num();
                    p.x.resize(d);
                    p.derived.resize(nd);
                    for (auto & v : p.x)
                        v = num();
                    for (auto & v : p.derived)
                        v = num();
                }
                resumed = true;
                if (talk)
                    std::cout << "  nested sampling: resumed from " << ckpt_file << " at iteration " << iteration
                              << "\n"
                              << std::flush;
            }
        }
        if (!resumed) {
            live = parallel_points(n, d, nd, nt, n_like, [&](int i, long & evals) {
                auto rng = task_rng(opt.seed, 0x11fe, std::uint64_t(i), 0x6e65);
                std::uniform_real_distribution<double> U(0.0, 1.0);
                std::vector<double> u(d);
                for (auto & v : u)
                    v = U(rng);
                return evaluate_unit(post, u, evals);
            });
            if (talk)
                std::cout << "  nested sampling: " << d << " parameters, " << n << " live points, " << nrep
                          << " slice steps per point, " << batch << " per iteration\n"
                          << std::flush;
        }
        if (files && rank == 0)
            post.write_paramnames(opt.output_root);

        auto write_checkpoint = [&]() {
            if (!files || !opt.checkpoint || rank != 0)
                return;
            const std::string tmp = ckpt_file + ".tmp";
            {
                std::ofstream f(tmp);
                if (!f)
                    throw std::runtime_error("run_nested: cannot write " + tmp);
                f << std::setprecision(17);
                f << "nested_checkpoint 1\n"
                  << d << " " << nd << " " << n << " " << batch << " " << nrep << " " << (opt.seed & 0xffffffffffffULL)
                  << "\n"
                  << iteration << " " << n_like << " ";
                write_number(f, logX);
                f << " ";
                write_number(f, logZ);
                f << "\n";
                for (const auto & p : live) {
                    write_number(f, p.logL);
                    for (double v : p.u)
                        f << " " << v;
                    for (double v : p.x)
                        f << " " << v;
                    for (double v : p.derived)
                        f << " " << v;
                    f << "\n";
                }
                f << dead.size() << "\n";
                for (const auto & p : dead) {
                    f << p.n << " ";
                    write_number(f, p.logL);
                    for (double v : p.x)
                        f << " " << v;
                    for (double v : p.derived)
                        f << " " << v;
                    f << "\n";
                }
            }
            std::rename(tmp.c_str(), ckpt_file.c_str());
        };

        auto remove = [&](const LivePoint & p, int nlive) {
            dead.push_back({p.x, p.derived, p.logL, nlive});
            const double dlogX = -1.0 / nlive;
            if (p.logL > NEG_INF)
                logZ = log_add(logZ, p.logL + logX + std::log(-std::expm1(dlogX)));
            logX += dlogX;
        };
        auto live_evidence = [&]() { // ln (X mean L) of the live points
            double s = NEG_INF;
            for (const auto & p : live)
                s = log_add(s, p.logL);
            return logX + s - std::log(double(live.size()));
        };

        // ---- iterations
        bool converged = false;
        for (;;) {
            const double lz_live = live_evidence();
            if (logZ > NEG_INF && lz_live - logZ < std::log(opt.precision)) {
                converged = true;
                break;
            }
            if (opt.max_iterations > 0 && iteration >= opt.max_iterations)
                break;
            // the batch lowest points
            std::vector<std::size_t> order(live.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return live[a].logL < live[b].logL;
            });
            for (int j = 0; j < batch; j++)
                remove(live[order[std::size_t(j)]], n - j);
            const double threshold = live[order[std::size_t(batch - 1)]].logL;
            std::vector<LivePoint> rest;
            for (std::size_t j = std::size_t(batch); j < order.size(); j++)
                rest.push_back(std::move(live[order[j]]));
            std::vector<std::size_t> starts;
            for (std::size_t j = 0; j < rest.size(); j++)
                if (rest[j].logL > threshold)
                    starts.push_back(j);
            if (starts.empty())
                throw std::runtime_error(threshold == NEG_INF ?
                                             "run_nested: the likelihood is zero at all live points" :
                                             "run_nested: the likelihood is flat over the live points (a plateau)");
            const auto Lc = live_cholesky(rest, d);
            auto fresh = parallel_points(batch, d, nd, nt, n_like, [&](int j, long & evals) {
                auto rng = task_rng(opt.seed, std::uint64_t(iteration + 1), std::uint64_t(j), 0x736c);
                std::uniform_int_distribution<std::size_t> pick(0, starts.size() - 1);
                const auto & s = rest[starts[pick(rng)]];
                return new_point(post, s, threshold, Lc, nrep, rng, evals);
            });
            live = std::move(rest);
            for (auto & p : fresh)
                live.push_back(std::move(p));
            iteration++;
            if (talk && iteration % print_every == 0)
                std::cout << "  nested: iteration " << iteration << ", " << dead.size()
                          << " dead points, ln Z = " << std::setprecision(6) << logZ
                          << ", ln(Z_live / Z) = " << live_evidence() - logZ << ", " << n_like
                          << " likelihood evaluations\n"
                          << std::flush;
            if (iteration % ckpt_every == 0)
                write_checkpoint();
        }
        write_checkpoint();

        // ---- final live points as the last shells, then the evidence with simulated shrinkage
        NestedResult res;
        res.iterations = iteration;
        res.n_dead = long(dead.size());
        res.converged = converged;
        res.n_like = n_like;
        {
            std::vector<std::size_t> order(live.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return live[a].logL < live[b].logL;
            });
            for (std::size_t j = 0; j < order.size(); j++)
                remove(live[order[j]], int(order.size() - j));
        }
        std::vector<double> logw(dead.size());
        {
            double lx = 0.0;
            for (std::size_t i = 0; i < dead.size(); i++) {
                const double dl = -1.0 / dead[i].n;
                logw[i] = dead[i].logL > NEG_INF ? dead[i].logL + lx + std::log(-std::expm1(dl)) : NEG_INF;
                lx += dl;
            }
        }
        res.logZ = NEG_INF;
        for (double w : logw)
            res.logZ = log_add(res.logZ, w);
        if (!(res.logZ > NEG_INF))
            throw std::runtime_error("run_nested: zero evidence (the likelihood is zero everywhere sampled)");
        res.information = 0.0;
        for (std::size_t i = 0; i < dead.size(); i++)
            if (logw[i] > NEG_INF)
                res.information += std::exp(logw[i] - res.logZ) * (dead[i].logL - res.logZ);
        {
            double s = 0.0, s2 = 0.0;
            for (int sim = 0; sim < opt.n_sims; sim++) {
                auto rng = task_rng(opt.seed, 0x5157, std::uint64_t(sim), 0x7a);
                std::uniform_real_distribution<double> U(0.0, 1.0);
                double lx = 0.0, lz = NEG_INF;
                for (const auto & p : dead) {
                    const double t = std::log(1.0 - U(rng)) / p.n; // ln of t ~ Beta(n, 1)
                    if (p.logL > NEG_INF)
                        lz = log_add(lz, p.logL + lx + std::log(-std::expm1(t)));
                    lx += t;
                }
                s += lz;
                s2 += lz * lz;
            }
            const double m = s / opt.n_sims;
            res.logZ_err = std::sqrt(std::max(0.0, (s2 - opt.n_sims * m * m) / (opt.n_sims - 1.0)));
        }

        // ---- posterior chain
        auto & ch = res.posterior;
        for (const auto & p : post.params()) {
            ChainColumn c;
            c.name = p.name;
            c.label = p.label.empty() ? p.name : p.label;
            c.min = p.min;
            c.max = p.max;
            ch.columns.push_back(c);
        }
        for (std::size_t i = 0; i < nd; i++) {
            ChainColumn c;
            c.name = post.derived_names()[i];
            c.label = post.derived_labels()[i];
            c.derived = true;
            ch.columns.push_back(c);
        }
        ch.add_chain();
        const double wmax = *std::max_element(logw.begin(), logw.end());
        for (std::size_t i = 0; i < dead.size(); i++) {
            const double w = std::exp(logw[i] - wmax);
            if (!(w > 0.0))
                continue;
            std::vector<double> row = dead[i].x;
            row.insert(row.end(), dead[i].derived.begin(), dead[i].derived.end());
            ch.weight[0].push_back(w);
            ch.minuslogpost[0].push_back(-(dead[i].logL + post.log_prior(dead[i].x)));
            ch.values[0].push_back(std::move(row));
        }
        if (talk) {
            std::cout << "  nested sampling " << (converged ? "converged" : "stopped at max_iterations")
                      << ": ln Z = " << std::setprecision(8) << res.logZ << " +- " << std::setprecision(3)
                      << res.logZ_err << ", information H = " << res.information << " nats, " << iteration
                      << " iterations, " << res.n_like << " likelihood evaluations, posterior effective samples "
                      << ch.kish_ess() << "\n"
                      << std::flush;
        }
        if (files && rank == 0) {
            write_chains(opt.output_root, ch);
            std::ostringstream h1, h2;
            h1 << std::setprecision(10) << "nested sampling: ln Z = " << res.logZ << " +- " << res.logZ_err;
            h2 << "information H = " << res.information << " nats, " << n << " live points, " << res.n_dead
               << " dead points, " << res.n_like << " likelihood evaluations" << (converged ? "" : " (not converged)");
            write_chain_summary(opt.output_root, ch, {h1.str(), h2.str()});
            std::ofstream f(opt.output_root + ".evidence.txt");
            f << std::setprecision(12)
              << "# logZ logZ_err information n_live num_repeats iterations n_dead n_like "
                 "converged\n"
              << res.logZ << " " << res.logZ_err << " " << res.information << " " << n << " " << nrep << " "
              << iteration << " " << res.n_dead << " " << res.n_like << " " << (converged ? 1 : 0) << "\n";
        }
        Parallel::barrier();
        return res;
    }

} // namespace FML::MCMC
