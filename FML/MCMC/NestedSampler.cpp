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
            int cluster = 0;
        };
        struct DeadPoint {
            std::vector<double> x, derived;
            double logL = NEG_INF;
            int n = 0;       // live points of its cluster when it was removed
            int cluster = 0; // its cluster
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

        // Unit-cube coordinates of points, whitened by their own covariance (Cholesky; diagonal if singular)
        std::vector<std::vector<double>> whitened(const std::vector<LivePoint> & pts, std::size_t d) {
            const auto L = live_cholesky(pts, d);
            std::vector<double> m(d, 0.0);
            for (const auto & p : pts)
                for (std::size_t i = 0; i < d; i++)
                    m[i] += p.u[i] / double(pts.size());
            std::vector<std::vector<double>> w(pts.size(), std::vector<double>(d));
            for (std::size_t k = 0; k < pts.size(); k++)
                for (std::size_t i = 0; i < d; i++) { // solve L y = u - m
                    double v = pts[k].u[i] - m[i];
                    for (std::size_t j = 0; j < i; j++)
                        v -= L[i][j] * w[k][j];
                    w[k][i] = v / L[i][i];
                }
            return w;
        }

        // Connected components of the graph joining every point to its k nearest neighbours (either direction)
        std::vector<int> knn_components(const std::vector<std::vector<double>> & w, int k, int & ncomp) {
            const std::size_t m = w.size();
            std::vector<std::vector<std::size_t>> adj(m);
            std::vector<std::pair<double, std::size_t>> dist(m);
            for (std::size_t a = 0; a < m; a++) {
                for (std::size_t b = 0; b < m; b++) {
                    double s = 0.0;
                    for (std::size_t i = 0; i < w[a].size(); i++)
                        s += (w[a][i] - w[b][i]) * (w[a][i] - w[b][i]);
                    dist[b] = {b == a ? std::numeric_limits<double>::infinity() : s, b};
                }
                std::partial_sort(dist.begin(), dist.begin() + std::min<std::size_t>(std::size_t(k), m), dist.end());
                for (int q = 0; q < k && std::size_t(q) < m - 1; q++) {
                    adj[a].push_back(dist[std::size_t(q)].second);
                    adj[dist[std::size_t(q)].second].push_back(a);
                }
            }
            std::vector<int> label(m, -1);
            ncomp = 0;
            for (std::size_t a = 0; a < m; a++) {
                if (label[a] >= 0)
                    continue;
                std::vector<std::size_t> stack = {a};
                label[a] = ncomp;
                while (!stack.empty()) {
                    const auto v = stack.back();
                    stack.pop_back();
                    for (auto u : adj[v])
                        if (label[u] < 0) {
                            label[u] = ncomp;
                            stack.push_back(u);
                        }
                }
                ncomp++;
            }
            return label;
        }

        bool same_partition(const std::vector<int> & a, const std::vector<int> & b) {
            std::vector<int> map_ab(a.size() + 1, -1), map_ba(b.size() + 1, -1);
            for (std::size_t i = 0; i < a.size(); i++) {
                auto & x = map_ab[std::size_t(a[i])];
                auto & y = map_ba[std::size_t(b[i])];
                if ((x >= 0 && x != b[i]) || (y >= 0 && y != a[i]))
                    return false;
                x = b[i];
                y = a[i];
            }
            return true;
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
            const std::size_t stride = 4 + 2 * d + nd;
            std::vector<double> pack;
            for (std::size_t t = 0; t < mine.size(); t++) {
                const auto & p = local[t];
                pack.push_back(double(mine[t]));
                pack.push_back(double(evals[t]));
                pack.push_back(p.logL);
                pack.push_back(double(p.cluster));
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
                p.cluster = int(all[k + 3]);
                p.u.assign(all.begin() + long(k + 4), all.begin() + long(k + 4 + d));
                p.x.assign(all.begin() + long(k + 4 + d), all.begin() + long(k + 4 + 2 * d));
                p.derived.assign(all.begin() + long(k + 4 + 2 * d), all.begin() + long(k + stride));
            }
            return out;
        }

        // ---- MultiNest-style ellipsoidal bounds in the unit hypercube (method = "ellipsoid")
        double log_unit_ball_volume(int d) { return 0.5 * d * std::log(M_PI) - std::lgamma(0.5 * d + 1.0); }

        struct Ellipsoid {
            std::vector<double> c;                 // centre
            std::vector<std::vector<double>> L;    // Cholesky factor of A: {x : (x - c)^T A^-1 (x - c) <= 1}
            std::vector<std::vector<double>> Ainv; // A^-1
            double logvol = 0.0;
            bool contains(const std::vector<double> & u) const {
                const std::size_t d = c.size();
                double s = 0.0;
                for (std::size_t i = 0; i < d; i++) {
                    double r = 0.0;
                    for (std::size_t j = 0; j < d; j++)
                        r += Ainv[i][j] * (u[j] - c[j]);
                    s += (u[i] - c[i]) * r;
                }
                return s <= 1.0 + 1e-12;
            }
            void scale_to_logvol(double lv) { // A -> f A
                const double f = std::exp(2.0 * (lv - logvol) / double(c.size())), sf = std::sqrt(f);
                for (std::size_t i = 0; i < c.size(); i++)
                    for (std::size_t j = 0; j < c.size(); j++) {
                        L[i][j] *= sf;
                        Ainv[i][j] /= f;
                    }
                logvol = lv;
            }
        };

        // The bounds of one cluster: its ellipsoids, ln of their total volume, and whether the whole cube is used
        struct Bounds {
            std::vector<Ellipsoid> ell;
            double logvol = NEG_INF;
            bool cube = true;
        };

        // The smallest ellipsoid of the shape of the points' covariance that encloses all of them
        bool fit_ellipsoid(const std::vector<std::vector<double>> & pts, std::size_t d, Ellipsoid & e) {
            const std::size_t m = pts.size();
            if (m <= d)
                return false;
            e.c.assign(d, 0.0);
            for (const auto & p : pts)
                for (std::size_t i = 0; i < d; i++)
                    e.c[i] += p[i] / double(m);
            std::vector<std::vector<double>> C(d, std::vector<double>(d, 0.0)), Cinv;
            for (const auto & p : pts)
                for (std::size_t i = 0; i < d; i++)
                    for (std::size_t j = 0; j <= i; j++)
                        C[i][j] += (p[i] - e.c[i]) * (p[j] - e.c[j]) / double(m - 1);
            for (std::size_t i = 0; i < d; i++)
                for (std::size_t j = 0; j < i; j++)
                    C[j][i] = C[i][j];
            if (!spd_inverse(C, Cinv)) {
                double tr = 0.0;
                for (std::size_t i = 0; i < d; i++)
                    tr += C[i][i];
                for (std::size_t i = 0; i < d; i++)
                    C[i][i] += 1e-10 * tr / double(d) + 1e-300;
                if (!spd_inverse(C, Cinv))
                    return false;
            }
            double k = 0.0; // the largest Mahalanobis distance^2
            for (const auto & p : pts) {
                double s = 0.0;
                for (std::size_t i = 0; i < d; i++)
                    for (std::size_t j = 0; j < d; j++)
                        s += (p[i] - e.c[i]) * Cinv[i][j] * (p[j] - e.c[j]);
                k = std::max(k, s);
            }
            k *= 1.0 + 1e-9;
            if (!(k > 0.0))
                return false;
            for (std::size_t i = 0; i < d; i++)
                for (std::size_t j = 0; j < d; j++) {
                    C[i][j] *= k;
                    Cinv[i][j] /= k;
                }
            if (!cholesky(C, e.L))
                return false;
            e.Ainv = Cinv;
            e.logvol = log_unit_ball_volume(int(d));
            for (std::size_t i = 0; i < d; i++)
                e.logvol += std::log(e.L[i][i]);
            return std::isfinite(e.logvol);
        }

        // MultiNest's recursive splitting by 2-means; logX is the expected volume of all n_total points
        void split_ellipsoids(const std::vector<std::vector<double>> & pts,
                              std::size_t d,
                              double logX,
                              int n_total,
                              bool aggressive,
                              double enlargement,
                              std::vector<Ellipsoid> & out) {
            const std::size_t m = pts.size();
            Ellipsoid E;
            if (!fit_ellipsoid(pts, d, E))
                throw std::runtime_error("ellipsoid fit failed");
            const double lv_expected = logX + std::log(double(m) / double(n_total));
            const double lv = std::max(E.logvol, lv_expected);
            const std::size_t min_points = 2 * (d + 1);
            if (m >= 2 * min_points) {
                // 2-means, started from the point farthest from the centre and the point farthest from that one
                auto farthest = [&](const std::vector<double> & a) {
                    std::size_t best_p = 0;
                    double best_d = -1.0;
                    for (std::size_t q = 0; q < m; q++) {
                        double s2 = 0.0;
                        for (std::size_t i = 0; i < d; i++)
                            s2 += (pts[q][i] - a[i]) * (pts[q][i] - a[i]);
                        if (s2 > best_d) {
                            best_d = s2;
                            best_p = q;
                        }
                    }
                    return best_p;
                };
                std::vector<double> c0 = pts[farthest(E.c)];
                std::vector<double> c1 = pts[farthest(c0)];
                std::vector<int> lab(m, -1);
                for (int it = 0; it < 100; it++) {
                    bool changed = false;
                    for (std::size_t q = 0; q < m; q++) {
                        double d0 = 0.0, d1 = 0.0;
                        for (std::size_t i = 0; i < d; i++) {
                            d0 += (pts[q][i] - c0[i]) * (pts[q][i] - c0[i]);
                            d1 += (pts[q][i] - c1[i]) * (pts[q][i] - c1[i]);
                        }
                        const int l = d1 < d0 ? 1 : 0;
                        if (l != lab[q]) {
                            lab[q] = l;
                            changed = true;
                        }
                    }
                    if (!changed)
                        break;
                    std::vector<double> s0(d, 0.0), s1(d, 0.0);
                    std::size_t n0 = 0, n1 = 0;
                    for (std::size_t q = 0; q < m; q++) {
                        auto & sum = lab[q] ? s1 : s0;
                        (lab[q] ? n1 : n0)++;
                        for (std::size_t i = 0; i < d; i++)
                            sum[i] += pts[q][i];
                    }
                    if (n0 == 0 || n1 == 0)
                        break;
                    for (std::size_t i = 0; i < d; i++) {
                        c0[i] = s0[i] / double(n0);
                        c1[i] = s1[i] / double(n1);
                    }
                }
                std::vector<std::vector<double>> P0, P1;
                for (std::size_t q = 0; q < m; q++)
                    (lab[q] ? P1 : P0).push_back(pts[q]);
                Ellipsoid E0, E1;
                if (P0.size() >= min_points && P1.size() >= min_points && fit_ellipsoid(P0, d, E0) &&
                    fit_ellipsoid(P1, d, E1)) {
                    const double lv0 = std::max(E0.logvol, logX + std::log(double(P0.size()) / double(n_total)));
                    const double lv1 = std::max(E1.logvol, logX + std::log(double(P1.size()) / double(n_total)));
                    const bool smaller =
                        aggressive ? log_add(lv0, lv1) < lv : log_add(lv0, lv1) < std::log(0.5) + lv;
                    if (smaller || (aggressive && E.logvol > std::log(2.0) + lv_expected)) {
                        split_ellipsoids(P0, d, logX, n_total, aggressive, enlargement, out);
                        split_ellipsoids(P1, d, logX, n_total, aggressive, enlargement, out);
                        return;
                    }
                }
            }
            E.scale_to_logvol(lv + std::log(enlargement));
            out.push_back(std::move(E));
        }

        // Uniform in the ellipsoid k, chosen with probability proportional to its volume (overlaps not corrected)
        std::vector<double> raw_draw(const Bounds & b, std::size_t d, std::mt19937_64 & g) {
            std::uniform_real_distribution<double> U(0.0, 1.0);
            std::normal_distribution<double> N(0.0, 1.0);
            const double r = U(g);
            std::size_t k = 0;
            double cum = 0.0;
            for (k = 0; k + 1 < b.ell.size(); k++)
                if ((cum += std::exp(b.ell[k].logvol - b.logvol)) >= r)
                    break;
            const auto & e = b.ell[k];
            std::vector<double> z(d), u(d);
            double nz = 0.0;
            for (auto & v : z) {
                v = N(g);
                nz += v * v;
            }
            const double rad = std::pow(U(g), 1.0 / double(d)) / std::sqrt(nz);
            for (std::size_t i = 0; i < d; i++) {
                double x = e.c[i];
                for (std::size_t j = 0; j <= i; j++)
                    x += e.L[i][j] * z[j] * rad;
                u[i] = x;
            }
            return u;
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
        const int cmin = opt.cluster_min > 0 ? opt.cluster_min : std::max(int(d) + 2, 5);
        if (opt.method != "slice" && opt.method != "ellipsoid")
            throw std::invalid_argument("run_nested: method must be slice or ellipsoid");
        const bool ellipsoids = opt.method == "ellipsoid";
        if (!(opt.enlargement >= 1.0) || opt.evidence_tolerance < 0.0 || opt.max_draws < 0)
            throw std::invalid_argument("run_nested: need enlargement >= 1, evidence_tolerance >= 0, max_draws >= 0");
        const long update_dead = opt.update_every > 0 ? opt.update_every : std::max(1, n / 20);
        const long max_draws = opt.max_draws > 0 ? opt.max_draws : 1000000;
        const int every = std::max(1, n / batch);
        const int ckpt_every = opt.checkpoint_every > 0 ? opt.checkpoint_every : every;
        const int print_every = opt.print_every > 0 ? opt.print_every : every;
        const bool talk = opt.verbose && rank == 0;
        const bool files = !opt.output_root.empty();
        const std::string ckpt_file = opt.output_root + ".nested_checkpoint";

        // State: live points (each in a cluster), dead points (cluster and its live points when removed), the
        // clusters with their expected ln X and ln Z, and the splits (when, parent, children with their points)
        struct Cluster {
            int id = 0;
            double logX = 0.0, logZ = NEG_INF;
        };
        struct Split {
            long at = 0; // number of dead points when it happened
            int parent = 0;
            std::vector<std::pair<int, int>> children; // (id, live points)
        };
        std::vector<LivePoint> live;
        std::vector<DeadPoint> dead;
        std::vector<Cluster> clusters(1); // active clusters; cluster 0 is the whole prior
        std::vector<Split> splits;
        int next_id = 1;
        long iteration = 0, n_like = 0;
        std::vector<std::pair<int, Bounds>> bounds; // ellipsoid: (cluster id, bounds)
        long bounds_built_at = -1;                   // ellipsoid: dead points when the bounds were built
        double logZ = NEG_INF; // expected, running
        auto cluster_index = [&](int id) {
            for (std::size_t c = 0; c < clusters.size(); c++)
                if (clusters[c].id == id)
                    return c;
            throw std::runtime_error("run_nested: internal error (unknown cluster)");
        };

        // ---- resume or start
        bool resumed = false;
        if (opt.resume) {
            if (!files)
                throw std::invalid_argument("run_nested: resume needs output_root");
            std::ifstream f(ckpt_file);
            if (f) {
                std::vector<std::string> tok;
                for (std::string t; f >> t;)
                    tok.push_back(t);
                std::size_t k = 0;
                auto num = [&]() {
                    if (k >= tok.size())
                        throw std::runtime_error("run_nested: truncated " + ckpt_file);
                    return std::stod(tok[k++]);
                };
                if (tok.size() < 2 || tok[0] != "nested_checkpoint" || (tok[1] != "1" && tok[1] != "2" && tok[1] != "3"))
                    throw std::runtime_error("run_nested: " + ckpt_file + " is not a nested-sampling checkpoint");
                const int version = std::stoi(tok[1]);
                k = 2;
                const double sd = num(), snd = num(), sn = num(), sb = num(), sr = num(), ss = num();
                const bool sclust = version >= 2 ? num() != 0.0 : false;
                const bool sell = version >= 3 ? num() != 0.0 : false;
                if (std::size_t(sd) != d || std::size_t(snd) != nd || int(sn) != n || int(sb) != batch ||
                    int(sr) != nrep || std::uint64_t(ss) != (opt.seed & 0xffffffffffffULL) ||
                    (version >= 2 && sclust != opt.clustering) || sell != ellipsoids)
                    throw std::runtime_error("run_nested: " + ckpt_file +
                                             " is from a run with other settings (parameters, n_live, batch, "
                                             "num_repeats, seed, clustering or method)");
                iteration = long(num());
                n_like = long(num());
                if (version == 1) { // one cluster
                    clusters[0].logX = num();
                    logZ = num();
                    clusters[0].logZ = logZ;
                } else {
                    logZ = num();
                    next_id = int(num());
                    clusters.resize(std::size_t(num()));
                    for (auto & c : clusters) {
                        c.id = int(num());
                        c.logX = num();
                        c.logZ = num();
                    }
                }
                live.resize(std::size_t(n));
                for (auto & p : live) {
                    p.cluster = version >= 2 ? int(num()) : 0;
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
                    p.cluster = version >= 2 ? int(num()) : 0;
                    p.n = int(num());
                    p.logL = num();
                    p.x.resize(d);
                    p.derived.resize(nd);
                    for (auto & v : p.x)
                        v = num();
                    for (auto & v : p.derived)
                        v = num();
                }
                if (version >= 2) {
                    splits.resize(std::size_t(num()));
                    for (auto & s : splits) {
                        s.at = long(num());
                        s.parent = int(num());
                        s.children.resize(std::size_t(num()));
                        for (auto & [id, m] : s.children) {
                            id = int(num());
                            m = int(num());
                        }
                    }
                }
                if (version >= 3) {
                    bounds_built_at = long(num());
                    bounds.resize(std::size_t(num()));
                    for (auto & [id, b] : bounds) {
                        id = int(num());
                        b.cube = num() != 0.0;
                        b.logvol = num();
                        b.ell.resize(std::size_t(num()));
                        for (auto & e : b.ell) {
                            e.logvol = num();
                            e.c.resize(d);
                            for (auto & v : e.c)
                                v = num();
                            e.L.assign(d, std::vector<double>(d));
                            for (auto & row : e.L)
                                for (auto & v : row)
                                    v = num();
                            e.Ainv.assign(d, std::vector<double>(d));
                            for (auto & row : e.Ainv)
                                for (auto & v : row)
                                    v = num();
                        }
                    }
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
                std::cout << "  nested sampling: " << d << " parameters, " << n << " live points, "
                          << (ellipsoids ? "ellipsoidal bounds (enlargement " + std::to_string(opt.enlargement) + ")"
                                         : std::to_string(nrep) + " slice steps per point")
                          << ", " << batch << " per iteration"
                          << (opt.clustering ? ", clustering" : "") << "\n"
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
                f << "nested_checkpoint 3\n"
                  << d << " " << nd << " " << n << " " << batch << " " << nrep << " " << (opt.seed & 0xffffffffffffULL)
                  << " " << (opt.clustering ? 1 : 0) << " " << (ellipsoids ? 1 : 0) << "\n"
                  << iteration << " " << n_like << " ";
                write_number(f, logZ);
                f << " " << next_id << " " << clusters.size() << "\n";
                for (const auto & c : clusters) {
                    f << c.id << " ";
                    write_number(f, c.logX);
                    f << " ";
                    write_number(f, c.logZ);
                    f << "\n";
                }
                for (const auto & p : live) {
                    f << p.cluster << " ";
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
                    f << p.cluster << " " << p.n << " ";
                    write_number(f, p.logL);
                    for (double v : p.x)
                        f << " " << v;
                    for (double v : p.derived)
                        f << " " << v;
                    f << "\n";
                }
                f << splits.size() << "\n";
                for (const auto & s : splits) {
                    f << s.at << " " << s.parent << " " << s.children.size();
                    for (const auto & [id, m] : s.children)
                        f << " " << id << " " << m;
                    f << "\n";
                }
                f << bounds_built_at << " " << bounds.size() << "\n";
                for (const auto & [id, b] : bounds) {
                    f << id << " " << (b.cube ? 1 : 0) << " ";
                    write_number(f, b.logvol);
                    f << " " << b.ell.size() << "\n";
                    for (const auto & e : b.ell) {
                        write_number(f, e.logvol);
                        for (double v : e.c)
                            f << " " << v;
                        for (const auto & row : e.L)
                            for (double v : row)
                                f << " " << v;
                        for (const auto & row : e.Ainv)
                            for (double v : row)
                                f << " " << v;
                        f << "\n";
                    }
                }
            }
            std::rename(tmp.c_str(), ckpt_file.c_str());
        };

        // A point of cluster id with nlive points in that cluster is removed: its shell
        auto remove = [&](const LivePoint & p, int nlive) {
            dead.push_back({p.x, p.derived, p.logL, nlive, p.cluster});
            auto & c = clusters[cluster_index(p.cluster)];
            const double dlogX = -1.0 / nlive;
            if (p.logL > NEG_INF) {
                const double w = p.logL + c.logX + std::log(-std::expm1(dlogX));
                logZ = log_add(logZ, w);
                c.logZ = log_add(c.logZ, w);
            }
            c.logX += dlogX;
        };
        auto live_evidence = [&]() { // ln sum_c X_c (mean L in c)
            double total = NEG_INF;
            for (const auto & c : clusters) {
                double s = NEG_INF;
                int m = 0;
                for (const auto & p : live)
                    if (p.cluster == c.id) {
                        s = log_add(s, p.logL);
                        m++;
                    }
                if (m > 0)
                    total = log_add(total, c.logX + s - std::log(double(m)));
            }
            return total;
        };
        // Re-cluster the live points of every cluster large enough (process-independent: same on all processes)
        auto recluster = [&]() {
            std::vector<Cluster> next;
            for (const auto & c : clusters) {
                std::vector<std::size_t> idx;
                for (std::size_t i = 0; i < live.size(); i++)
                    if (live[i].cluster == c.id)
                        idx.push_back(i);
                const int m = int(idx.size());
                std::vector<int> labels;
                int ncomp = 1;
                if (m >= 2 * cmin) {
                    std::vector<LivePoint> pts;
                    for (auto i : idx)
                        pts.push_back(live[i]);
                    const auto w = whitened(pts, d);
                    const int k1 = std::min(m - 1, std::max(5, int(d) + 1));
                    const int k2 = std::min(m - 1, 2 * k1);
                    int n1 = 0, n2 = 0;
                    const auto l1 = knn_components(w, k1, n1);
                    const auto l2 = knn_components(w, k2, n2);
                    // a split is kept if both neighbourhoods give the same partition with no piece below cmin
                    if (n1 >= 2 && n1 == n2 && same_partition(l1, l2)) {
                        std::vector<int> sizes(std::size_t(n1), 0);
                        for (int l : l1)
                            sizes[std::size_t(l)]++;
                        if (*std::min_element(sizes.begin(), sizes.end()) >= cmin) {
                            labels = l1;
                            ncomp = n1;
                        }
                    }
                }
                if (ncomp == 1) {
                    next.push_back(c);
                    continue;
                }
                Split s;
                s.at = long(dead.size());
                s.parent = c.id;
                std::vector<int> sizes(std::size_t(ncomp), 0);
                for (int l : labels)
                    sizes[std::size_t(l)]++;
                std::vector<int> ids(static_cast<std::size_t>(ncomp));
                for (int q = 0; q < ncomp; q++) {
                    ids[std::size_t(q)] = next_id++;
                    s.children.push_back({ids[std::size_t(q)], sizes[std::size_t(q)]});
                    Cluster child;
                    child.id = ids[std::size_t(q)];
                    child.logX = c.logX + std::log(double(sizes[std::size_t(q)]) / double(m));
                    next.push_back(child);
                }
                for (std::size_t j = 0; j < idx.size(); j++)
                    live[idx[j]].cluster = ids[std::size_t(labels[j])];
                splits.push_back(std::move(s));
                if (talk)
                    std::cout << "  nested: cluster " << c.id << " (" << m << " live points) split into " << ncomp
                              << " at iteration " << iteration << "\n"
                              << std::flush;
            }
            clusters = std::move(next);
        };

        // ---- iterations
        bool converged = false;
        for (;;) {
            if (opt.evidence_tolerance > 0.0) { // MultiNest: ln(Z + sum_c X_c L_max,c) - ln Z < tolerance
                double lmaxX = NEG_INF;
                for (const auto & c : clusters) {
                    double lmax = NEG_INF;
                    for (const auto & p : live)
                        if (p.cluster == c.id)
                            lmax = std::max(lmax, p.logL);
                    if (lmax > NEG_INF)
                        lmaxX = log_add(lmaxX, c.logX + lmax);
                }
                if (logZ > NEG_INF && log_add(logZ, lmaxX) - logZ < opt.evidence_tolerance) {
                    converged = true;
                    break;
                }
            } else if (logZ > NEG_INF && live_evidence() - logZ < std::log(opt.precision)) {
                converged = true;
                break;
            }
            if (opt.max_iterations > 0 && iteration >= opt.max_iterations)
                break;
            // the batch lowest points, each removed from its cluster
            std::vector<std::size_t> order(live.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return live[a].logL < live[b].logL;
            });
            std::vector<int> nlive_of(std::size_t(next_id), 0);
            for (const auto & p : live)
                nlive_of[std::size_t(p.cluster)]++;
            for (int j = 0; j < batch; j++) {
                const auto & p = live[order[std::size_t(j)]];
                remove(p, nlive_of[std::size_t(p.cluster)]--);
            }
            const double threshold = live[order[std::size_t(batch - 1)]].logL;
            std::vector<LivePoint> rest;
            for (std::size_t j = std::size_t(batch); j < order.size(); j++)
                rest.push_back(std::move(live[order[j]]));
            // clusters with points left; starting points (above the threshold) and whitening of each
            std::vector<Cluster> alive;
            std::vector<std::vector<std::size_t>> starts;
            std::vector<std::vector<std::vector<double>>> chol;
            std::vector<double> cum; // cumulative X_c of the clusters that can grow (relative to the largest)
            double lxmax = NEG_INF;
            for (const auto & c : clusters)
                lxmax = std::max(lxmax, c.logX);
            for (const auto & c : clusters) {
                std::vector<LivePoint> members;
                std::vector<std::size_t> st;
                for (std::size_t j = 0; j < rest.size(); j++)
                    if (rest[j].cluster == c.id) {
                        members.push_back(rest[j]);
                        if (rest[j].logL > threshold)
                            st.push_back(j);
                    }
                if (members.empty())
                    continue; // the cluster has died out
                alive.push_back(c);
                starts.push_back(st);
                chol.push_back(members.size() >= d + 2 ? live_cholesky(members, d) : live_cholesky(rest, d));
                cum.push_back((cum.empty() ? 0.0 : cum.back()) + (st.empty() ? 0.0 : std::exp(c.logX - lxmax)));
            }
            clusters = alive;
            // ellipsoid: rebuild the bounds every update_dead dead points and when the clusters have changed
            if (ellipsoids) {
                bool stale = bounds_built_at < 0 || long(dead.size()) - bounds_built_at >= update_dead ||
                             bounds.size() != alive.size();
                for (std::size_t c = 0; c < alive.size() && !stale; c++)
                    stale = bounds[c].first != alive[c].id;
                if (stale) {
                    bounds.clear();
                    for (const auto & c : alive) {
                        std::vector<std::vector<double>> pts;
                        for (const auto & p : rest)
                            if (p.cluster == c.id)
                                pts.push_back(p.u);
                        Bounds b;
                        b.cube = false;
                        if (pts.size() >= d + 2) {
                            try {
                                split_ellipsoids(pts, d, c.logX, int(pts.size()), opt.aggressive_split,
                                                 opt.enlargement, b.ell);
                            } catch (const std::exception &) {
                                b.ell.clear(); // degenerate points: slice steps for this cluster
                            }
                        }
                        for (const auto & e : b.ell)
                            b.logvol = log_add(b.logvol, e.logvol);
                        // the whole cube while the ellipsoids' part inside it is not smaller (one cluster only)
                        if (!b.ell.empty() && alive.size() == 1) {
                            auto rng = task_rng(opt.seed, std::uint64_t(iteration + 1), std::uint64_t(c.id), 0x6375);
                            const int M = 4000;
                            int in = 0;
                            for (int t = 0; t < M; t++)
                                in += in_cube(raw_draw(b, d, rng)) ? 1 : 0;
                            b.cube = in < 4 || b.logvol + std::log(double(in) / M) >= 0.0;
                        }
                        bounds.push_back({c.id, std::move(b)});
                    }
                    bounds_built_at = long(dead.size());
                }
            }
            if (cum.empty() || !(cum.back() > 0.0))
                throw std::runtime_error(threshold == NEG_INF ?
                                             "run_nested: the likelihood is zero at all live points" :
                                             "run_nested: the likelihood is flat over the live points (a plateau)");
            auto fresh = parallel_points(batch, d, nd, nt, n_like, [&](int j, long & evals) {
                auto rng = task_rng(opt.seed, std::uint64_t(iteration + 1), std::uint64_t(j), 0x736c);
                // a cluster with probability proportional to its volume, then a start point in it
                std::uniform_real_distribution<double> U(0.0, 1.0);
                const double r = U(rng) * cum.back();
                std::size_t c = 0;
                while (c + 1 < cum.size() && (r >= cum[c] || starts[c].empty()))
                    c++;
                if (ellipsoids && (bounds[c].second.cube || !bounds[c].second.ell.empty())) {
                    // uniform in the bounds of the cluster, above the threshold
                    const auto & b = bounds[c].second;
                    long calls = 0, draws = 0;
                    for (;;) {
                        if (++draws > 100 * max_draws)
                            throw std::runtime_error("run_nested: no point inside the unit cube from the ellipsoids");
                        std::vector<double> u(d);
                        if (b.cube) {
                            for (auto & v : u)
                                v = U(rng);
                        } else {
                            u = raw_draw(b, d, rng);
                            if (!in_cube(u))
                                continue;
                            int q = 0;
                            for (const auto & e : b.ell)
                                q += e.contains(u) ? 1 : 0;
                            if (q > 1 && U(rng) * q >= 1.0)
                                continue;
                        }
                        auto p = evaluate_unit(post, u, evals);
                        if (p.logL > threshold) {
                            p.cluster = alive[c].id;
                            return p;
                        }
                        if (++calls >= max_draws)
                            throw std::runtime_error(
                                "run_nested: " + std::to_string(max_draws) +
                                " likelihood calls without a new point inside the ellipsoids; use method = slice, or "
                                "raise enlargement or max_draws");
                    }
                }
                std::uniform_int_distribution<std::size_t> pick(0, starts[c].size() - 1);
                auto p = new_point(post, rest[starts[c][pick(rng)]], threshold, chol[c], nrep, rng, evals);
                p.cluster = alive[c].id;
                return p;
            });
            live = std::move(rest);
            for (auto & p : fresh)
                live.push_back(std::move(p));
            iteration++;
            if (opt.clustering && iteration % every == 0)
                recluster();
            if (talk && iteration % print_every == 0)
                std::cout << "  nested: iteration " << iteration << ", " << dead.size() << " dead points, "
                          << clusters.size() << " cluster" << (clusters.size() > 1 ? "s" : "")
                          << (ellipsoids ? ", " + std::to_string(std::accumulate(bounds.begin(), bounds.end(), 0,
                                                                                 [](int a, const auto & b) {
                                                                                     return a + int(b.second.ell.size());
                                                                                 })) +
                                               " ellipsoids"
                                         : std::string())
                          << ", ln Z = " << std::setprecision(6) << logZ
                          << ", ln(Z_live / Z) = " << live_evidence() - logZ << ", " << n_like
                          << " likelihood evaluations\n"
                          << std::flush;
            if (iteration % ckpt_every == 0)
                write_checkpoint();
        }
        write_checkpoint();

        // ---- final live points as the last shells of their clusters
        NestedResult res;
        res.iterations = iteration;
        res.n_dead = long(dead.size());
        res.converged = converged;
        res.n_like = n_like;
        for (const auto & bc : bounds)
            res.n_ellipsoids += int(bc.second.ell.size());
        {
            std::vector<std::size_t> order(live.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return live[a].logL < live[b].logL;
            });
            std::vector<int> nlive_of(std::size_t(next_id), 0);
            for (const auto & p : live)
                nlive_of[std::size_t(p.cluster)]++;
            for (auto i : order)
                remove(live[i], nlive_of[std::size_t(live[i].cluster)]--);
        }

        // ---- replay of the deaths and splits: expected (sim < 0) or simulated volumes. Returns the ln weights of
        // the dead points; adds ln Z of every final cluster to lz_cluster (by position in clusters)
        // the leaf clusters (never split; also those that died out): their local evidences add up to Z
        std::vector<int> leaves;
        for (int id = 0; id < next_id; id++)
            if (std::none_of(splits.begin(), splits.end(), [&](const Split & s) { return s.parent == id; }))
                leaves.push_back(id);
        // every dead point is attributed to a leaf: its own cluster, or (dead before a split) the descendant leaf
        // with the nearest point (prior-scaled coordinates), so that the local evidences include the mass collected
        // before the modes were split
        std::vector<int> leaf_of(dead.size());
        {
            std::vector<int> parent_of(std::size_t(next_id), -1);
            for (const auto & sp : splits)
                for (const auto & ch : sp.children)
                    parent_of[std::size_t(ch.first)] = sp.parent;
            auto descends = [&](int leaf, int anc) {
                for (int c = leaf; c >= 0; c = parent_of[std::size_t(c)])
                    if (c == anc)
                        return true;
                return false;
            };
            std::vector<bool> is_leaf(std::size_t(next_id), false);
            for (int l : leaves)
                is_leaf[std::size_t(l)] = true;
            auto scaled = [&](const std::vector<double> & x, std::size_t i) {
                const auto & p = post.params()[i];
                return (x[i] - p.min) / (p.max - p.min);
            };
            std::vector<std::size_t> in_leaf;
            for (std::size_t i = 0; i < dead.size(); i++)
                if (is_leaf[std::size_t(dead[i].cluster)])
                    in_leaf.push_back(i);
            for (std::size_t i = 0; i < dead.size(); i++) {
                const int c = dead[i].cluster;
                leaf_of[i] = c;
                if (is_leaf[std::size_t(c)] || dead[i].logL == NEG_INF)
                    continue;
                double best = std::numeric_limits<double>::infinity();
                for (auto j : in_leaf) {
                    if (!descends(dead[j].cluster, c))
                        continue;
                    double s2 = 0.0;
                    for (std::size_t k = 0; k < d; k++)
                        s2 += std::pow(scaled(dead[i].x, k) - scaled(dead[j].x, k), 2);
                    if (s2 < best) {
                        best = s2;
                        leaf_of[i] = dead[j].cluster;
                    }
                }
            }
        }
        auto replay = [&](int sim, std::vector<double> & lz_cluster) {
            std::mt19937_64 rng = task_rng(opt.seed, 0x5157, std::uint64_t(sim < 0 ? 0 : sim), 0x7a);
            std::uniform_real_distribution<double> U(0.0, 1.0);
            std::vector<double> lx(std::size_t(next_id), NEG_INF);
            lx[0] = 0.0;
            std::vector<double> logw(dead.size(), NEG_INF), lzc(std::size_t(next_id), NEG_INF);
            std::size_t s = 0;
            for (std::size_t i = 0; i <= dead.size(); i++) {
                for (; s < splits.size() && splits[s].at == long(i); s++) {
                    const auto & sp = splits[s];
                    int m = 0;
                    for (const auto & ch : sp.children)
                        m += ch.second;
                    std::vector<double> f;
                    double fs = 0.0;
                    for (const auto & ch : sp.children) { // expected m_j / m, or Dirichlet(m_1, ..., m_k)
                        double g = double(ch.second) / double(m);
                        if (sim >= 0)
                            g = std::gamma_distribution<double>(double(ch.second), 1.0)(rng);
                        f.push_back(g);
                        fs += g;
                    }
                    for (std::size_t q = 0; q < f.size(); q++)
                        lx[std::size_t(sp.children[q].first)] = lx[std::size_t(sp.parent)] + std::log(f[q] / fs);
                }
                if (i == dead.size())
                    break;
                const auto & p = dead[i];
                const double t = sim < 0 ? -1.0 / p.n : std::log(1.0 - U(rng)) / p.n;
                double & x = lx[std::size_t(p.cluster)];
                if (p.logL > NEG_INF) {
                    logw[i] = p.logL + x + std::log(-std::expm1(t));
                    lzc[std::size_t(leaf_of[i])] = log_add(lzc[std::size_t(leaf_of[i])], logw[i]);
                }
                x += t;
            }
            lz_cluster.assign(leaves.size(), NEG_INF);
            for (std::size_t c = 0; c < leaves.size(); c++)
                lz_cluster[c] = lzc[std::size_t(leaves[c])];
            return logw;
        };
        std::vector<double> lzc;
        const auto logw = replay(-1, lzc);
        res.logZ = NEG_INF;
        for (double w : logw)
            res.logZ = log_add(res.logZ, w);
        if (!(res.logZ > NEG_INF))
            throw std::runtime_error("run_nested: zero evidence (the likelihood is zero everywhere sampled)");
        res.information = 0.0;
        for (std::size_t i = 0; i < dead.size(); i++)
            if (logw[i] > NEG_INF)
                res.information += std::exp(logw[i] - res.logZ) * (dead[i].logL - res.logZ);
        res.cluster_logZ = lzc;
        {
            const std::size_t nc = leaves.size();
            double s = 0.0, s2 = 0.0;
            std::vector<double> cs(nc, 0.0), cs2(nc, 0.0);
            for (int sim = 0; sim < opt.n_sims; sim++) {
                std::vector<double> lc;
                const auto w = replay(sim, lc);
                double lz = NEG_INF;
                for (double v : w)
                    lz = log_add(lz, v);
                s += lz;
                s2 += lz * lz;
                for (std::size_t c = 0; c < nc; c++)
                    if (lc[c] > NEG_INF) {
                        cs[c] += lc[c];
                        cs2[c] += lc[c] * lc[c];
                    }
            }
            auto stdev = [&](double a, double a2) {
                const double m = a / opt.n_sims;
                return std::sqrt(std::max(0.0, (a2 - opt.n_sims * m * m) / (opt.n_sims - 1.0)));
            };
            res.logZ_err = stdev(s, s2);
            for (std::size_t c = 0; c < nc; c++)
                res.cluster_logZ_err.push_back(stdev(cs[c], cs2[c]));
        }
        res.n_clusters = int(leaves.size());
        res.n_splits = int(splits.size());
        res.cluster_ids = leaves;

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
        std::vector<int> row_cluster;
        for (std::size_t i = 0; i < dead.size(); i++) {
            const double w = std::exp(logw[i] - wmax);
            if (!(w > 0.0))
                continue;
            std::vector<double> row = dead[i].x;
            row.insert(row.end(), dead[i].derived.begin(), dead[i].derived.end());
            ch.weight[0].push_back(w);
            ch.minuslogpost[0].push_back(-(dead[i].logL + post.log_prior(dead[i].x)));
            ch.values[0].push_back(std::move(row));
            row_cluster.push_back(leaf_of[i]);
        }
        res.posterior_cluster = row_cluster;
        if (talk) {
            std::cout << "  nested sampling " << (converged ? "converged" : "stopped at max_iterations")
                      << ": ln Z = " << std::setprecision(8) << res.logZ << " +- " << std::setprecision(3)
                      << res.logZ_err << ", information H = " << res.information << " nats, " << iteration
                      << " iterations, " << res.n_like << " likelihood evaluations, posterior effective samples "
                      << ch.kish_ess() << "\n";
            if (res.n_clusters > 1) {
                std::cout << "  " << res.n_clusters << " clusters (" << clusters.size()
                          << " alive at the end); their ln Z (posterior mass):";
                for (std::size_t c = 0; c < lzc.size(); c++)
                    std::cout << " " << std::setprecision(5) << lzc[c] << " +- " << std::setprecision(2)
                              << res.cluster_logZ_err[c] << " (" << std::exp(lzc[c] - res.logZ) << ")";
                std::cout << "\n";
            }
            std::cout << std::flush;
        }
        if (files && rank == 0) {
            write_chains(opt.output_root, ch);
            std::ostringstream h1, h2;
            h1 << std::setprecision(10) << "nested sampling: ln Z = " << res.logZ << " +- " << res.logZ_err;
            h2 << "information H = " << res.information << " nats, " << n << " live points, " << res.n_dead
               << " dead points, " << res.n_like << " likelihood evaluations, " << res.n_clusters << " clusters"
               << (converged ? "" : " (not converged)");
            write_chain_summary(opt.output_root, ch, {h1.str(), h2.str()});
            std::ofstream f(opt.output_root + ".evidence.txt");
            f << std::setprecision(12)
              << "# logZ logZ_err information n_live num_repeats iterations n_dead n_like converged n_clusters\n"
              << res.logZ << " " << res.logZ_err << " " << res.information << " " << n << " " << nrep << " "
              << iteration << " " << res.n_dead << " " << res.n_like << " " << (converged ? 1 : 0) << " "
              << res.n_clusters << "\n";
            if (res.n_clusters > 1) {
                f << "# clusters (leaves of the splits): id logZ logZ_err posterior_mass\n";
                for (std::size_t c = 0; c < lzc.size(); c++)
                    f << "# " << res.cluster_ids[c] << " " << lzc[c] << " " << res.cluster_logZ_err[c] << " "
                      << std::exp(lzc[c] - res.logZ) << "\n";
            }
        }
        Parallel::barrier();
        return res;
    }

} // namespace FML::MCMC
