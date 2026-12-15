#include <FML/MCMC/GaussNewton.h>
#include <FML/MCMC/Chains.h>
#include <FML/MCMC/Parallel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace FML::MCMC {

    namespace {
        using Vec = std::vector<double>;
        using Mat = std::vector<std::vector<double>>;

        double now() {
            using namespace std::chrono;
            return duration<double>(steady_clock::now().time_since_epoch()).count();
        }

        // Solve A x = b for symmetric positive-definite A (Cholesky); false if not positive definite
        bool spd_solve(const Mat & A, const Vec & b, Vec & x) {
            Mat L;
            if (!cholesky(A, L))
                return false;
            const size_t n = b.size();
            Vec y(n);
            for (size_t i = 0; i < n; i++) {
                double v = b[i];
                for (size_t j = 0; j < i; j++)
                    v -= L[i][j] * y[j];
                y[i] = v / L[i][i];
            }
            x.assign(n, 0.0);
            for (size_t i = n; i-- > 0;) {
                double v = y[i];
                for (size_t j = i + 1; j < n; j++)
                    v -= L[j][i] * x[j];
                x[i] = v / L[i][i];
            }
            return true;
        }
    } // namespace

    GaussNewton::GaussNewton(const Posterior & posterior, ResidualFunction residuals, GaussNewtonOptions options)
        : post(posterior), resid(std::move(residuals)), opt(options) {
        if (!resid)
            throw std::invalid_argument("GaussNewton: no residual function");
        if (!(opt.fd_step > 0.0) || !(opt.tol > 0.0))
            throw std::invalid_argument("GaussNewton: fd_step and tol must be positive");
    }

    GaussNewton::Eval GaussNewton::evaluate(const Vec & x) const {
        Eval e;
        const auto & par = post.params();
        for (size_t i = 0; i < par.size(); i++)
            if (!(x[i] >= par[i].min && x[i] <= par[i].max))
                return e;
        try {
            ResidualResult rr = resid(x);
            if (!rr.ok || !std::isfinite(rr.s))
                return e;
            e.r = std::move(rr.r);
            e.s = rr.s;
        } catch (const std::exception &) {
            return e;
        }
        for (size_t i = 0; i < par.size(); i++) // Gaussian priors as residuals
            if (par[i].gaussian_prior)
                e.r.push_back((par[i].prior_mean - x[i]) / par[i].prior_sigma);
        double f = e.s;
        for (double v : e.r)
            f += v * v;
        if (!std::isfinite(f))
            return Eval{};
        e.f = f;
        e.ok = true;
        return e;
    }

    // The points of each group are evaluated one after the other by one process (so that the theory cached for the
    // first point serves the fast parameters of the others); group g goes to process g mod size. Gathered on all.
    std::vector<GaussNewton::Eval> GaussNewton::evaluate_groups(const std::vector<std::vector<Vec>> & groups,
                                                                size_t n_r) const {
        size_t n_pts = 0;
        std::vector<size_t> first;
        for (const auto & g : groups) {
            first.push_back(n_pts);
            n_pts += g.size();
        }
        const size_t w = n_r + 3; // r, s, f, ok
        Vec buf(n_pts * w, 0.0);
        const int rank = Parallel::rank(), size = Parallel::size();
        for (size_t g = 0; g < groups.size(); g++) {
            if (int(g % size_t(size)) != rank)
                continue;
            for (size_t k = 0; k < groups[g].size(); k++) {
                const Eval e = evaluate(groups[g][k]);
                double * b = &buf[(first[g] + k) * w];
                if (e.ok && e.r.size() != n_r) {
                    // not a throw here: the other processes would wait in the allreduce below
                    std::cerr << "GaussNewton: the number of residuals changed between points (" << e.r.size() << " instead of "
                              << n_r << "); the point counts as failed\n";
                } else if (e.ok) {
                    std::copy(e.r.begin(), e.r.end(), b);
                    b[n_r] = e.s;
                    b[n_r + 1] = e.f;
                    b[n_r + 2] = 1.0;
                }
            }
        }
        Parallel::allreduce_sum(buf);
        std::vector<Eval> out(n_pts);
        for (size_t p = 0; p < n_pts; p++) {
            const double * b = &buf[p * w];
            if (b[n_r + 2] > 0.5) {
                out[p].r.assign(b, b + n_r);
                out[p].s = b[n_r];
                out[p].f = b[n_r + 1];
                out[p].ok = true;
            }
        }
        return out;
    }

    GaussNewtonResult GaussNewton::run(const Vec & x0) const {
        const double t0 = now();
        const size_t d = post.dim();
        const auto & par = post.params();
        const size_t n_slow = post.n_slow();
        const bool talk = opt.verbose && Parallel::rank() == 0;
        GaussNewtonResult res;

        // the start point on process 0 (its theory stays cached there), broadcast
        Eval e0;
        {
            Vec nbuf(1, 0.0);
            Eval loc;
            if (Parallel::rank() == 0) {
                loc = evaluate(x0);
                nbuf[0] = loc.ok ? double(loc.r.size()) : -1.0;
            }
            Parallel::allreduce_sum(nbuf);
            if (nbuf[0] < 0.0)
                throw std::runtime_error("GaussNewton: the start point is outside the prior or the likelihood fails");
            const size_t n_r = size_t(nbuf[0]);
            res.evals++;
            // broadcast through a one-group evaluation would recompute; send the numbers instead
            Vec b(n_r + 2, 0.0);
            if (Parallel::rank() == 0) {
                std::copy(loc.r.begin(), loc.r.end(), b.begin());
                b[n_r] = loc.s;
                b[n_r + 1] = loc.f;
            }
            Parallel::allreduce_sum(b);
            e0.r.assign(b.begin(), b.begin() + long(n_r));
            e0.s = b[n_r];
            e0.f = b[n_r + 1];
            e0.ok = true;
        }
        const size_t n_r = e0.r.size();
        Vec x = x0;
        Vec h(d);
        for (size_t i = 0; i < d; i++)
            h[i] = opt.fd_step * par[i].proposal;
        double lambda = opt.lambda0;
        Mat A_last;
        if (talk)
            std::cout << "Gauss-Newton: " << d << " parameters (" << n_slow << " slow), " << n_r
                      << " residuals; -2 ln P = " << std::setprecision(10) << e0.f << " at the start\n"
                      << std::flush;

        for (int it = 1; it <= opt.max_iterations; it++) {
            res.iterations = it;
            // --- finite differences --------------------------------------------------------------------------------
            // which sides are possible within the box
            std::vector<bool> plus(d), minus(d);
            for (size_t i = 0; i < d; i++) {
                plus[i] = x[i] + h[i] <= par[i].max;
                minus[i] = x[i] - h[i] >= par[i].min;
                if (!opt.central) { // forward: one side only
                    if (plus[i])
                        minus[i] = false;
                }
                if (!plus[i] && !minus[i])
                    throw std::runtime_error("GaussNewton: the prior range of " + par[i].name +
                                             " is narrower than the finite-difference step");
            }
            // group 0: the current point (cached on process 0) and the fast differences; then one group per slow point
            std::vector<std::vector<Vec>> groups(1);
            groups[0].push_back(x);
            struct Ref {
                size_t g = 0, k = 0;
                bool have = false;
            };
            std::vector<Ref> rp(d), rm(d);
            for (size_t i = 0; i < d; i++)
                for (int sgn : {1, -1}) {
                    if ((sgn > 0 && !plus[i]) || (sgn < 0 && !minus[i]))
                        continue;
                    Vec y = x;
                    y[i] += sgn * h[i];
                    Ref ref;
                    ref.have = true;
                    if (i >= n_slow) {
                        ref.g = 0;
                        ref.k = groups[0].size();
                        groups[0].push_back(y);
                        res.fast_evals++;
                    } else {
                        ref.g = groups.size();
                        ref.k = 0;
                        groups.push_back({y});
                        res.evals++;
                    }
                    (sgn > 0 ? rp : rm)[i] = ref;
                }
            const auto ev = evaluate_groups(groups, n_r);
            std::vector<size_t> first;
            {
                size_t n = 0;
                for (const auto & g : groups) {
                    first.push_back(n);
                    n += g.size();
                }
            }
            auto at = [&](const Ref & r) -> const Eval & { return ev[first[r.g] + r.k]; };
            const Eval & ec = ev[0];
            if (!ec.ok)
                throw std::runtime_error("GaussNewton: the current point could not be re-evaluated");
            // Jacobian of the residuals (columns), gradient and diagonal curvature of s
            Mat J(d, Vec(n_r, 0.0));
            Vec gs(d, 0.0), Hs(d, 0.0);
            for (size_t i = 0; i < d; i++) {
                const bool hp = rp[i].have && at(rp[i]).ok, hm = rm[i].have && at(rm[i]).ok;
                if (hp && hm) {
                    const Eval &a = at(rp[i]), &b = at(rm[i]);
                    for (size_t k = 0; k < n_r; k++)
                        J[i][k] = (a.r[k] - b.r[k]) / (2.0 * h[i]);
                    gs[i] = (a.s - b.s) / (2.0 * h[i]);
                    Hs[i] = std::max(0.0, (a.s - 2.0 * ec.s + b.s) / (h[i] * h[i]));
                } else if (hp || hm) {
                    const Eval & a = hp ? at(rp[i]) : at(rm[i]);
                    const double sg = hp ? 1.0 : -1.0;
                    for (size_t k = 0; k < n_r; k++)
                        J[i][k] = sg * (a.r[k] - ec.r[k]) / h[i];
                    gs[i] = sg * (a.s - ec.s) / h[i];
                } else {
                    throw std::runtime_error("GaussNewton: the likelihood fails at both finite-difference points of " +
                                             par[i].name + "; reduce gn_fd_step");
                }
            }
            // A = J^T J + H_s/2, g = J^T r + grad s / 2   (for -ln P; f = -2 ln P)
            Mat A(d, Vec(d, 0.0));
            Vec g(d, 0.0);
            for (size_t i = 0; i < d; i++) {
                for (size_t j = 0; j <= i; j++) {
                    double v = 0.0;
                    for (size_t k = 0; k < n_r; k++)
                        v += J[i][k] * J[j][k];
                    A[i][j] = A[j][i] = v;
                }
                A[i][i] += 0.5 * Hs[i];
                double v = 0.0;
                for (size_t k = 0; k < n_r; k++)
                    v += J[i][k] * ec.r[k];
                g[i] = v + 0.5 * gs[i];
            }
            // the Gauss-Newton step and its predicted decrease g^T A^-1 g
            Vec step;
            Mat Ar = A;
            bool pd = spd_solve(Ar, g, step);
            for (int k = 0; !pd && k < 6; k++) { // a ridge for directions the data do not constrain
                for (size_t i = 0; i < d; i++)
                    Ar[i][i] = A[i][i] * (1.0 + std::pow(10.0, -8 + k)) + 1e-300;
                pd = spd_solve(Ar, g, step);
            }
            if (!pd)
                throw std::runtime_error("GaussNewton: the Gauss-Newton matrix is not positive definite");
            double pred = 0.0;
            for (size_t i = 0; i < d; i++)
                pred += g[i] * step[i];
            A_last = A;
            res.system_x = x;
            res.system_g = g;
            res.system_A = A;
            if (talk) {
                double big = 0.0; // the largest step in units of the A^-1 widths
                Mat Ci;
                if (spd_inverse(A, Ci))
                    for (size_t i = 0; i < d; i++)
                        big = std::max(big, std::abs(step[i]) / std::sqrt(Ci[i][i]));
                std::cout << "  iteration " << it << ": -2 ln P = " << std::setprecision(10) << ec.f
                          << ", predicted decrease " << std::setprecision(4) << pred << ", largest step "
                          << std::setprecision(3) << big << " sigma, " << res.evals << " slow evaluations, "
                          << std::setprecision(4) << now() - t0 << " s\n"
                          << std::flush;
            }
            if (pred < opt.tol) {
                res.converged = true;
                break;
            }
            // --- damped step, tried on process 0 ------------------------------------------------------------------
            bool accepted = false;
            for (int tries = 0; tries < opt.max_tries; tries++) {
                // Marquardt damping, with a floor of 1/proposal^2 on the scale of each direction: a direction the data
                // hardly constrain (A_ii ~ 0, e.g. an initial condition on an attractor) is otherwise not damped at all,
                // its step stays huge whatever lambda, and it is cut back to the prior box (every trial step failed)
                Mat Al = A;
                for (size_t i = 0; i < d; i++) {
                    const double floor_ii = par[i].proposal > 0.0 ? 1.0 / (par[i].proposal * par[i].proposal) : 0.0;
                    Al[i][i] += lambda * std::max(A[i][i], floor_ii);
                }
                // the damped step with the bounds as an active set: a parameter at (within 0.1% of the box width of)
                // a bound whose step points out of the box is held there and the step is solved again for the others,
                // which then follow the constrained valley (projecting the unconstrained step instead moves them as if
                // the held parameter had moved)
                Vec dx(d, 0.0);
                std::vector<char> held(d, 0);
                for (int pass = 0; pass <= int(d); pass++) {
                    std::vector<size_t> fr;
                    for (size_t i = 0; i < d; i++)
                        if (!held[i])
                            fr.push_back(i);
                    Mat Af(fr.size(), Vec(fr.size()));
                    Vec gf(fr.size()), df;
                    for (size_t a_ = 0; a_ < fr.size(); a_++) {
                        gf[a_] = g[fr[a_]];
                        for (size_t b_ = 0; b_ < fr.size(); b_++)
                            Af[a_][b_] = Al[fr[a_]][fr[b_]];
                    }
                    std::fill(dx.begin(), dx.end(), 0.0);
                    if (fr.empty())
                        break;
                    if (!spd_solve(Af, gf, df)) {
                        for (size_t a_ = 0; a_ < fr.size(); a_++)
                            dx[fr[a_]] = -step[fr[a_]];
                        break;
                    }
                    for (size_t a_ = 0; a_ < fr.size(); a_++)
                        dx[fr[a_]] = -df[a_];
                    bool more = false;
                    for (size_t i = 0; i < d; i++) {
                        if (held[i])
                            continue;
                        const double eps = 1e-3 * (par[i].max - par[i].min);
                        if ((dx[i] > 0.0 && x[i] >= par[i].max - eps) || (dx[i] < 0.0 && x[i] <= par[i].min + eps))
                            held[i] = 1, more = true;
                    }
                    if (!more)
                        break;
                }
                // the step projected onto the prior box: a component that would leave the box stops just inside it
                // (0.999 of the way to the bound), the others are taken whole. (Scaling the whole step by the most
                // limiting component instead stalls the fit when one parameter presses against its bound: every
                // later step is then cut to almost nothing.)
                double frac = 1.0; // < 1: some component was cut back (for the report)
                Vec y = x;
                for (size_t i = 0; i < d; i++) {
                    double di = dx[i];
                    if (x[i] + di > par[i].max)
                        di = 0.999 * (par[i].max - x[i]), frac = 0.0;
                    if (x[i] + di < par[i].min)
                        di = 0.999 * (par[i].min - x[i]), frac = 0.0;
                    y[i] += di;
                }
                const auto et = evaluate_groups({{y}}, n_r)[0];
                res.evals++;
                if (et.ok && et.f < ec.f) {
                    const double gain = ec.f - et.f;
                    x = y;
                    e0 = et;
                    lambda = lambda / 10.0 < 1e-7 ? 0.0 : lambda / 10.0;
                    accepted = true;
                    if (talk && (tries > 0 || frac < 1.0))
                        std::cout << "    step accepted after " << tries << " rejections (lambda = " << lambda * 10.0
                                  << (frac < 1.0 ? ", cut back to the prior box" : "") << ")\n";
                    if (gain < 0.1 * opt.tol && pred < 10.0 * opt.tol) {
                        res.converged = true; // covariance from the previous Jacobian (one step away)
                        it = opt.max_iterations + 1;
                    }
                    break;
                }
                lambda = lambda == 0.0 ? opt.lambda_start : 10.0 * lambda;
                if (talk)
                    std::cout << "    step rejected (" << (et.ok ? "-2 ln P = " + std::to_string(et.f) : "failed")
                              << "), lambda -> " << lambda << "\n"
                              << std::flush;
            }
            if (!accepted) {
                if (talk)
                    std::cout << "  no step lowers -2 ln P after " << opt.max_tries << " tries: stopping\n";
                break;
            }
        }
        res.x = x;
        res.minus2lnP = e0.f;
        if (!A_last.empty() && !spd_inverse(A_last, res.covariance))
            res.covariance.clear();
        // ln P, ln L and the derived parameters at the best fit (process 0, whose cache holds the point)
        if (Parallel::rank() == 0) {
            const auto p = post.evaluate(x);
            res.logpost = p.logpost;
            res.loglike = p.loglike;
            res.derived = p.derived;
        }
        Vec b = {Parallel::rank() == 0 ? res.logpost : 0.0, Parallel::rank() == 0 ? res.loglike : 0.0};
        Parallel::allreduce_sum(b);
        res.logpost = b[0];
        res.loglike = b[1];
        res.seconds = now() - t0;
        return res;
    }

    void GaussNewton::write(const std::string & root, const GaussNewtonResult & r) const {
        if (Parallel::rank() != 0)
            return;
        post.write_paramnames(root);
        std::ofstream f(root + ".minimum.txt");
        f << "# best fit (Gauss-Newton" << (r.converged ? "" : ", not converged") << ", " << r.iterations
          << " iterations, " << r.evals << " slow evaluations, " << r.seconds << " s)\n";
        f << std::setprecision(12) << "-2lnL = " << -2.0 * r.loglike << "\n-2lnP = " << -2.0 * r.logpost << "\n";
        const auto & names = post.names();
        for (size_t i = 0; i < names.size(); i++) {
            const double v = i < r.x.size() ? r.x[i] : (i - r.x.size() < r.derived.size() ? r.derived[i - r.x.size()] :
                                                                                           std::nan(""));
            f << names[i] << " = " << v;
            if (i < r.x.size() && !r.covariance.empty())
                f << "   +- " << std::sqrt(r.covariance[i][i]);
            f << "\n";
        }
        if (!r.covariance.empty())
            write_covmat(root + ".covmat", post.params(), r.covariance);
        if (opt.write_system && !r.system_A.empty()) {
            // <root>.gn.txt: the sampled parameters, the point of the last Jacobian, g and the rows of A (for -ln P; the
            // quadratic model -ln P(x + dx) = -ln P(x) + g.dx + dx.A.dx/2, so A^-1 is the covariance)
            std::ofstream s(root + ".gn.txt");
            s << std::setprecision(17) << "# names";
            for (size_t i = 0; i < r.system_x.size(); i++)
                s << " " << names[i];
            s << "\n# x\n";
            for (double v : r.system_x)
                s << v << " ";
            s << "\n# g\n";
            for (double v : r.system_g)
                s << v << " ";
            s << "\n# A\n";
            for (const auto & row : r.system_A) {
                for (double v : row)
                    s << v << " ";
                s << "\n";
            }
        }
    }

} // namespace FML::MCMC
