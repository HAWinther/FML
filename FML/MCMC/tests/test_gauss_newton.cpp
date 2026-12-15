// =============================================================================
// Tests of the Gauss-Newton minimizer (GaussNewton.h). Run with `make run`.
//
//   * Linear least squares with a Gaussian prior: the exact solution and covariance (A^-1) in one step, -2 ln P
//   * Rosenbrock as residuals (10 (y - x^2), 1 - x): minimum (1, 1) from (-1.2, 1) through the damping
//   * Residuals + a non-Gaussian term s(x): the same minimum as the Nelder-Mead minimizer
//   * Fast/slow: the slow theory is computed 2 n_slow + 1 times per iteration (+ the tried steps), the fast
//     differences reuse the current point
//   * Minimum outside the prior box: stops at the boundary
//   * Forward differences: the same minimum
// =============================================================================

#include <FML/tests/TestHelpers.h>
#include <FML/MCMC/GaussNewton.h>
#include <FML/MCMC/Minimizer.h>

#include <cmath>
#include <iostream>
#include <map>

using namespace FML::MCMC;

using FML::TESTS::check;
using FML::TESTS::check_close;
using FML::TESTS::check_rel;

namespace {
    SampledParameter P(const std::string & n, double start, double lo, double hi, double prop, bool fast = false) {
        SampledParameter p;
        p.name = n;
        p.start = start;
        p.min = lo;
        p.max = hi;
        p.proposal = prop;
        p.fast = fast;
        return p;
    }
    GaussNewtonOptions quiet() {
        GaussNewtonOptions o;
        o.verbose = false;
        o.tol = 1e-8;
        return o;
    }
    // The posterior for a residual function: ln L = -(|r|^2 + s)/2
    LikelihoodFunction from_residuals(ResidualFunction f) {
        return [f](const std::vector<double> & x) {
            LikelihoodResult r;
            const auto rr = f(x);
            if (!rr.ok)
                return r;
            double q = rr.s;
            for (double v : rr.r)
                q += v * v;
            r.loglike = -0.5 * q;
            return r;
        };
    }
} // namespace

int main() {
    // --- linear least squares: r = (y - M x)/sigma, a Gaussian prior on x1 -------------------------------------------
    {
        const std::vector<std::vector<double>> M = {{1, 0, 0}, {1, 1, 0}, {1, 2, 4}, {1, 3, 9}, {0, 1, -1}};
        const std::vector<double> y = {1.0, 2.9, 9.2, 18.8, 0.1}, sig = {0.1, 0.2, 0.3, 0.2, 0.5};
        ResidualFunction rf = [&](const std::vector<double> & x) {
            ResidualResult r;
            for (size_t k = 0; k < y.size(); k++) {
                double m = 0.0;
                for (size_t i = 0; i < 3; i++)
                    m += M[k][i] * x[i];
                r.r.push_back((y[k] - m) / sig[k]);
            }
            r.ok = true;
            return r;
        };
        auto par = std::vector<SampledParameter>{P("a", 0.0, -10, 10, 1), P("b", 0.0, -10, 10, 1), P("c", 0.0, -10, 10, 1)};
        par[1].gaussian_prior = true;
        par[1].prior_mean = 1.0;
        par[1].prior_sigma = 0.3;
        const Posterior post(par, {}, {}, from_residuals(rf));
        // exact: A = M^T W M + prior, b = M^T W y + prior
        std::vector<std::vector<double>> A(3, std::vector<double>(3, 0.0)), C;
        std::vector<double> b(3, 0.0), xs(3, 0.0);
        for (size_t k = 0; k < y.size(); k++)
            for (size_t i = 0; i < 3; i++) {
                b[i] += M[k][i] * y[k] / (sig[k] * sig[k]);
                for (size_t j = 0; j < 3; j++)
                    A[i][j] += M[k][i] * M[k][j] / (sig[k] * sig[k]);
            }
        A[1][1] += 1.0 / 0.09;
        b[1] += 1.0 / 0.09;
        spd_inverse(A, C);
        for (size_t i = 0; i < 3; i++)
            for (size_t j = 0; j < 3; j++)
                xs[i] += C[i][j] * b[j];
        GaussNewton gn(post, rf, quiet());
        const auto r = gn.run(post.start());
        for (size_t i = 0; i < 3; i++) {
            check_close(r.x[i], xs[i], 1e-9, "linear: x[" + std::to_string(i) + "]");
            for (size_t j = 0; j < 3; j++)
                check_close(r.covariance[i][j], C[i][j], 1e-9 * std::sqrt(C[i][i] * C[j][j]) + 1e-14, "linear: covariance");
        }
        check(r.converged && r.iterations == 2, "linear: one step, then converged at the next Jacobian");
        check_close(-2.0 * r.logpost, r.minus2lnP, 1e-9, "linear: -2 ln P = |r|^2 + prior");
    }

    // --- Rosenbrock: r = (10 (y - x^2), 1 - x) ---------------------------------------------------------------------
    {
        ResidualFunction rf = [](const std::vector<double> & x) {
            ResidualResult r;
            r.r = {10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]};
            r.ok = true;
            return r;
        };
        const Posterior post({P("x", -1.2, -5, 5, 0.1), P("y", 1.0, -5, 5, 0.1)}, {}, {}, from_residuals(rf));
        auto o = quiet();
        o.fd_step = 0.01;
        o.max_iterations = 100;
        GaussNewton gn(post, rf, o);
        const auto r = gn.run(post.start());
        check_close(r.x[0], 1.0, 1e-5, "Rosenbrock: x");
        check_close(r.x[1], 1.0, 1e-5, "Rosenbrock: y");
        check(r.converged, "Rosenbrock: converged");
    }

    // --- residuals + a non-Gaussian term: compare with Nelder-Mead ----------------------------------------------------
    {
        ResidualFunction rf = [](const std::vector<double> & x) {
            ResidualResult r;
            r.r = {(x[0] - 1.0) / 0.5, (x[0] + x[1] - 0.5) / 0.3};
            r.s = 40.0 * std::pow(x[1] - 0.2, 4) + 3.0 * std::exp(x[0]); // not a square
            r.ok = true;
            return r;
        };
        const Posterior post({P("x", 0.0, -5, 5, 0.3), P("y", 0.0, -5, 5, 0.3)}, {}, {}, from_residuals(rf));
        auto o = quiet();
        o.fd_step = 0.01;
        GaussNewton gn(post, rf, o);
        const auto r = gn.run(post.start());
        MinimizerOptions mo;
        mo.starts = 1;
        mo.verbose = false;
        mo.tol = 1e-10;
        Minimizer nm(post, mo);
        const auto m = nm.run();
        check_close(r.x[0], m.x[0], 1e-4, "mixed: x as Nelder-Mead");
        check_close(r.x[1], m.x[1], 1e-4, "mixed: y as Nelder-Mead");
        check_close(-2.0 * r.logpost, -2.0 * m.logpost, 1e-7, "mixed: -2 ln P as Nelder-Mead");
    }

    // --- fast/slow: count the slow theory evaluations ------------------------------------------------------------------
    {
        long slow_calls = 0;
        std::vector<double> last_slow;
        ResidualFunction rf = [&](const std::vector<double> & x) {
            const std::vector<double> key(x.begin(), x.begin() + 2);
            if (key != last_slow) { // a cache of one slow point, as the theory cache of ./mcmc
                slow_calls++;
                last_slow = key;
            }
            ResidualResult r;
            const double th = std::sin(x[0]) + x[1] * x[1]; // "theory"
            r.r = {(th * x[2] - 1.3) / 0.1, (x[0] - 0.4) / 0.2, (x[1] - 0.7) / 0.5, (x[2] - 1.0) / 0.05,
                   (x[3] + x[0] - 0.2) / 0.1};
            r.ok = true;
            return r;
        };
        const Posterior post({P("s1", 0.0, -3, 3, 0.2), P("s2", 0.5, -3, 3, 0.2), P("f1", 1.0, 0, 3, 0.05, true),
                              P("f2", 0.0, -3, 3, 0.1, true)},
                             {}, {}, from_residuals(rf));
        auto o = quiet();
        o.tol = 1e-6;
        GaussNewton gn(post, rf, o);
        const auto r = gn.run(post.start());
        check(r.converged, "fast/slow: converged");
        // every slow evaluation counted by the minimizer is a theory computation (plus the final evaluate)
        check(slow_calls <= r.evals + 1, "fast/slow: no extra theory computations for the fast parameters (" +
                                             std::to_string(slow_calls) + " vs " + std::to_string(r.evals) + ")");
        check(r.fast_evals == 4L * r.iterations, "fast/slow: 2 differences per fast parameter and iteration");
        MinimizerOptions mo;
        mo.starts = 1;
        mo.verbose = false;
        mo.tol = 1e-10;
        const auto m = Minimizer(post, mo).run();
        check_close(-2.0 * r.logpost, -2.0 * m.logpost, 1e-6, "fast/slow: -2 ln P as Nelder-Mead");
    }

    // --- minimum outside the box ---------------------------------------------------------------------------------------
    {
        ResidualFunction rf = [](const std::vector<double> & x) {
            ResidualResult r;
            r.r = {(x[0] - 3.0) / 0.5, (x[1] - x[0]) / 0.5};
            r.ok = true;
            return r;
        };
        const Posterior post({P("x", 0.0, -2, 2, 0.3), P("y", 0.0, -5, 5, 0.3)}, {}, {}, from_residuals(rf));
        auto o = quiet();
        o.tol = 1e-6;
        GaussNewton gn(post, rf, o);
        const auto r = gn.run(post.start());
        check(r.x[0] > 1.99 && r.x[0] <= 2.0, "box: x at its upper bound (" + std::to_string(r.x[0]) + ")");
        check_close(r.x[1], r.x[0], 1e-2, "box: y follows x");
    }

    // --- forward differences -------------------------------------------------------------------------------------------
    {
        ResidualFunction rf = [](const std::vector<double> & x) {
            ResidualResult r;
            r.r = {(std::exp(0.3 * x[0]) - 1.5) / 0.05, (x[0] * x[1] - 2.0) / 0.1, (x[1] - 1.0) / 2.0};
            r.ok = true;
            return r;
        };
        const Posterior post({P("x", 0.5, -5, 5, 0.1), P("y", 0.5, -5, 5, 0.1)}, {}, {}, from_residuals(rf));
        auto o = quiet();
        o.fd_step = 0.01;
        GaussNewton c(post, rf, o);
        o.central = false;
        o.fd_step = 1e-4;
        GaussNewton f(post, rf, o);
        const auto rc = c.run(post.start()), rfw = f.run(post.start());
        check_close(rfw.x[0], rc.x[0], 1e-4, "forward: x as central");
        check_close(rfw.x[1], rc.x[1], 1e-4, "forward: y as central");
        check(rfw.evals < rc.evals, "forward: fewer evaluations");
    }

    return FML::TESTS::summary("MCMC Gauss-Newton");
}
