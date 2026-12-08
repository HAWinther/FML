// =============================================================================
// Tests of nested sampling with MultiNest-style ellipsoidal bounds (NestedOptions::method = "ellipsoid") and the
// MultiNest stopping rule (evidence_tolerance). Run with `make run` in this folder.
//
//   * 5D unit Gaussian in [-10, 10]^5 over several seeds: ln Z, posterior widths
//   * Two well separated 2D Gaussians with weights 0.7 / 0.3: ln Z, the weight of each mode, clustering with local
//     evidences
//   * 11D Gaussian correlated along a chain (rho = 0.9), widths 0.003 - 0.023 of the box, as in a BACCO P(k) fit:
//     ln Z, widths, correlation
//   * Calibration over seeds: no bias of ln Z, reported errors equal to the scatter
//   * The same result for any number of threads; a resumed run (across bounds rebuilds) equals an uninterrupted one
//   * Invalid options are refused
// The first three are the checks of the MultiNest-style sampler proposed in mcmc_nested_sampler_20261208.patch.
// =============================================================================
#include <FML/tests/TestHelpers.h>
#include <FML/MCMC/NestedSampler.h>
#include <FML/MCMC/Parallel.h>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>

using namespace FML::MCMC;
using FML::TESTS::check;
using FML::TESTS::check_rel;

namespace {
    SampledParameter P(const std::string & n, double lo, double hi) {
        SampledParameter p;
        p.name = n;
        p.min = lo;
        p.max = hi;
        p.start = 0.5 * (lo + hi);
        p.proposal = 0.1 * (hi - lo);
        return p;
    }
    void on_root(const std::function<void()> & f) {
        if (Parallel::rank() == 0)
            f();
        Parallel::barrier();
    }
    // Weight of the posterior rows with x0 > 0
    double weight_right(const NestedResult & r) {
        double w = 0.0, W = 0.0;
        for (std::size_t i = 0; i < r.posterior.values[0].size(); i++) {
            W += r.posterior.weight[0][i];
            if (r.posterior.values[0][i][0] > 0.0)
                w += r.posterior.weight[0][i];
        }
        return w / W;
    }
} // namespace

int main() {
    NestedOptions base;
    base.method = "ellipsoid";
    base.evidence_tolerance = 0.1;
    base.verbose = false;

    std::cout << "5D unit Gaussian in [-10, 10]^5\n";
    {
        const int d = 5;
        std::vector<SampledParameter> ps;
        for (int i = 0; i < d; i++)
            ps.push_back(P("x" + std::to_string(i), -10, 10));
        Posterior post(ps, {}, {}, [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = 0.0;
            for (double v : x)
                r.loglike -= 0.5 * v * v;
            return r;
        });
        const double exact = d * std::log(std::sqrt(2.0 * M_PI) / 20.0);
        double dev = 0.0;
        for (int s = 1; s <= 5; s++) {
            NestedOptions o = base;
            o.n_live = 500;
            o.seed = std::uint64_t(s);
            const auto r = run_nested(post, o);
            const auto sd = r.posterior.stddev();
            std::cout << "  seed " << s << ": ln Z = " << r.logZ << " +- " << r.logZ_err << " (exact " << exact
                      << "), sd x0 " << sd[0] << ", " << r.n_like << " evaluations, " << r.n_ellipsoids
                      << " ellipsoids\n";
            dev += (r.logZ - exact) / 5.0;
            check(r.converged && std::fabs(r.logZ - exact) < 4.0 * r.logZ_err, "ln Z within 4 sigma");
            check_rel(sd[0], 1.0, 0.1, "posterior sigma");
        }
        std::cout << "  mean ln Z - exact over 5 seeds: " << dev << "\n";
    }

    std::cout << "Two separated modes, weights 0.7 / 0.3\n";
    {
        Posterior post({P("x", -10, 10), P("y", -10, 10)}, {}, {}, [](const std::vector<double> & x) {
            auto g = [&](double cx, double w) {
                return w * std::exp(-0.5 * ((x[0] - cx) * (x[0] - cx) + x[1] * x[1]) / 0.25) / (2.0 * M_PI * 0.25);
            };
            LikelihoodResult r;
            r.loglike = std::log(g(-5.0, 0.7) + g(5.0, 0.3) + 1e-300);
            return r;
        });
        const double exact = std::log(1.0 / 400.0);
        for (bool clustering : {false, true}) {
            NestedOptions o = base;
            o.n_live = 500;
            o.seed = 3;
            o.clustering = clustering;
            const auto r = run_nested(post, o);
            const double wr = weight_right(r);
            std::cout << "  clustering " << clustering << ": ln Z = " << r.logZ << " +- " << r.logZ_err << " (exact "
                      << exact << "), weight of the right mode " << wr << " (exact 0.3), " << r.n_clusters
                      << " clusters, " << r.n_like << " evaluations\n";
            const std::string C = clustering ? "clustering: " : "one cluster: ";
            check(std::fabs(r.logZ - exact) < 4.0 * r.logZ_err, C + "ln Z within 4 sigma");
            check(std::fabs(wr - 0.3) < 0.04, C + "mode weights");
            if (clustering && check(r.n_clusters == 2, "the two modes became clusters")) {
                const int lo = r.cluster_logZ[0] < r.cluster_logZ[1] ? 0 : 1;
                const double e1 = r.cluster_logZ[std::size_t(lo)] - std::log(0.3 / 400.0);
                const double e2 = r.cluster_logZ[std::size_t(1 - lo)] - std::log(0.7 / 400.0);
                std::cout << "  local ln Z - exact: " << e1 << " +- " << r.cluster_logZ_err[std::size_t(lo)] << ", "
                          << e2 << " +- " << r.cluster_logZ_err[std::size_t(1 - lo)] << "\n";
                check(std::fabs(e1) < 4.0 * r.cluster_logZ_err[std::size_t(lo)] &&
                          std::fabs(e2) < 4.0 * r.cluster_logZ_err[std::size_t(1 - lo)],
                      "local evidences within 4 sigma");
            }
        }
    }

    std::cout << "11D Gaussian correlated along a chain (as a BACCO P(k) fit)\n";
    {
        const int d = 11;
        const double rho = 0.9;
        std::vector<SampledParameter> ps;
        std::vector<double> w(d);
        for (int i = 0; i < d; i++) {
            ps.push_back(P("x" + std::to_string(i), 0, 1));
            w[std::size_t(i)] = 0.02 * std::pow(0.7, i) + 0.003; // marginal standard deviations
        }
        // y_i = (x_i - 0.5) / w_i is an AR(1) sequence with correlation rho between neighbours
        Posterior post(ps, {}, {}, [&](const std::vector<double> & x) {
            LikelihoodResult r;
            double q = 0.0, prev = 0.0;
            for (int i = 0; i < d; i++) {
                const double y = (x[std::size_t(i)] - 0.5) / w[std::size_t(i)];
                q += i == 0 ? y * y : (y - rho * prev) * (y - rho * prev) / (1.0 - rho * rho);
                prev = y;
            }
            r.loglike = -0.5 * q;
            return r;
        });
        double exact = 0.0; // ln of the integral of exp(-q / 2) over the unit box (the box prior has volume 1)
        for (int i = 0; i < d; i++)
            exact += std::log(std::sqrt(2.0 * M_PI) * w[std::size_t(i)]) + (i ? 0.5 * std::log(1.0 - rho * rho) : 0.0);
        long evals[2] = {0, 0};
        for (std::string method : {"ellipsoid", "slice"}) {
            NestedOptions o = base;
            o.method = method;
            o.n_live = 800;
            o.seed = 7;
            const auto r = run_nested(post, o);
            const auto sd = r.posterior.stddev();
            const auto C = r.posterior.covariance({0, 1});
            double worst = 0.0;
            for (int i = 0; i < d; i++)
                worst = std::max(worst, std::fabs(sd[std::size_t(i)] / w[std::size_t(i)] - 1.0));
            const double r01 = C[0][1] / std::sqrt(C[0][0] * C[1][1]);
            evals[method == "slice"] = r.n_like;
            std::cout << "  " << method << ": ln Z = " << r.logZ << " +- " << r.logZ_err << " (exact " << exact
                      << "), worst sigma error " << worst << ", correlation " << r01 << " (0.9), " << r.n_like
                      << " evaluations\n";
            const std::string M = method + ": ";
            check(std::fabs(r.logZ - exact) < 4.0 * r.logZ_err, M + "ln Z within 4 sigma");
            check(worst < 0.1, M + "all posterior sigmas within 10%");
            check(std::fabs(r01 - 0.9) < 0.03, M + "correlation");
        }
        std::cout << "  likelihood evaluations, ellipsoid / slice: " << double(evals[0]) / double(evals[1]) << "\n";
    }

    std::cout << "Calibration over seeds (2D correlated Gaussian)\n";
    {
        Posterior post({P("x", -1, 1), P("y", -1, 1)}, {}, {}, [](const std::vector<double> & x) {
            const double s = 0.1, rho = 0.9, a = x[0] / s, b = x[1] / s;
            LikelihoodResult r;
            r.loglike = -0.5 * (a * a - 2.0 * rho * a * b + b * b) / (1.0 - rho * rho) - std::log(2.0 * M_PI * s * s) -
                        0.5 * std::log(1.0 - rho * rho);
            return r;
        });
        const int seeds = 30;
        double mean = 0.0, var = 0.0, err = 0.0;
        for (int k = 0; k < seeds; k++) {
            NestedOptions o = base;
            o.evidence_tolerance = 0.0; // the precision criterion, as the slice calibration in test_nested
            o.n_live = 100;
            o.seed = std::uint64_t(500 + k);
            const auto r = run_nested(post, o);
            const double e = r.logZ + 2.0 * std::log(2.0);
            mean += e / seeds;
            var += e * e / seeds;
            err += r.logZ_err / seeds;
        }
        const double scatter = std::sqrt(var - mean * mean);
        std::cout << "  mean ln Z - exact " << mean << ", scatter " << scatter << ", mean reported error " << err
                  << "\n";
        check(std::fabs(mean) < 3.0 * scatter / std::sqrt(double(seeds)), "no bias (within 3 sigma of the mean)");
        check(scatter / err > 0.7 && scatter / err < 1.4, "reported error = scatter over seeds (within 40%)");
    }

    std::cout << "Reproducibility and resume\n";
    {
        Posterior post({P("x", -1, 1), P("y", -1, 1), P("z", -1, 1)}, {}, {}, [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = -0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / 0.01;
            return r;
        });
        NestedOptions o = base;
        o.n_live = 150;
        o.batch = 4;
        o.seed = 11;
        o.threads = 1;
        const auto a = run_nested(post, o);
        o.threads = 4;
        const auto b = run_nested(post, o);
        check(a.logZ == b.logZ && a.posterior.values == b.posterior.values && a.n_like == b.n_like,
              "1 and 4 threads give the same result (bitwise)");
        const std::string dir = "test_output_nested_ellipsoid";
        on_root([&] { std::filesystem::create_directories(dir); });
        o.output_root = dir + "/e";
        const auto full = run_nested(post, o);
        o.max_iterations = 77; // after several rebuilds of the bounds, between two rebuilds
        const auto part = run_nested(post, o);
        o.max_iterations = 0;
        o.resume = true;
        const auto res = run_nested(post, o);
        check(!part.converged && res.logZ == full.logZ && res.posterior.weight == full.posterior.weight &&
                  res.n_like == full.n_like,
              "resume (bounds from the checkpoint) = uninterrupted run (bitwise)");
        o.resume = true;
        o.method = "slice";
        bool threw = false;
        try {
            run_nested(post, o);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "resume with another method is refused");
        on_root([&] { std::filesystem::remove_all(dir); });
    }

    std::cout << "Invalid options\n";
    {
        Posterior post({P("x", -1, 1)}, {}, {}, [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = -x[0] * x[0];
            return r;
        });
        for (int k = 0; k < 3; k++) {
            NestedOptions o = base;
            if (k == 0)
                o.method = "multinest";
            if (k == 1)
                o.enlargement = 0.5;
            if (k == 2)
                o.evidence_tolerance = -1.0;
            bool threw = false;
            try {
                run_nested(post, o);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            check(threw, std::string(k == 0 ? "unknown method" : k == 1 ? "enlargement < 1" : "tolerance < 0") +
                             " is refused");
        }
    }
    return FML::TESTS::summary("MCMC nested, ellipsoidal bounds");
}
