// =============================================================================
// Tests of nested sampling (NestedSampler.h) against analytic evidences. Run with `make run` in this folder.
//
//   * Prior transform: flat, Gaussian, Gaussian truncated in the upper tail (moments of the transformed grid)
//   * Correlated Gaussian likelihoods in 2 and 6 dimensions: ln Z, posterior moments, derived parameters
//   * Calibration over seeds: no bias of ln Z and reported errors equal to the scatter (also with batch > 1)
//   * Two separated modes with weights 0.3 / 0.7: clustering, ln Z, the mass and local evidence of each mode, exact
//     resume across a split, clustering off
//   * A Gaussian prior times a Gaussian likelihood (analytic Z and posterior), a likelihood that fails (L = 0)
//     in part of the prior
//   * Reproducibility (same seed and batch, any number of threads), checkpoint/resume = uninterrupted, output
// =============================================================================

#include <FML/tests/TestHelpers.h>
#include <FML/MCMC/NestedSampler.h>
#include <FML/MCMC/Parallel.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>

using namespace FML::MCMC;
using FML::TESTS::check;
using FML::TESTS::check_close;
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
    double Phi(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }
    void on_root(const std::function<void()> & f) {
        if (Parallel::rank() == 0)
            f();
        Parallel::barrier();
    }
    // Pairs (x_2i, x_2i+1) correlated with rho, sigma s, centred on 0, normalized: Z = 1 / 2^d on [-1, 1]^d
    LikelihoodFunction gaussian_pairs(int d, double s, double rho) {
        return [=](const std::vector<double> & x) {
            LikelihoodResult r;
            double c = 0.0;
            for (int i = 0; i + 1 < d; i += 2) {
                const double a = x[i] / s, b = x[i + 1] / s;
                c += (a * a - 2.0 * rho * a * b + b * b) / (1.0 - rho * rho);
            }
            if (d % 2)
                c += std::pow(x[d - 1] / s, 2);
            r.loglike =
                -0.5 * c - 0.5 * d * std::log(2.0 * M_PI) - d * std::log(s) - (d / 2) * 0.5 * std::log(1.0 - rho * rho);
            r.derived = {x[0] + x[1]};
            return r;
        };
    }
    std::vector<SampledParameter> cube(int d) {
        std::vector<SampledParameter> ps;
        for (int i = 0; i < d; i++)
            ps.push_back(P("x" + std::to_string(i), -1, 1));
        return ps;
    }
} // namespace

int main() {
    std::cout << std::unitbuf;
    NestedOptions quiet;
    quiet.verbose = false;
    quiet.batch = 4; // fixed: the same result for any number of MPI processes and threads

    std::cout << "Prior transform\n";
    {
        auto pf = P("f", -2, 3), pg = P("g", -10, 10), pt = P("t", 0.5, 3);
        pg.gaussian_prior = pt.gaussian_prior = true;
        pg.prior_mean = 1.0;
        pg.prior_sigma = 0.5;
        pt.prior_mean = 0.0;
        pt.prior_sigma = 1.0;
        LikelihoodFunction none = [](const std::vector<double> &) {
            LikelihoodResult r;
            r.loglike = 0;
            return r;
        };
        Posterior post({pf, pg, pt}, {}, {}, none);
        const int N = 200000;
        double m[3] = {0, 0, 0}, m2[3] = {0, 0, 0}, lo = 1e300, hi = -1e300;
        for (int k = 0; k < N; k++) {
            const double u = (k + 0.5) / N;
            const auto x = prior_transform(post, {u, u, u});
            for (int i = 0; i < 3; i++) {
                m[i] += x[i] / N;
                m2[i] += x[i] * x[i] / N;
            }
            lo = std::min(lo, x[2]);
            hi = std::max(hi, x[2]);
        }
        check_close(m[0], 0.5, 1e-6, "flat: mean");
        check_close(m2[0] - m[0] * m[0], 25.0 / 12.0, 1e-4, "flat: variance");
        check_close(m[1], 1.0, 1e-6, "Gaussian: mean");
        check_close(std::sqrt(m2[1] - m[1] * m[1]), 0.5, 1e-4, "Gaussian: sigma");
        // N(0,1) truncated to [0.5, 3] (upper-tail branch)
        const double phi = [](double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI); }(0.5) -
                           std::exp(-4.5) / std::sqrt(2.0 * M_PI);
        const double Zt = Phi(3.0) - Phi(0.5);
        check_close(m[2], phi / Zt, 1e-5, "truncated Gaussian in the tail: mean");
        check(lo >= 0.5 && hi <= 3.0 && lo < 0.5001 && hi > 2.99, "truncated Gaussian: within and filling [0.5, 3]");
    }

    std::cout << "Correlated Gaussians\n";
    for (int d : {2, 6}) {
        Posterior post(cube(d), {"s"}, {"x_0+x_1"}, gaussian_pairs(d, 0.1, 0.9));
        NestedOptions o = quiet;
        o.seed = 3;
        o.n_live = 100 * d; // posterior moments to ~2% (the default 25 d gives ln Z, but fewer samples)
        const auto r = run_nested(post, o);
        const double exact = -d * std::log(2.0);
        const auto m = r.posterior.mean(), sd = r.posterior.stddev();
        const auto C = r.posterior.covariance({0, 1});
        std::cout << "  d = " << d << ": ln Z = " << r.logZ << " +- " << r.logZ_err << " (exact " << exact
                  << "), H = " << r.information << ", " << r.n_like << " evaluations, ESS " << r.posterior.kish_ess()
                  << "\n";
        const std::string D = "d = " + std::to_string(d) + ": ";
        check(r.converged, D + "converged");
        check(std::fabs(r.logZ - exact) < 3.0 * r.logZ_err, D + "ln Z within 3 sigma of the exact value");
        check_rel(r.logZ_err, std::sqrt(r.information / (100.0 * d)), 0.25, D + "error ~ sqrt(H / n_live)");
        check(std::fabs(m[0]) < 0.01 && std::fabs(m[1]) < 0.01, D + "posterior means");
        check_rel(sd[0], 0.1, 0.06, D + "posterior sigma");
        check_close(C[0][1] / std::sqrt(C[0][0] * C[1][1]), 0.9, 0.02, D + "posterior correlation");
        check_rel(sd[d], 0.1 * std::sqrt(2.0 * 1.9), 0.06, D + "derived x0 + x1");
        check(r.posterior.kish_ess() > 50.0 * d, D + "posterior effective samples");
    }

    std::cout << "Calibration over seeds (4D, n_live = 100)\n";
    for (int batch : {1, 8}) {
        Posterior post(cube(4), {"s"}, {"s"}, gaussian_pairs(4, 0.05, 0.95));
        const double exact = -4.0 * std::log(2.0);
        const int seeds = 60;
        double s = 0, s2 = 0, err = 0;
        for (int k = 0; k < seeds; k++) {
            NestedOptions o = quiet;
            o.n_live = 100;
            o.batch = batch;
            o.seed = 1000 + k;
            const auto r = run_nested(post, o);
            s += r.logZ - exact;
            s2 += std::pow(r.logZ - exact, 2);
            err += r.logZ_err / seeds;
        }
        const double mean = s / seeds, scatter = std::sqrt(s2 / seeds - mean * mean);
        std::cout << "  batch " << batch << ": mean(ln Z - exact) = " << mean << ", scatter " << scatter
                  << ", reported error " << err << "\n";
        const std::string B = "batch " + std::to_string(batch) + ": ";
        check(std::fabs(mean) < 3.0 * scatter / std::sqrt(double(seeds)), B + "no bias (within 3 sigma of the mean)");
        check(scatter / err > 0.75 && scatter / err < 1.3, B + "reported error = scatter over seeds (within 25%)");
    }

    std::cout << "Two separated modes: clustering and local evidences\n";
    {
        // 0.3 N((-0.5,-0.5), 0.05^2) + 0.7 N((0.5,0.5), 0.05^2) on [-1,1]^2: Z = 1/4, local 0.3/4 and 0.7/4
        LikelihoodFunction like = [](const std::vector<double> & x) {
            const double s = 0.05, n = 1.0 / (2.0 * M_PI * s * s);
            const double a = std::pow(x[0] + 0.5, 2) + std::pow(x[1] + 0.5, 2);
            const double b = std::pow(x[0] - 0.5, 2) + std::pow(x[1] - 0.5, 2);
            LikelihoodResult r;
            r.loglike = std::log(n * (0.3 * std::exp(-0.5 * a / (s * s)) + 0.7 * std::exp(-0.5 * b / (s * s))));
            return r;
        };
        Posterior post(cube(2), {}, {}, like);
        const int seeds = 10;
        double frac = 0.0, dz = 0.0, err = 0.0, c1 = 0.0, c2 = 0.0, chi = 0.0;
        int split = 0;
        for (int k = 0; k < seeds; k++) {
            NestedOptions o = quiet;
            o.n_live = 200;
            o.seed = 300 + k;
            const auto r = run_nested(post, o);
            double w = 0.0, W = 0.0;
            for (std::size_t i = 0; i < r.posterior.values[0].size(); i++) {
                W += r.posterior.weight[0][i];
                if (r.posterior.values[0][i][0] > 0.0)
                    w += r.posterior.weight[0][i];
            }
            frac += w / W / seeds;
            dz += (r.logZ + std::log(4.0)) / seeds;
            err += r.logZ_err / seeds;
            if (r.n_clusters == 2) {
                split++;
                const int lo = r.cluster_logZ[0] < r.cluster_logZ[1] ? 0 : 1;
                const double e1 = r.cluster_logZ[std::size_t(lo)] - std::log(0.3 / 4.0);
                const double e2 = r.cluster_logZ[std::size_t(1 - lo)] - std::log(0.7 / 4.0);
                c1 += e1 / seeds;
                c2 += e2 / seeds;
                chi += (std::pow(e1 / r.cluster_logZ_err[std::size_t(lo)], 2) +
                        std::pow(e2 / r.cluster_logZ_err[std::size_t(1 - lo)], 2)) /
                       (2.0 * seeds);
                // the rows of the posterior are labelled by cluster: the 0.3 mode is at x < 0
                bool ok = true;
                for (std::size_t i = 0; i < r.posterior.values[0].size(); i++)
                    if (r.posterior.weight[0][i] > 1e-6)
                        ok = ok && ((r.posterior_cluster[i] == r.cluster_ids[std::size_t(lo)]) ==
                                    (r.posterior.values[0][i][0] < 0.0));
                if (k == 0)
                    check(ok, "posterior rows labelled by their mode");
            }
        }
        std::cout << "  mean over " << seeds << " seeds: ln Z - exact = " << dz << " (error of one run " << err
                  << "), mass in the second mode " << frac << ", local ln Z - exact " << c1 << ", " << c2 << " (chi2/n "
                  << chi << ")\n";
        check(split == seeds, "the live points split into the two modes in every run");
        check(std::fabs(dz) < 3.0 * err / std::sqrt(double(seeds)), "ln Z = -ln 4 on average");
        check_close(frac, 0.7, 0.07, "mass of the modes 0.3 / 0.7 on average");
        check(std::fabs(c1) < 3.0 * 0.21 / std::sqrt(double(seeds)) &&
                  std::fabs(c2) < 3.0 * 0.2 / std::sqrt(double(seeds)),
              "local evidences ln(0.3/4) and ln(0.7/4) on average");
        check(chi < 2.0, "local evidence errors match the scatter (chi2/n < 2)");
        NestedOptions o = quiet;
        o.n_live = 200;
        o.seed = 300;
        o.clustering = false;
        const auto one = run_nested(post, o);
        check(one.n_clusters == 1 && one.n_splits == 0 && std::fabs(one.logZ + std::log(4.0)) < 3.0 * one.logZ_err,
              "clustering = false: one cluster, ln Z still right");
        // exact resume across a split
        const std::string dir = "test_output_nested_modes";
        on_root([&] { std::filesystem::create_directories(dir); });
        o.clustering = true;
        o.output_root = dir + "/m";
        const auto full = run_nested(post, o);
        o.max_iterations = 120; // after the split (at iteration 50)
        run_nested(post, o);
        o.max_iterations = 0;
        o.resume = true;
        const auto res = run_nested(post, o);
        check(res.logZ == full.logZ && res.cluster_logZ == full.cluster_logZ &&
                  res.posterior.weight == full.posterior.weight && res.n_splits == full.n_splits,
              "resume across a split = uninterrupted run (bitwise)");
        on_root([&] { std::filesystem::remove_all(dir); });
    }

    std::cout << "Gaussian prior, failing likelihood\n";
    {
        // prior N(0, 1) on [-6, 6], likelihood N(x; 1, 0.5) (normalized): Z = N(1; 0, 1 + 0.25)
        auto p = P("x", -6, 6);
        p.gaussian_prior = true;
        p.prior_mean = 0.0;
        p.prior_sigma = 1.0;
        LikelihoodFunction like = [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = -0.5 * std::pow((x[0] - 1.0) / 0.5, 2) - std::log(0.5 * std::sqrt(2.0 * M_PI));
            return r;
        };
        Posterior post({p}, {}, {}, like);
        NestedOptions o = quiet;
        o.n_live = 200;
        const auto r = run_nested(post, o);
        const double exact = -0.5 / 1.25 - 0.5 * std::log(2.0 * M_PI * 1.25) - std::log(Phi(6.0) - Phi(-6.0));
        const auto m = r.posterior.mean(), sd = r.posterior.stddev();
        std::cout << "  ln Z = " << r.logZ << " +- " << r.logZ_err << " (exact " << exact << ")\n";
        check(std::fabs(r.logZ - exact) < 3.0 * r.logZ_err, "Gaussian prior: ln Z within 3 sigma");
        check_close(m[0], 0.8, 0.07, "Gaussian prior: posterior mean 0.8 (scatter over seeds 0.023)");
        check_rel(sd[0], std::sqrt(0.2), 0.1, "Gaussian prior: posterior sigma sqrt(0.2)");
        // -ln P column = -(ln L + ln prior), as Sampler writes it
        const auto & x0 = r.posterior.values[0][10];
        check_close(r.posterior.minuslogpost[0][10],
                    -(like(x0).loglike + post.log_prior(x0)),
                    1e-12,
                    "-ln P column = -(ln L + ln prior)");

        // N(0, 0.2) on [-1, 1] (flat prior 1/2), the likelihood throws for x < -0.5: Z = (Phi(5) - Phi(-2.5)) / 2
        LikelihoodFunction fails = [](const std::vector<double> & x) {
            if (x[0] < -0.5)
                throw std::runtime_error("no theory here");
            LikelihoodResult r;
            r.loglike = -0.5 * std::pow(x[0] / 0.2, 2) - std::log(0.2 * std::sqrt(2.0 * M_PI));
            return r;
        };
        Posterior pf({P("x", -1, 1)}, {}, {}, fails);
        const auto rf = run_nested(pf, o);
        const double ef = std::log((Phi(5.0) - Phi(-2.5)) / 2.0);
        double xmin = 1e300;
        for (const auto & row : rf.posterior.values[0])
            xmin = std::min(xmin, row[0]);
        std::cout << "  failing region: ln Z = " << rf.logZ << " +- " << rf.logZ_err << " (exact " << ef << ")\n";
        check(std::fabs(rf.logZ - ef) < 3.0 * rf.logZ_err, "failing likelihood counts as L = 0: ln Z within 3 sigma");
        check(xmin >= -0.5, "no posterior samples where the likelihood fails");
    }

    std::cout << "Reproducibility, resume, output\n";
    {
        Posterior post(cube(3), {"s"}, {"s"}, gaussian_pairs(3, 0.1, 0.5));
        NestedOptions o = quiet;
        o.batch = 4;
        o.seed = 9;
        o.threads = 1;
        const auto a = run_nested(post, o);
        o.threads = 3;
        const auto b = run_nested(post, o);
        check(a.logZ == b.logZ && a.posterior.values == b.posterior.values && a.n_like == b.n_like,
              "same seed and batch: identical result with 1 and 3 threads");
        const std::string dir = "test_output_nested";
        on_root([&] { std::filesystem::create_directories(dir); });
        o.output_root = dir + "/ns";
        o.max_iterations = 40;
        const auto part = run_nested(post, o);
        check(!part.converged && part.iterations == 40, "stopped at max_iterations");
        o.max_iterations = 0;
        o.resume = true;
        const auto c = run_nested(post, o);
        check(c.converged && c.logZ == a.logZ && c.logZ_err == a.logZ_err && c.posterior.values == a.posterior.values &&
                  c.posterior.weight == a.posterior.weight && c.n_like == a.n_like,
              "resumed run = uninterrupted run (bitwise)");
        const auto ch = read_chains(dir + "/ns");
        check(ch.n_rows() == a.posterior.n_rows() && ch.columns.size() == 4 && ch.columns[3].derived,
              "posterior chain written and read back");
        check_rel(ch.mean()[0] + 1.0, a.posterior.mean()[0] + 1.0, 1e-9, "same posterior mean from the file");
        std::ifstream f(dir + "/ns.evidence.txt");
        std::string header;
        std::getline(f, header);
        double lz = 0, le = 0;
        f >> lz >> le;
        check_close(lz, a.logZ, 1e-9, "<root>.evidence.txt: ln Z");
        check(std::filesystem::exists(dir + "/ns.summary.txt") && std::filesystem::exists(dir + "/ns.covmat"),
              "summary and covmat written");
        o.n_live = 80;
        bool threw = false;
        try {
            run_nested(post, o);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "resume with other settings is refused");
        on_root([&] { std::filesystem::remove_all(dir); });
    }
    return FML::TESTS::summary("MCMC nested");
}
