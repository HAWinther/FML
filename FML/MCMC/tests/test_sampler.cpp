// =============================================================================
// Tests of the MCMC sampler (Sampler.h). Run with `make run` in this folder.
//
//   * Cholesky factorization
//   * A correlated 3D Gaussian (means, covariance, R-1, acceptance), a flat bounded prior (uniform moments), a
//     Gaussian prior, rejection of points where the likelihood fails
//   * GetDist output, fast/slow sampling, checkpoint and resume
//   * Stopping on the confidence-limit R-1 (Rminus1_cl) and on the effective sample size (also for one chain)
//   * The random-direction proposal (moments, fast/slow, exact resume) and the Hessian initial proposal
// =============================================================================

#include <FML/tests/TestHelpers.h>
#include <FML/MCMC/Sampler.h>
#include <FML/MCMC/Parallel.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iomanip>
#include <sstream>

using namespace FML::MCMC;

using FML::TESTS::check;
using FML::TESTS::check_close;
using FML::TESTS::check_rel;

namespace {
    SamplerOptions quiet(int chains = 4, int burn = 2000, int samples = 20000) {
        SamplerOptions o;
        o.chains = chains;
        o.burn_in = burn;
        o.min_samples = samples;
        o.max_steps = burn + samples;
        o.check_every = samples;
        o.verbose = false;
        o.Rminus1_stop = 1.0; // run exactly min_samples
        return o;
    }
    SampledParameter P(const std::string & n, double start, double lo, double hi, double prop) {
        SampledParameter p;
        p.name = n;
        p.start = start;
        p.min = lo;
        p.max = hi;
        p.proposal = prop;
        return p;
    }
} // namespace

int main() {
    std::cout << std::unitbuf;

    std::cout << "Cholesky\n";
    {
        std::vector<std::vector<double>> A = {{4, 2, 0.4}, {2, 5, 1}, {0.4, 1, 3}}, L;
        check(FML::MCMC::cholesky(A, L), "positive definite matrix factorized");
        double e = 0.0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0.0;
                for (int k = 0; k < 3; k++)
                    s += L[i][k] * L[j][k];
                e = std::max(e, std::fabs(s - A[i][j]));
            }
        check_close(e, 0.0, 1e-14, "L L^T = A");
        check(!FML::MCMC::cholesky({{1, 2}, {2, 1}}, L), "indefinite matrix rejected");
    }

    std::cout << "Correlated 3D Gaussian\n";
    {
        const std::vector<double> mu = {1.0, -2.0, 0.5}, sig = {0.5, 2.0, 0.1};
        const double rho[3][3] = {{1, 0.8, -0.3}, {0.8, 1, 0.1}, {-0.3, 0.1, 1}};
        std::vector<std::vector<double>> C(3, std::vector<double>(3)), Ci;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                C[i][j] = rho[i][j] * sig[i] * sig[j];
        // inverse via Cholesky
        std::vector<std::vector<double>> L;
        FML::MCMC::cholesky(C, L);
        Ci.assign(3, std::vector<double>(3, 0.0));
        for (int col = 0; col < 3; col++) {
            std::vector<double> e(3, 0.0), y(3), x(3);
            e[col] = 1.0;
            for (int i = 0; i < 3; i++) {
                double s = e[i];
                for (int k = 0; k < i; k++)
                    s -= L[i][k] * y[k];
                y[i] = s / L[i][i];
            }
            for (int i = 2; i >= 0; i--) {
                double s = y[i];
                for (int k = i + 1; k < 3; k++)
                    s -= L[k][i] * x[k];
                x[i] = s / L[i][i];
            }
            for (int i = 0; i < 3; i++)
                Ci[i][col] = x[i];
        }
        LikelihoodFunction like = [&](const std::vector<double> & x) {
            LikelihoodResult r;
            double c2 = 0.0;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    c2 += (x[i] - mu[i]) * Ci[i][j] * (x[j] - mu[j]);
            r.loglike = -0.5 * c2;
            r.derived = {x[0] + x[1]};
            return r;
        };
        // deliberately poor initial proposal and start: the adaptation has to find the covariance
        Sampler mc({P("a", 0.0, -10, 10, 1.0), P("b", 0.0, -20, 20, 1.0), P("c", 0.0, -5, 5, 1.0)},
                   {"a_plus_b"},
                   {"a+b"},
                   like,
                   quiet(4, 4000, 30000));
        mc.run();
        const auto diagnostic = mc.diagnostics(3); // includes derived a+b and rejected-step repeats
        check(diagnostic.valid(), "modern sampler diagnostics valid");
        check(diagnostic.rhat < 1.02, "modern sampler rank Rhat");
        check(diagnostic.ess_bulk > 400 && diagnostic.ess_tail > 400, "modern sampler bulk/tail ESS");
        std::vector<std::vector<double>> traces(4);
        for (int i = 0; i < 4; ++i)
            for (const auto & row : mc.samples(i))
                traces[i].push_back(row[3]);
        check_close(diagnostic.ess_bulk,
                    diagnose_chains(traces).ess_bulk,
                    1e-12,
                    "sampler adapter preserves full traces");
        bool invalid_column = false;
        try {
            mc.diagnostics(4);
        } catch (const std::out_of_range &) {
            invalid_column = true;
        }
        check(invalid_column, "sampler diagnostic invalid column");
        const auto m = mc.mean(), s = mc.stddev();
        const auto cv = mc.covariance();
        double em = 0.0, ec = 0.0;
        for (int i = 0; i < 3; i++) {
            em = std::max(em, std::fabs(m[i] - mu[i]) / sig[i]);
            for (int j = 0; j < 3; j++)
                ec = std::max(ec, std::fabs(cv[i][j] - C[i][j]) / (sig[i] * sig[j]));
        }
        std::cout << "  acceptance " << mc.acceptance() << ", R-1 = " << mc.Rminus1() << "\n";
        check_close(em, 0.0, 0.05, "means (in units of sigma)");
        check_close(ec, 0.0, 0.05, "covariance (in units of sigma_i sigma_j)");
        const double sab = std::sqrt(C[0][0] + C[1][1] + 2 * C[0][1]);
        check_rel(s[3], sab, 0.05, "derived a + b: standard deviation");
        check(mc.Rminus1() < 0.01, "R-1 < 0.01");
        check(mc.converged(), "converged() after a stop on R-1");
        {
            // R-1 recomputed from the chains: largest eigenvalue of W^-1 B by power iteration (CosmoMC/Cobaya)
            const int nc = 4, dd = 3;
            std::vector<std::vector<double>> means(nc, std::vector<double>(dd, 0.0));
            std::vector<std::vector<double>> W(dd, std::vector<double>(dd, 0.0)), B(dd, std::vector<double>(dd, 0.0));
            std::vector<double> gm(dd, 0.0);
            for (int c = 0; c < nc; c++) {
                const auto & r = mc.samples(c);
                const double n = double(r.size());
                for (const auto & x : r)
                    for (int i = 0; i < dd; i++)
                        means[c][i] += x[i] / n;
                for (const auto & x : r)
                    for (int i = 0; i < dd; i++)
                        for (int j = 0; j < dd; j++)
                            W[i][j] += (x[i] - means[c][i]) * (x[j] - means[c][j]) / (n - 1.0) / nc;
                for (int i = 0; i < dd; i++)
                    gm[i] += means[c][i] / nc;
            }
            for (int c = 0; c < nc; c++)
                for (int i = 0; i < dd; i++)
                    for (int j = 0; j < dd; j++)
                        B[i][j] += (means[c][i] - gm[i]) * (means[c][j] - gm[j]) / (nc - 1.0);
            auto solveW = [&](std::vector<double> v) { // Gauss elimination on a copy of W
                auto A = W;
                for (int k = 0; k < dd; k++)
                    for (int i = k + 1; i < dd; i++) {
                        const double f = A[i][k] / A[k][k];
                        for (int j = k; j < dd; j++)
                            A[i][j] -= f * A[k][j];
                        v[i] -= f * v[k];
                    }
                for (int i = dd - 1; i >= 0; i--) {
                    for (int j = i + 1; j < dd; j++)
                        v[i] -= A[i][j] * v[j];
                    v[i] /= A[i][i];
                }
                return v;
            };
            std::vector<double> v{1.0, 0.7, 0.3};
            double lambda = 0.0;
            for (int it = 0; it < 500; it++) {
                std::vector<double> Bv(dd, 0.0);
                for (int i = 0; i < dd; i++)
                    for (int j = 0; j < dd; j++)
                        Bv[i] += B[i][j] * v[j];
                auto w = solveW(Bv);
                double norm = 0.0;
                for (double x : w)
                    norm += x * x;
                norm = std::sqrt(norm);
                lambda = norm / std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                for (int i = 0; i < dd; i++)
                    v[i] = w[i] / norm;
            }
            check_rel(mc.Rminus1(), lambda, 1e-6, "R-1 = largest eigenvalue of W^-1 B from the chains");
        }
        check(mc.acceptance() > 0.15 && mc.acceptance() < 0.45, "acceptance near 0.25-0.35 (adapted)");
        check_close(std::fabs(mc.best_fit()[0] - mu[0]) / sig[0], 0.0, 0.3, "best fit near the peak");
    }

    std::cout << "Priors\n";
    {
        LikelihoodFunction flat = [](const std::vector<double> &) {
            LikelihoodResult r;
            r.loglike = 0.0;
            return r;
        };
        Sampler u({P("u", 0.5, 0.0, 1.0, 0.2)}, {}, {}, flat, quiet(4, 1000, 40000));
        u.run();
        check_close(u.mean()[0], 0.5, 0.01, "flat prior on [0, 1]: mean 1/2");
        check_rel(u.stddev()[0] * u.stddev()[0], 1.0 / 12.0, 0.03, "flat prior: variance 1/12");
        auto g = P("g", 0.0, -100, 100, 1.0);
        g.gaussian_prior = true;
        g.prior_mean = 3.0;
        g.prior_sigma = 0.7;
        Sampler gm({g}, {}, {}, flat, quiet(4, 1000, 40000));
        gm.run();
        check_close(gm.mean()[0], 3.0, 0.03, "Gaussian prior: mean");
        check_rel(gm.stddev()[0], 0.7, 0.03, "Gaussian prior: sigma");
        // likelihood that fails for x < 0: no sample there, and the run does not stop
        LikelihoodFunction half = [](const std::vector<double> & x) {
            if (x[0] < 0.0)
                throw std::runtime_error("unphysical");
            LikelihoodResult r;
            r.loglike = -0.5 * x[0] * x[0];
            return r;
        };
        Sampler hm({P("x", 0.5, -5, 5, 0.5)}, {}, {}, half, quiet(2, 1000, 20000));
        hm.run();
        double xmin = 1e9;
        for (int c = 0; c < 2; c++)
            for (const auto & r : hm.samples(c))
                xmin = std::min(xmin, r[0]);
        check(xmin >= 0.0, "failed evaluations are rejected (no sample with x < 0)");
        check_close(hm.mean()[0], std::sqrt(2.0 / M_PI), 0.03, "half-normal mean sqrt(2/pi)");
    }

    std::cout << "GetDist output\n";
    {
        const std::string dir = "data/test_mcmc";
        std::filesystem::create_directories(dir);
        LikelihoodFunction g = [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = -0.5 * x[0] * x[0];
            r.derived = {2 * x[0]};
            return r;
        };
        auto o = quiet(2, 500, 3000);
        o.output_root = dir + "/toy";
        Sampler mc({P("x", 0.0, -10, 10, 1.0)}, {"twox"}, {"2x"}, g, o);
        mc.run();
        double w = 0.0;
        int cols = 0;
        std::ifstream f(dir + "/toy_1.txt");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream is(line);
            double v;
            std::vector<double> row;
            while (is >> v)
                row.push_back(v);
            cols = int(row.size());
            w += row[0];
            if (std::fabs(row[3] - 2.0 * row[2]) > 1e-8)
                cols = -1;
        }
        check(cols == 4, "chain file: weight, -ln posterior, x, derived");
        check_close(w, 3000.0, 1e-12, "weights sum to the number of steps");
        check(std::filesystem::exists(dir + "/toy.paramnames") && std::filesystem::exists(dir + "/toy.ranges") &&
                  std::filesystem::exists(dir + "/toy.covmat") && std::filesystem::exists(dir + "/toy.summary.txt"),
              "paramnames, ranges, covmat, summary written");
    }

    std::cout << "Fast/slow sampling\n";
    {
        // 2D Gaussian, correlation 0.6; b is fast. The likelihood counts the calls whose slow value is not one of the
        // last two (= theory recomputations with a two-entry cache, as in ./mcmc)
        const double rho = 0.6;
        long slow_calls = 0, calls = 0;
        double last_a[2] = {1e300, 1e300};
        LikelihoodFunction like = [&](const std::vector<double> & x) {
            calls++;
            if (x[0] != last_a[0] && x[0] != last_a[1]) {
                slow_calls++;
                last_a[1] = last_a[0];
                last_a[0] = x[0];
            } else if (x[0] == last_a[1])
                std::swap(last_a[0], last_a[1]);
            LikelihoodResult r;
            const double a = x[0], b = (x[1] - 1.0) / 0.5;
            r.loglike = -0.5 * (a * a - 2.0 * rho * a * b + b * b) / (1.0 - rho * rho);
            return r;
        };
        auto pa = P("a", 0.0, -10, 10, 1.0), pb = P("b", 1.0, -10, 10, 0.5);
        pb.fast = true;
        SamplerOptions o = quiet(4, 2000, 20000);
        o.threads = 1;
        o.oversample_fast = 4;
        Sampler mc({pa, pb}, {}, {}, like, o);
        mc.run();
        const auto m = mc.mean(), sd = mc.stddev();
        const auto cv = mc.covariance();
        std::cout << "  acceptance " << mc.acceptance() << ", " << calls << " calls, " << slow_calls
                  << " with a new slow value\n";
        check_close(m[0], 0.0, 0.05, "mean of the slow parameter");
        check_close(m[1], 1.0, 0.025, "mean of the fast parameter");
        check_rel(sd[1], 0.5, 0.03, "sigma of the fast parameter");
        check_close(cv[0][1] / (sd[0] * sd[1]), rho, 0.03, "correlation");
        check(calls > 4.5 * 4 * 22000 && calls < 5.5 * 4 * 22000, "4 fast calls per slow step: ~5 calls per step");
        check(slow_calls < 1.01 * 4 * 22000 + 100, "fast updates reuse the slow part: one new slow value per step");
        bool threw = false;
        try {
            Sampler({pb, pa}, {}, {}, like, o);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "fast parameters must come last");
    }

    std::cout << "Fast/slow sampling with many fast parameters\n";
    {
        // Two slow parameters with correlation 0.9 (like tau and logA) and 24 fast nuisance parameters, each
        // correlated with the first slow one (x_i = 0.3 a + e_i): the slow step must move the slow parameters as
        // far as a 2D problem would (it proposes in the slow coordinates only, the fast ones follow their
        // conditional mean), so the effective sample size of a and b must not degrade with the number of fast ones
        const int nf = 24;
        const double rho = 0.9;
        LikelihoodFunction like = [&](const std::vector<double> & x) {
            LikelihoodResult r;
            const double a = x[0], b = x[1];
            r.loglike = -0.5 * (a * a - 2.0 * rho * a * b + b * b) / (1.0 - rho * rho);
            for (int i = 0; i < nf; i++)
                r.loglike -= 0.5 * std::pow(x[2 + i] - 0.3 * a, 2);
            return r;
        };
        std::vector<SampledParameter> ps = {P("a", 0.5, -10, 10, 0.3), P("b", 0.5, -10, 10, 0.3)};
        for (int i = 0; i < nf; i++) {
            auto q = P("f" + std::to_string(i), 0.0, -10, 10, 0.3);
            q.fast = true;
            ps.push_back(q);
        }
        SamplerOptions o = quiet(4, 3000, 6000);
        o.threads = 1;
        o.oversample_fast = 4;
        Sampler mc(ps, {}, {}, like, o);
        mc.run();
        const auto m = mc.mean(), sd = mc.stddev();
        const auto da = mc.diagnostics(0), db = mc.diagnostics(1), df = mc.diagnostics(2);
        std::cout << "  acceptance " << mc.acceptance() << ", ESS (bulk) of a " << da.ess_bulk << ", b "
                  << db.ess_bulk << ", f0 " << df.ess_bulk << " of 24000 steps\n";
        check_close(m[0], 0.0, 0.1, "mean of a");
        check_rel(sd[0], 1.0, 0.1, "sigma of a");
        check_rel(sd[2], std::sqrt(1.09), 0.05, "sigma of a fast parameter");
        check(da.ess_bulk > 1500 && db.ess_bulk > 1500, "slow parameters mix as in 2D (ESS > 1500 of 24000 steps; ~280 if the slow step also draws the fast coordinates)");
    }

    std::cout << "Checkpoint and resume\n";
    {
        const std::string dir = "test_output_mcmc_ckpt";
        std::filesystem::create_directories(dir);
        LikelihoodFunction like = [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = -0.5 * (x[0] * x[0] + std::pow((x[1] - 2.0) / 3.0, 2));
            r.derived = {x[0] * x[1]};
            return r;
        };
        auto run = [&](const std::string & root, long max_steps, bool resume) {
            SamplerOptions o = quiet(3, 400, 1200);
            o.check_every = 200;
            o.max_steps = max_steps;
            o.output_root = root;
            o.resume = resume;
            o.seed = 7;
            Sampler mc({P("u", 0.0, -10, 10, 0.5), P("v", 2.0, -20, 20, 1.0)}, {"uv"}, {"uv"}, like, o);
            mc.run();
            return mc.samples(0);
        };
        const auto full = run(dir + "/full", 1600, false);
        run(dir + "/part", 1000, false); // "interrupted" after 600 samples per chain
        check(std::filesystem::exists(dir + "/part_2.checkpoint"), "checkpoint written");
        const auto resumed = run(dir + "/part", 1600, true);
        bool same = full.size() == resumed.size();
        for (size_t i = 0; same && i < full.size(); i++)
            for (size_t j = 0; j < full[i].size(); j++)
                same = same && std::fabs(full[i][j] - resumed[i][j]) <= 1e-10 * (1.0 + std::fabs(full[i][j]));
        check(same, "resumed run = uninterrupted run (" + std::to_string(full.size()) + " samples of chain 1)");
        check(run(dir + "/new", 1600, true).size() == full.size(), "resume without checkpoints starts afresh");
        std::filesystem::remove_all(dir);
    }

    {
        LikelihoodFunction flat = [](const std::vector<double> &) {
            LikelihoodResult r;
            r.loglike = 0;
            return r;
        };
        auto options = quiet(2, 0, 16);
        options.max_steps = 32;
        Sampler frozen({P("frozen", .1, 0., 2., 1e-100)}, {}, {}, flat, options);
        frozen.run();
        check(std::isinf(frozen.Rminus1()), "legacy stopping rejects zero within-chain variance");
        check(frozen.n_samples() == 64, "frozen sampler reaches step cap");
        check(frozen.diagnostics(0).status == DiagnosticStatus::ConstantChain, "modern frozen sampler status");
    }
    std::cout << "Stopping on confidence limits (Rminus1_cl) and on ESS\n";
    {
        // correlated 2D Gaussian with a skewed derived parameter; poor start so the chains need to converge
        const double rho = 0.7;
        LikelihoodFunction like = [&](const std::vector<double> & x) {
            LikelihoodResult r;
            const double a = x[0], b = (x[1] - 1.0) / 2.0;
            r.loglike = -0.5 * (a * a - 2.0 * rho * a * b + b * b) / (1.0 - rho * rho);
            return r;
        };
        auto opts = [&](int chains) {
            SamplerOptions o;
            o.chains = chains;
            o.burn_in = 1000;
            o.min_samples = 500;
            o.max_steps = 300000;
            o.check_every = 500;
            o.Rminus1_stop = 0.05;
            o.verbose = false;
            o.seed = 11;
            return o;
        };
        auto params = [&]() {
            return std::vector<SampledParameter>{P("a", 2.0, -10, 10, 0.5), P("b", -3.0, -20, 20, 0.5)};
        };
        Sampler plain(params(), {}, {}, like, opts(4));
        plain.run();
        check(plain.converged() && std::isnan(plain.Rminus1_cl()) && std::isnan(plain.min_ess()),
              "R-1 only: converged, tail/ESS criteria not evaluated");

        auto ocl = opts(4);
        ocl.Rminus1_cl_stop = 0.05;
        Sampler cl(params(), {}, {}, like, ocl);
        cl.run();
        std::cout << "  R-1 only: " << plain.n_samples() / 4
                  << " samples per chain; with R-1(cl) < 0.05: " << cl.n_samples() / 4
                  << " (R-1(cl) = " << cl.Rminus1_cl() << ")\n";
        check(cl.converged() && cl.Rminus1_cl() < 0.05, "tail criterion met at the stop");
        check(cl.n_samples() >= plain.n_samples(), "tail criterion never stops earlier than R-1 alone");
        // the statistic, recomputed from the samples (Cobaya's definition)
        {
            double worst = 0.0;
            for (int p = 0; p < 2; p++) {
                std::vector<double> lo, hi;
                double W = 0.0;
                for (int c = 0; c < 4; c++) {
                    std::vector<double> v;
                    for (const auto & r : cl.samples(c))
                        v.push_back(r[p]);
                    double m = 0.0, s2 = 0.0;
                    for (double x : v)
                        m += x / v.size();
                    for (double x : v)
                        s2 += (x - m) * (x - m) / (v.size() - 1.0);
                    W += s2 / 4.0;
                    std::sort(v.begin(), v.end());
                    auto q = [&](double f) {
                        const double pos = f * (v.size() - 1.0);
                        const size_t i = size_t(pos);
                        return v[i] + (pos - i) * (v[i + 1] - v[i]);
                    };
                    lo.push_back(q(0.025));
                    hi.push_back(q(0.975));
                }
                for (const auto * b : {&lo, &hi}) {
                    double m = 0.0, s2 = 0.0;
                    for (double x : *b)
                        m += x / 4.0;
                    for (double x : *b)
                        s2 += (x - m) * (x - m) / 4.0;
                    worst = std::max(worst, std::sqrt(s2 / W));
                }
            }
            check_close(cl.Rminus1_cl(), worst, 1e-10, "Rminus1_cl = std over chains of the 95% bounds / sigma");
        }

        auto oess = opts(4);
        oess.min_ess = 3000;
        Sampler ess(params(), {}, {}, like, oess);
        ess.run();
        double direct = 1e300;
        for (int p = 0; p < 2; p++) {
            const auto dg = ess.diagnostics(p);
            direct = std::min(direct, std::min(dg.ess_bulk, dg.ess_tail));
        }
        std::cout << "  min_ess = 3000: " << ess.n_samples() / 4 << " samples per chain, min ESS " << ess.min_ess()
                  << "\n";
        check(ess.converged() && ess.min_ess() >= 3000, "ESS criterion met at the stop");
        check_close(ess.min_ess(), direct, 1e-9 * direct, "min_ess() = smallest bulk/tail ESS of the diagnostics");

        if (FML::MCMC::Parallel::size() == 1) { // one chain cannot run on several MPI processes
            auto one = opts(1);
            one.min_ess = 1000;
            Sampler single(params(), {}, {}, like, one);
            single.run();
            std::cout << "  one chain, min_ess = 1000: " << single.n_samples() << " samples, min ESS "
                      << single.min_ess() << "\n";
            check(single.converged() && single.n_samples() < 300000 - 1000, "a single chain stops on min_ess");
            const auto ms = single.mean(), ss = single.stddev();
            check_close(ms[1], 1.0, 0.2, "single chain: mean of b");
            check_rel(ss[1], 2.0, 0.1, "single chain: sigma of b");

            auto none = opts(1);
            none.max_steps = 3000;
            Sampler single_r(params(), {}, {}, like, none);
            single_r.run();
            check(!single_r.converged() && single_r.n_samples() == 2000,
                  "a single chain without min_ess runs to max_steps");
        }
    }

    std::cout << "Random-direction proposal\n";
    {
        const std::vector<double> mu = {1.0, -2.0, 0.5, 0.0}, sg = {0.5, 2.0, 0.1, 1.0};
        LikelihoodFunction like = [&](const std::vector<double> & x) {
            LikelihoodResult r;
            const double a = (x[0] - mu[0]) / sg[0], b = (x[1] - mu[1]) / sg[1];
            r.loglike = -0.5 * (a * a - 1.6 * a * b + b * b) / (1.0 - 0.64);
            for (int i = 2; i < 4; i++)
                r.loglike -= 0.5 * std::pow((x[i] - mu[i]) / sg[i], 2);
            return r;
        };
        auto ps = std::vector<SampledParameter>{P("a", 0.0, -10, 10, 1.0),
                                                P("b", 0.0, -20, 20, 1.0),
                                                P("c", 0.0, -5, 5, 1.0),
                                                P("d", 0.0, -9, 9, 1.0)};
        SamplerOptions o = quiet(4, 4000, 30000);
        o.proposal = ProposalKind::RandomDirection;
        Sampler mc(ps, {}, {}, like, o);
        mc.run();
        const auto m = mc.mean(), sd = mc.stddev();
        const auto cv = mc.covariance();
        std::cout << "  acceptance " << mc.acceptance() << ", R-1 = " << mc.Rminus1() << "\n";
        double em = 0.0, es = 0.0;
        for (int i = 0; i < 4; i++) {
            em = std::max(em, std::fabs(m[i] - mu[i]) / sg[i]);
            es = std::max(es, std::fabs(sd[i] / sg[i] - 1.0));
        }
        check(em < 0.05, "means (max error " + std::to_string(em) + " sigma)");
        check(es < 0.04, "standard deviations (max relative error " + std::to_string(es) + ")");
        check_close(cv[0][1] / (sd[0] * sd[1]), 0.8, 0.02, "correlation");
        check_close(mc.acceptance(), 0.35, 0.07, "acceptance tuned to the RandomDirection target 0.35");

        // fast/slow with the random-direction proposal (separate bases for the slow and fast blocks)
        auto pf = ps;
        pf[2].fast = pf[3].fast = true;
        SamplerOptions of = quiet(4, 3000, 20000);
        of.proposal = ProposalKind::RandomDirection;
        Sampler mf(pf, {}, {}, like, of);
        mf.run();
        const auto mm = mf.mean(), sf = mf.stddev();
        double ef = 0.0;
        for (int i = 0; i < 4; i++)
            ef = std::max({ef, std::fabs(mm[i] - mu[i]) / sg[i], std::fabs(sf[i] / sg[i] - 1.0)});
        check(ef < 0.06, "fast/slow: means and sigmas (max error " + std::to_string(ef) + ")");

        // checkpoint/resume reproduces the uninterrupted run (the basis state is in the checkpoint)
        const std::string dir = "test_output_mcmc_rd_ckpt";
        std::filesystem::create_directories(dir);
        auto run = [&](const std::string & root, long max_steps, bool resume) {
            SamplerOptions oc = quiet(2, 300, 900);
            oc.check_every = 150;
            oc.max_steps = max_steps;
            oc.output_root = root;
            oc.resume = resume;
            oc.seed = 5;
            oc.proposal = ProposalKind::RandomDirection;
            Sampler s(ps, {}, {}, like, oc);
            s.run();
            return s.samples(1);
        };
        const auto full = run(dir + "/full", 1200, false);
        run(dir + "/part", 750, false);
        const auto resumed = run(dir + "/part", 1200, true);
        bool same = full.size() == resumed.size();
        for (size_t i = 0; same && i < full.size(); i++)
            for (size_t j = 0; j < full[i].size(); j++) // rows before the interruption come from the 12-digit .txt
                same = same && std::fabs(full[i][j] - resumed[i][j]) <= 1e-10 * (1.0 + std::fabs(full[i][j]));
        check(same, "RandomDirection: resumed run = uninterrupted run (" + std::to_string(full.size()) + " samples)");
        std::filesystem::remove_all(dir);
    }

    std::cout << "Initial proposal from the Hessian at the best fit\n";
    {
        // Gaussian with strong correlation and very different widths; the start is 10 sigma away and the step
        // sizes are poor. The burn-in does not adapt (adapt_every > burn_in): it only takes the chains to the
        // posterior with the Hessian proposal, after which the pooled burn-in covariance is frozen as usual
        const std::vector<double> mu = {0.3, 5.0, -1.0}, sg = {0.01, 3.0, 0.2};
        const double r01 = 0.95;
        LikelihoodFunction like = [&](const std::vector<double> & x) {
            LikelihoodResult r;
            const double a = (x[0] - mu[0]) / sg[0], b = (x[1] - mu[1]) / sg[1], c = (x[2] - mu[2]) / sg[2];
            r.loglike = -0.5 * ((a * a - 2.0 * r01 * a * b + b * b) / (1.0 - r01 * r01) + c * c);
            return r;
        };
        auto ps =
            std::vector<SampledParameter>{P("a", 0.2, -1, 1, 0.05), P("b", 2.0, -30, 30, 1.0), P("c", 0.0, -5, 5, 1.0)};
        const std::string dir = "test_output_mcmc_hessian";
        std::filesystem::create_directories(dir);
        SamplerOptions o = quiet(4, 500, 4000);
        o.adapt_every = 100000;
        o.hessian_covmat = true;
        o.hessian_minimizer.verbose = false;
        o.output_root = dir + "/h";
        o.checkpoint = false;
        Sampler mc(ps, {}, {}, like, o);
        mc.run();
        const auto & bf = mc.hessian_best_fit();
        double eb = 0.0;
        for (int i = 0; i < 3; i++)
            eb = std::max(eb, std::fabs(bf.x[i] - mu[i]) / sg[i]);
        check(eb < 0.05, "best fit found (max error " + std::to_string(eb) + " sigma)");
        std::vector<std::string> missing;
        const auto C = read_covmat(dir + "/h.hessian.covmat", ps, missing);
        check(missing.empty(), "<root>.hessian.covmat written");
        check_rel(C[0][0], sg[0] * sg[0], 0.03, "Hessian covariance: var(a)");
        check_rel(C[1][1], sg[1] * sg[1], 0.03, "Hessian covariance: var(b)");
        check_close(C[0][1] / std::sqrt(C[0][0] * C[1][1]), r01, 0.01, "Hessian covariance: correlation");
        const auto m = mc.mean(), sd = mc.stddev();
        std::cout << "  burn-in without adaptation: acceptance " << mc.acceptance() << ", R-1 = " << mc.Rminus1()
                  << "\n";
        check(mc.Rminus1() < 0.05, "chains converge with the Hessian proposal and no adaptation");
        check_close(m[0], mu[0], 0.1 * sg[0], "mean of a");
        check_rel(sd[1], sg[1], 0.1, "sigma of b");
        bool threw = false;
        try {
            SamplerOptions bad = o;
            bad.initial_covmat = C;
            Sampler(ps, {}, {}, like, bad);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "hessian_covmat and initial_covmat are exclusive");
        std::filesystem::remove_all(dir);
    }

    return FML::TESTS::summary("MCMC sampler");
}
