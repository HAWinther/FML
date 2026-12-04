// =============================================================================
// Tests of the affine-invariant ensemble sampler (EnsembleSampler.h). Run with `make run` in this folder.
//
//   * Autocorrelation time of AR(1) walkers (exact tau = (1 + phi) / (1 - phi))
//   * Every move (stretch, walk, DE, DE-snooker, KDE) and a mixture on a skewed target (three Gamma(2) parameters:
//     a wrong Hastings factor biases the moments), within 4 standard errors from the estimated effective samples
//   * Affine invariance: the stretch move on a rescaled posterior gives the rescaled samples
//   * A badly scaled, correlated Gaussian; a prior bound (half-normal); the autocorrelation stopping rule
//   * Reproducibility over threads, resume = uninterrupted, output, errors
// =============================================================================

#include <FML/tests/TestHelpers.h>
#include <FML/MCMC/EnsembleSampler.h>
#include <FML/MCMC/Parallel.h>

#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <random>

using namespace FML::MCMC;
using FML::TESTS::check;
using FML::TESTS::check_close;
using FML::TESTS::check_rel;

namespace {
    SampledParameter P(const std::string & n, double start, double lo, double hi, double prop) {
        SampledParameter p;
        p.name = n;
        p.start = start;
        p.min = lo;
        p.max = hi;
        p.proposal = prop;
        return p;
    }
    void on_root(const std::function<void()> & f) {
        if (Parallel::rank() == 0)
            f();
        Parallel::barrier();
    }
    bool throws(const std::function<void()> & f) {
        try {
            f();
        } catch (const std::exception &) {
            return true;
        }
        return false;
    }
} // namespace

int main() {
    std::cout << std::unitbuf;
    EnsembleOptions quiet;
    quiet.verbose = false;

    std::cout << "Autocorrelation time\n";
    {
        const double phi = 0.9;
        std::mt19937_64 rng(7);
        std::normal_distribution<double> N(0.0, 1.0);
        std::vector<std::vector<double>> s(32, std::vector<double>(20000));
        for (auto & w : s) {
            double x = N(rng) / std::sqrt(1.0 - phi * phi);
            for (auto & v : w) {
                x = phi * x + N(rng);
                v = x;
            }
        }
        const double tau = integrated_autocorr_time(s);
        std::cout << "  AR(1) with phi = 0.9: tau = " << tau << " (exact 19)\n";
        check_rel(tau, 19.0, 0.05, "AR(1): tau = (1 + phi) / (1 - phi)");
        std::vector<std::vector<double>> white(32, std::vector<double>(5000));
        for (auto & w : white)
            for (auto & v : w)
                v = N(rng);
        check_close(integrated_autocorr_time(white), 1.0, 0.1, "white noise: tau = 1");
    }

    std::cout << "Every move on three Gamma(2) parameters\n";
    {
        LikelihoodFunction gam = [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = 0.0;
            for (double v : x) {
                if (!(v > 0.0))
                    return LikelihoodResult();
                r.loglike += std::log(v) - v;
            }
            r.derived = {x[0] * x[1]};
            return r;
        };
        Posterior post({P("a", 2, 0, 60, 1), P("b", 2, 0, 60, 1), P("c", 2, 0, 60, 1)}, {"ab"}, {"ab"}, gam);
        struct Case {
            std::string name;
            std::vector<EnsembleMoveWeight> moves;
        };
        const std::vector<Case> cases = {
            {"stretch", {{EnsembleMove::Stretch, 1}}},
            {"walk (3 helpers)", {{EnsembleMove::Walk, 1}}},
            {"DE", {{EnsembleMove::DE, 1}}},
            {"DE-snooker", {{EnsembleMove::DESnooker, 1}}},
            {"KDE", {{EnsembleMove::KDE, 1}}},
            {"DE 0.8 + snooker 0.2", {{EnsembleMove::DE, 0.8}, {EnsembleMove::DESnooker, 0.2}}}};
        for (const auto & c : cases) {
            EnsembleOptions o = quiet;
            o.walkers = 32;
            o.moves = c.moves;
            o.walk_subset = 3;
            o.max_steps = 6000;
            o.tau_factor = 1e9; // fixed length
            o.burn_in = 500;
            o.seed = 11;
            const auto r = run_ensemble(post, o);
            const auto m = r.posterior.mean(), sd = r.posterior.stddev();
            const double ess = r.effective_samples();
            double em = 0.0, ev = 0.0;
            for (int i = 0; i < 3; i++) {
                em = std::max(em, std::fabs(m[i] - 2.0));
                ev = std::max(ev, std::fabs(sd[i] * sd[i] / 2.0 - 1.0));
            }
            // standard errors: mean sqrt(2 / ESS); variance (relative) sqrt((kurtosis - 1) / ESS) = sqrt(5 / ESS)
            std::cout << "  " << c.name << ": acceptance " << r.mean_acceptance() << ", tau " << r.max_tau() << ", ESS "
                      << ess << ", max |mean - 2| " << em << ", max |var / 2 - 1| " << ev << "\n";
            check(em < 4.0 * std::sqrt(2.0 / ess), c.name + ": means = 2 within 4 standard errors");
            check(ev < 4.0 * std::sqrt(5.0 / ess), c.name + ": variances = 2 within 4 standard errors");
            check(std::fabs(m[3] - 4.0) < 4.0 * std::sqrt(24.0 / ess), c.name + ": derived <ab> = 4");
            check(r.mean_acceptance() > 0.1 && r.mean_acceptance() < 0.8, c.name + ": acceptance in (0.1, 0.8)");
        }
    }

    std::cout << "Affine invariance and a badly scaled Gaussian\n";
    {
        // x: sigma (1e-3, 1, 1e3), correlations 0.95 between 0 and 1, -0.2 between 1 and 2
        const double s[3] = {1e-3, 1.0, 1e3}, r01 = 0.95, r12 = -0.2; // positive definite: 1 - r01^2 - r12^2 > 0
        auto make = [&](double scale) {
            LikelihoodFunction like = [=](const std::vector<double> & y) {
                const double a = y[0] / scale / s[0], b = y[1] / scale / s[1], c = y[2] / scale / s[2];
                // inverse of [[1, r01, 0], [r01, 1, r12], [0, r12, 1]]
                const double det = 1.0 - r01 * r01 - r12 * r12;
                const double q = ((1 - r12 * r12) * a * a + b * b + (1 - r01 * r01) * c * c - 2 * r01 * a * b -
                                  2 * r12 * b * c + 2 * r01 * r12 * a * c) /
                                 det;
                LikelihoodResult r;
                r.loglike = -0.5 * q;
                return r;
            };
            return Posterior({P("x", 0.1 * s[0] * scale, -50 * s[0] * scale, 50 * s[0] * scale, s[0] * scale),
                              P("y", 0.1 * scale, -50 * scale, 50 * scale, scale),
                              P("z", 0.1 * s[2] * scale, -50 * s[2] * scale, 50 * s[2] * scale, s[2] * scale)},
                             {},
                             {},
                             like);
        };
        EnsembleOptions o = quiet;
        o.walkers = 24;
        o.seed = 3;
        const auto a = run_ensemble(make(1.0), o);
        const auto b = run_ensemble(make(8.0), o); // a power of 2: exact rescaling in floating point
        double e = 0.0;
        bool same_shape = a.posterior.n_rows() == b.posterior.n_rows();
        for (std::size_t k = 0; same_shape && k < a.posterior.values[0].size(); k++)
            for (int i = 0; i < 3; i++)
                e = std::max(e, std::fabs(b.posterior.values[0][k][i] / (8.0 * a.posterior.values[0][k][i]) - 1.0));
        check(same_shape && e < 1e-12,
              "stretch move: rescaled posterior -> rescaled samples (" + std::to_string(e) + ")");
        const auto m = a.posterior.mean(), sd = a.posterior.stddev();
        const auto C = a.posterior.covariance({0, 1, 2});
        const double ess = a.effective_samples();
        std::cout << "  converged " << a.converged << " after " << a.steps << " steps, tau " << a.max_tau()
                  << ", burn-in " << a.burn_in << ", ESS " << ess << "\n";
        check(a.converged && double(a.steps) > 50.0 * a.max_tau(), "stopping rule: steps > 50 tau");
        check(a.burn_in == long(std::ceil(3.0 * a.max_tau())), "automatic burn-in = 3 tau");
        for (int i = 0; i < 3; i++)
            check(std::fabs(m[i]) < 4.0 * s[i] / std::sqrt(ess) &&
                      std::fabs(sd[i] / s[i] - 1.0) < 4.0 / std::sqrt(2 * ess),
                  "scale " + std::to_string(s[i]) + ": mean and sigma");
        check_close(C[0][1] / (sd[0] * sd[1]), r01, 0.02, "correlation 0.95 across 3 decades of scale");
        check_close(C[1][2] / (sd[1] * sd[2]), r12, 0.03, "correlation -0.2 across 3 decades of scale");
    }

    std::cout << "Prior bound: half-normal\n";
    {
        LikelihoodFunction like = [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = -0.5 * (x[0] * x[0] + x[1] * x[1]);
            return r;
        };
        EnsembleOptions o = quiet;
        o.moves = {{EnsembleMove::DE, 0.8}, {EnsembleMove::DESnooker, 0.2}};
        o.seed = 5;
        const auto r = run_ensemble(Posterior({P("x", 0.5, 0, 10, 0.5), P("y", 0, -10, 10, 1)}, {}, {}, like), o);
        const auto m = r.posterior.mean(), sd = r.posterior.stddev();
        double xmin = 1e300;
        for (const auto & row : r.posterior.values[0])
            xmin = std::min(xmin, row[0]);
        const double ess = r.effective_samples();
        check(xmin >= 0.0, "no samples outside the prior");
        check(std::fabs(m[0] - std::sqrt(2.0 / M_PI)) < 4.0 * 0.6 / std::sqrt(ess), "half-normal mean sqrt(2/pi)");
        check(std::fabs(sd[0] / std::sqrt(1.0 - 2.0 / M_PI) - 1.0) < 4.0 / std::sqrt(ess), "half-normal sigma");
    }

    std::cout << "Reproducibility, resume, output, errors\n";
    {
        LikelihoodFunction like = [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = -0.5 * (std::pow(x[0] - 1.0, 2) + std::pow((x[1] + x[0]) / 0.3, 2));
            r.derived = {x[0] - x[1]};
            return r;
        };
        Posterior post({P("u", 0, -10, 10, 1), P("v", 0, -10, 10, 1)}, {"w"}, {"u-v"}, like);
        EnsembleOptions o = quiet;
        o.walkers = 12;
        o.moves = {{EnsembleMove::Stretch, 0.5}, {EnsembleMove::KDE, 0.5}};
        o.check_every = 100;
        o.max_steps = 3000;
        o.tau_factor = 1e9;
        o.burn_in = 200;
        o.threads = 1;
        const auto a = run_ensemble(post, o);
        o.threads = 3;
        const auto b = run_ensemble(post, o);
        check(a.posterior.values == b.posterior.values && a.n_like == b.n_like, "identical with 1 and 3 threads");
        const std::string dir = "test_output_ensemble";
        on_root([&] { std::filesystem::create_directories(dir); });
        o.output_root = dir + "/es";
        o.max_steps = 1700; // "interrupted"
        run_ensemble(post, o);
        o.max_steps = 3000;
        o.resume = true;
        const auto c = run_ensemble(post, o);
        bool same = c.posterior.n_rows() == a.posterior.n_rows();
        double e = 0.0;
        for (std::size_t k = 0; same && k < a.posterior.values[0].size(); k++)
            for (std::size_t i = 0; i < 3; i++)
                e = std::max(e, std::fabs(c.posterior.values[0][k][i] - a.posterior.values[0][k][i]));
        check(same && e < 1e-9, "resumed run = uninterrupted run (rows before the checkpoint to 12 digits)");
        check(c.acceptance == a.acceptance && c.n_like == a.n_like, "resumed: same acceptance and evaluations");
        const auto ch = read_chains(dir + "/es");
        check(ch.n_chains() == 1 && ch.n_rows() == a.posterior.n_rows() && ch.columns.size() == 3 &&
                  ch.columns[2].derived,
              "chain written: all walkers after the burn-in");
        check_rel(ch.mean()[0], a.posterior.mean()[0], 1e-9, "same mean from the file");
        on_root([&] { std::filesystem::remove_all(dir); });
        EnsembleOptions bad = quiet;
        bad.walkers = 7;
        check(throws([&] { run_ensemble(post, bad); }), "odd number of walkers refused");
        bad.walkers = 2;
        check(throws([&] { run_ensemble(post, bad); }), "fewer than max(2 d, 4) walkers refused");
    }
    return FML::TESTS::summary("MCMC ensemble");
}
