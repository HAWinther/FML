// Tests of the microcanonical samplers (MCLMC.h: unadjusted MCLMC and Metropolis-adjusted MAMS) on targets with known
// moments.
#include <FML/tests/TestHelpers.h>
#include <FML/MCMC/MCLMC.h>
#include <numeric>

using namespace FML::MCMC;
using Vector = std::vector<double>;

static void moments(const Vector & x, double & mean, double & var) {
    mean = std::accumulate(x.begin(), x.end(), 0.) / double(x.size());
    var = 0;
    for (double v : x)
        var += (v - mean) * (v - mean);
    var /= double(x.size() - 1);
}

// Sampled mean and variance against the truth, tolerances from the effective sample size (plus bias_tol for the
// variance, for the unadjusted sampler)
static void check_moments(const std::string & what, const Vector & x, double mean_true, double var_true,
                          double bias_tol = .02) {
    double mean, var;
    moments(x, mean, var);
    const double ess = double(x.size()) / integrated_autocorrelation_time(x);
    FML::TESTS::check_close((mean - mean_true) / std::sqrt(var_true / ess), 0, 5, what + " mean (5 sigma)");
    FML::TESTS::check_rel(var, var_true, 5 * std::sqrt(2 / ess) + bias_tol, what + " variance");
}

static Vector column(const MCLMCResult & r, std::size_t j) {
    Vector c;
    for (const auto & row : r.recorded)
        c.push_back(row.at(j));
    return c;
}

// Diagonal Gaussian: a custom block of nc coordinates (variances 1e-2 .. 1e2) and np parameters (1e-3 .. 1e1)
struct Gaussian {
    int nc = 50, np = 10;
    Vector var, mu;
    Gaussian() {
        for (int i = 0; i < nc; ++i)
            var.push_back(std::pow(10., -2 + 4. * i / (nc - 1)));
        for (int i = 0; i < np; ++i)
            var.push_back(std::pow(10., -3 + 4. * i / (np - 1)));
        for (int i = 0; i < nc + np; ++i)
            mu.push_back(.1 * i - 2);
    }
    double operator()(const Vector & x, Vector & g) const {
        double u = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            g[i] = (x[i] - mu[i]) / var[i];
            u += .5 * (x[i] - mu[i]) * g[i];
        }
        return u;
    }
    // Exact preconditioner: x = T z with T = diag(sigma)
    MCLMCPreconditioner preconditioner() const {
        MCLMCPreconditioner p;
        p.n_custom = nc;
        p.apply_inverse_sqrt = [this](Vector & b) {
            for (int i = 0; i < nc; ++i)
                b[i] *= std::sqrt(var[i]);
        };
        p.apply_sqrt = [this](Vector & b) {
            for (int i = 0; i < nc; ++i)
                b[i] /= std::sqrt(var[i]);
        };
        for (int i = nc; i < nc + np; ++i)
            p.diagonal.push_back(1 / var[i]);
        return p;
    }
};
static const std::vector<int> probe = {0, 25, 49, 50, 55, 59};
static Vector probe_recorder(const Vector & x) {
    Vector r;
    for (int i : probe)
        r.push_back(x[i]);
    return r;
}

// 1. MAMS with an operator preconditioner on the custom block and a diagonal one on the parameters
static void test_mams_preconditioned() {
    std::cout << "MAMS, diagonal Gaussian d = 60, preconditioned (operator block + diagonal parameters)\n";
    Gaussian G;
    MCLMCOptions opt;
    opt.adjustment = MCLMCAdjustment::Metropolis;
    opt.warmup = 400;
    opt.samples = 3000;
    opt.step_size = .5;
    opt.seed = 11;
    const auto r = run_mclmc(G, Vector(60, 0.), G.preconditioner(), opt, probe_recorder);
    FML::TESTS::check_close((r.acceptance > .8 && r.acceptance < .97) ? 0. : 1., 0, 0,
                            "acceptance near the 0.9 target (" + std::to_string(r.acceptance) + ")");
    FML::TESTS::check_rel(r.L, std::sqrt(60.), .3, "adapted L ~ sqrt(sum Var z) = sqrt(d)");
    for (std::size_t j = 0; j < probe.size(); ++j)
        check_moments("x" + std::to_string(probe[j]), column(r, j), G.mu[probe[j]], G.var[probe[j]]);
    FML::TESTS::check_close(double(r.divergences), 0, 0, "no divergences");
}

// 2. Unadjusted MCLMC, same target, small EEVPD: unbiased to within a few percent
static void test_mclmc_preconditioned() {
    std::cout << "MCLMC (unadjusted), diagonal Gaussian d = 60, preconditioned, EEVPD 1e-4\n";
    Gaussian G;
    MCLMCOptions opt;
    opt.warmup = 1000;
    opt.samples = 40000;
    opt.thin = 4;
    opt.step_size = .5;
    opt.target_eevpd = 1e-4;
    opt.seed = 12;
    const auto r = run_mclmc(G, Vector(60, 0.), G.preconditioner(), opt, probe_recorder);
    FML::TESTS::check_rel(r.eevpd, opt.target_eevpd, .6, "sampling EEVPD near target (" + std::to_string(r.eevpd) + ")");
    for (std::size_t j = 0; j < probe.size(); ++j)
        check_moments("x" + std::to_string(probe[j]), column(r, j), G.mu[probe[j]], G.var[probe[j]], .05);
}

// 3. No preconditioning (variances 1e-2 .. 1e2 for the custom block only): step and L adaptation do the work
static void test_mams_plain() {
    std::cout << "MAMS, diagonal Gaussian d = 50, variances 1e-2 .. 1e2, no preconditioner\n";
    Gaussian G;
    G.np = 0;
    G.var.resize(50);
    G.mu.resize(50);
    MCLMCOptions opt;
    opt.adjustment = MCLMCAdjustment::Metropolis;
    opt.warmup = 500;
    opt.samples = 4000;
    opt.step_size = .1;
    opt.seed = 13;
    const auto r = run_mclmc(G, Vector(50, 0.), {}, opt, [](const Vector & x) { return Vector{x[0], x[25], x[49]}; });
    const int idx[3] = {0, 25, 49};
    for (int j = 0; j < 3; ++j)
        check_moments("x" + std::to_string(idx[j]), column(r, j), G.mu[idx[j]], G.var[idx[j]]);
}

// 4. A bounded parameter: x0 >= 0 with a unit Gaussian (half-normal), plus a free one
static void test_bounds() {
    std::cout << "MAMS, half-normal parameter (reflection at 0)\n";
    auto U = [](const Vector & x, Vector & g) {
        g = {x[0], x[1]};
        return .5 * (x[0] * x[0] + x[1] * x[1]);
    };
    MCLMCOptions opt;
    opt.adjustment = MCLMCAdjustment::Metropolis;
    opt.warmup = 300;
    opt.samples = 6000;
    opt.lower = {0, -HUGE_VAL};
    opt.upper = {HUGE_VAL, HUGE_VAL};
    opt.seed = 14;
    const auto r = run_mclmc(U, {.5, 0.}, {}, opt);
    const auto x0 = column(r, 0);
    FML::TESTS::check_close(*std::min_element(x0.begin(), x0.end()) >= 0 ? 0. : 1., 0, 0, "all samples inside");
    check_moments("half-normal", x0, std::sqrt(2 / M_PI), 1 - 2 / M_PI);
    check_moments("free", column(r, 1), 0, 1);
}

// 5. Reproducibility and argument checks
static void test_misc() {
    std::cout << "Reproducibility and invalid arguments\n";
    Gaussian G;
    MCLMCOptions opt;
    opt.warmup = 50;
    opt.samples = 50;
    opt.seed = 5;
    const auto a = run_mclmc(G, Vector(60, 0.), G.preconditioner(), opt);
    const auto b = run_mclmc(G, Vector(60, 0.), G.preconditioner(), opt);
    FML::TESTS::check_close(a.recorded == b.recorded ? 0. : 1., 0, 0, "same seed, same chain");
    FML::TESTS::check_close(double(a.gradient_evaluations), 2. * 100 + 1, 0, "two gradients per MCLMC step");
    auto bad = opt;
    bad.thin = 0;
    FML::TESTS::check_local(FML::TESTS::throws([&] { run_mclmc(G, Vector(60, 0.), G.preconditioner(), bad); }), "thin = 0 throws");
    auto p = G.preconditioner();
    p.apply_sqrt = nullptr;
    FML::TESTS::check_local(FML::TESTS::throws([&] { run_mclmc(G, Vector(60, 0.), p, opt); }), "one-sided preconditioner throws");
    auto ob = opt;
    ob.lower = Vector(10, 0.);
    FML::TESTS::check_local(FML::TESTS::throws([&] { run_mclmc(G, Vector(60, -1.), G.preconditioner(), ob); }), "start outside bounds throws");
}

int main() {
    test_mams_preconditioned();
    test_mclmc_preconditioned();
    test_mams_plain();
    test_bounds();
    test_misc();
    return FML::TESTS::summary("MCMC mclmc");
}
