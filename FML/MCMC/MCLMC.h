#ifndef FML_MCMC_MCLMC_HEADER
#define FML_MCMC_MCLMC_HEADER
// Microcanonical Langevin Monte Carlo for gradient-based posteriors of any dimension: the unadjusted sampler MCLMC
// (Robnik, De Luca, Silverstein & Seljak 2023, JMLR 24, 311; Robnik & Seljak 2024, PMLR 253, 111) and its
// Metropolis-adjusted variant MAMS (Robnik, Cohn-Gordon & Seljak 2025, NeurIPS, arXiv:2503.01707). Header only,
// C++17, no FML dependencies (shares the execution hooks and the dual averaging of HMC.h).
//
// Both move a position z with a velocity u of unit length under the isokinetic dynamics dz/dt = u,
// du/dt = -(I - u u^T) grad U / (d - 1), integrated with the minimal-norm (McLachlan) scheme
//   V(lambda e) T(e/2) V((1 - 2 lambda) e) T(e/2) V(lambda e),  lambda = 0.1931833275037836,
// with the closed-form velocity update. Two gradient evaluations per step. The energy error of a step is
// dE = dU + dK with the kinetic change dK of the velocity updates (it contains the phase-space volume change).
//   Unadjusted (MCLMC): after every step the velocity is partially refreshed, u <- (u + nu xi)/|.| with
//     nu = sqrt((exp(2 e / L) - 1) / d). No accept/reject: the stationary distribution is biased by an amount
//     controlled by the step size. The step size is adapted during warmup towards <dE^2>/d = target_eevpd.
//     CAUTION: the per-dimension average can hide a large error in a few slow directions (in a 262k-dimensional
//     field-level problem, EEVPD 1e-5 still biased the amplitude parameter by ~30%). Check against an adjusted run or
//     a run with a much smaller step before trusting the result.
//   Adjusted (MAMS): every trajectory starts with a full velocity refresh, runs n ~ L / e steps (jittered uniformly in
//     [n/2, 3n/2]) without refresh and is accepted with min(1, exp(-dE)): exact. The step size is adapted by dual
//     averaging (Hoffman & Gelman 2014) towards target_acceptance (0.9 is recommended for MAMS).
// The trajectory / momentum-decoherence length L defaults to sqrt(d) and is, with adapt_L, set at the end of warmup to
// sqrt(sum_i Var z_i) estimated over the second half of warmup (Robnik et al. 2023, stage 2).
//
// Preconditioning is a fixed linear change of variables x = T z: on the custom block (the first n_custom coordinates,
// e.g. a field) T = M^{-1/2} given as an operator (must be symmetric, e.g. Fourier-diagonal; apply_sqrt = M^{1/2} is
// needed once to map the initial point), on the parameter block T = diag(m)^{-1/2}. The sampler works in z; the
// potential, the recorder, bounds and the returned state are in x. Bounds of the parameter block are handled by
// reflection (exact for MAMS). Distributed custom blocks use the HMCExecution hooks (sum_custom, draw_custom,
// all_valid) exactly as run_hmc: parameters replicated, all ranks same options; draw_custom is then required (the
// internal generator drives shared decisions and must stay identical on all ranks). No checkpoint/restart yet.
#include "HMC.h"

namespace FML::MCMC {

    struct MCLMCPreconditioner {
        using Vector = std::vector<double>;
        std::size_t n_custom = 0;
        std::function<void(Vector &)> apply_inverse_sqrt; // in place on the custom block: z -> M^{-1/2} z (symmetric)
        std::function<void(Vector &)> apply_sqrt;         // in place on the custom block: x -> M^{1/2} x (start only)
        Vector diagonal; // mass of the parameter block (empty: 1): x_i = z_i / sqrt(m_i)
    };

    enum class MCLMCAdjustment { Unadjusted, Metropolis };

    struct MCLMCOptions {
        MCLMCAdjustment adjustment = MCLMCAdjustment::Unadjusted; // Unadjusted = MCLMC, Metropolis = MAMS
        int warmup = 500;  // steps (MCLMC) or trajectories (MAMS)
        int samples = 1000; // steps (MCLMC) or trajectories (MAMS) after warmup
        int thin = 1;       // MCLMC: record every thin-th step (MAMS records every trajectory)
        double step_size = 1; // initial; adapted during warmup unless adapt_step_size = false
        bool adapt_step_size = true;
        double target_eevpd = 1e-6;     // MCLMC: target energy-error variance per dimension
        double target_acceptance = 0.9; // MAMS
        double L = 0;                   // trajectory / decoherence length (0: sqrt(d))
        bool adapt_L = true;            // set L = sqrt(sum Var z) at the end of warmup (needs warmup >= 20)
        bool jitter = true;             // MAMS: number of steps uniform in [n/2, 3n/2] (n = L / step) instead of n
        std::vector<double> lower, upper; // bounds of the parameter block in x (empty: unbounded; +-inf allowed)
        double divergence_threshold = 1000; // dE above this counts as a divergence (sampling phase)
        std::uint64_t seed = 1;
        int verbose_every = 0; // print progress every this many steps/trajectories (0: silent)
    };

    struct MCLMCResult {
        std::vector<std::vector<double>> recorded; // one row per recorded sample (default: the parameter block, in x)
        std::vector<double> potential;             // U per recorded sample
        double step_size = 0, L = 0;               // after adaptation
        double eevpd = 0;      // mean dE^2 / d over the sampling phase (both variants)
        double acceptance = 0; // MAMS: mean acceptance probability in the sampling phase
        long divergences = 0;  // sampling phase (MCLMC: non-finite steps, which are undone)
        long gradient_evaluations = 0;
        std::vector<double> last; // final state (x)
    };

    inline MCLMCResult run_mclmc(const HMCPotential & potential,
                                 const std::vector<double> & initial,
                                 MCLMCPreconditioner pre,
                                 const MCLMCOptions & opt,
                                 const HMCRecorder & record = nullptr,
                                 const HMCExecution & execution = {}) {
        using Vector = std::vector<double>;
        const std::size_t n = initial.size(), nc = pre.n_custom, np = n - std::min(n, nc);
        const bool adjusted = opt.adjustment == MCLMCAdjustment::Metropolis;
        if (nc > n)
            throw std::invalid_argument("[run_mclmc] n_custom exceeds the dimension");
        if (nc > 0 && (!pre.apply_inverse_sqrt) != (!pre.apply_sqrt))
            throw std::invalid_argument("[run_mclmc] Give both apply_inverse_sqrt and apply_sqrt (or neither)");
        if (pre.diagonal.empty())
            pre.diagonal.assign(np, 1.);
        if (pre.diagonal.size() != np)
            throw std::invalid_argument("[run_mclmc] diagonal must have one entry per parameter");
        for (double m : pre.diagonal)
            if (!(m > 0) || !std::isfinite(m))
                throw std::invalid_argument("[run_mclmc] Diagonal masses must be positive");
        if (opt.warmup < 0 || opt.samples < 0 || opt.warmup > INT_MAX - opt.samples || opt.thin < 1 ||
            !(opt.step_size > 0) || !std::isfinite(opt.step_size) || !(opt.target_eevpd > 0) ||
            !(opt.target_acceptance > 0 && opt.target_acceptance < 1) || !(opt.L >= 0) || !std::isfinite(opt.L) ||
            !(opt.divergence_threshold >= 0))
            throw std::invalid_argument("[run_mclmc] Invalid options");
        Vector sd(np), lower(np), upper(np); // bounds in z
        for (std::size_t i = 0; i < np; ++i) {
            sd[i] = std::sqrt(pre.diagonal[i]);
            lower[i] = opt.lower.empty() ? -std::numeric_limits<double>::infinity() : opt.lower.at(i) * sd[i];
            upper[i] = opt.upper.empty() ? std::numeric_limits<double>::infinity() : opt.upper.at(i) * sd[i];
            if (!(lower[i] < upper[i]))
                throw std::invalid_argument("[run_mclmc] Invalid bounds");
        }
        if ((!opt.lower.empty() && opt.lower.size() != np) || (!opt.upper.empty() && opt.upper.size() != np))
            throw std::invalid_argument("[run_mclmc] Bounds must have one entry per parameter");
        const auto sum_custom = [&](double v) { return execution.sum_custom ? execution.sum_custom(v) : v; };
        const auto all_valid = [&](bool v) { return execution.all_valid ? execution.all_valid(v) : v; };
        const double d = sum_custom(double(nc)) + double(np);
        if (!(d >= 2))
            throw std::invalid_argument("[run_mclmc] Needs at least two dimensions");

        // x <-> z
        Vector block(nc);
        const auto to_x = [&](const Vector & z, Vector & x) {
            x.resize(n);
            if (nc) {
                std::copy(z.begin(), z.begin() + nc, block.begin());
                if (pre.apply_inverse_sqrt)
                    pre.apply_inverse_sqrt(block);
                std::copy(block.begin(), block.end(), x.begin());
            }
            for (std::size_t i = 0; i < np; ++i)
                x[nc + i] = z[nc + i] / sd[i];
        };
        Vector z(n), x_buf, gx(n);
        {
            bool ok = detail::finite_vector(initial);
            for (std::size_t i = 0; i < np; ++i)
                ok &= initial[nc + i] * sd[i] >= lower[i] && initial[nc + i] * sd[i] <= upper[i];
            if (!all_valid(ok))
                throw std::invalid_argument("[run_mclmc] Invalid/nonfinite initial point");
            if (nc) {
                std::copy(initial.begin(), initial.begin() + nc, block.begin());
                if (pre.apply_sqrt)
                    pre.apply_sqrt(block);
                std::copy(block.begin(), block.end(), z.begin());
            }
            for (std::size_t i = 0; i < np; ++i)
                z[nc + i] = initial[nc + i] * sd[i];
        }
        MCLMCResult result;
        // U(z) and its z-gradient T grad_x U
        const auto evaluate = [&](const Vector & zz, Vector & gz) {
            to_x(zz, x_buf);
            gx.assign(n, 0.);
            const double U = potential(x_buf, gx);
            ++result.gradient_evaluations;
            gz.resize(n);
            if (nc) {
                std::copy(gx.begin(), gx.begin() + nc, block.begin());
                if (pre.apply_inverse_sqrt)
                    pre.apply_inverse_sqrt(block);
                std::copy(block.begin(), block.end(), gz.begin());
            }
            for (std::size_t i = 0; i < np; ++i)
                gz[nc + i] = gx[nc + i] / sd[i];
            return U;
        };
        const auto dot = [&](const Vector & a, const Vector & b) {
            double c = 0;
            for (std::size_t i = 0; i < nc; ++i)
                c += a[i] * b[i];
            c = sum_custom(c);
            for (std::size_t i = nc; i < n; ++i)
                c += a[i] * b[i];
            return c;
        };

        std::mt19937_64 rng(opt.seed); // replicated: drives all shared decisions
        std::normal_distribution<double> gauss;
        std::uniform_real_distribution<double> uniform;
        Vector u(n), noise(n);
        const auto draw_noise = [&](std::uint64_t counter) {
            if (execution.draw_custom) {
                execution.draw_custom(block, opt.seed, counter);
                std::copy(block.begin(), block.end(), noise.begin());
            } else
                for (std::size_t i = 0; i < nc; ++i)
                    noise[i] = gauss(rng);
            for (std::size_t i = 0; i < np; ++i)
                noise[nc + i] = gauss(rng);
        };
        const auto normalize = [&](Vector & v) {
            const double norm = std::sqrt(dot(v, v));
            for (auto & e : v)
                e /= norm;
        };

        Vector g(n);
        double U = evaluate(z, g);
        if (!all_valid(std::isfinite(U) && detail::finite_vector(g)))
            throw std::invalid_argument("[run_mclmc] Nonfinite initial potential/gradient");
        const std::uint64_t counter_base = std::uint64_t(1) << 62; // draw_custom counters: initial velocity
        draw_noise(counter_base);
        u = noise;
        normalize(u);

        // Isokinetic velocity update by the force over time t; returns the kinetic-energy change
        const auto vstep = [&](double t, const Vector & grad) {
            const double gn = std::sqrt(dot(grad, grad));
            if (!(gn > 0))
                return 0.;
            const double ue = -dot(u, grad) / gn;
            const double delta = t * gn / (d - 1), zeta = std::exp(-delta);
            const double ce = (1 - zeta) * (1 + zeta + ue * (1 - zeta)), cu = 2 * zeta;
            for (std::size_t i = 0; i < n; ++i)
                u[i] = cu * u[i] - ce * grad[i] / gn;
            normalize(u);
            return (delta - std::log(2.) + std::log(1 + ue + (1 - ue) * zeta * zeta)) * (d - 1);
        };
        // Position update with reflection of bounded parameters (velocity component flipped)
        const auto tstep = [&](double t) {
            for (std::size_t i = 0; i < n; ++i)
                z[i] += t * u[i];
            bool inside = true;
            for (std::size_t i = 0; i < np; ++i) {
                double & y = z[nc + i];
                for (int r = 0; r < 100 && (y < lower[i] || y > upper[i]); ++r) {
                    y = y < lower[i] ? 2 * lower[i] - y : 2 * upper[i] - y;
                    u[nc + i] = -u[nc + i];
                }
                inside &= y >= lower[i] && y <= upper[i];
            }
            return inside;
        };
        constexpr double lam = 0.1931833275037836;
        // One McLachlan step; returns dE (infinite if the potential became non-finite)
        const auto step = [&](double e) {
            const double U0 = U;
            double dK = vstep(lam * e, g);
            if (!tstep(e / 2))
                return std::numeric_limits<double>::infinity();
            U = evaluate(z, g);
            if (!std::isfinite(U))
                return std::numeric_limits<double>::infinity();
            dK += vstep((1 - 2 * lam) * e, g);
            if (!tstep(e / 2))
                return std::numeric_limits<double>::infinity();
            U = evaluate(z, g);
            if (!std::isfinite(U))
                return std::numeric_limits<double>::infinity();
            dK += vstep(lam * e, g);
            return U - U0 + dK;
        };

        double eps = opt.step_size, L = opt.L > 0 ? opt.L : std::sqrt(d);
        detail::DualAveraging da;
        da.restart(eps);
        double logeps_sum = 0, xi_scaled_sum = 0; // second half of warmup: sum log(step), sum xi / step^6
        long logeps_n = 0;
        // Variance of z over the second half of warmup (adapt_L)
        Vector mean, m2;
        long count = 0;
        const bool estimate_L = opt.adapt_L && opt.warmup >= 20;
        if (estimate_L) {
            mean.assign(n, 0.);
            m2.assign(n, 0.);
        }
        const auto accumulate = [&] {
            ++count;
            for (std::size_t i = 0; i < n; ++i) {
                const double dz = z[i] - mean[i];
                mean[i] += dz / double(count);
                m2[i] += dz * (z[i] - mean[i]);
            }
        };
        const auto finish_warmup = [&] {
            if (opt.adapt_step_size)
                eps = adjusted ? da.final_step() : (logeps_n ? std::exp(logeps_sum / double(logeps_n)) : eps);
            // The log-space adaptation targets a typical xi; the heavy tail makes the mean larger. Rescale so that the
            // mean xi over the second half of warmup (xi ~ step^6) matches the target.
            if (!adjusted && opt.adapt_step_size && logeps_n > 0 && xi_scaled_sum > 0) {
                const double mean_xi = xi_scaled_sum / double(logeps_n) * std::pow(eps, 6);
                const double f = std::pow(opt.target_eevpd / mean_xi, 1. / 6);
                if (std::isfinite(f))
                    eps *= std::clamp(f, .25, 4.);
            }
            if (estimate_L && count > 1) {
                double v = 0;
                for (std::size_t i = 0; i < nc; ++i)
                    v += m2[i] / double(count - 1);
                v = sum_custom(v);
                for (std::size_t i = nc; i < n; ++i)
                    v += m2[i] / double(count - 1);
                if (v > 0 && std::isfinite(v))
                    L = std::sqrt(v);
            }
        };
        const auto record_state = [&] {
            to_x(z, x_buf);
            result.recorded.push_back(record ? record(x_buf) : Vector(x_buf.begin() + nc, x_buf.end()));
            result.potential.push_back(U);
        };

        const int total = opt.warmup + opt.samples;
        double e2_sum = 0, acc_sum = 0;
        long e2_n = 0;
        Vector z0, g0, u0;
        for (int it = 0; it < total; ++it) {
            const bool warm = it < opt.warmup;
            if (it == opt.warmup)
                finish_warmup();
            z0 = z, g0 = g;
            const double U0 = U;
            double accept_prob = 1, dE = 0;
            if (adjusted) {
                draw_noise(std::uint64_t(it));
                u = noise;
                normalize(u);
                const int nmean = std::max(1, int(std::lround(L / eps)));
                const int nsteps = opt.jitter ? std::max(1, nmean / 2 + int(uniform(rng) * double(nmean + 1))) : nmean;
                for (int k = 0; k < nsteps && std::isfinite(dE); ++k)
                    dE += step(eps);
                accept_prob = std::isfinite(dE) ? std::min(1., std::exp(-dE)) : 0.;
                if (!(uniform(rng) < accept_prob)) {
                    z.swap(z0);
                    g.swap(g0);
                    U = U0;
                }
                if (warm && opt.adapt_step_size)
                    eps = da.update(accept_prob, opt.target_acceptance);
            } else {
                u0 = u;
                dE = step(eps);
                const double xi = dE * dE / d;
                if (!std::isfinite(dE) || (warm && xi > 1e4 * opt.target_eevpd)) {
                    z.swap(z0);
                    g.swap(g0);
                    U = U0;
                    u = u0;
                    if (warm)
                        eps *= 0.5;
                    else
                        ++result.divergences;
                } else if (warm && opt.adapt_step_size) {
                    // Damped stochastic approximation on log(step) towards xi = target (xi ~ step^6 for McLachlan)
                    const double r = std::clamp(xi / opt.target_eevpd, 1e-4, 1e4);
                    if (it >= opt.warmup / 2)
                        xi_scaled_sum += xi / std::pow(eps, 6); // with the step that produced xi
                    eps *= std::exp(-0.1 * std::log(r) / 6);
                    if (it >= opt.warmup / 2) {
                        logeps_sum += std::log(eps);
                        ++logeps_n;
                    }
                }
                // Partial velocity refresh
                const double nu = std::sqrt((std::exp(2 * eps / L) - 1) / d);
                draw_noise(std::uint64_t(it));
                for (std::size_t i = 0; i < n; ++i)
                    u[i] += nu * noise[i];
                normalize(u);
            }
            if (warm) {
                if (estimate_L && it >= opt.warmup / 2)
                    accumulate();
            } else {
                if (std::isfinite(dE)) {
                    e2_sum += dE * dE / d;
                    ++e2_n;
                }
                if (adjusted && !(dE <= opt.divergence_threshold))
                    ++result.divergences;
                acc_sum += accept_prob;
                if (adjusted || (it - opt.warmup) % opt.thin == opt.thin - 1)
                    record_state();
            }
            if (opt.verbose_every > 0 && it % opt.verbose_every == 0) {
                std::cout << "[run_mclmc] " << (warm ? "warmup " : "sample ") << it << " U " << U << " step " << eps
                          << " L " << L << " dE " << dE;
                if (adjusted)
                    std::cout << " accept " << accept_prob;
                std::cout << "\n";
            }
        }
        if (total == opt.warmup)
            finish_warmup();
        result.step_size = eps;
        result.L = L;
        result.eevpd = e2_n ? e2_sum / double(e2_n) : 0;
        result.acceptance = adjusted && opt.samples ? acc_sum / opt.samples : 0;
        to_x(z, x_buf);
        result.last = x_buf;
        return result;
    }
} // namespace FML::MCMC
#endif
