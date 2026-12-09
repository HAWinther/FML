//==========================================================
// Tests of the multigrid solver (MultigridSolver/MultiGridSolver.h), run on 1, 2 and 4 tasks:
//   - the finite difference helpers get_Gradient / get_Gradient2 (orders 1-4) against analytic derivatives
//   - Poisson's equation with a white-noise source: the residual is reduced by > 5 per V-cycle (2+2 sweeps)
//   - a DGP-type equation (mixed second derivatives, i.e. the 3^3 cells around a cell, and an operator that
//     only determines the field up to a constant): converges with the cube ordering of the sweeps and the
//     mean of the residual subtracted
//   - FofrSolverCosmology (with FFTW): the cubic of the sqrt method, the sqrt and log methods give the same fifth
//     force, and the sqrt method converges for |f_R0| = 1e-6 at a = 0.5 (where the log method gives NaN) and for n = 2
//   - SymmetronSolverCosmology: zero field before symmetry breaking, linear theory for a small cosine density
//     perturbation (with the discrete Laplacian), screening in a halo; the generalised (N, M) = (2, 4), (2, 6),
//     (4, 6): a uniform density gives the minimum of the effective potential, linear theory
//   - DilatonSolverCosmology: a uniform density (the minimum of the effective potential, r = 1 and r = 3/2), linear
//     theory for a small cosine perturbation, the exact discrete solution for a strongly nonlinear sine profile
//     (the test of Brax et al. 2012, arXiv:1206.3568, eq. 86-87), screening in a halo and the warm start
//   - DGPSolverCosmology: converges with a clustered field
// Run with: make run (in this folder) or make test (from the top folder)
//==========================================================
#include <FML/Global/Global.h>
#include <FML/MultigridSolver/MultiGridSolver.h>
#include <FML/Units/Units.h>
#ifdef USE_FFTW
#include <FML/AdaptiveMPIGrid/AdaptiveMPIGrid.h>
#include <FML/MultigridSolver/AMRDGPSolver.h>
#include <FML/MultigridSolver/DGPSolver.h>
#include <FML/MultigridSolver/DilatonSolver.h>
#include <FML/MultigridSolver/FofrSolver.h>
#include <FML/MultigridSolver/SymmetronSolver.h>
#endif

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <FML/tests/TestHelpers.h>

using FML::TESTS::check_local;
using FML::TESTS::num;

using namespace FML::SOLVERS::MULTIGRIDSOLVER;
constexpr int NDIM = 3;
using Solver = MultiGridSolver<NDIM, double>;


// Deterministic noise in [-1,1] from the global coordinate (the same for any number of tasks)
double noise(const std::array<int, NDIM> & c) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < NDIM; i++) {
        h ^= uint64_t(c[i] + 1000003 * i);
        h *= 1099511628211ull;
        h ^= h >> 29;
    }
    h *= 0x9E3779B97F4A7C15ull;
    return double(h >> 11) / double(1ull << 52) - 1.0;
}

// A zero-mean field: a smooth peak plus noise, restricted to all levels
void make_source(MPIMultiGrid<NDIM, double> & rho, int N, double amp) {
    auto & g = rho.get_grid(0);
    double sum = 0.0;
    for (IndexInt i = 0; i < g.get_NtotLocal(); i++) {
        auto c = g.globalcoord_from_index(i);
        double r2 = 0;
        for (int k = 0; k < NDIM; k++) {
            const double dx = (c[k] + 0.5) / N - 0.4;
            r2 += dx * dx;
        }
        g[i] = 10.0 * std::exp(-r2 / 0.01) + 0.5 * noise(c);
        sum += g[i];
    }
    FML::SumOverTasks(&sum);
    const double mean = sum / std::pow(double(N), NDIM);
    for (IndexInt i = 0; i < g.get_NtotLocal(); i++)
        g[i] = amp * (g[i] - mean);
    rho.restrict_down_all();
}

// Termination tests use an intentionally unsolved constant operator and no sweeps,
// making residuals/counts exact and independent of decomposition.
void test_termination_status() {
    Solver s(16, 1, false, true, 1, 1);
    s.set_initial_guess(0.0);
    s.set_ngs_sweeps(0, 0, 0);
    check_local(s.get_solve_result().status == SolveStatus::NotStarted && !s.is_converged() &&
                    std::isnan(s.get_residual()),
                "status before the first solve is NotStarted");
    MultiGridFunction<NDIM, double> constant = [](Solver *, int, IndexInt) {
        return std::pair<double, double>{1., 1.};
    };
    int calls = 0;
    MultiGridConvCrit never = [&](double, double, int) {
        ++calls;
        return false;
    };
    s.set_maxsteps(2);
    auto result = s.solve(constant, never);
    check_local(result.status == SolveStatus::MaxIterations && !s.is_converged() && result.iterations == 2 &&
                    result.residual == 1. && result.initial_residual == 1. && calls == 3,
                "exhaustion returns MaxIterations, exact V-cycle count and residuals");
    s.is_converged();
    s.get_solve_result();
    check_local(calls == 3, "status queries do not invoke the convergence callback");
    MultiGridConvCrit at_limit = [](double, double, int step) { return step >= 1; };
    s.set_maxsteps(1);
    result = s.solve(constant, at_limit);
    check_local(result.converged() && s.is_converged() && result.iterations == 1,
                "convergence at the iteration limit takes precedence and resets the previous failure");
    s.set_maxsteps(0);
    result = s.solve(constant, never);
    check_local(result.status == SolveStatus::MaxIterations && result.iterations == 0,
                "zero V-cycle budget stops after the initial fine-grid sweeps");
    MultiGridFunction<NDIM, double> zero = [](Solver *, int, IndexInt) { return std::pair<double, double>{0., 1.}; };
    result = s.solve(zero, s.ConvergenceCriterionResidual);
    check_local(result.converged() && result.iterations == 0 && result.residual == 0.,
                "initial convergence is reported before a zero iteration limit");
    result = s.solve(zero, s.ConvergenceCriterionError);
    check_local(result.converged() && result.iterations == 0,
                "relative criterion accepts an exactly zero initial residual");
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        MultiGridFunction<NDIM, double> broken = [=](Solver *, int, IndexInt) {
            return std::pair<double, double>{FML::ThisTask == 0 ? invalid : 1., 1.};
        };
        calls = 0;
        MultiGridConvCrit permissive = [&](double, double, int) {
            ++calls;
            return true;
        };
        s.set_maxsteps(4);
        result = s.solve(broken, permissive);
        check_local(result.status == SolveStatus::NonFinite && !s.is_converged() && result.iterations == 0 &&
                        !std::isfinite(result.residual) && calls == 0,
                    "one-rank nonfinite initial residual stops collectively before the callback");
    }
    MultiGridFunction<NDIM, double> late_failure = [](Solver * sol, int, IndexInt) {
        return std::pair<double, double>{
            FML::ThisTask == 0 && sol->get_number_of_vcycles() > 0 ? std::numeric_limits<double>::infinity() : 1.,
            1.};
    };
    s.set_maxsteps(1);
    result = s.solve(late_failure, at_limit);
    check_local(result.status == SolveStatus::NonFinite && result.iterations == 1 && result.initial_residual == 1.,
                "nonfinite failure during a V-cycle takes precedence over callback and iteration limit");
    s.set_maxsteps(2);
    MultiGridConvCrit rank_dependent = [](double, double, int) { return FML::ThisTask != 0; };
    result = s.solve(constant, rank_dependent);
    check_local(result.status == SolveStatus::MaxIterations && result.iterations == 2,
                "rank-dependent criteria stop only when every rank agrees");
    s.set_maxsteps(FML::ThisTask == 0 ? 1 : 3);
    result = s.solve(constant, rank_dependent);
    check_local(result.status == SolveStatus::MaxIterations && result.iterations == 1,
                "different rank budgets collectively honor the smallest V-cycle limit");
    Solver coarse(16, 2, false, true, 1, 1);
    coarse.set_initial_guess(0.0);
    coarse.set_ngs_sweeps(0, 0, 0);
    coarse.set_maxsteps(1);
    MultiGridFunction<NDIM, double> coarse_failure = [](Solver *, int level, IndexInt) {
        return std::pair<double, double>{FML::ThisTask == 0 && level > 0 ? std::numeric_limits<double>::quiet_NaN() :
                                                                           1.,
                                         1.};
    };
    result = coarse.solve(coarse_failure, never);
    check_local(result.status == SolveStatus::NonFinite && result.iterations == 1 && result.residual == 1.,
                "coarse-grid nonfinite residual remains a failure even if final fine-grid residual is finite");
}

//==========================================================================================
// The cell gradient across coarse/fine faces (AMRMultiGridSolver: gradient field, get_gradient,
// get_solution_gradient): from the ghost value of the Laplacian, so second order away from the interface and
// converging at it (with the coarse value alone the normal component had an O(1) error, ~0.13 of the gradient)
//==========================================================================================
void test_amr_coarse_fine_gradient() {
    using AGrid = FML::GRID::AdaptiveMPIGrid<NDIM, double>;
    using AMRSolver = FML::SOLVERS::AMRMULTIGRIDSOLVER::AMRMultiGridSolver<NDIM>;
    using AIndex = FML::GRID::IndexInt;
    const double K = 2.0 * M_PI, P[3]{0.3, 1.1, 0.7};
    auto f_of = [&](const auto & x) {
        double v = 1.0;
        for (int d = 0; d < NDIM; d++)
            v *= std::sin(K * x[d] + P[d % 3]);
        return v;
    };
    auto g_of = [&](const auto & x, int dim) {
        double v = 1.0;
        for (int d = 0; d < NDIM; d++)
            v *= d == dim ? K * std::cos(K * x[d] + P[d % 3]) : std::sin(K * x[d] + P[d % 3]);
        return v;
    };
    double err_cf[2]{}, err_in[2]{};
    for (int lmin : {4, 5}) {
        AGrid grid(lmin, lmin + 1, true);
        for (AIndex i = 0; i < grid.get_n_local(); i++) {
            const auto x = grid.get_cell_center(grid.get_cell(i));
            double r2 = 0.0;
            for (int d = 0; d < NDIM; d++)
                r2 += (x[d] - 0.4) * (x[d] - 0.4);
            grid.set_flag(i, r2 < 0.2 * 0.2 ? AGrid::REFINE : AGrid::KEEP);
        }
        grid.adapt();
        grid.load_balance();
        std::vector<double> f(grid.get_n_local());
        for (AIndex i = 0; i < grid.get_n_local(); i++)
            f[i] = f_of(grid.get_cell_center(grid.get_cell(i)));
        AMRSolver sol(grid, -1, false);
        sol.set_gradient_field(true);
        sol.set_initial_guess(f);
        sol.set_convergence_criterion_residual(true);
        sol.set_epsilon(1.0);
        sol.solve([](const AMRSolver &, int, AIndex) { return std::pair<double, double>{0.0, -1.0}; });
        sol.get_residual();
        const auto gs = sol.get_solution_gradient();
        const int k = lmin - 4;
        for (AIndex i = 0; i < grid.get_n_local(); i++) {
            bool cf = false;
            for (int d = 0; d < NDIM; d++)
                for (int s = -1; s <= 1; s += 2)
                    cf = cf or grid.get_face_neighbors(i, d, s).relation != AGrid::FaceNeighbors::SAME;
            const auto x = grid.get_cell_center(grid.get_cell(i));
            const auto g = sol.get_gradient(0, i);
            for (int d = 0; d < NDIM; d++) {
                const double e = std::max(std::abs(g[d] - g_of(x, d)), std::abs(gs[i][d] - g_of(x, d))) / K;
                (cf ? err_cf[k] : err_in[k]) = std::max(cf ? err_cf[k] : err_in[k], e);
            }
        }
        FML::MaxOverTasks(&err_cf[k]);
        FML::MaxOverTasks(&err_in[k]);
    }
    check_local(err_cf[1] < 2.0 * err_in[1] and err_cf[1] < 0.6 * err_cf[0],
                "AMR cell gradient at coarse/fine cells: max error / |grad| " + num(err_cf[0], 3) + " -> " +
                    num(err_cf[1], 3) + " (levels 4-5 -> 5-6; interior " + num(err_in[0], 3) + " -> " +
                    num(err_in[1], 3) + ")");
}

#ifdef USE_FFTW
//==========================================================================================
// The plaquette stencil on an adaptive grid (AMRMultiGridSolver::get_plaquette_squares, AMRDGPSolverCosmology)
//==========================================================================================
void test_amr_dgp_stencil() {
    using AGrid = FML::GRID::AdaptiveMPIGrid<NDIM, double>;
    using AMRSolver = FML::SOLVERS::AMRMULTIGRIDSOLVER::AMRMultiGridSolver<NDIM>;
    using AIndex = FML::GRID::IndexInt;
    auto refined_grid = [](int lmin, int lmax) {
        AGrid grid(lmin, lmax, true);
        for (int pass = 0; pass < lmax - lmin; pass++) {
            for (AIndex i = 0; i < grid.get_n_local(); i++) {
                const auto x = grid.get_cell_center(grid.get_cell(i));
                double r2 = 0.0;
                for (int d = 0; d < NDIM; d++)
                    r2 += (x[d] - 0.4) * (x[d] - 0.4);
                grid.set_flag(i, r2 < 0.2 * 0.2 ? AGrid::REFINE : AGrid::KEEP);
            }
            grid.adapt();
            grid.load_balance();
        }
        return grid;
    };
    auto cell_noise = [](const AGrid & grid, AIndex i) {
        const auto & c = grid.get_cell(i);
        const auto x = grid.get_cell_center(c);
        std::array<int, NDIM> k;
        for (int d = 0; d < NDIM; d++)
            k[d] = int(std::floor(x[d] * (1 << c.level))) + 1000 * c.level;
        return noise(k);
    };

    // The volume mean of the discrete nonlinear term (D^2 f)^2 - sum_ab f_ab^2 of a random field over its rms, with
    // the standard (get_hessian) and the plaquette mixed terms; and that the face differences give the Laplacian
    auto term_means = [&](const AGrid & grid, double & mean_wide, double & mean_plaq, double & lap_error) {
        AMRSolver sol(grid, -1, false);
        sol.set_gradient_field(true);
        sol.set_face_difference_field(true);
        std::vector<double> f(grid.get_n_local());
        for (AIndex i = 0; i < grid.get_n_local(); i++)
            f[i] = cell_noise(grid, i);
        sol.set_initial_guess(f);
        sol.set_convergence_criterion_residual(true);
        sol.set_epsilon(1.0);
        sol.solve([](const AMRSolver &, int, AIndex) { return std::pair<double, double>{0.0, -1.0}; });
        sol.get_residual(); // the gradient and face-difference fields of this f
        double sw = 0.0, sp = 0.0, s2 = 0.0, vol = 0.0;
        lap_error = 0.0;
        for (AIndex i = 0; i < grid.get_n_local(); i++) {
            const double v = std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
            const double h = sol.get_cell_size(0, i);
            const auto H = sol.get_hessian(0, i);
            const auto E = sol.get_face_differences(0, i);
            double lap = 0.0, diag2 = 0.0, all2 = 0.0;
            for (int a = 0; a < NDIM; a++) {
                lap += H[a][a];
                diag2 += H[a][a] * H[a][a];
                for (int b = 0; b < NDIM; b++)
                    all2 += H[a][b] * H[a][b];
                lap_error = std::max(lap_error, std::abs((E[2 * a] + E[2 * a + 1]) / h - H[a][a]) / (std::abs(H[a][a]) + 1.0 / (h * h)));
            }
            const double ow = lap * lap - all2, op = lap * lap - diag2 - sol.get_plaquette_squares(0, i);
            sw += v * ow;
            sp += v * op;
            s2 += v * ow * ow;
            vol += v;
        }
        FML::SumOverTasks(&sw);
        FML::SumOverTasks(&sp);
        FML::SumOverTasks(&s2);
        FML::SumOverTasks(&vol);
        FML::MaxOverTasks(&lap_error);
        const double rms = std::sqrt(s2 / vol);
        mean_wide = sw / vol / rms;
        mean_plaq = sp / vol / rms;
    };
    {
        double mw, mp, le;
        term_means(refined_grid(4, 4), mw, mp, le);
        check_local(le < 1e-12 and std::abs(mp) < 1e-12 and mw > 0.3,
                    "AMR uniform grid: box mean of the discrete nonlinear term / rms " + num(mw, 3) + " (standard), " +
                        num(std::abs(mp), 3) + " (plaquette); face differences give the Laplacian to " + num(le, 3));
        term_means(refined_grid(3, 5), mw, mp, le);
        check_local(le < 1e-12 and std::abs(mp) < 0.1 * mw,
                    "AMR refined grid (levels 3-5): box mean of the discrete nonlinear term / rms " + num(mw, 3) +
                        " (standard), " + num(mp, 3) + " (plaquette, not exactly zero across refinement boundaries)");
    }

    // AMRDGPSolverCosmology on a uniform grid against DGPSolverCosmology (the same discretisation), both stencils
    if (FML::NTasks == 1) {
        const int level = 4, N = 1 << level;
        const double OmegaM = 0.3, a = 1.0, rcH0 = 0.5, beta = 1.0 + 2.0 * rcH0 * (1.0 - 0.3 / 2.0), H0Box = 1.0;
        auto delta_of = [&](const std::array<double, NDIM> & x, const std::array<int, NDIM> & k) {
            double r2 = 0.0;
            for (int d = 0; d < NDIM; d++)
                r2 += (x[d] - 0.5) * (x[d] - 0.5);
            const double s2 = 0.12 * 0.12;
            return 2.0 * std::exp(-r2 / (2 * s2)) * (3.0 - r2 / s2) + 0.3 * noise(k);
        };
        AGrid grid = refined_grid(level, level);
        std::vector<double> delta(grid.get_n_local());
        std::vector<std::array<int, NDIM>> coord(grid.get_n_local());
        FML::GRID::FFTWGrid<NDIM> delta_u(N, 1, 1);
        for (AIndex i = 0; i < grid.get_n_local(); i++) {
            const auto x = grid.get_cell_center(grid.get_cell(i));
            for (int d = 0; d < NDIM; d++)
                coord[i][d] = int(std::floor(x[d] * N));
            delta[i] = delta_of(x, coord[i]);
            delta_u.set_real(coord[i], delta[i]);
        }
        for (std::string stencil : {"standard", "plaquette"}) {
            AMRDGPSolverCosmology<NDIM> amr(OmegaM, rcH0, beta, H0Box, false);
            amr.set_cross_stencil(stencil);
            amr.set_epsilon(1e-10);
            std::vector<double> phi;
            const auto res = amr.solve(a, grid, delta, phi);
            DGPSolverCosmology<NDIM> uni(OmegaM, rcH0, beta, H0Box, false);
            uni.set_cross_stencil(stencil);
            uni.set_epsilon(1e-10);
            FML::GRID::FFTWGrid<NDIM> phi_u;
            uni.solve(a, delta_u, phi_u);
            double ma = 0.0, mu = 0.0;
            const double n = double(phi.size());
            for (size_t i = 0; i < phi.size(); i++) {
                ma += phi[i] / n;
                mu += phi_u.get_real(coord[i]) / n;
            }
            double d2 = 0.0, p2 = 0.0;
            for (size_t i = 0; i < phi.size(); i++) {
                const double pu = phi_u.get_real(coord[i]) - mu;
                d2 += std::pow(phi[i] - ma - pu, 2);
                p2 += pu * pu;
            }
            check_local(res.converged() and amr.get_cross_stencil() == stencil and d2 < 1e-10 * p2,
                        "AMRDGPSolverCosmology (" + stencil + ") on a uniform grid = DGPSolverCosmology to " +
                            num(std::sqrt(d2 / p2), 3) + " (rms)");
        }
    }
}
#endif

int main() {
    test_termination_status();
    test_amr_coarse_fine_gradient();
#ifdef USE_FFTW
    test_amr_dgp_stencil();
#endif
    const int N = 32;

    // 1. Derivatives
    for (int order = 1; order <= 4; order++) {
        Solver s(N, -1, false, true, 4, 4);
        s.set_initial_guess([](std::array<double, NDIM> & x) {
            return std::sin(2 * M_PI * x[0]) + std::sin(4 * M_PI * x[1]) + std::cos(2 * M_PI * x[2]);
        });
        s.get_grid(0).communicate_boundaries();
        double e1 = 0, e2 = 0;
        for (IndexInt i = 0; i < s.get_NtotLocal(0); i++) {
            auto x = s.get_Coordinate(0, i);
            auto g = s.get_Gradient(0, i, order);
            auto g2 = s.get_Gradient2(0, i, order);
            const double d1[3] = {2 * M_PI * std::cos(2 * M_PI * x[0]),
                                  4 * M_PI * std::cos(4 * M_PI * x[1]),
                                  -2 * M_PI * std::sin(2 * M_PI * x[2])};
            const double d2[3] = {-4 * M_PI * M_PI * std::sin(2 * M_PI * x[0]),
                                  -16 * M_PI * M_PI * std::sin(4 * M_PI * x[1]),
                                  -4 * M_PI * M_PI * std::cos(2 * M_PI * x[2])};
            for (int k = 0; k < 3; k++) {
                e1 = std::max(e1, std::abs(g[k] - d1[k]) / (4 * M_PI));
                e2 = std::max(e2, std::abs(g2[k] - d2[k]) / (16 * M_PI * M_PI));
            }
        }
        FML::MaxOverTasks(&e1);
        FML::MaxOverTasks(&e2);
        // Truncation error ~ (k h)^(2 order) with k h = 4 pi / 32
        const double expected = std::pow(4 * M_PI / N, 2 * order);
        check_local(e1 < expected and e2 < expected,
                    "get_Gradient / get_Gradient2 of order " + std::to_string(order) + ": relative errors " +
                        num(e1, 3) + ", " + num(e2, 3) + " (truncation error ~" + num(expected, 3) + ")");
    }

    // 2. Poisson
    {
        MPIMultiGrid<NDIM, double> rho(N, -1, true, 1, 1);
        make_source(rho, N, 1e3);
        Solver s(N, -1, false, true, 1, 1);
        s.set_ngs_sweeps(2, 2, 2);
        s.set_initial_guess(0.0);
        std::vector<double> hist;
        MultiGridConvCrit crit = [&](double r, double, int step) {
            hist.push_back(r);
            return step >= 8;
        };
        MultiGridFunction<NDIM, double> eq = [&](Solver * sol, int level, IndexInt index) {
            auto il = sol->get_neighbor_gridindex(level, index);
            return std::pair<double, double>{sol->get_Laplacian(level, il) - rho.get_y(level, index),
                                             sol->get_derivLaplacian(level, il)};
        };
        const auto result = s.solve(eq, crit);
        check_local(result.converged() && result.iterations == 8 && result.residual == hist.back() &&
                        result.initial_residual == hist.front(),
                    "Poisson solve returns its actual final residual and V-cycle count");
        const double factor = std::pow(hist.back() / hist[1], 1.0 / (hist.size() - 2));
        check_local(factor < 0.2,
                    "Poisson: residual reduced by a factor " + num(factor, 3) + " per V-cycle (2+2 sweeps)");
    }

    // 2b. N not a power of 2: the number of levels, and Poisson's equation for two cosines (eigenfunctions of the
    //     discrete Laplacian, so the exact discrete solution is known) on 48^3 (3 2^4) and 40^3 (5 2^3)
    {
        const int T = FML::NTasks;
        auto expected_levels = [&](int n) {
            int l = 1;
            while (n % 2 == 0 and (T > 1 ? (n / 2) % T == 0 : n / 2 >= 2)) {
                n /= 2;
                l++;
            }
            return l;
        };
        // (32 and a power-of-2 number of tasks: the levels as before, one slice per task on the coarsest)
        bool levels_ok = (T & (T - 1)) != 0 or
                         MPIMultiGrid<NDIM, double>::max_levels(32) == (T == 1 ? 5 : 5 - FML::GRID::intlog2(T) + 1);
        for (int n : {48, 40, 96, 6})
            levels_ok = levels_ok and MPIMultiGrid<NDIM, double>::max_levels(n) == expected_levels(n);
        if (T == 1)
            levels_ok = levels_ok and MPIMultiGrid<NDIM, double>::max_levels(48) == 5 and
                        MPIMultiGrid<NDIM, double>::max_levels(40) == 4 and
                        MPIMultiGrid<NDIM, double>::max_levels(7) == 1;
        check_local(levels_ok, "MPIMultiGrid::max_levels: halve while N is even (and N / 2 divisible by NTasks)");

        for (int n : {48, 40}) {
            if (n % T != 0)
                continue;
            auto mode = [&](const std::array<int, NDIM> & c) {
                return std::cos(2 * M_PI * (c[0] + 0.5) / n) + 0.5 * std::cos(2 * M_PI * 2 * (c[1] + 0.5) / n);
            };
            // The eigenvalues of the 7-point Laplacian (h = 1/n): -4 n^2 sin^2(pi m / n)
            auto lambda = [&](int m) { return -4.0 * n * n * std::pow(std::sin(M_PI * m / n), 2); };
            MPIMultiGrid<NDIM, double> rho(n, -1, true, 1, 1);
            auto & g = rho.get_grid(0);
            for (IndexInt i = 0; i < g.get_NtotLocal(); i++)
                g[i] = mode(g.globalcoord_from_index(i));
            rho.restrict_down_all();
            Solver s(n, -1, false, true, 1, 1);
            s.set_ngs_sweeps(2, 2, 2);
            s.set_epsilon(1e-10);
            s.set_maxsteps(40);
            s.set_initial_guess(0.0);
            MultiGridFunction<NDIM, double> eq = [&](Solver * sol, int level, IndexInt index) {
                auto il = sol->get_neighbor_gridindex(level, index);
                return std::pair<double, double>{sol->get_Laplacian(level, il) - rho.get_y(level, index),
                                                 sol->get_derivLaplacian(level, il)};
            };
            const auto result = s.solve(eq, s.ConvergenceCriterionResidual);
            // (periodic: the solution is determined up to a constant, so compare without the mean)
            auto & f = s.get_grid(0);
            double mean = 0.0;
            for (IndexInt i = 0; i < f.get_NtotLocal(); i++)
                mean += f[i];
            FML::SumOverTasks(&mean);
            mean /= std::pow(double(n), NDIM);
            double err = 0.0;
            for (IndexInt i = 0; i < f.get_NtotLocal(); i++) {
                const auto c = f.globalcoord_from_index(i);
                const double exact = std::cos(2 * M_PI * (c[0] + 0.5) / n) / lambda(1) +
                                     0.5 * std::cos(2 * M_PI * 2 * (c[1] + 0.5) / n) / lambda(2);
                err = std::max(err, std::abs(f[i] - mean - exact) * std::abs(lambda(1)));
            }
            FML::MaxOverTasks(&err);
            check_local(result.converged() and err < 1e-8,
                        "Poisson on " + std::to_string(n) + "^3 (" + std::to_string(rho.get_Nlevel()) +
                            " levels, coarsest " + std::to_string(rho.get_N(rho.get_Nlevel() - 1)) + "^3): " +
                            std::to_string(result.iterations) + " V-cycles, error " + num(err, 2));
        }
    }

    // 3. DGP-type equation: D^2 phi - 0.5 alpha (sqrt(1 + 4 (2/3) sigma / alpha^2) - 1) / (2/3) = 0
    //    with sigma = (traceless part of phi_ij)^2 + alpha delta
    {
        MPIMultiGrid<NDIM, double> rho(N, -1, true, 1, 1);
        make_source(rho, N, 0.3);
        for (int l = 0; l < rho.get_Nlevel(); l++)
            rho.get_grid(l).communicate_boundaries();
        Solver s(N, -1, false, true, 1, 1);
        s.set_ngs_sweeps(2, 2, 10);
        s.set_cube_ordering(true);
        s.set_subtract_mean_residual(true);
        s.set_epsilon(1e-8);
        s.set_maxsteps(30);
        s.set_initial_guess(0.0);
        MultiGridConvCrit crit = [&](double r, double r0, int step) {
            return s.ConvergenceCriterionResidual(r, r0, step);
        };
        const double alpha = 3.0;
        MultiGridFunction<NDIM, double> eq = [&](Solver * sol, int level, IndexInt index) {
            const double h = sol->get_Gridspacing(level);
            auto cl = sol->get_cube_gridindex(level, index);
            auto F = [&](int k) { return sol->get_Field(level, cl[k]); };
            const int M = 13;
            const double phi = F(M);
            const double pxx = (F(M + 1) + F(M - 1) - 2 * phi) / (h * h);
            const double pyy = (F(M + 3) + F(M - 3) - 2 * phi) / (h * h);
            const double pzz = (F(M + 9) + F(M - 9) - 2 * phi) / (h * h);
            const double pxy = (F(M + 4) + F(M - 4) - F(M + 2) - F(M - 2)) * 0.25 / (h * h);
            const double pyz = (F(M + 12) + F(M - 12) - F(M + 6) - F(M - 6)) * 0.25 / (h * h);
            const double pzx = (F(M + 10) + F(M - 10) - F(M + 8) - F(M - 8)) * 0.25 / (h * h);
            const double lap = pxx + pyy + pzz;
            const double cross = pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pyz * pyz + pzx * pzx);
            const double sigma = cross - lap * lap / 3.0 + alpha * rho.get_y(level, index);
            const double disc = std::max(1.0 + 4.0 * (2.0 / 3.0) * sigma / (alpha * alpha), 0.0);
            return std::pair<double, double>{lap - 0.75 * alpha * (std::sqrt(disc) - 1.0), -6.0 / (h * h)};
        };
        s.solve(eq, crit);
        check_local(s.get_residual() < 1e-8 and s.get_number_of_vcycles() < 30,
                    "DGP-type equation: residual " + num(s.get_residual(), 3) + " after " +
                        std::to_string(s.get_number_of_vcycles()) + " V-cycles (cube ordering, mean subtracted)");
    }

#ifdef USE_FFTW
    // 4. f(R)
    {
        // The positive root of the cubic u^3 + p u + q (q < 0) for the three cases (one real root with p > 0 and
        // p < 0, three real roots)
        double maxerr = 0.0;
        for (double p : {3.0, 1e-3, -0.5, -3.0, -30.0})
            for (double q : {-1e-6, -0.1, -2.0, -50.0}) {
                const double u = FofrSolverCosmology<NDIM>::positive_cubic_root(p, q);
                maxerr = std::max(maxerr, std::abs(u * u * u + p * u + q) / (std::abs(q) + std::abs(p * u)));
                if (not(u > 0.0))
                    maxerr = 1.0;
            }
        check_local(maxerr < 1e-12, "f(R): positive root of the cubic (relative error " + num(maxerr, 3) + ")");

        // A clustered density field
        FML::GRID::FFTWGrid<NDIM> delta(N, 1, 1);
        double sum = 0.0;
        for (int islice = 0; islice < delta.get_local_nx(); islice++)
            for (auto && ri : delta.get_real_range(islice, islice + 1)) {
                auto c = delta.get_coord_from_index(ri);
                c[0] += delta.get_local_x_start();
                double r2 = 0;
                for (int k = 0; k < NDIM; k++) {
                    const double dx = (c[k] + 0.5) / N - 0.4;
                    r2 += dx * dx;
                }
                const double r = std::sqrt(r2) * 20;
                const double d = 20.0 / (r + 0.1) / (1 + r) / (1 + r) + 0.3 * (1.0 + noise(c)); // >= 0
                delta.set_real_from_index(ri, d);
                sum += d;
            }
        FML::SumOverTasks(&sum);
        const double mean = sum / std::pow(double(N), NDIM);
        for (int islice = 0; islice < delta.get_local_nx(); islice++)
            for (auto && ri : delta.get_real_range(islice, islice + 1))
                delta.set_real_from_index(ri, delta.get_real_from_index(ri) / mean - 1.0);

        // Solve and return the fifth force (finite difference gradient) and the number of V-cycles
        // (the density contrast is multiplied by a * boost: for boost > 1 the halo is denser, but delta >= -1 still)
        auto solve = [&](std::string method,
                         double fofr0,
                         double n,
                         double a,
                         FML::GRID::FFTWGrid<NDIM> & phi,
                         double eps = 1e-8,
                         double boost = 1.0,
                         int nsweeps = 10) {
            FML::GRID::FFTWGrid<NDIM> d = delta;
            for (int islice = 0; islice < d.get_local_nx(); islice++)
                for (auto && ri : d.get_real_range(islice, islice + 1)) {
                    const double dd = d.get_real_from_index(ri);
                    d.set_real_from_index(ri, dd > 0 ? dd * a * boost : dd * a);
                }
            FofrSolverCosmology<NDIM> solver(0.3, n, fofr0, 256.0 / FML::UTILS::SI::c_over_H0_mpch, false);
            solver.set_method(method);
            solver.set_ngs_steps(nsweeps, nsweeps, 2 * nsweeps);
            solver.set_epsilon(eps);
            solver.set_maxsteps(50);
            solver.solve(a, d, phi);
            return solver.get_number_of_vcycles();
        };
        // The rms of the y-derivative and of its difference between two solutions
        auto force_difference = [&](FML::GRID::FFTWGrid<NDIM> & p1, FML::GRID::FFTWGrid<NDIM> & p2) {
            double s2 = 0.0, d2 = 0.0;
            for (int islice = 0; islice < p1.get_local_nx(); islice++)
                for (auto && ri : p1.get_real_range(islice, islice + 1)) {
                    auto c = p1.get_coord_from_index(ri);
                    // The y-derivative (no extra slices needed with MPI)
                    auto cp = c, cm = c;
                    cp[1] = (c[1] + 1) % N;
                    cm[1] = (c[1] - 1 + N) % N;
                    const double f1 = p1.get_real(cp) - p1.get_real(cm), f2 = p2.get_real(cp) - p2.get_real(cm);
                    s2 += f1 * f1;
                    d2 += (f1 - f2) * (f1 - f2);
                }
            FML::SumOverTasks(&s2);
            FML::SumOverTasks(&d2);
            return std::sqrt(d2 / s2);
        };

        FML::GRID::FFTWGrid<NDIM> phi_log, phi_sqrt;
        solve("log", 1e-5, 1.0, 1.0, phi_log);
        const int nv = solve("sqrt", 1e-5, 1.0, 1.0, phi_sqrt);
        const double diff = force_difference(phi_log, phi_sqrt);
        check_local(diff < 0.01 and nv < 20,
                    "f(R) |f_R0| = 1e-5, a = 1: sqrt and log methods agree (rms fifth force difference " +
                        num(diff, 3) + "; sqrt " + std::to_string(nv) + " V-cycles)");

        // Hard cases for the log method (it gives NaN here): check that sqrt converges to a tight tolerance and is
        // the same as with a looser one
        for (double n : {1.0, 2.0}) {
            FML::GRID::FFTWGrid<NDIM> phi1, phi2;
            // (one sweep per level so that the V-cycles do the work)
            const int nv1 = solve("sqrt", 1e-6, n, 0.5, phi1, 1e-13, 10.0, 1);
            solve("sqrt", 1e-6, n, 0.5, phi2, 1e-7, 10.0, 1);
            const double dd = force_difference(phi1, phi2);
            check_local(nv1 > 0 and dd < 1e-4,
                        "f(R) |f_R0| = 1e-6, n = " + num(n, 3) +
                            ", a = 0.5 with the sqrt method: the solution with residual < "
                            "1e-7 is within " +
                            num(dd, 3) + " of one with < 1e-13 (" + std::to_string(nv1) + " V-cycles)");
        }

        // 5. Symmetron (assb = 0.5, range 8 Mpc/h today, box 256 Mpc/h). The solver returns forcenorm (phi/phi0)^2
        const double H0Box = 256.0 / FML::UTILS::SI::c_over_H0_mpch, assb = 0.5, L = 8.0, H0L = L / FML::UTILS::SI::c_over_H0_mpch;
        auto symmetron_field = [&](double a, FML::GRID::FFTWGrid<NDIM> & d, FML::GRID::FFTWGrid<NDIM> & phi) {
            SymmetronSolverCosmology<NDIM> solver(0.3, assb, 1.0, L, H0Box, false);
            solver.set_epsilon(1e-10);
            solver.solve(a, d, phi);
            const double forcenorm = 3.0 * 0.3 * a * a * (H0L / H0Box) * (H0L / H0Box) / (assb * assb * assb);
            for (int islice = 0; islice < phi.get_local_nx(); islice++)
                for (auto && ri : phi.get_real_range(islice, islice + 1))
                    phi.set_real_from_index(ri, std::sqrt(phi.get_real_from_index(ri) / forcenorm));
        };
        {
            // Before symmetry breaking the field is zero
            FML::GRID::FFTWGrid<NDIM> phi;
            symmetron_field(0.4, delta, phi);
            double pmax = 0.0;
            for (int islice = 0; islice < phi.get_local_nx(); islice++)
                for (auto && ri : phi.get_real_range(islice, islice + 1))
                    pmax = std::max<double>(pmax, std::abs(phi.get_real_from_index(ri)));
            FML::MaxOverTasks(&pmax);
            check_local(pmax == 0.0, "Symmetron a = 0.4 < assb: zero field (max " + num(pmax, 3) + ")");
        }
        {
            // delta = A cos(2 pi m x): phi = f0 + dphi with D^2 dphi = norm (fac delta f0 + 2 f0^2 dphi)
            const double a = 1.0, A = 1e-4;
            const int m = 4;
            FML::GRID::FFTWGrid<NDIM> d(N, 1, 1), phi;
            for (int islice = 0; islice < d.get_local_nx(); islice++)
                for (auto && ri : d.get_real_range(islice, islice + 1)) {
                    auto c = d.get_coord_from_index(ri);
                    c[0] += d.get_local_x_start();
                    d.set_real_from_index(ri, A * std::cos(2 * M_PI * m * (c[0] + 0.5) / N));
                }
            symmetron_field(a, d, phi);
            const double f0 = std::sqrt(1.0 - std::pow(assb / a, 3)), fac = std::pow(assb / a, 3);
            const double norm = 0.5 * a * a * H0Box * H0Box / (H0L * H0L);
            const double k2 = 2.0 * N * N * (1.0 - std::cos(2 * M_PI * m / N));
            const double amp = -norm * fac * f0 * A / (k2 + 2.0 * norm * f0 * f0);
            double maxerr = 0.0;
            for (int islice = 0; islice < phi.get_local_nx(); islice++)
                for (auto && ri : phi.get_real_range(islice, islice + 1)) {
                    auto c = phi.get_coord_from_index(ri);
                    c[0] += phi.get_local_x_start();
                    const double lin = f0 + amp * std::cos(2 * M_PI * m * (c[0] + 0.5) / N);
                    maxerr = std::max(maxerr, std::abs(phi.get_real_from_index(ri) - lin));
                }
            FML::MaxOverTasks(&maxerr);
            // (float grids: the field is f0 ~ 1 plus a perturbation of ~1e-5, resolved to only a few digits)
            if (!FML::TESTS::skip_in_single_precision("Symmetron: linear theory for a small cosine perturbation"))
                check_local(maxerr < 1e-4 * std::abs(amp),
                            "Symmetron: linear theory for a small cosine perturbation (error " +
                                num(maxerr / std::abs(amp), 3) + " of the amplitude)");
        }
        {
            // A halo: screened in the center (phi << phi0), unscreened far away
            FML::GRID::FFTWGrid<NDIM> phi;
            symmetron_field(1.0, delta, phi);
            double pmin = 1e30, pmax = 0.0;
            for (int islice = 0; islice < phi.get_local_nx(); islice++)
                for (auto && ri : phi.get_real_range(islice, islice + 1)) {
                    pmin = std::min(pmin, double(phi.get_real_from_index(ri)));
                    pmax = std::max(pmax, double(phi.get_real_from_index(ri)));
                }
            FML::MinOverTasks(&pmin);
            FML::MaxOverTasks(&pmax);
            const double f0 = std::sqrt(1.0 - std::pow(assb, 3));
            check_local(pmin < 0.3 * f0 and pmax > f0 and pmax < 1.0,
                        "Symmetron a = 1 with a halo: phi/phi0 from " + num(pmin, 3) + " (screened) to " +
                            num(pmax, 3) + " (background " + num(f0, 3) + ", vacuum 1)");
        }

        // 5a. The generalised symmetron (N, M) (Brax et al. 2012): a uniform density gives the minimum of the
        // effective potential, chi^(M-N) = 1 - (a_ssb/a)^3 (1 + delta0); linear theory for a small cosine
        // (-k^2 dchi = norm [fac chi^(N-1) A + (M - N) chi^(N-2) (1 - fac) dchi], norm = a^2 H0Box^2 / ((M-N) xi^2));
        // (2, 4) agrees with the original solver call
        for (auto [Ns, Ms] : {std::pair<double, double>{2, 4}, {2, 6}, {4, 6}}) {
            const std::string nm = "Symmetron (N, M) = (" + std::to_string(int(Ns)) + ", " + std::to_string(int(Ms)) + ")";
            auto chi_field = [&](double a, FML::GRID::FFTWGrid<NDIM> & d, FML::GRID::FFTWGrid<NDIM> & chi) {
                SymmetronSolverCosmology<NDIM> solver(0.3, assb, 1.0, L, H0Box, false, Ns, Ms);
                solver.set_epsilon(1e-11);
                solver.solve(a, d, chi);
                const double fn = solver.get_forcenorm(a);
                for (int islice = 0; islice < chi.get_local_nx(); islice++)
                    for (auto && ri : chi.get_real_range(islice, islice + 1))
                        chi.set_real_from_index(ri, std::pow(chi.get_real_from_index(ri) / fn, 1.0 / Ns));
            };
            auto maxerr = [&](FML::GRID::FFTWGrid<NDIM> & g, auto && f) {
                double m = 0.0;
                for (int islice = 0; islice < g.get_local_nx(); islice++)
                    for (auto && ri : g.get_real_range(islice, islice + 1)) {
                        auto c = g.get_coord_from_index(ri);
                        c[0] += g.get_local_x_start();
                        m = std::max(m, std::abs(double(g.get_real_from_index(ri)) - f(c)));
                    }
                FML::MaxOverTasks(&m);
                return m;
            };
            {
                const double a = 0.9, delta0 = 0.5, fac = std::pow(assb / a, 3);
                FML::GRID::FFTWGrid<NDIM> d(N, 1, 1), chi;
                d.fill_real_grid(delta0);
                chi_field(a, d, chi);
                const double exact = std::pow(1.0 - fac * (1.0 + delta0), 1.0 / (Ms - Ns));
                const double err = maxerr(chi, [&](auto &) { return exact; });
                check_local(err < FML::TESTS::grid_tol(1e-8, 1e-6),
                            nm +
                                ": uniform density 1 + delta = 1.5 gives the minimum of the effective "
                                "potential, chi = " +
                                num(exact, 4) + " (error " + num(err, 3) + ")");
            }
            {
                const double a = 1.0, A = 1e-5, fac = std::pow(assb / a, 3), xi = H0L;
                const int m = 4;
                FML::GRID::FFTWGrid<NDIM> d(N, 1, 1), chi;
                for (int islice = 0; islice < d.get_local_nx(); islice++)
                    for (auto && ri : d.get_real_range(islice, islice + 1)) {
                        auto c = d.get_coord_from_index(ri);
                        c[0] += d.get_local_x_start();
                        d.set_real_from_index(ri, A * std::cos(2 * M_PI * m * (c[0] + 0.5) / N));
                    }
                chi_field(a, d, chi);
                const double c0 = std::pow(1.0 - fac, 1.0 / (Ms - Ns));
                const double norm = a * a * H0Box * H0Box / ((Ms - Ns) * xi * xi);
                const double k2 = 2.0 * N * N * (1.0 - std::cos(2 * M_PI * m / N));
                const double amp = -norm * fac * std::pow(c0, Ns - 1) * A /
                                   (k2 + norm * (Ms - Ns) * std::pow(c0, Ns - 2) * (1.0 - fac));
                const double err = maxerr(chi, [&](auto & c) { return c0 + amp * std::cos(2 * M_PI * m * (c[0] + 0.5) / N); });
                if (!FML::TESTS::skip_in_single_precision(nm + ": linear theory for a small cosine perturbation"))
                    check_local(err < 1e-5 * std::abs(amp),
                                nm + ": linear theory for a small cosine perturbation (error " +
                                    num(err / std::abs(amp), 3) + " of the amplitude)");
            }
        }

        // 5b. Dilaton (box 256 Mpc/h; A2 = 5e5, beta0 = 0.5, xi = 1e-3: range 3 Mpc/h today, shorter than a cell,
        // and A2 = 5e3, xi = 1e-2: 30 Mpc/h, the same s = 1.35, where the Laplacian matters). We look at
        // u = ln(phi / phi_bar) = ln(PhiF / PhiF_bar) / 2
        {
            const double OmegaM = 0.3, beta0 = 0.5;
            double A2 = 5e5, xi = 1e-3;
            auto dilaton_u = [&](double r,
                                 double a,
                                 FML::GRID::FFTWGrid<NDIM> & d,
                                 FML::GRID::FFTWGrid<NDIM> & u,
                                 double eps = 1e-10,
                                 FML::GRID::FFTWGrid<NDIM> * previous = nullptr,
                                 double aprev = -1.0) {
                DilatonSolverCosmology<NDIM> solver(OmegaM, A2, beta0, r, xi, H0Box, false);
                solver.set_epsilon(eps);
                solver.set_maxsteps(100);
                if (previous)
                    solver.set_previous_solution(*previous, aprev);
                solver.solve(a, d, u);
                const double phifbar = solver.get_phif_background(a);
                for (int islice = 0; islice < u.get_local_nx(); islice++)
                    for (auto && ri : u.get_real_range(islice, islice + 1))
                        u.set_real_from_index(ri, 0.5 * std::log(u.get_real_from_index(ri) / phifbar));
                return solver.get_number_of_vcycles();
            };
            auto max_over_grid = [](const FML::GRID::FFTWGrid<NDIM> & g, auto && f) {
                double m = 0.0;
                for (int islice = 0; islice < g.get_local_nx(); islice++)
                    for (auto && ri : g.get_real_range(islice, islice + 1)) {
                        auto c = g.get_coord_from_index(ri);
                        c[0] += g.get_local_x_start();
                        m = std::max(m, f(c, double(g.get_real_from_index(ri))));
                    }
                FML::MaxOverTasks(&m);
                return m;
            };
            const double s = 9.0 * OmegaM * A2 * xi * xi;
            for (double r : {1.0, 1.5}) {
                // A uniform density 1 + delta0: the field is at the minimum of the effective potential,
                // (1 + p y)^(-3/p) = (1 + delta0) a^-3 with y = (a^p - 1)/p + u/s
                const double a = 0.8, delta0 = 2.0, p = 2.0 * r - 3.0;
                const double Ea = p == 0.0 ? std::log(a) : (std::pow(a, p) - 1.0) / p;
                const double T = (1.0 + delta0) / (a * a * a);
                const double y = p == 0.0 ? -std::log(T) / 3.0 : (std::pow(T, -p / 3.0) - 1.0) / p;
                const double uexact = s * (y - Ea);
                FML::GRID::FFTWGrid<NDIM> d(N, 1, 1), u;
                d.fill_real_grid(delta0);
                dilaton_u(r, a, d, u);
                const double err = max_over_grid(u, [&](auto &, double v) { return std::abs(v - uexact); });
                check_local(err < FML::TESTS::grid_tol(1e-8, 1e-6) * std::abs(uexact),
                            "Dilaton r = " + num(r, 3) +
                                ": uniform density 1 + delta = 3 gives the minimum of the "
                                "effective potential, u = " +
                                num(uexact, 4) + " (error " + num(err, 3) + ")");
            }
            for (double xx : {1e-3, 1e-2}) {
                // delta = A cos(2 pi m x): u = amp cos(2 pi m x) with -k^2 amp = norm a^-3 (A + 3 a^-p amp / s)
                xi = xx;
                A2 = 5e5 * 1e-6 / (xi * xi);
                const double a = 1.0, A = 1e-5, r = 1.0, p = 2.0 * r - 3.0;
                const int m = 4;
                FML::GRID::FFTWGrid<NDIM> d(N, 1, 1), u;
                for (int islice = 0; islice < d.get_local_nx(); islice++)
                    for (auto && ri : d.get_real_range(islice, islice + 1)) {
                        auto c = d.get_coord_from_index(ri);
                        c[0] += d.get_local_x_start();
                        d.set_real_from_index(ri, A * std::cos(2 * M_PI * m * (c[0] + 0.5) / N));
                    }
                dilaton_u(r, a, d, u, 1e-12);
                const double norm = 3.0 * A2 * OmegaM * a * a * H0Box * H0Box / (a * a * a);
                const double k2 = 2.0 * N * N * (1.0 - std::cos(2 * M_PI * m / N));
                const double amp = -norm * A / (k2 + 3.0 * norm * std::pow(a, -p) / s);
                const double err = max_over_grid(u, [&](auto & c, double v) {
                    return std::abs(v - amp * std::cos(2 * M_PI * m * (c[0] + 0.5) / N));
                });
                // (float grids: the source is a difference of order-unity terms that is ~1e-5)
                if (!FML::TESTS::skip_in_single_precision("Dilaton xi = " + num(xi, 3) +
                                                          ": linear theory for a small cosine perturbation"))
                    check_local(err < 1e-4 * std::abs(amp),
                                "Dilaton xi = " + num(xi, 3) +
                                    ": linear theory for a small cosine perturbation (error " +
                                    num(err / std::abs(amp), 3) + " of the amplitude)");
            }
            // The long range from here on
            A2 = 5e3;
            xi = 1e-2;
            for (double r : {1.0, 1.5}) {
                // The sine profile of the paper (eq. 86-87): e^u = (2 - sin(2 pi x)) / 3 and the density that gives it
                // with the discrete operator (so the discrete solution is exact): u from ln(1/3) to 0
                const double a = 0.7, p = 2.0 * r - 3.0;
                const double Ea = p == 0.0 ? std::log(a) : (std::pow(a, p) - 1.0) / p;
                const double norm = 3.0 * A2 * OmegaM * a * a * H0Box * H0Box;
                auto uexact = [&](int ix) { return std::log((2.0 - std::sin(2 * M_PI * ((ix + N) % N + 0.5) / N)) / 3.0); };
                FML::GRID::FFTWGrid<NDIM> d(N, 1, 1), u;
                double dmin = 1e30;
                for (int islice = 0; islice < d.get_local_nx(); islice++)
                    for (auto && ri : d.get_real_range(islice, islice + 1)) {
                        auto c = d.get_coord_from_index(ri);
                        const int ix = c[0] + d.get_local_x_start();
                        const double uc = uexact(ix);
                        double kin = 0.0;
                        for (int o : {-1, 1}) {
                            const double un = uexact(ix + o);
                            kin += (std::exp(un) - std::exp(uc)) * N * N;
                        }
                        const double y = Ea + uc / s;
                        const double T = p == 0.0 ? std::exp(-3.0 * y) : std::pow(1.0 + p * y, -3.0 / p);
                        const double dd = a * a * a * (T + kin / (norm * std::exp(uc))) - 1.0;
                        dmin = std::min(dmin, dd);
                        d.set_real_from_index(ri, dd);
                    }
                FML::MinOverTasks(&dmin);
                const int nv = dilaton_u(r, a, d, u, 1e-10);
                const double err = max_over_grid(u, [&](auto & c, double v) { return std::abs(v - uexact(c[0])); });
                check_local(dmin > -1.0 and err < FML::TESTS::grid_tol(1e-8, 1e-6) and nv < 30,
                            "Dilaton r = " + num(r, 3) +
                                ", a = 0.7: the nonlinear sine profile (phi/phi_bar from 1/3 "
                                "to 1) is the discrete solution (max error in u " +
                                num(err, 3) + ", " + std::to_string(nv) + " V-cycles)");
            }
            {
                // A halo: screened in the center (phi << phi_bar), above the background in the voids. The warm start
                // from the solution at a = 0.9 gives the same field in fewer V-cycles
                FML::GRID::FFTWGrid<NDIM> u, u09, uwarm;
                FML::GRID::FFTWGrid<NDIM> phif09;
                const int nv = dilaton_u(1.0, 1.0, delta, u, 1e-9);
                double umin = 1e30, umax = -1e30;
                bool finite = true;
                for (int islice = 0; islice < u.get_local_nx(); islice++)
                    for (auto && ri : u.get_real_range(islice, islice + 1)) {
                        const double v = u.get_real_from_index(ri);
                        finite = finite and std::isfinite(v);
                        umin = std::min(umin, v);
                        umax = std::max(umax, v);
                    }
                FML::MinOverTasks(&umin);
                FML::MaxOverTasks(&umax);
                int nfinite = finite ? 1 : 0;
                FML::MinOverTasks(&nfinite);
                finite = nfinite == 1;
                check_local(finite and umin < -1.0 and umax > 0.0 and nv < 30,
                            "Dilaton a = 1 with a halo: ln(phi/phi_bar) from " + num(umin, 3) + " (screened) to " +
                                num(umax, 3) + " (" + std::to_string(nv) + " V-cycles)");

                // The warm start (the solver's own output at a = 0.9 is the previous solution)
                {
                    DilatonSolverCosmology<NDIM> solver(OmegaM, A2, beta0, 1.0, xi, H0Box, false);
                    solver.set_epsilon(1e-9);
                    solver.solve(0.9, delta, phif09);
                }
                const int nvwarm = dilaton_u(1.0, 1.0, delta, uwarm, 1e-9, &phif09, 0.9);
                double maxdiff = 0.0;
                for (int islice = 0; islice < u.get_local_nx(); islice++)
                    for (auto && ri : u.get_real_range(islice, islice + 1))
                        maxdiff = std::max(maxdiff,
                                           std::abs(double(u.get_real_from_index(ri) - uwarm.get_real_from_index(ri))));
                FML::MaxOverTasks(&maxdiff);
                check_local(maxdiff < 1e-6 and nvwarm <= nv,
                            "Dilaton warm start from a = 0.9: the same field (max difference " + num(maxdiff, 3) +
                                ") in " + std::to_string(nvwarm) + " V-cycles (" + std::to_string(nv) + " cold)");
            }
        }

        // 6. DGP (rc H0 = 1, a = 1)
        {
            FML::GRID::FFTWGrid<NDIM> phi;
            const double a = 1.0, rcH0 = 1.0, E2 = 1.0;
            const double beta = 1.0 + 2.0 * rcH0 * std::sqrt(E2) * (1.0 - 0.3 / (2.0 * E2));
            DGPSolverCosmology<NDIM> solver(0.3, rcH0, beta, H0Box, false);
            solver.set_epsilon(1e-8);
            solver.set_maxsteps(30);
            solver.solve(a, delta, phi);
            bool finite = true;
            for (int islice = 0; islice < phi.get_local_nx(); islice++)
                for (auto && ri : phi.get_real_range(islice, islice + 1))
                    finite = finite and std::isfinite(phi.get_real_from_index(ri));
            check_local(finite, "DGP rc H0 = 1 with a halo: finite solution");

            // The plaquette stencil of the mixed derivatives: converges to nearly the same field
            FML::GRID::FFTWGrid<NDIM> phi_plaq;
            DGPSolverCosmology<NDIM> solver_plaq(0.3, rcH0, beta, H0Box, false);
            solver_plaq.set_epsilon(1e-8);
            solver_plaq.set_maxsteps(30);
            solver_plaq.set_cross_stencil("plaquette");
            solver_plaq.solve(a, delta, phi_plaq);
            double diff2 = 0.0, norm2 = 0.0;
            finite = true;
            for (int islice = 0; islice < phi.get_local_nx(); islice++)
                for (auto && ri : phi.get_real_range(islice, islice + 1)) {
                    const double p0 = phi.get_real_from_index(ri), p1 = phi_plaq.get_real_from_index(ri);
                    finite = finite and std::isfinite(p1);
                    diff2 += (p1 - p0) * (p1 - p0);
                    norm2 += p0 * p0;
                }
            FML::SumOverTasks(&diff2);
            FML::SumOverTasks(&norm2);
            check_local(finite and solver_plaq.get_cross_stencil() == "plaquette" and diff2 < 0.01 * norm2,
                        "DGP with the plaquette cross stencil: finite, within " + num(std::sqrt(diff2 / norm2), 3) +
                            " (rms) of the standard stencil");
            bool threw = false;
            try {
                solver_plaq.set_cross_stencil("wide");
            } catch (const std::runtime_error &) {
                threw = true;
            }
            check_local(threw, "DGP: an unknown cross stencil throws");
        }

        // 7. The discrete Vainshtein term (D^2 phi)^2 - sum_ij phi_ij^2 summed over a periodic box: zero with the
        //    compact phi_ii and the plaquette phi_ij^2 (summation by parts), not with the wide phi_ij of ECOSMOG
        //    (the k^0 artefact behind the constant large-scale P(k) offset, see DGPSolver.h)
        if (FML::NTasks == 1) {
            const int n = 16;
            std::vector<double> f(n * n * n);
            std::mt19937 gen(1234);
            std::normal_distribution<double> gauss(0.0, 1.0);
            for (auto & v : f)
                v = gauss(gen);
            auto F = [&](int i, int j, int k) { return f[((i + n) % n) * n * n + ((j + n) % n) * n + (k + n) % n]; };
            double sum_wide = 0.0, sum_plaq = 0.0, sum2 = 0.0;
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    for (int k = 0; k < n; k++) {
                        const int e[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                        auto G = [&](int d1, int s1, int d2, int s2) {
                            return F(i + s1 * e[d1][0] + s2 * e[d2][0], j + s1 * e[d1][1] + s2 * e[d2][1],
                                     k + s1 * e[d1][2] + s2 * e[d2][2]);
                        };
                        const double c = F(i, j, k);
                        double lap = 0.0, diag2 = 0.0, wide = 0.0, plaq = 0.0;
                        for (int d = 0; d < 3; d++) {
                            const double pdd = G(d, 1, d, 0) + G(d, -1, d, 0) - 2.0 * c;
                            lap += pdd;
                            diag2 += pdd * pdd;
                        }
                        for (int d1 = 0; d1 < 3; d1++)
                            for (int d2 = d1 + 1; d2 < 3; d2++) {
                                const double w = 0.25 * (G(d1, 1, d2, 1) + G(d1, -1, d2, -1) - G(d1, 1, d2, -1) -
                                                         G(d1, -1, d2, 1));
                                wide += 2.0 * w * w;
                                double q = 0.0;
                                for (int s : {-1, 1})
                                    for (int t : {-1, 1}) {
                                        const double d = c - G(d1, s, d2, 0) - G(d2, t, d1, 0) + G(d1, s, d2, t);
                                        q += d * d;
                                    }
                                plaq += 2.0 * 0.25 * q;
                            }
                        const double o_wide = lap * lap - diag2 - wide;
                        const double o_plaq = lap * lap - diag2 - plaq;
                        sum_wide += o_wide;
                        sum_plaq += o_plaq;
                        sum2 += o_wide * o_wide;
                    }
            const double npts = double(n) * n * n, rms = std::sqrt(sum2 / npts);
            check_local(std::abs(sum_plaq / npts) < 1e-12 * rms and sum_wide / npts > 0.3 * rms,
                        "DGP: box mean of the discrete nonlinear term / rms: " + num(sum_wide / npts / rms, 3) +
                            " (wide stencil), " + num(std::abs(sum_plaq / npts) / rms, 3) + " (plaquette)");
        }
    }
#endif

    return FML::TESTS::summary("multigrid");
}
