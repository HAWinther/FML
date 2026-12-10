#include <FML/AdaptiveMPIGrid/AdaptiveMPIGrid.h>
#include <FML/FFTWGrid/FFTWGrid.h>
#include <FML/Global/Global.h>
#include <FML/MultigridSolver/AMRFofrSolver.h>
#include <FML/MultigridSolver/FofrSolver.h>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>

//==========================================================================================
// Hu-Sawicki f(R) on an adaptively refined grid (AMRFofrSolverCosmology, the cell solve of Bose et al. 2017) for a
// compensated spherical overdensity in a 100 Mpc/h box (Compton wavelength ~ 7.6 Mpc/h for |f_R0| = 1e-5 today):
//
//   1. On a uniform grid the AMR solver solves the same discrete equation as FofrSolverCosmology: the same PhiF
//      (n = 1 and n = 2).
//   2. On a refined grid the fifth force converges at second order to that of a fine uniform FofrSolverCosmology
//      solve (the reference), with the screened core resolved by the refinement.
//   3. Deep screening with the Compton wavelength below the cell size (|f_R0| = 1e-6, a = 0.3, |f_R| / |f_R_bar| down
//      to ~1e-6): the field stays positive and the solve converges (n = 1 and n = 2), with the V-cycles stopped at cells
//      of ~2 Compton wavelengths (with all the levels they stall).
//   4. The screened cutoff (Barreira, Bose & Li 2015): starting from the solution at a slightly earlier a, the refined
//      leaves with |f_R| / |f_R_bar| below a threshold are held fixed. The fifth force against the full solve from the
//      same start, the number of fixed leaves, V-cycles and time.
//
// Run: mpirun -np 4 ./amrfofr   (the results are the same on any number of tasks)
//==========================================================================================

using namespace FML::GRID;
constexpr int NDIM = 3;
using AGrid = AdaptiveMPIGrid<NDIM, double>;
using Vec = std::array<double, NDIM>;

static int nfail = 0;
void check(bool ok, const std::string & what) {
    if (not ok)
        nfail++;
    if (FML::ThisTask == 0)
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
}

struct Model {
    double OmegaM{0.3}, n{1.0}, fR0{1e-5}, a{1.0};
    double H0Box{100.0 / 2997.92458};
    double A{40.0}, s{0.04}; // The profile
};
const Vec center{0.5, 0.5, 0.5};

double radius(const Vec & x) {
    double r2 = 0.0;
    for (int d = 0; d < NDIM; d++)
        r2 += (x[d] - center[d]) * (x[d] - center[d]);
    return std::sqrt(r2);
}
// Compensated: the mass within r is A s^... r^3 exp(-r^2/2s^2) (zero total mass)
double delta_of_r(const Model & M, double r) { return M.A * std::exp(-r * r / (2 * M.s * M.s)) * (3.0 - r * r / (M.s * M.s)); }

// The uniform solve on N^3 cells: PhiF on every cell, gathered to all tasks (index (ix N + iy) N + iz)
std::vector<double> uniform_solution(const Model & M, int N, int * vcycles = nullptr) {
    FFTWGrid<NDIM> delta(N, 1, 1), phi;
    const long long x0 = delta.get_local_x_start();
    for (auto && ri : delta.get_real_range()) {
        auto c = delta.get_coord_from_index(ri);
        Vec x{(c[0] + x0 + 0.5) / N, (c[1] + 0.5) / N, (c[2] + 0.5) / N};
        delta.set_real_from_index(ri, delta_of_r(M, radius(x)));
    }
    FofrSolverCosmology<NDIM> fofr(M.OmegaM, M.n, M.fR0, M.H0Box, false);
    fofr.set_epsilon(1e-9);
    fofr.set_relative_criterion(true);
    fofr.set_ngs_steps(3, 3, 3);
    fofr.solve(M.a, delta, phi);
    if (vcycles)
        *vcycles = fofr.get_number_of_vcycles();
    std::vector<double> all(size_t(N) * N * N, 0.0);
    for (auto && ri : phi.get_real_range()) {
        auto c = phi.get_coord_from_index(ri);
        all[(size_t(c[0] + x0) * N + c[1]) * N + c[2]] = phi.get_real_from_index(ri);
    }
    FML::SumArrayOverTasks(all.data(), all.size());
    return all;
}

// The gradient of a periodic field on N^3 cells (central differences), trilinearly interpolated to x
Vec interpolated_gradient(const std::vector<double> & f, int N, const Vec & x) {
    auto F = [&](int i, int j, int k) {
        i = (i % N + N) % N, j = (j % N + N) % N, k = (k % N + N) % N;
        return f[(size_t(i) * N + j) * N + k];
    };
    auto G = [&](int i, int j, int k) {
        return Vec{0.5 * N * (F(i + 1, j, k) - F(i - 1, j, k)),
                   0.5 * N * (F(i, j + 1, k) - F(i, j - 1, k)),
                   0.5 * N * (F(i, j, k + 1) - F(i, j, k - 1))};
    };
    double t[3];
    int i0[3];
    for (int d = 0; d < 3; d++) {
        const double y = x[d] * N - 0.5;
        i0[d] = int(std::floor(y));
        t[d] = y - i0[d];
    }
    Vec g{};
    for (int c = 0; c < 8; c++) {
        const int di = c & 1, dj = (c >> 1) & 1, dk = (c >> 2) & 1;
        const double wgt = (di ? t[0] : 1 - t[0]) * (dj ? t[1] : 1 - t[1]) * (dk ? t[2] : 1 - t[2]);
        const Vec gc = G(i0[0] + di, i0[1] + dj, i0[2] + dk);
        for (int d = 0; d < 3; d++)
            g[d] += wgt * gc[d];
    }
    return g;
}

AGrid make_grid(int lmin, int lmax, double refine_radius) {
    AGrid grid(lmin, lmax, true);
    for (int pass = 0; pass < lmax - lmin; pass++) {
        for (IndexInt i = 0; i < grid.get_n_local(); i++)
            grid.set_flag(i, radius(grid.get_cell_center(grid.get_cell(i))) < refine_radius ? AGrid::REFINE : AGrid::KEEP);
        grid.adapt();
        grid.load_balance();
    }
    return grid;
}

struct Run {
    std::vector<double> phi, w;
    std::vector<Vec> force;
    FML::SOLVERS::AMRMULTIGRIDSOLVER::SolveResult result;
    double wmin{0.0};
};
Run amr_solve(const Model & M, const AGrid & grid, bool verbose = false, double eps = 1e-11) {
    std::vector<double> delta(grid.get_n_local());
    for (IndexInt i = 0; i < grid.get_n_local(); i++)
        delta[i] = delta_of_r(M, radius(grid.get_cell_center(grid.get_cell(i))));
    AMRFofrSolverCosmology<NDIM> fofr(M.OmegaM, M.n, M.fR0, M.H0Box, verbose);
    fofr.set_epsilon(eps);
    fofr.set_relative_criterion(true);
    Run r;
    r.result = fofr.solve(M.a, grid, delta, r.phi, &r.force);
    r.w = fofr.get_field();
    r.wmin = 1e300;
    for (auto x : r.w)
        r.wmin = std::min(r.wmin, x);
    FML::MinOverTasks(&r.wmin);
    return r;
}

int main(int argc, char ** argv) {
    // 1. Uniform grid: = FofrSolverCosmology
    for (double n : {1.0, 2.0}) {
        Model M;
        M.n = n;
        const int level = 5, N = 1 << level;
        auto grid = make_grid(level, level, 0.0);
        auto run = amr_solve(M, grid);
        const auto ref = uniform_solution(M, N);
        double d2 = 0.0, p2 = 0.0;
        for (IndexInt i = 0; i < grid.get_n_local(); i++) {
            const auto x = grid.get_cell_center(grid.get_cell(i));
            const int ix = int(x[0] * N), iy = int(x[1] * N), iz = int(x[2] * N);
            const double pu = ref[(size_t(ix) * N + iy) * N + iz];
            d2 += (run.phi[i] - pu) * (run.phi[i] - pu);
            p2 += pu * pu;
        }
        FML::SumOverTasks(&d2);
        FML::SumOverTasks(&p2);
        std::ostringstream os;
        os << "n = " << n << ", uniform 32^3: AMRFofrSolverCosmology = FofrSolverCosmology to " << std::setprecision(3)
           << std::sqrt(d2 / p2) << " (rms; " << run.result.iterations << " V-cycles, f_R/f_R_bar min " << run.wmin << ")";
        check(run.result.converged() and std::sqrt(d2 / p2) < 1e-8, os.str());
    }

    // 2. Refined grids against a fine uniform solve: radial fifth force within 3 s, in units of its maximum
    {
        Model M;
        const int Nref = argc > 1 ? std::atoi(argv[1]) : 128;
        int vref = 0;
        const auto ref = uniform_solution(M, Nref, &vref);
        const double rmax = 3.0 * M.s;
        auto error = [&](const AGrid & grid, const Run & run, double & emax, double & fmax_out) {
            double e2 = 0.0, vol = 0.0, fmax = 0.0;
            emax = 0.0;
            std::vector<std::pair<double, double>> fr;
            for (IndexInt i = 0; i < grid.get_n_local(); i++) {
                const auto x = grid.get_cell_center(grid.get_cell(i));
                const double r = radius(x);
                if (r > rmax or r == 0.0)
                    continue;
                const auto gref = interpolated_gradient(ref, Nref, x);
                double fa = 0.0, fb = 0.0;
                for (int d = 0; d < NDIM; d++) {
                    fa += run.force[i][d] * (x[d] - center[d]) / r;
                    fb += gref[d] * (x[d] - center[d]) / r;
                }
                fr.push_back({fa, fb});
                fmax = std::max(fmax, std::abs(fb));
            }
            FML::MaxOverTasks(&fmax);
            for (IndexInt i = 0, k = 0; i < grid.get_n_local(); i++) {
                const auto & c = grid.get_cell(i);
                const double r = radius(grid.get_cell_center(c));
                if (r > rmax or r == 0.0)
                    continue;
                const double v = std::ldexp(1.0, -NDIM * c.level);
                const double e = (fr[k].first - fr[k].second) / fmax;
                k++;
                e2 += v * e * e;
                vol += v;
                emax = std::max(emax, std::abs(e));
            }
            FML::SumOverTasks(&e2);
            FML::SumOverTasks(&vol);
            FML::MaxOverTasks(&emax);
            fmax_out = fmax;
            return std::sqrt(e2 / vol);
        };
        double e[3], em[3], fmax = 0.0;
        double wcore = 0.0;
        const int lmins[3] = {3, 4, 4}, lmaxs[3] = {5, 6, 4};
        for (int k = 0; k < 3; k++) {
            auto grid = make_grid(lmins[k], lmaxs[k], 0.2);
            auto run = amr_solve(M, grid, k == 0);
            e[k] = error(grid, run, em[k], fmax);
            if (k == 1)
                wcore = run.wmin;
            if (FML::ThisTask == 0)
                std::cout << "  levels " << lmins[k] << "-" << lmaxs[k] << ": fifth-force error rms " << std::scientific
                          << std::setprecision(3) << e[k] << " max " << em[k] << " (units of the peak force " << fmax
                          << "), " << run.result.iterations << " V-cycles, f_R/f_R_bar min " << run.wmin
                          << std::defaultfloat << "\n";
            double checksum = 0.0;
            for (IndexInt i = 0; i < grid.get_n_local(); i++)
                checksum += run.w[i] * std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
            FML::SumOverTasks(&checksum);
            if (FML::ThisTask == 0)
                std::cout << "  checksum " << std::setprecision(15) << checksum << std::setprecision(6) << "\n";
            if (not run.result.converged())
                nfail++;
        }
        const double order = std::log2(e[0] / e[1]);
        std::ostringstream os;
        os << "refined grids against uniform " << Nref << "^3 (" << vref << " V-cycles): error 3-5 " << std::setprecision(3)
           << e[0] << ", 4-6 " << e[1] << " (order " << order << "); uniform 4 (no refinement) " << e[2]
           << "; screened core f_R/f_R_bar = " << wcore;
        check(order > 1.6 and e[1] < 0.02 and e[1] < 0.2 * e[2], os.str());
    }

    // 3. Deep screening: |f_R0| = 1e-6 at a = 0.3 (|f_R_bar| = 6.5e-9), a dense halo
    for (double n : {1.0, 2.0}) {
        Model M;
        M.fR0 = 1e-6;
        M.a = 0.3;
        M.n = n;
        M.A = 400.0;
        M.s = 0.02;
        auto grid = make_grid(4, n == 1.0 ? 7 : 6, 0.1);
        auto run = amr_solve(M, grid, std::getenv("FOFR_VERBOSE") != nullptr, 1e-8);
        long long nbad = 0;
        for (auto x : run.w)
            nbad += not(x > 0.0 and std::isfinite(x));
        FML::SumOverTasks(&nbad);
        std::ostringstream os;
        os << "n = " << n << ", |f_R0| = 1e-6, a = 0.3, levels 4-" << (n == 1.0 ? 7 : 6) << ": converged in " << run.result.iterations
           << " V-cycles, f_R/f_R_bar min " << std::setprecision(3) << run.wmin << ", " << nbad << " leaves not positive";
        check(run.result.converged() and nbad == 0 and run.wmin < 0.1, os.str());
    }

    // 4. The screened cutoff
    {
        struct Case {
            std::string name;
            Model M;
            int lmin, lmax;
            double refine_radius, aprev;
        };
        Model F5;
        Model F6;
        F6.fR0 = 1e-6;
        F6.a = 0.3;
        F6.A = 400.0;
        F6.s = 0.02;
        const std::vector<Case> cases{{"F5, a = 1, levels 4-7", F5, 4, 7, 0.2, 0.97}, {"F6, a = 0.3, levels 4-7", F6, 4, 7, 0.1, 0.29}};
        for (const auto & C : cases) {
            auto grid = make_grid(C.lmin, C.lmax, C.refine_radius);
            std::vector<double> delta(grid.get_n_local());
            for (IndexInt i = 0; i < grid.get_n_local(); i++)
                delta[i] = delta_of_r(C.M, radius(grid.get_cell_center(grid.get_cell(i))));
            // The previous field, then the solve at a with a cutoff (0: full)
            auto solve_with = [&](double cutoff, std::vector<Vec> & force, double & seconds, int & vcycles, long long & nfixed) {
                AMRFofrSolverCosmology<NDIM> fofr(C.M.OmegaM, C.M.n, C.M.fR0, C.M.H0Box, false);
                fofr.set_epsilon(1e-8);
                fofr.set_relative_criterion(true);
                std::vector<double> phi;
                fofr.solve(C.aprev, grid, delta, phi);
                fofr.set_screened_cutoff(cutoff);
                const auto t0 = std::chrono::steady_clock::now();
                auto res = fofr.solve(C.M.a, grid, delta, phi, &force);
                seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                vcycles = res.iterations;
                nfixed = fofr.get_number_of_fixed_leaves();
                return res.converged();
            };
            std::vector<Vec> ffull;
            double tfull;
            int vfull;
            long long nf;
            solve_with(0.0, ffull, tfull, vfull, nf);
            // The peak radial fifth force (r < 3 s)
            double fmax = 0.0;
            for (IndexInt i = 0; i < grid.get_n_local(); i++) {
                const double r = radius(grid.get_cell_center(grid.get_cell(i)));
                if (r < 3 * C.M.s)
                    fmax = std::max(fmax, std::sqrt(ffull[i][0] * ffull[i][0] + ffull[i][1] * ffull[i][1] + ffull[i][2] * ffull[i][2]));
            }
            FML::MaxOverTasks(&fmax);
            long long nleaves = grid.get_n_local();
            FML::SumOverTasks(&nleaves);
            if (FML::ThisTask == 0)
                std::cout << "  screened cutoff, " << C.name << " (" << nleaves << " leaves): full solve " << vfull
                          << " V-cycles, " << std::setprecision(3) << tfull << " s\n";
            for (double cutoff : {1e-1, 1e-2, 1e-3}) {
                std::vector<Vec> f;
                double t;
                int v;
                long long nfixed;
                const bool ok = solve_with(cutoff, f, t, v, nfixed);
                double e2 = 0.0, vol = 0.0, emax = 0.0;
                for (IndexInt i = 0; i < grid.get_n_local(); i++) {
                    const auto & c = grid.get_cell(i);
                    const double vl = std::ldexp(1.0, -NDIM * c.level);
                    double e = 0.0;
                    for (int d = 0; d < NDIM; d++)
                        e += (f[i][d] - ffull[i][d]) * (f[i][d] - ffull[i][d]);
                    e = std::sqrt(e) / fmax;
                    e2 += vl * e * e;
                    vol += vl;
                    emax = std::max(emax, e);
                }
                FML::SumOverTasks(&e2);
                FML::SumOverTasks(&vol);
                FML::MaxOverTasks(&emax);
                std::ostringstream os;
                os << C.name << ", screened cutoff " << cutoff << ": " << nfixed << " leaves fixed, " << v << " V-cycles, "
                   << std::setprecision(3) << t << " s (full " << tfull << " s); fifth force vs the full solve: rms "
                   << std::sqrt(e2 / vol) << " max " << emax << " (of the peak force)";
                check(ok and std::sqrt(e2 / vol) < 1e-3, os.str());
            }
        }
    }

    if (FML::ThisTask == 0)
        std::cout << "\n" << (nfail == 0 ? "All tests passed" : std::to_string(nfail) + " tests FAILED") << "\n";
    return nfail == 0 ? 0 : 1;
}
