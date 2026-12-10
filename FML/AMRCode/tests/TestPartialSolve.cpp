#include <FML/AdaptiveMPIGrid/AdaptiveMPIGrid.h>
#include <FML/Global/Global.h>
#include <FML/MultigridSolver/AMRDGPSolver.h>
#include <FML/MultigridSolver/AMRMultiGridSolver.h>

#include <cmath>

//==========================================================================================
// Test of the partial solve of AMRMultiGridSolver (solve(eq, min_active_level)), used for
// subcycling in AMRNBody:
//  1. Full solve of D^2 phi = delta on a grid refined around a peak (levels 4-7).
//  2. Scramble phi on the leaves at level >= L and do a partial solve: the fixed (coarser)
//     leaves must be untouched and the result must equal the full solution.
//  3. The partial solve must take about as many V-cycles as the full solve.
//  4. Two solvers sharing one hierarchy (AMRMultiGridHierarchy) give the same solutions, to the last
//     bit, as solvers with their own hierarchies, also after the other one has solved (full and partial
//     solves; the sets of unknowns of partial solves are cached in the hierarchy).
//  5. A compact hierarchy (only the cells near the refinement on the levels above the base level) gives
//     the same solutions as a full one in a sequence of full and partial solves with changing sources
//     (full solves to the last bit, partial ones up to round-off) and uses less memory.
//  6. The same with set_subtract_mean_residual (Poisson) and with the DGP equation (gradient field: the
//     Hessian, standard and plaquette cross stencil) on compact hierarchies built for its stencil: the
//     solutions agree with those on a full hierarchy (up to a constant) to the convergence tolerance.
// Run: mpirun -np N ./testpartial   (the checksums must not depend on N)
//==========================================================================================

using namespace FML::GRID;
using namespace FML::SOLVERS::AMRMULTIGRIDSOLVER;

int main() {
    constexpr int NDIM = 3;
    using Grid = AdaptiveMPIGrid<NDIM, double>;
    const int levelmin = 4, levelmax = 7;
    const std::array<double, 3> center{0.43, 0.51, 0.56};
    const double sigma = 0.04;
    auto r2 = [&](const std::array<double, 3> & x) {
        double s = 0.0;
        for (int d = 0; d < 3; d++) {
            double dx = x[d] - center[d];
            dx -= std::round(dx);
            s += dx * dx;
        }
        return s;
    };

    Grid grid(levelmin, levelmax, {true, true, true});
    for (int pass = 0; pass < levelmax - levelmin; pass++) {
        for (IndexInt i = 0; i < grid.get_n_local(); i++) {
            const auto & c = grid.get_cell(i);
            const double radius = 0.25 / (1 << (c.level - levelmin));
            grid.set_flag(i, std::sqrt(r2(grid.get_cell_center(c))) < radius ? Grid::REFINE : Grid::KEEP);
        }
        grid.adapt();
        grid.load_balance();
    }

    // A compensated source with zero volume-weighted mean
    const IndexInt n = grid.get_n_local();
    std::vector<double> delta(n);
    double mean = 0.0;
    for (IndexInt i = 0; i < n; i++) {
        const auto & c = grid.get_cell(i);
        const double q = r2(grid.get_cell_center(c)) / (2 * sigma * sigma);
        delta[i] = std::exp(-q) * (3.0 - 2.0 * q);
        mean += delta[i] * std::ldexp(1.0, -NDIM * c.level);
    }
    FML::SumOverTasks(&mean);
    for (auto & d : delta)
        d -= mean;

    AMRMultiGridSolver<NDIM> solver(grid, -1, false);
    int id = solver.add_external_field(delta);
    AMREquation<NDIM> eq = [id](const AMRMultiGridSolver<NDIM> & sol, int level, IndexInt i) {
        auto [lap, dlap] = sol.get_laplacian(level, i);
        return std::pair<double, double>{lap - sol.get_external_field(id, level, i), dlap};
    };
    // Absolute residual criterion: the partial solves start from a scrambled guess with a large residual
    solver.set_convergence_criterion_residual(true);
    solver.set_epsilon(1e-11);
    solver.set_maxsteps(50);
    solver.set_subtract_mean_residual(true);
    auto rfull = solver.solve(eq);
    const std::vector<double> phi_full = solver.get_solution();

    // Mean residual reduction per V-cycle
    auto rate = [](const SolveResult & r) { return std::pow(r.residual / r.initial_residual, 1.0 / r.iterations); };
    int nfail = 0;
    for (int L = levelmin + 1; L <= levelmax; L++) {
        // Scramble the unknowns
        std::vector<double> guess = phi_full;
        long long nactive = 0;
        for (IndexInt i = 0; i < n; i++)
            if (grid.get_cell(i).level >= L) {
                guess[i] += 0.3 * std::sin(17.0 * i + L);
                nactive++;
            }
        FML::SumOverTasks(&nactive);
        solver.set_initial_guess(guess);
        auto r = solver.solve(eq, L);
        const auto & phi = solver.get_solution();
        double maxerr_active = 0.0, maxchange_fixed = 0.0, maxphi = 0.0;
        for (IndexInt i = 0; i < n; i++) {
            maxphi = std::max(maxphi, std::abs(phi_full[i]));
            if (grid.get_cell(i).level >= L)
                maxerr_active = std::max(maxerr_active, std::abs(phi[i] - phi_full[i]));
            else
                maxchange_fixed = std::max(maxchange_fixed, std::abs(phi[i] - guess[i]));
        }
        FML::MaxOverTasks(&maxerr_active);
        FML::MaxOverTasks(&maxchange_fixed);
        FML::MaxOverTasks(&maxphi);
        const bool ok = r.converged() and maxchange_fixed == 0.0 and maxerr_active < 1e-9 * maxphi and rate(r) < 0.25;
        nfail += not ok;
        if (FML::ThisTask == 0)
            std::cout << "Partial solve L = " << L << " (" << nactive << " unknown leaves): " << r.iterations
                       << " V-cycles, reduction " << rate(r) << " per cycle (full solve " << rate(rfull) << "), max|phi - phi_full| / max|phi| = "
                      << maxerr_active / maxphi << ", fixed cells changed by " << maxchange_fixed
                      << (ok ? "  OK" : "  FAIL") << "\n";
    }

    // 4. A shared hierarchy: another equation (D^2 psi = 2 delta) solved first on the same hierarchy
    {
        auto solve_both = [&](AMRMultiGridSolver<NDIM> & s, double scale) {
            std::vector<double> src = delta;
            for (auto & d : src)
                d *= scale;
            const int sid = s.add_external_field(src);
            AMREquation<NDIM> e = [sid](const AMRMultiGridSolver<NDIM> & sol, int level, IndexInt i) {
                auto [lap, dlap] = sol.get_laplacian(level, i);
                return std::pair<double, double>{lap - sol.get_external_field(sid, level, i), dlap};
            };
            s.set_convergence_criterion_residual(true);
            s.set_epsilon(1e-11);
            s.set_maxsteps(50);
            s.set_subtract_mean_residual(true);
            s.solve(e);
            std::vector<double> full = s.get_solution(), guess = full;
            for (IndexInt i = 0; i < n; i++)
                if (grid.get_cell(i).level >= levelmin + 2)
                    guess[i] += 0.3 * std::sin(5.0 * i);
            s.set_initial_guess(guess);
            s.solve(e, levelmin + 2);
            return std::pair<std::vector<double>, std::vector<double>>{full, s.get_solution()};
        };
        auto h = std::make_shared<const AMRMultiGridHierarchy<NDIM>>(grid);
        AMRMultiGridSolver<NDIM> other(h, false), shared(h, false), own(grid, -1, false);
        solve_both(other, 2.0);
        const auto rshared = solve_both(shared, 1.0);
        const auto rown = solve_both(own, 1.0);
        int same = rshared.first == rown.first and rshared.second == rown.second;
        FML::MinOverTasks(&same);
        const double mem_shared = shared.memory_usage(false)["total"], mem_own = own.memory_usage()["total"];
        const bool ok = same and mem_shared < 0.5 * mem_own;
        nfail += not ok;
        if (FML::ThisTask == 0)
            std::cout << "Shared hierarchy: solutions " << (same ? "identical" : "DIFFER")
                      << " to those with an own hierarchy, " << "memory of the second solver " << mem_shared / mem_own
                      << " of a solver with its own hierarchy" << (ok ? "  OK" : "  FAIL") << "\n";
    }

    // 5. A compact hierarchy
    {
        auto hfull = std::make_shared<const AMRMultiGridHierarchy<NDIM>>(grid, -1, false);
        auto hcompact = std::make_shared<const AMRMultiGridHierarchy<NDIM>>(grid, -1, true);
        AMRMultiGridSolver<NDIM> sf(hfull, false), sc(hcompact, false);
        const int idf = sf.add_external_field(delta), idc = sc.add_external_field(delta);
        auto poisson = [](int sid) {
            return AMREquation<NDIM>([sid](const AMRMultiGridSolver<NDIM> & sol, int level, IndexInt i) {
                auto [lap, dlap] = sol.get_laplacian(level, i);
                return std::pair<double, double>{lap - sol.get_external_field(sid, level, i), dlap};
            });
        };
        // A non-trivial initial guess (the coarse levels must be set from it)
        std::vector<double> guess(n);
        for (IndexInt i = 0; i < n; i++)
            guess[i] = 1e-3 * std::sin(7.0 * i);
        for (auto * s : {&sf, &sc}) {
            s->set_convergence_criterion_residual(true);
            s->set_epsilon(1e-10);
            s->set_maxsteps(50);
            s->set_initial_guess(guess);
        }
        bool ok = true;
        int step = 0;
        for (int L : {0, levelmax, levelmax - 1, levelmax, levelmin + 1, 0, levelmax, levelmax - 1, 0}) {
            // A changing source with zero mean
            std::vector<double> d(n);
            double dmean = 0.0;
            for (IndexInt i = 0; i < n; i++) {
                d[i] = delta[i] * (1.0 + 0.1 * step + 0.05 * std::sin(3.0 * i + step));
                dmean += d[i] * std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
            }
            FML::SumOverTasks(&dmean);
            for (auto & x : d)
                x -= dmean;
            sf.set_external_field(idf, d);
            sc.set_external_field(idc, d);
            const auto rf = L > 0 ? sf.solve(poisson(idf), L) : sf.solve(poisson(idf));
            const auto rc = L > 0 ? sc.solve(poisson(idc), L) : sc.solve(poisson(idc));
            double maxdiff = 0.0, maxphi = 0.0;
            for (IndexInt i = 0; i < n; i++) {
                maxdiff = std::max(maxdiff, std::abs(sf.get_solution()[i] - sc.get_solution()[i]));
                maxphi = std::max(maxphi, std::abs(sf.get_solution()[i]));
            }
            FML::MaxOverTasks(&maxdiff);
            FML::MaxOverTasks(&maxphi);
            const bool good = rf.converged() and rc.converged() and (L > 0 ? maxdiff <= 1e-12 * maxphi : maxdiff == 0.0);
            ok = ok and good;
            if (FML::ThisTask == 0)
                std::cout << "Compact hierarchy, " << (L > 0 ? "partial solve L = " + std::to_string(L) : std::string("full solve"))
                          << ": " << rc.iterations << " V-cycles (full hierarchy " << rf.iterations
                          << "), max|phi - phi_full| / max|phi| = " << maxdiff / maxphi << (good ? "  OK" : "  FAIL") << "\n";
            step++;
        }
        const double mc = sc.memory_usage()["total"], mf = sf.memory_usage()["total"];
        ok = ok and mc < mf;
        nfail += not ok;
        if (FML::ThisTask == 0)
            std::cout << "Compact hierarchy: memory " << mc / mf << " of the full one" << (ok ? "  OK" : "  FAIL") << "\n";
    }

    // 6. Compact hierarchies with set_subtract_mean_residual and the gradient field (DGP)
    {
        // DGP in the units of AMRDGPSolverCosmology at a = 1 (Omega_M = 0.3, rcH0 = 1, normal branch); a source with
        // a peak of delta ~ 300 (much stronger sources stall the solve on either hierarchy: no solution where the
        // discriminant is clamped)
        const double OmegaM = 0.3, rcH0 = 1.0, a = 1.0, H0Box = 128.0 / 2997.92458;
        const double E = 1.0, dlnE = -1.5 * OmegaM;
        const double beta = 1.0 + 2.0 * rcH0 * E * (1.0 + dlnE / 3.0);
        struct Case {
            std::string name;
            int radius;
            std::string stencil; // "" : Poisson
        };
        for (const Case & cs : {Case{"Poisson, mean residual subtracted", 1, ""},
                                Case{"DGP, standard cross stencil", 3, "standard"},
                                Case{"DGP, plaquette cross stencil", 4, "plaquette"}}) {
            const bool isdgp = not cs.stencil.empty();
            auto hfull = std::make_shared<const AMRMultiGridHierarchy<NDIM>>(grid, -1, false);
            auto hcompact = std::make_shared<const AMRMultiGridHierarchy<NDIM>>(grid, -1, true, cs.radius);
            AMRMultiGridSolver<NDIM> sf(hfull, false), sc(hcompact, false);
            AMRDGPSolverCosmology<NDIM> D(OmegaM, rcH0, beta, H0Box, false);
            if (isdgp)
                D.set_cross_stencil(cs.stencil);
            const int idf = sf.add_external_field(delta), idc = sc.add_external_field(delta);
            for (auto * s : {&sf, &sc}) {
                s->set_convergence_criterion_residual(true);
                s->set_maxsteps(60);
                s->set_subtract_mean_residual(true);
                if (isdgp) {
                    s->set_gradient_field(true);
                    s->set_face_difference_field(cs.stencil == "plaquette");
                }
                s->set_initial_guess(0.0);
            }
            auto equation = [&](int sid) {
                if (isdgp)
                    return D.get_equation(a, sid);
                return AMREquation<NDIM>([sid](const AMRMultiGridSolver<NDIM> & sol, int level, IndexInt i) {
                    auto [lap, dlap] = sol.get_laplacian(level, i);
                    return std::pair<double, double>{lap - sol.get_external_field(sid, level, i), dlap};
                });
            };
            bool ok = true;
            double worst = 0.0;
            int step = 0, itf = 0, itc = 0;
            for (int L : {0, levelmax, levelmax - 1, levelmin + 1, 0, levelmax}) {
                // A changing source; for DGP with a non-zero mean (the mean residual takes it out)
                std::vector<double> d(n);
                for (IndexInt i = 0; i < n; i++)
                    d[i] = (isdgp ? 100.0 : 1.0) * delta[i] * (1.0 + 0.1 * step + 0.05 * std::sin(3.0 * i + step)) +
                           (isdgp ? 0.2 : 0.0);
                sf.set_external_field(idf, d);
                sc.set_external_field(idc, d);
                double rms = 0.0;
                for (IndexInt i = 0; i < n; i++)
                    rms += d[i] * d[i] * std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
                FML::SumOverTasks(&rms);
                const double eps = 1e-11 * (isdgp ? OmegaM * a / beta : 1.0) * std::sqrt(rms);
                sf.set_epsilon(eps);
                sc.set_epsilon(eps);
                const auto rf = L > 0 ? sf.solve(equation(idf), L) : sf.solve(equation(idf));
                const auto rc = L > 0 ? sc.solve(equation(idc), L) : sc.solve(equation(idc));
                itf += rf.iterations;
                itc += rc.iterations;
                // Up to a constant
                double mf = 0.0, mc = 0.0;
                for (IndexInt i = 0; i < n; i++) {
                    const double v = std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
                    mf += sf.get_solution()[i] * v;
                    mc += sc.get_solution()[i] * v;
                }
                FML::SumOverTasks(&mf);
                FML::SumOverTasks(&mc);
                double maxdiff = 0.0, maxphi = 0.0;
                for (IndexInt i = 0; i < n; i++) {
                    maxdiff = std::max(maxdiff, std::abs(sf.get_solution()[i] - mf - sc.get_solution()[i] + mc));
                    maxphi = std::max(maxphi, std::abs(sf.get_solution()[i] - mf));
                }
                FML::MaxOverTasks(&maxdiff);
                FML::MaxOverTasks(&maxphi);
                const bool good = rf.converged() and rc.converged() and maxdiff <= 1e-9 * maxphi;
                worst = std::max(worst, maxdiff / maxphi);
                ok = ok and good;
                if (FML::ThisTask == 0)
                    std::cout << "Compact hierarchy, " << cs.name << ", "
                              << (L > 0 ? "partial solve L = " + std::to_string(L) : std::string("full solve")) << ": "
                              << rc.iterations << " V-cycles (full hierarchy " << rf.iterations << "), residual "
                              << rc.residual / eps << " eps (initial " << rc.initial_residual / eps << ", full hierarchy "
                              << rf.residual / eps << "), max|phi - phi_full| / max|phi| = " << maxdiff / maxphi
                              << (good ? "  OK" : "  FAIL") << "\n";
                step++;
            }
            const double mc = sc.memory_usage()["total"], mf = sf.memory_usage()["total"];
            ok = ok and mc < mf and itc <= itf + 6;
            nfail += not ok;
            if (FML::ThisTask == 0)
                std::cout << "Compact hierarchy, " << cs.name << ": memory " << mc / mf << " of the full one, " << itc
                          << " V-cycles in all (full hierarchy " << itf << "), worst difference " << worst
                          << (ok ? "  OK" : "  FAIL") << "\n";
        }
    }

    double checksum = 0.0;
    for (IndexInt i = 0; i < n; i++)
        checksum += phi_full[i] * std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
    FML::SumOverTasks(&checksum);
    const auto nglobal = grid.get_n_global(); // collective
    if (FML::ThisTask == 0)
        std::cout << "Leaves: " << nglobal << "  checksum " << std::setprecision(12) << checksum << "\n"
                  << (nfail ? "FAILED\n" : "ALL OK\n");
    return nfail;
}
