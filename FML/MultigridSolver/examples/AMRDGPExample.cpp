#include <FML/AdaptiveMPIGrid/AdaptiveMPIGrid.h>
#include <FML/Global/Global.h>
#include <FML/MultigridSolver/AMRDGPSolver.h>

#include <iomanip>
#include <sstream>
#include <string>

//==========================================================================================
// The DGP fifth force on an adaptively refined grid (AMRDGPSolverCosmology) for a spherical,
// compensated overdensity, where the equation has an exact solution (Vainshtein screening):
//
//   M(r) = int_0^r delta r'^2 dr' = A r^3 exp(-r^2 / 2s^2)   (zero total mass: periodic box is fine)
//   delta(r) = A exp(-r^2 / 2s^2) (3 - r^2 / s^2)
//   r^2 phi' + (2/alpha) r phi'^2 = OmegaM a M / beta
//   => phi'(r) = (alpha r / 4) [ sqrt(1 + 8 OmegaM a M / (alpha beta r^3)) - 1 ]
//
// The linear (unscreened) force is OmegaM a M / (beta r^2). The test compares the radial fifth force
// of the AMR solution with the exact one, with the uniform grids at the coarsest and finest level,
// and checks second order convergence. Run: mpirun -np 4 ./amrdgp
//==========================================================================================

using namespace FML::GRID;
constexpr int NDIM = 3;
using Grid = AdaptiveMPIGrid<NDIM, double>;
using Vec = std::array<double, NDIM>;

static int nfail = 0;

// Model and profile
// (OmegaM a / (beta alpha) < 1/3 as for DGP in a cosmology: with delta >= -1 the discriminant is then positive)
const double OmegaM = 1.0, a_scale = 1.0, beta = 2.2, rcH0 = 2.0, H0Box = 1.0;
const double alpha = 3.0 * beta * std::pow(a_scale, 4) / (rcH0 * rcH0);
const double A = 5.0, s = 0.05;
const Vec center{0.5, 0.5, 0.5};

double radius(const Vec & x) {
    double r2 = 0.0;
    for (int d = 0; d < NDIM; d++)
        r2 += (x[d] - center[d]) * (x[d] - center[d]);
    return std::sqrt(r2);
}
double delta_of_r(double r) { return A * std::exp(-r * r / (2 * s * s)) * (3.0 - r * r / (s * s)); }
double force_exact(double r) {
    return alpha * r / 4.0 * (std::sqrt(1.0 + 8.0 * OmegaM * a_scale * A * std::exp(-r * r / (2 * s * s)) / (alpha * beta)) - 1.0);
}
double force_linear(double r) { return OmegaM * a_scale / beta * A * r * std::exp(-r * r / (2 * s * s)); }

struct Result {
    double rms, max, linear_rms, checksum;
    int vcycles;
    double base_checksum{0.0}; // sum of vol * |D phi|^2 over the unrefined base-level leaves away from the object
    double seconds{0.0};
};

Result run(int levelmin, int levelmax, double refine_radius, bool verbose, std::string stencil = "standard", int truncation = -1) {
    Grid grid(levelmin, levelmax, true);
    for (int pass = 0; pass < levelmax - levelmin; pass++) {
        for (IndexInt i = 0; i < grid.get_n_local(); i++)
            grid.set_flag(i, radius(grid.get_cell_center(grid.get_cell(i))) < refine_radius ? Grid::REFINE : Grid::KEEP);
        grid.adapt();
        grid.load_balance();
    }
    if (verbose)
        grid.info();

    std::vector<double> delta(grid.get_n_local());
    for (IndexInt i = 0; i < grid.get_n_local(); i++)
        delta[i] = delta_of_r(radius(grid.get_cell_center(grid.get_cell(i))));

    AMRDGPSolverCosmology<NDIM> dgp(OmegaM, rcH0, beta, H0Box, verbose);
    dgp.set_epsilon(1e-9);
    dgp.set_relative_criterion(true);
    dgp.set_cross_stencil(stencil);
    dgp.set_truncation_level(truncation);
    std::vector<double> phi;
    std::vector<Vec> force;
    const double t0 = MPI_Wtime();
    auto result = dgp.solve(a_scale, grid, delta, phi, &force);
    const double seconds = MPI_Wtime() - t0;
    if (not result.converged())
        nfail++;

    // Radial force (of the field phi = potential / 0.5) vs the exact one, within 3 s of the center
    const double fmax = force_exact(s); // about the peak
    double err2 = 0.0, errmax = 0.0, vol = 0.0, lin2 = 0.0, checksum = 0.0;
    for (IndexInt i = 0; i < grid.get_n_local(); i++) {
        const auto & c = grid.get_cell(i);
        const auto x = grid.get_cell_center(c);
        const double r = radius(x);
        const double v = std::ldexp(1.0, -NDIM * c.level);
        checksum += v * phi[i] * phi[i];
        if (r > 3 * s or r == 0.0)
            continue;
        double fr = 0.0;
        for (int d = 0; d < NDIM; d++)
            fr += force[i][d] / 0.5 * (x[d] - center[d]) / r;
        const double e = (fr - force_exact(r)) / fmax;
        err2 += v * e * e;
        lin2 += v * std::pow((force_linear(r) - force_exact(r)) / fmax, 2);
        vol += v;
        errmax = std::max(errmax, std::abs(e));
    }
    FML::SumOverTasks(&err2);
    FML::SumOverTasks(&vol);
    FML::MaxOverTasks(&errmax);
    FML::SumOverTasks(&checksum);
    FML::SumOverTasks(&lin2);
    double base = 0.0;
    for (IndexInt i = 0; i < grid.get_n_local(); i++) {
        const auto & c = grid.get_cell(i);
        if (c.level == levelmin and radius(grid.get_cell_center(c)) > refine_radius + 0.1)
            for (int d = 0; d < NDIM; d++)
                base += std::ldexp(1.0, -NDIM * c.level) * force[i][d] * force[i][d];
    }
    FML::SumOverTasks(&base);
    Result r{std::sqrt(err2 / vol), errmax, std::sqrt(lin2 / vol), checksum, result.iterations};
    r.base_checksum = base;
    r.seconds = seconds;
    return r;
}

// Level truncation at T against a full solve on the grid refined only up to T: the field on the leaves both grids have
// (the leaves at levels <= T of the truncated run): phi up to a constant, max difference in units of the range of phi
// (one task: the leaves are looked up in the other grid)
double truncation_consistency(int levelmin, int levelmax, int T, double refine_radius) {
    auto make = [&](int lmax) {
        Grid grid(levelmin, lmax, true);
        for (int pass = 0; pass < lmax - levelmin; pass++) {
            for (IndexInt i = 0; i < grid.get_n_local(); i++)
                grid.set_flag(i, radius(grid.get_cell_center(grid.get_cell(i))) < refine_radius ? Grid::REFINE : Grid::KEEP);
            grid.adapt();
            grid.load_balance();
        }
        return grid;
    };
    auto solve = [&](const Grid & grid, const std::vector<double> & delta, int truncation, std::vector<double> & phi) {
        AMRDGPSolverCosmology<NDIM> dgp(OmegaM, rcH0, beta, H0Box, false);
        dgp.set_epsilon(1e-11);
        dgp.set_relative_criterion(true);
        dgp.set_truncation_level(truncation);
        dgp.solve(a_scale, grid, delta, phi);
    };
    // B: the grid of A truncated at T (as the solver's own level), with the volume average of A's density
    Grid A = make(levelmax);
    Grid B = A.truncated<double>(T);
    std::vector<double> dA(A.get_n_local()), dB(B.get_n_local(), 0.0);
    for (IndexInt i = 0; i < A.get_n_local(); i++) {
        const auto & c = A.get_cell(i);
        dA[i] = delta_of_r(radius(A.get_cell_center(c)));
        const auto ref = B.find_leaf(A.get_cell_center(c));
        dB[ref.index] += dA[i] * std::ldexp(1.0, -NDIM * (c.level - B.get_cell(ref.index).level));
    }
    std::vector<double> pA, pB;
    solve(A, dA, T, pA);
    solve(B, dB, -1, pB);
    // The field on the common leaves (up to a constant: DGP fixes phi only up to one)
    std::vector<std::pair<double, double>> common; // (A, B) on the leaves of A at levels <= T
    for (IndexInt i = 0; i < A.get_n_local(); i++) {
        const auto & c = A.get_cell(i);
        if (c.level > T)
            continue;
        const auto ref = B.find_leaf(A.get_cell_center(c));
        if (ref.is_local() and B.get_cell(ref.index).level == c.level)
            common.push_back({pA[i], pB[ref.index]});
    }
    if (common.empty())
        return 1.0;
    double mean = 0.0, lo = 1e300, hi = -1e300;
    for (auto & [x, y] : common)
        mean += (x - y) / double(common.size());
    for (auto y : pB) {
        lo = std::min(lo, y);
        hi = std::max(hi, y);
    }
    double dmax = 0.0;
    for (auto & [x, y] : common)
        dmax = std::max(dmax, std::abs(x - y - mean));
    return dmax / (hi - lo);
}

int main() {
    auto print = [](std::string name, Result r) {
        if (FML::ThisTask == 0)
            std::cout << std::left << std::setw(22) << name << " force error rms " << std::scientific
                      << std::setprecision(3) << r.rms << "  max " << r.max << "  V-cycles " << r.vcycles
                      << "  checksum " << std::setprecision(12) << r.checksum << std::defaultfloat << "\n";
    };
    const double refine_radius = 0.2;
    const int lmin = 3, lmax = 6;

    auto amr = run(lmin, lmax, refine_radius, true);
    auto coarse = run(lmin, lmin, refine_radius, false);
    auto fine = run(lmax, lmax, refine_radius, false);
    auto amr2 = run(lmin + 1, lmax + 1, refine_radius, false);

    if (FML::ThisTask == 0)
        std::cout << "\nScreening: exact / linear force at r = s/2 is " << force_exact(0.5 * s) / force_linear(0.5 * s)
                  << "; the linear force is off by " << amr.linear_rms << " (rms, in units of the peak force)\n";
    print("Uniform (level " + std::to_string(lmin) + ")", coarse);
    print("Uniform (level " + std::to_string(lmax) + ")", fine);
    print("AMR (levels " + std::to_string(lmin) + "-" + std::to_string(lmax) + ")", amr);
    print("AMR (levels " + std::to_string(lmin + 1) + "-" + std::to_string(lmax + 1) + ")", amr2);
    const double order = std::log2(amr.rms / amr2.rms);
    if (FML::ThisTask == 0)
        std::cout << "Convergence order when refining every level by one: " << order << "\n";
    if (amr.rms > 1.5 * fine.rms or order < 1.7 or amr.rms > 0.02)
        nfail++;

    // The plaquette stencil of the mixed derivatives in the nonlinear term (see DGPSolver.h): also second order
    auto pamr = run(lmin, lmax, refine_radius, false, "plaquette");
    auto pamr2 = run(lmin + 1, lmax + 1, refine_radius, false, "plaquette");
    print("AMR plaquette (" + std::to_string(lmin) + "-" + std::to_string(lmax) + ")", pamr);
    print("AMR plaquette (" + std::to_string(lmin + 1) + "-" + std::to_string(lmax + 1) + ")", pamr2);
    const double porder = std::log2(pamr.rms / pamr2.rms);
    if (FML::ThisTask == 0)
        std::cout << "Convergence order with the plaquette stencil: " << porder << "\n";
    if (porder < 1.7 or pamr.rms > 0.02)
        nfail++;

    // Level truncation (Barreira, Bose & Li 2015): solve only up to a refinement level and interpolate the finer leaves.
    // At or above the finest level nothing changes; truncated at T the base-level leaves far from the object have the
    // same field as a full solve on the grid refined only up to T (the same truncated grid); the force error grows as
    // T goes down while the solve gets cheaper
    {
        auto full = run(lmin, lmax + 1, refine_radius, false);
        auto same = run(lmin, lmax + 1, refine_radius, false, "standard", lmax + 1);
        const bool identical = full.checksum == same.checksum and full.rms == same.rms;
        if (FML::ThisTask == 0)
            std::cout << "\nLevel truncation (levels " << lmin << "-" << lmax + 1 << ", full solve " << std::scientific
                      << std::setprecision(3) << full.rms << " force error, " << full.vcycles << " V-cycles, "
                      << std::defaultfloat << std::setprecision(3) << full.seconds << " s)\n"
                      << "  truncated at the finest level: " << (identical ? "identical" : "DIFFERENT") << "\n";
        if (not identical)
            nfail++;
        for (int T = lmax; T >= lmin; T--) {
            auto tr = run(lmin, lmax + 1, refine_radius, false, "standard", T);
            const double rel = FML::NTasks == 1 ? truncation_consistency(lmin, lmax + 1, T, refine_radius) : 0.0;
            if (FML::ThisTask == 0)
                std::cout << "  truncated at level " << T << ": force error rms " << std::scientific << std::setprecision(3)
                          << tr.rms << " max " << tr.max << ", " << tr.vcycles << " V-cycles, " << std::defaultfloat
                          << tr.seconds << " s" << (FML::NTasks == 1 ? "; phi on the common leaves = full solve on levels " +
                                                    std::to_string(lmin) + "-" + std::to_string(T) + " to " +
                                                    [&] { std::ostringstream os; os << std::scientific << std::setprecision(2) << rel; return os.str(); }() : std::string()) << "\n";
            if (rel > 1e-6)
                nfail++;
        }
    }

    if (FML::ThisTask == 0)
        std::cout << "\n" << (nfail == 0 ? "All tests passed" : std::to_string(nfail) + " tests FAILED") << "\n";
    return nfail == 0 ? 0 : 1;
}
