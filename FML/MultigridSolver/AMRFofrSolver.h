#ifndef AMRFOFRSOLVER_HEADER
#define AMRFOFRSOLVER_HEADER

#include <FML/AdaptiveMPIGrid/AdaptiveMPIGrid.h>
#include <FML/Global/Global.h>
#include <FML/MultigridSolver/AMRMultiGridSolver.h>
#include <FML/MultigridSolver/FofrSolver.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

//======================================================================
///
/// Hu-Sawicki f(R) gravity on an adaptively refined grid (AdaptiveMPIGrid), the AMR version of FofrSolverCosmology
/// (FofrSolver.h; Hu & Sawicki 2007, arXiv:0705.1158): the same parameters (OmegaM, n, |f_R0|, H0 Box / c), background
/// R(a) (flat LCDM without radiation, or set_background_ricci), units and returned potential
/// PhiF = a^2 |f_R| / (2 (H0 Box)^2) (total force D(PhiGR + PhiF) with PhiGR = a^2 Phi / (H0 Box)^2).
///
/// The unknown of the multigrid is w = |f_R| / |f_R_bar|(a) = PhiF / PhiF_bar (1 in the background, so a solution
/// carries over to the next time step as it is). With the flux Laplacian D^2 of AMRMultiGridSolver (box units)
///
///   D^2 w = K delta - Q [ w^(-1/(n+1)) - 1 ],   K = (1/3) 1.5 OmegaM a / PhiF_bar,   Q = 0.5 a^4 R(a) / PhiF_bar
///
/// (R(a) in units of 3 H0^2 / c^2), which is FofrSolverCosmology's equation for PhiF divided by PhiF_bar: on a uniform
/// grid the same discrete equation, and the same solution. The Gauss-Seidel update is that of Bose, Li, Barreira et al.
/// 2017 (arXiv:1611.09375): the equation in a cell (neighbours fixed; the Laplacian is affine in the cell's value,
/// lap + dlap (w' - w)) is solved exactly for u = sqrt(w). With A = lap - dlap w, c = -1/dlap and r the rest of the
/// source (K delta plus the FAS source) it is, for n = 1, the cubic
///
///   u^3 + c (Q + r - A) u - c Q = 0
///
/// which has exactly one positive root (FofrSolverCosmology::positive_cubic_root), so w > 0 on every level and after
/// every sweep. For n != 1 the cell equation is strictly decreasing in u from +inf to -inf and is solved with the
/// safeguarded Newton-bisection of FofrSolverCosmology::solve_cell_general_n. A coarse-grid correction can leave a
/// transient w <= 0; the equation then uses a tiny positive w (a huge restoring term) and the next sweep fixes it.
/// The V-cycles stop at the coarsest grid with cells no larger than 2 times the background Compton wavelength
/// (set_coarsest_cell_over_compton; AMRMultiGridSolver::set_coarsest_solve_level): on coarser grids the equation is
/// dominated by the mass term, the sweeps damp the error there anyway, and with deep wells of |f_R| (screened halos)
/// their corrections made the V-cycles stall when the Compton wavelength is below the cell size (|f_R0| = 1e-6 at
/// a = 0.3, Compton wavelength 0.84 Mpc/h in a 100 Mpc/h box: no convergence stopping at cells of 3.7 Compton
/// wavelengths or coarser; 28 V-cycles, 0.53 per V-cycle, stopping at 1.85; the same stall is seen with
/// FofrSolverCosmology on a uniform grid).
/// The coarse gradient in the coarse/fine ghost values is limited by default (set_coarse_fine_limiter: a ghost between
/// the values of positive cells, as for the dilaton; the deep wells of |f_R| next to screened halos otherwise give
/// negative ghosts).
///
///   AMRFofrSolverCosmology<3> fofr(OmegaM, nfofr, fofr0, H0Box, verbose);
///   std::vector<double> phi;                   // per local leaf of the grid
///   fofr.solve(a, grid, delta, phi);           // delta per local leaf of the grid
///   fofr.solve(a, grid, delta, phi, &force);   // also the fifth force D(PhiF) = PhiF_bar D(w) per leaf
///   fofr.get_field();                          // w of the last solve (it also starts the next solve on the same
///                                              // leaves, see set_previous_field)
///
/// For a code that keeps its own AMRMultiGridSolver (e.g. AMRCode, with partial solves) the equation and the update are
/// available as get_equation / get_update (the density as an external field of that solver).
///
//======================================================================
template <int NDIM>
class AMRFofrSolverCosmology {
  public:
    using Solver = FML::SOLVERS::AMRMULTIGRIDSOLVER::AMRMultiGridSolver<NDIM>;
    using Equation = FML::SOLVERS::AMRMULTIGRIDSOLVER::AMREquation<NDIM>;
    using Update = FML::SOLVERS::AMRMULTIGRIDSOLVER::AMRUpdateFunction<NDIM>;
    using SolveResult = FML::SOLVERS::AMRMULTIGRIDSOLVER::SolveResult;
    using SolveStatus = FML::SOLVERS::AMRMULTIGRIDSOLVER::SolveStatus;
    using IndexInt = FML::GRID::IndexInt;
    using Vec = std::array<double, NDIM>;
    /// The uniform-grid solver: the model (background, units) and the cell solves
    using Uniform = FofrSolverCosmology<NDIM, double>;

  private:
    double OmegaM{0.3};
    double nfofr{1.0};
    double fofr0{1e-5};
    /// The dimensionless number H0 * Box / c
    double H0Box{};
    bool verbose{true};
    Uniform model;

    int ngs_pre{2};
    int ngs_post{2};
    int ngs_first{0};
    int maxsteps{100};
    int coarsest_level{-1};
    bool limiter{true};
    double coarsest_cell_over_compton{2.0};
    /// Screened cutoff (0: off): refined leaves with w < this in the field to start from are not solved for
    double screened_cutoff{0.0};
    long long last_n_fixed{0};
    int truncation_level{-1};

    /// Converged when residual < epsilon, or (relative) residual < epsilon * rms(linear source K delta)
    double epsilon{1e-6};
    bool relative_criterion{false};

    /// w of the last solve, and a field to start the next solve from (per leaf of the same grid)
    std::vector<double> field;
    std::vector<double> previous_field;

    SolveResult last_result{};

  public:
    /// w below this (a transient after a coarse-grid correction) is taken as this in the equation
    static constexpr double w_floor = 1e-30;

    AMRFofrSolverCosmology(double OmegaM, double nfofr, double fofr0, double H0Box, bool verbose)
        : OmegaM(OmegaM), nfofr(nfofr), fofr0(fofr0), H0Box(H0Box), verbose(verbose),
          model(OmegaM, nfofr, fofr0, H0Box, false) {}

    /// Gauss-Seidel sweeps before and after the coarse grid correction (and on level 0 before the first V-cycle)
    void set_ngs_steps(int pre, int post, int first = 0) {
        ngs_pre = pre;
        ngs_post = post;
        ngs_first = first;
    }
    void set_epsilon(double eps) { epsilon = eps; }
    /// Converged when the rms residual is below epsilon (fiducial) or, with relative = true, below epsilon times the
    /// rms of the linear source K delta
    void set_relative_criterion(bool relative) { relative_criterion = relative; }
    void set_maxsteps(int steps) { maxsteps = steps; }
    /// The refinement level of the coarsest multigrid level (default 2)
    void set_coarsest_level(int level) { coarsest_level = level; }
    /// Limit the coarse gradient of the coarse/fine ghost values (default true, see the class description)
    void set_coarse_fine_limiter(bool limit) { limiter = limit; }
    /// The V-cycles stop at the coarsest grid with cells no larger than this times the background Compton wavelength
    /// (default 2; 0: all the levels). See the class description
    void set_coarsest_cell_over_compton(double ratio) { coarsest_cell_over_compton = ratio; }
    /// The refinement level the V-cycles stop at (AMRMultiGridSolver::set_coarsest_solve_level; -1: all the levels):
    /// the coarsest level L with 2^-L <= coarsest_cell_over_compton * Compton wavelength
    int get_coarsest_solve_level(double a) const {
        if (coarsest_cell_over_compton <= 0.0)
            return -1;
        const double hmax = coarsest_cell_over_compton * get_compton_wavelength(a);
        return hmax >= 1.0 ? -1 : int(std::ceil(-std::log2(hmax) - 1e-12));
    }
    /// Use this background Ricci scalar, R(a) c^2 / (3 H0^2), instead of flat LCDM without radiation
    void set_background_ricci(std::function<double(double)> R_over_3H02_of_a) {
        model.set_background_ricci(std::move(R_over_3H02_of_a));
    }
    /// Screened cutoff (Barreira, Bose & Li 2015, arXiv:1511.08200, sec. 5, their proposal for chameleons; default 0:
    /// off): the leaves above the base level whose w = |f_R| / |f_R_bar| in the field to start from (the previous
    /// solution) is below this are not solved for; they keep that value (Dirichlet values for the others, see
    /// AMRMultiGridSolver::solve(eq, unknown)). Deep inside screened regions the field is tiny and its gradient, the
    /// fifth force, negligible there. Needs a previous field on the same leaves (else a full solve). If the partial solve
    /// does not converge, a full solve follows
    void set_screened_cutoff(double w_threshold) { screened_cutoff = w_threshold; }
    /// Level truncation (Barreira, Bose & Li 2015; AMRMultiGridSolver::set_truncation_level; default -1: off): solve
    /// only up to this refinement level and interpolate w to the finer leaves (the screened cutoff is then not used)
    void set_truncation_level(int level) { truncation_level = level; }
    /// The number of leaves held fixed by the screened cutoff in the last solve
    long long get_number_of_fixed_leaves() const { return last_n_fixed; }
    /// The leaves to solve for with the screened cutoff: the base-level leaves, and the finer ones with w >= threshold
    /// (w per local leaf, the field to start from)
    template <class T>
    static std::vector<char> unscreened_leaves(const FML::GRID::AdaptiveMPIGrid<NDIM, T> & grid,
                                               const std::vector<double> & w,
                                               double threshold) {
        std::vector<char> unknown(grid.get_n_local(), 1);
        for (IndexInt i = 0; i < grid.get_n_local(); i++)
            if (grid.get_cell(i).level > grid.get_levelmin() and w[i] < threshold)
                unknown[i] = 0;
        return unknown;
    }
    int get_number_of_vcycles() const { return last_result.iterations; }
    SolveResult get_solve_result() const { return last_result; }

    /// The field w = |f_R| / |f_R_bar| of the last solve (per local leaf)
    const std::vector<double> & get_field() const { return field; }
    /// Start the next solve from this field w (per local leaf of the grid of the next solve; the default is the field
    /// of the last solve if the number of leaves matches, else the background w = 1)
    void set_previous_field(const std::vector<double> & w) { previous_field = w; }

    /// The background |f_R|(a) and PhiF_bar = a^2 |f_R|(a) / (2 (H0Box)^2) (PhiF = PhiF_bar w)
    double get_fofr_background(double a) const { return model.get_fofr_background(a); }
    double get_phif_background(double a) const { return a * a * get_fofr_background(a) / (2.0 * H0Box * H0Box); }
    /// The factors K (of delta) and Q (of the potential term) of the equation for w
    double get_K(double a) const { return (1.0 / 3.0) * 1.5 * OmegaM * a / get_phif_background(a); }
    double get_Q(double a) const { return 0.5 * a * a * a * a * model.get_ricci_background(a) / get_phif_background(a); }
    /// The Compton wavelength of the scalaron in the background (box units): linearised about w = 1 the equation is
    /// D^2 dw = K delta + Q / (n + 1) dw, so lambda = sqrt((n + 1) / Q)
    double get_compton_wavelength(double a) const { return std::sqrt((nfofr + 1.0) / get_Q(a)); }

    /// L(w) = D^2 w - K delta + Q [w^(-1/(n+1)) - 1] and dL/dw, with delta the external field id_delta of the solver
    Equation get_equation(double a, int id_delta) const {
        const double K = get_K(a), Q = get_Q(a), m = 1.0 / (nfofr + 1.0);
        const bool n_is_one = std::abs(nfofr - 1.0) < 1e-12;
        return [=](const Solver & sol, int level, IndexInt i) {
            auto [lap, dlap] = sol.get_laplacian(level, i);
            const double w = std::max(sol.get_field(level, i), w_floor);
            const double d = sol.get_external_field(id_delta, level, i);
            const double ratio = n_is_one ? 1.0 / std::sqrt(w) : std::pow(w, -m);
            return std::pair<double, double>{lap - K * d + Q * (ratio - 1.0), dlap - Q * m * ratio / w};
        };
    }

    /// The Gauss-Seidel update: solve L(w) = source in the cell for u = sqrt(w) (Bose et al. 2017; with the Laplacian
    /// D^2 w' = lap + dlap (w' - w), affine in the cell's value). Returns w' = u^2 > 0
    Update get_update(double a, int id_delta) const {
        const double K = get_K(a), Q = get_Q(a), alpha = 2.0 / (nfofr + 1.0);
        const bool n_is_one = std::abs(nfofr - 1.0) < 1e-12;
        return [=](const Solver & sol, int level, IndexInt i, double source) {
            auto [lap, dlap] = sol.get_laplacian(level, i);
            const double w = sol.get_field(level, i);
            const double d = sol.get_external_field(id_delta, level, i);
            // D^2 w' = A + dlap u^2 with A = lap - dlap w; c = -1/dlap > 0; r = K delta + source
            const double A = lap - dlap * w, c = -1.0 / dlap, rhs = K * d + source;
            double u;
            if (n_is_one) {
                // A + dlap u^2 + Q (1/u - 1) - r = 0, times c u: u^3 + c (Q + r - A) u - c Q = 0
                u = Uniform::positive_cubic_root(c * (Q + rhs - A), -c * Q);
            } else {
                // (sumnb - 2 NDIM u^2) / h2 + Q ((1/u)^alpha - 1) - r with h2 = 2 NDIM c and sumnb = A h2
                const double h2 = 2.0 * NDIM * c;
                const double ustart = w > 0.0 and std::isfinite(w) ? std::sqrt(w) : 1.0;
                u = Uniform::solve_cell_general_n(ustart, A * h2, h2, rhs, Q, 1.0, alpha);
            }
            return u * u;
        };
    }

    /// Solve for the fifth-force potential PhiF = PhiF_bar w (per local leaf of grid) given the overdensity delta (per
    /// local leaf). If force is given it gets the fifth force D(PhiF) = PhiF_bar D(w) (box units)
    template <class T>
    SolveResult solve(double a,
                      const FML::GRID::AdaptiveMPIGrid<NDIM, T> & grid,
                      const std::vector<double> & delta,
                      std::vector<double> & phi,
                      std::vector<Vec> * force = nullptr);
};

template <int NDIM>
template <class T>
typename AMRFofrSolverCosmology<NDIM>::SolveResult
AMRFofrSolverCosmology<NDIM>::solve(double a,
                                    const FML::GRID::AdaptiveMPIGrid<NDIM, T> & grid,
                                    const std::vector<double> & delta,
                                    std::vector<double> & phi,
                                    std::vector<Vec> * force) {
    const IndexInt n = grid.get_n_local();
    assert_mpi(IndexInt(delta.size()) == n, "AMRFofrSolverCosmology::solve: delta has the wrong size");

    if (FML::ThisTask == 0 and verbose) {
        std::cout << "\n";
        std::cout << "#=====================================================\n";
        std::cout << "# Running AMR multigrid solver for f(R)\n";
        std::cout << "# a           : " << a << "\n";
        std::cout << "# OmegaM      : " << OmegaM << "\n";
        std::cout << "# nfofr       : " << nfofr << "\n";
        std::cout << "# f_R0        : " << fofr0 << "\n";
        std::cout << "# f_R(a)      : " << get_fofr_background(a) << "\n";
        std::cout << "# H0Box       : " << H0Box << "\n";
        std::cout << "# Compton     : " << get_compton_wavelength(a) << " (box units)\n";
        std::cout << "# Convergence : residual < " << epsilon << (relative_criterion ? " * rms(linear source)" : "") << "\n";
        std::cout << "#=====================================================\n";
    }

    // The rms of the linear source K delta (volume weighted)
    double source_rms = 0.0;
    for (IndexInt i = 0; i < n; i++)
        source_rms += delta[i] * delta[i] * std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
    FML::SumOverTasks(&source_rms);
    source_rms = get_K(a) * std::sqrt(source_rms);

    Solver sol(grid, coarsest_level, verbose);
    sol.set_truncation_level(truncation_level);
    const int id_delta = sol.add_external_field(delta);
    sol.set_ngs_sweeps(ngs_pre, ngs_post, ngs_first);
    sol.set_maxsteps(maxsteps);
    sol.set_convergence_criterion_residual(true);
    sol.set_epsilon(relative_criterion and source_rms > 0.0 ? epsilon * source_rms : epsilon);

    // Start from a previous field (given, or the last one on a grid with as many leaves), else the background w = 1
    const std::vector<double> & start = previous_field.size() == size_t(n) ? previous_field : field;
    std::vector<double> guess;
    if (start.size() == size_t(n)) {
        guess.resize(n);
        for (IndexInt i = 0; i < n; i++)
            guess[i] = start[i] > 0.0 and std::isfinite(start[i]) ? start[i] : 1.0;
        sol.set_initial_guess(guess);
    } else {
        sol.set_initial_guess(1.0);
    }
    previous_field.clear();

    sol.set_coarse_fine_limiter(limiter);
    sol.set_coarsest_solve_level(get_coarsest_solve_level(a));
    sol.set_custom_update(get_update(a, id_delta));
    // The screened cutoff (if on and there is a field to start from): a partial solve, a full one if it fails
    last_n_fixed = 0;
    bool done = false;
    if (screened_cutoff > 0.0 and not guess.empty()) {
        const auto unknown = unscreened_leaves(grid, guess, screened_cutoff);
        for (auto u : unknown)
            last_n_fixed += u ? 0 : 1;
        FML::SumOverTasks(&last_n_fixed);
        last_result = sol.solve(get_equation(a, id_delta), unknown);
        done = last_result.converged();
        if (not done) {
            if (FML::ThisTask == 0 and verbose)
                std::cout << "# Screened cutoff: the partial solve did not converge, full solve\n";
            sol.set_initial_guess(guess);
            last_n_fixed = 0;
        }
    }
    if (not done)
        last_result = sol.solve(get_equation(a, id_delta));

    // The fifth-force potential (and force)
    field = sol.get_solution();
    const double phifbar = get_phif_background(a);
    phi.resize(n);
    double wmin = std::numeric_limits<double>::max(), wmax = -wmin, wmean = 0.0;
    long long nbad = 0;
    for (IndexInt i = 0; i < n; i++) {
        const double w = field[i];
        phi[i] = phifbar * w;
        if (not(w > 0.0 and std::isfinite(w))) {
            nbad++;
            continue;
        }
        wmin = std::min(wmin, w);
        wmax = std::max(wmax, w);
        wmean += w * std::ldexp(1.0, -NDIM * grid.get_cell(i).level);
    }
    if (force) {
        *force = sol.get_solution_gradient();
        for (auto & g : *force)
            for (auto & x : g)
                x *= phifbar;
    }
    FML::SumOverTasks(&nbad);
    FML::MinOverTasks(&wmin);
    FML::MaxOverTasks(&wmax);
    FML::SumOverTasks(&wmean);
    if (nbad > 0) {
        last_result.status = SolveStatus::NonFinite;
        if (FML::ThisTask == 0)
            std::cerr << "[AMRFofrSolverCosmology] The f(R) solution is not finite or not positive in " << nbad
                      << " leaves (a = " << a << ")\n";
    }
    if (FML::ThisTask == 0 and verbose) {
        std::cout << "#=====================================================\n";
        std::cout << "# V-cycles: " << last_result.iterations
                  << (last_result.converged() ? " (converged)" : " (NOT converged)") << "  residual "
                  << last_result.residual << "\n";
        std::cout << "# The minimum value of f_R / f_R(a) : " << wmin << "\n";
        std::cout << "# The mean value of f_R / f_R(a)    : " << wmean << "\n";
        std::cout << "# The maximum value of f_R / f_R(a) : " << wmax << "\n";
        std::cout << "#=====================================================\n\n";
    }
    return last_result;
}

#endif
