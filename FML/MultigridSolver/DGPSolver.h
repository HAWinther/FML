#ifndef DGPSOLVER_HEADER
#define DGPSOLVER_HEADER

#include <FML/FFTWGrid/FFTWGrid.h>
#include <FML/MPIGrid/ConvertMPIGridFFTWGrid.h>
#include <FML/MultigridSolver/MultiGridSolver.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>


//======================================================================
/// Solver the DGP gravity equation in a cosmological setting (Dvali, Gabadadze & Porrati 2000, arXiv:hep-th/0005016)
/// The solver returns PhiF so that in a
/// cosmological setting where PhiGR = a^2 Phi / (H0 Box)^2 we simply
/// have the total force = D(PhiGR + PhiF)
/// This class (kind of) assumes a LCDM cosmology
//======================================================================
template <int NDIM, typename SolverType = double>
class DGPSolverCosmology {
  private:
    // Type aliases used below (kept inside the class so they don't leak into user code)
    template <int N>
    using FFTWGrid = FML::GRID::FFTWGrid<N>;
    template <int N, class T>
    using MPIMultiGrid = FML::SOLVERS::MULTIGRIDSOLVER::MPIMultiGrid<N, T>;
    template <int N, class T>
    using MultiGridSolver = FML::SOLVERS::MULTIGRIDSOLVER::MultiGridSolver<N, T>;
    using MultiGridConvCrit = FML::SOLVERS::MULTIGRIDSOLVER::MultiGridConvCrit;
    template <int N, class T>
    using MultiGridFunction = FML::SOLVERS::MULTIGRIDSOLVER::MultiGridFunction<N, T>;
    using IndexInt = FML::SOLVERS::MULTIGRIDSOLVER::IndexInt;

    int Nmesh{};
    int Nlevels{-1};
    int nleft{1};
    int nright{1};

    int ngs_fine{10};
    int ngs_coarse{10};
    int ngs_first{40};

    int maxsteps{1000};

    /// Convergence criterion: residual < epsilon
    double epsilon{1e-6};
    /// Converged when residual < epsilon * rms(linear source) instead of residual < epsilon
    bool relative_criterion{false};

    /// Matter density parameter today
    double OmegaM{0.3};
    /// The cross-over scale rcH0/c
    double rcH0_DGP{1.0};
    /// The beta-function (coupling strength = 1/3beta)
    double beta_DGP{1e-6};
    /// The dimensionless number H0 * Box / c
    double H0Box{};

    /// Print info as we go along
    bool verbose{true};

    /// The box is periodic?
    bool periodic{true};

    /// The number of V-cycles of the last solve
    int last_nvcycles{0};

    /// Allow a negative discriminant (set to zero there, the cells counted in last_n_negative_discriminant) instead of
    /// stopping. Not possible for DGP; the cubic Galileon (the same equation with its r_c(a), beta(a)) has no real
    /// solution in deep voids (QuasiStaticGravity_CubicGalileon.h; Barreira et al. 2013, arXiv:1306.3219, who also set
    /// the discriminant to zero there)
    bool allow_negative_discriminant{false};
    /// The stencil of the mixed derivatives phi_ij^2 (i != j) in the nonlinear term. standard (false): the wide
    /// two-step central differences of ECOSMOG. plaquette (true): the mean of the squares of the four one-sided
    /// (plaquette) differences; with the compact phi_ii the discrete nonlinear term is then an exact total derivative
    /// (sum over the box = 0) like the continuum one. The standard stencil gives it a non-zero mean that suppresses
    /// P(k) by a constant 0.2-0.6% on the largest scales (Documentation, sec. on DGP). Set with set_cross_stencil;
    /// the default can be changed with the environment variable FML_DGP_CROSS_STENCIL=plaquette
    bool plaquette_cross{std::getenv("FML_DGP_CROSS_STENCIL") != nullptr and
                         std::string(std::getenv("FML_DGP_CROSS_STENCIL")) == "plaquette"};
    long long last_n_negative_discriminant{0};

    /// A previous solution (real space, same grid) to start from (warm start)
    /// (copies the previous solution to an MPIGrid on the grid's decomposition; its number of cells per dim)
    std::function<void(FML::GRID::MPIGrid<NDIM, SolverType> &)> previous_solution{};
    int previous_nmesh{0};

  public:
    DGPSolverCosmology(double OmegaM, double rcH0_DGP, double beta_DGP, double H0Box, bool verbose)
        : OmegaM(OmegaM), rcH0_DGP(rcH0_DGP), beta_DGP(beta_DGP), H0Box(H0Box), verbose(verbose) {}

    /// Set how many sweeps over the grid to use when solving a given level
    void set_ngs_steps(int _ngs_fine, int _ngs_coarse, int _ngs_first) {
        ngs_fine = _ngs_fine;
        ngs_coarse = _ngs_coarse;
        ngs_first = _ngs_first;
    }

    /// Set convergenc criterion
    /// The number of multigrid levels (-1: as many as the grid and its decomposition allow)
    void set_nlevels(int _Nlevels) { Nlevels = _Nlevels; }

    void set_epsilon(double _epsilon) { epsilon = _epsilon; }
    /// Converged when the rms residual is below epsilon (fiducial) or, with relative = true, below epsilon times the
    /// rms of the linear source of the equation (the residual scale changes by orders of magnitude over a simulation,
    /// so a fixed tolerance is either met trivially or not at all)
    void set_relative_criterion(bool relative) { relative_criterion = relative; }

    /// Allow a negative discriminant of the equation (set to zero there) instead of stopping
    void set_allow_negative_discriminant(bool allow) { allow_negative_discriminant = allow; }
    /// The stencil of the mixed derivatives in the nonlinear term: "standard" or "plaquette" (exact total derivative)
    void set_cross_stencil(const std::string & stencil) {
        if (stencil != "standard" and stencil != "plaquette")
            throw std::runtime_error("[DGPSolverCosmology] Unknown cross stencil " + stencil +
                                     " (options: standard, plaquette)");
        plaquette_cross = stencil == "plaquette";
    }
    std::string get_cross_stencil() const { return plaquette_cross ? "plaquette" : "standard"; }
    /// The number of cells of the last solve where the discriminant was negative (with allow_negative_discriminant)
    long long get_number_of_negative_discriminant_cells() const { return last_n_negative_discriminant; }

    /// Set maximum number of steps to take (in case residual saturates)
    void set_maxsteps(int _maxsteps) { maxsteps = _maxsteps; }

    /// The number of V-cycles of the last solve
    int get_number_of_vcycles() const { return last_nvcycles; }

    /// Start the next solve from a previous solution (the returned fifth-force potential, real space, same grid). The
    /// grid must stay alive until solve() is called
    template <template <int> class Grid>
    void set_previous_solution(Grid<NDIM> & previous_potential_real) {
        previous_solution = [&previous_potential_real](FML::GRID::MPIGrid<NDIM, SolverType> & guess) {
            ConvertToMPIGrid(previous_potential_real, guess);
        };
        previous_nmesh = previous_potential_real.get_nmesh();
    }

    /// Do the solving and return the fifth-force potential.
    /// We solve for f where a phi / phi0 f_R / (2 (H0Box)^2) = e^f and return e^f
    /// (Grid: FFTWGrid, or a grid with a domain such as PencilGrid: the solver then runs on its pencils)
    template <template <int> class Grid = FML::GRID::FFTWGrid>
    void solve(double a, Grid<NDIM> & overdensity_real, Grid<NDIM> & fifth_force_potential_real) {
        // The domain of the multigrid grids: none (the fiducial slabs) for an FFTWGrid
        const auto mg_domain = multigrid_domain_of(overdensity_real);

        // The operator splitting with w = 1/3 below (it makes the Jacobian of the square-root term vanish) and the
        // second derivatives are written for three dimensions
        if constexpr (NDIM != 3)
            throw std::runtime_error("[DGPSolverCosmology] The DGP equation is only implemented for NDIM = 3");

        Nmesh = overdensity_real.get_nmesh();

        if (FML::ThisTask == 0 and verbose) {
            std::cout << "\n";
            std::cout << "#=====================================================\n";
            std::cout << "# Running multigridsolver for DGP\n";
            std::cout << "# Nmesh       : " << Nmesh << "\n";
            std::cout << "# a           : " << a << "\n";
            std::cout << "# OmegaM      : " << OmegaM << "\n";
            std::cout << "# rcH0/c      : " << rcH0_DGP << "\n";
            std::cout << "# beta_DGP    : " << beta_DGP << "\n";
            std::cout << "# H0Box       : " << H0Box << "\n";
            std::cout << "# Convergence : residual < " << epsilon << "\n";
            std::cout << "# Ngs_sweeps  : " << ngs_fine << " (fine) , " << ngs_coarse << " (coarse)\n";
            std::cout << "# Ngs_sweeps  : " << ngs_first << " (first step)\n";
            std::cout << "#=====================================================\n";
        }

        // Set up multigrid for density
        MPIMultiGrid<NDIM, SolverType> density_multigrid =
            mg_domain ? MPIMultiGrid<NDIM, SolverType>(Nmesh, *mg_domain, Nlevels, periodic, nleft, nright) :
                        MPIMultiGrid<NDIM, SolverType>(Nmesh, Nlevels, periodic, nleft, nright);
        auto & grid = density_multigrid.get_grid();

#ifdef USE_OMP
#pragma omp parallel for
#endif
        for (FML::IndexIntType irow = 0; irow < overdensity_real.get_local_nrows(); irow++) {
            for (auto && real_index : overdensity_real.get_real_range_of_rows(irow, irow + 1)) {
                // Fetch the value in the cell
                auto density_in_cell = overdensity_real.get_real_from_index(real_index);
                // Fetch the coordinates of the cell (ix,iy,iz) and index
                auto coord = overdensity_real.get_coord_from_index(real_index);
                auto density_grid_index = grid.index_from_coord(coord);
                // Set the value
                grid.set_y(density_grid_index, density_in_cell);
            }
        }
        density_multigrid.restrict_down_all();

        // Factors to define the equation
        const double alpha_DGP = 3.0 * beta_DGP * (a * a * a * a) / (rcH0_DGP * rcH0_DGP);

        // The background value of the field we solve for (we solve for perturbations about the background)
        const double f0 = 0.0;

        // Set up solver
        MultiGridSolver<NDIM, SolverType> g =
            mg_domain ? MultiGridSolver<NDIM, SolverType>(Nmesh, *mg_domain, Nlevels, verbose, periodic, nleft, nright) :
                        MultiGridSolver<NDIM, SolverType>(Nmesh, Nlevels, verbose, periodic, nleft, nright);

        // Set some options
        g.set_epsilon(epsilon);
        g.set_ngs_sweeps(ngs_fine, ngs_coarse, ngs_first);
        g.set_maxsteps(maxsteps);

        // The equation uses the mixed derivatives (the 3^NDIM cells around a cell) so sweep over the grid in the
        // cube ordering (otherwise cells being updated at the same time read each other)
        g.set_cube_ordering(true);

        // The equation only determines phi up to a constant (L(phi + c) = L(phi)) and the discretized
        // non-linear term does not have exactly zero mean, so there is no exact solution and the residual
        // stalls (at ~1e-2 - 1e-4, which never reaches the usual epsilon). Solve L(phi) = const instead
        // (the constant is the mean of L; it does not affect the force)
        g.set_subtract_mean_residual(true);

        // Set the initial guess: zero or a previous solution (the returned potential is forcenorm times the field)
        const double forcenorm = 0.5;
        g.set_initial_guess(f0);
        if (previous_solution and previous_nmesh == Nmesh) {
            FML::GRID::MPIGrid<NDIM, SolverType> guess;
            previous_solution(guess);
            const IndexInt NtotLocal = guess.get_NtotLocal();
            SolverType * y = guess.get_y();
            for (IndexInt i = 0; i < NtotLocal; i++)
                y[i] /= forcenorm;
            g.set_initial_guess(y);
        }

        //======================================================================
        // Set the convergence criterion
        // (ConvergenceCriterionResidual is rms-residual < epsilon)
        //======================================================================
        // The linear source of the equation (D^2 phi = OmegaM a delta / beta in the linear regime)
        const double source_rms = OmegaM * a / beta_DGP * density_multigrid.get_grid(0).norm();
        MultiGridConvCrit ConvergenceCriterion = [&](double rms_residual, double rms_residual_ini, int step_number) {
            if (relative_criterion and source_rms > 0.0)
                return rms_residual < epsilon * source_rms;
            return g.ConvergenceCriterionResidual(rms_residual, rms_residual_ini, step_number);
        };

        //======================================================================
        // Implement the equation to be solved
        //======================================================================
        bool count_negative_discriminant = false;
        long long n_negative_discriminant = 0;

        // The indices of the 3^NDIM cells around a cell in the order of get_cube_gridindex (the first coordinate
        // varies fastest). On a periodic power-of-2 grid (the usual case) from shifts and masks: get_cube_gridindex
        // converts the coordinates of all 27 cells and was most of the cost of the solve. The x-neighbors are in the
        // extra slices with several tasks (the local index is then out of [0, NtotLocal)), the grid wraps in x on one
        // task
        // (the fast path needs the layout of the slabs: y held whole by every task. x wraps if held whole)
        const bool y_whole = not mg_domain or mg_domain->is_slab() or mg_domain->pencil_py() == 1;
        auto cube_gridindex = [&](MultiGridSolver<NDIM, SolverType> * sol, int level, IndexInt index) {
            const int N = sol->get_N(level);
            if constexpr (NDIM == 3) {
                if (periodic and y_whole and N >= 2 and (N & (N - 1)) == 0) {
                    const auto xrange = sol->get_grid(level).get_local_range(0);
                    const bool single_task = xrange[1] == N;
                    const int p = __builtin_ctz(unsigned(N));
                    const IndexInt m = N - 1;
                    const IndexInt iz = index & m, iy = (index >> p) & m, ix = index >> (2 * p);
                    const IndexInt N2 = IndexInt(N) * N;
                    IndexInt xb[3], yb[3], zb[3];
                    for (int d = 0; d < 3; d++) {
                        const IndexInt jx = single_task ? ((ix + d - 1) & m) : ix + d - 1;
                        xb[d] = jx * N2;
                        yb[d] = ((iy + d - 1) & m) << p;
                        zb[d] = (iz + d - 1) & m;
                    }
                    std::array<IndexInt, FML::power(3, NDIM)> list;
                    for (int dz = 0; dz < 3; dz++)
                        for (int dy = 0; dy < 3; dy++)
                            for (int dx = 0; dx < 3; dx++)
                                list[dx + 3 * dy + 9 * dz] = xb[dx] + yb[dy] + zb[dz];
                    return list;
                }
            }
            return sol->get_cube_gridindex(level, index);
        };

        MultiGridFunction<NDIM, double> Equation =
            [&](MultiGridSolver<NDIM, SolverType> * sol, int level, IndexInt index) {
                const auto h = sol->get_Gridspacing(level);

                //======================================================================
                // Set the (over) density field from formula
                //======================================================================
                auto delta = density_multigrid.get_y(level, index);

                //======================================================================
                // Get a list of the index of the closest 27 cells
                //======================================================================
                auto cube_index_list = cube_gridindex(sol, level, index);
                double phi = sol->get_Field(level, index);

                //======================================================================
                // Second derivatives (as written this only works for NDIM=3)
                //======================================================================
                const int MID = FML::power(3, NDIM) / 2;
                const int NDIM2 = NDIM * NDIM;

                double phi_xy = (sol->get_Field(level, cube_index_list[MID + NDIM + 1]) +
                                 sol->get_Field(level, cube_index_list[MID - NDIM - 1]) -
                                 sol->get_Field(level, cube_index_list[MID + NDIM - 1]) -
                                 sol->get_Field(level, cube_index_list[MID - NDIM + 1])) *
                                0.25 / (h * h);

                double phi_yz = 0.0, phi_zx = 0.0, phi_zz = 0.0;
                if constexpr (NDIM == 3) {
                    phi_yz = (sol->get_Field(level, cube_index_list[MID + NDIM2 + NDIM]) +
                              sol->get_Field(level, cube_index_list[MID - NDIM2 - NDIM]) -
                              sol->get_Field(level, cube_index_list[MID + NDIM2 - NDIM]) -
                              sol->get_Field(level, cube_index_list[MID - NDIM2 + NDIM])) *
                             0.25 / (h * h);

                    phi_zx = (sol->get_Field(level, cube_index_list[MID + NDIM2 + 1]) +
                              sol->get_Field(level, cube_index_list[MID - NDIM2 - 1]) -
                              sol->get_Field(level, cube_index_list[MID + NDIM2 - 1]) -
                              sol->get_Field(level, cube_index_list[MID - NDIM2 + 1])) *
                             0.25 / (h * h);
                    phi_zz = (sol->get_Field(level, cube_index_list[MID + NDIM2]) +
                              sol->get_Field(level, cube_index_list[MID - NDIM2]) - 2 * phi) /
                             (h * h);
                }

                double phi_xx = (sol->get_Field(level, cube_index_list[MID + 1]) +
                                 sol->get_Field(level, cube_index_list[MID - 1]) - 2 * phi) /
                                (h * h);

                double phi_yy = (sol->get_Field(level, cube_index_list[MID + NDIM]) +
                                 sol->get_Field(level, cube_index_list[MID - NDIM]) - 2 * phi) /
                                (h * h);

                //======================================================================
                // The equation D^2 phi + fac*(Sum phi_iiphi_jj - phi_ij^2) - source = 0
                // and the derivative of it. Here we use the operator splitting method to make it stable
                //======================================================================
                const double w = 1.0 / 3.0;
                const double laplacian = phi_xx + phi_yy + phi_zz;
                double cross = phi_xx * phi_xx + phi_yy * phi_yy + phi_zz * phi_zz +
                               2.0 * (phi_xy * phi_xy + phi_yz * phi_yz + phi_zx * phi_zx);
                if constexpr (NDIM == 3) {
                    if (plaquette_cross) {
                        // phi_ij^2 (i != j) as the mean of the squares of the four one-sided (plaquette) differences
                        // D^s_i D^t_j phi. With the compact phi_ii this makes sum_x [(D^2 phi)^2 - sum_ij phi_ij^2]
                        // vanish identically (summation by parts), i.e. the discrete Vainshtein term is a total
                        // derivative like the continuum (nabla^2 phi)^2 - (nabla_i nabla_j phi)^2 = d_i d_j T_ij.
                        // Same 27 cells; the Newton derivative below stays that of the Laplacian (the plaquettes'
                        // dependence on the centre cell is not included in it)
                        auto F = [&](int off) { return sol->get_Field(level, cube_index_list[MID + off]); };
                        auto plaq = [&](int di, int dj) {
                            double sum = 0.0;
                            for (int s : {-1, 1})
                                for (int t : {-1, 1}) {
                                    const double d = phi - F(s * di) - F(t * dj) + F(s * di + t * dj);
                                    sum += d * d;
                                }
                            return 0.25 * sum / (h * h * h * h);
                        };
                        cross = phi_xx * phi_xx + phi_yy * phi_yy + phi_zz * phi_zz +
                                2.0 * (plaq(1, NDIM) + plaq(NDIM, NDIM2) + plaq(NDIM2, 1));
                    }
                }
                const double sigma = (cross + OmegaM * a * alpha_DGP / beta_DGP * delta - w * laplacian * laplacian);
                double disc = 1.0 + 4.0 * (1 - w) * sigma / (alpha_DGP * alpha_DGP);

                // The discriminant is > 1/9 if delta >= -1 for any rc, a and phi (the traceless part of phi_ij is
                // squared and OmegaM a / (beta alpha) < 1/3), so a negative value means a bad density field: we
                // use zero (no crash inside the OpenMP loop) and the final solution is checked below
                if (disc < 0.0) {
                    if (count_negative_discriminant) {
#ifdef USE_OMP
#pragma omp atomic
#endif
                        n_negative_discriminant++;
                    }
                    disc = 0.0;
                }
                const double eq = laplacian - 0.5 * alpha_DGP * (std::sqrt(disc) - 1.0) / (1.0 - w);
                const double deq = -2.0 * NDIM / (h * h);

                //======================================================================
                // Returns the equation and the derivative to the solver
                //======================================================================
                return std::pair<SolverType, SolverType>{eq, deq};
            };

        // Solve the equation and fetch the solution
        g.solve(Equation, ConvergenceCriterion);
        last_nvcycles = g.get_number_of_vcycles();

        // The solution is only real if the discriminant is non-negative everywhere on the main grid
        {
            count_negative_discriminant = true;
            g.get_grid(0).communicate_boundaries();
            const IndexInt NtotLocal = g.get_NtotLocal(0);
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (IndexInt i = 0; i < NtotLocal; i++)
                Equation(&g, 0, i);
            count_negative_discriminant = false;
            FML::SumOverTasks(&n_negative_discriminant);
            last_n_negative_discriminant = n_negative_discriminant;
            if (n_negative_discriminant > 0 and not allow_negative_discriminant) {
                if (FML::ThisTask == 0)
                    std::cerr << "[DGPSolverCosmology] The discriminant of the DGP equation is negative in "
                              << n_negative_discriminant << " cells at a = " << a
                              << ": no real solution. For the normal branch this is not possible with delta >= -1 (the "
                                 "discriminant is >= 1/9 for any rc and a), so check the density field\n"
                              << std::flush;
                FML::abort_mpi(1);
            }
        }
        auto sol = g.get_grid(0);
        ConvertToGrid(sol, fifth_force_potential_real);

        // Convert to fifth-force potential

        FML::GRID::FloatType fmin = std::numeric_limits<FML::GRID::FloatType>::max();
        FML::GRID::FloatType fmax = -std::numeric_limits<FML::GRID::FloatType>::max();
        FML::GRID::FloatType fmean = 0.0;
#ifdef USE_OMP
#pragma omp parallel for reduction(max : fmax) reduction(min : fmin) reduction(+ : fmean)
#endif
        for (FML::IndexIntType irow = 0; irow < fifth_force_potential_real.get_local_nrows(); irow++) {
            for (auto && real_index : fifth_force_potential_real.get_real_range_of_rows(irow, irow + 1)) {
                auto value = fifth_force_potential_real.get_real_from_index(real_index);
                value *= forcenorm;
                fifth_force_potential_real.set_real_from_index(real_index, value);

                fmean += value;
                fmax = std::max(fmax, value);
                fmin = std::min(fmin, value);
            }
        }
        FML::MinOverTasks(&fmin);
        FML::MaxOverTasks(&fmax);
        FML::SumOverTasks(&fmean);
        fmean /= std::pow(Nmesh, NDIM);

        if (FML::ThisTask == 0 and verbose) {
            std::cout << "#=====================================================\n";
            std::cout << "# The minimum value of phi_DGP : " << fmin - fmean << "\n";
            std::cout << "# The mean value of phi_DGP: " << fmean << "\n";
            std::cout << "# The maximum value phi_DGP: " << fmax - fmean << "\n";
            std::cout << "#=====================================================\n";
            std::cout << "\n";
        }
    }
};

#endif
