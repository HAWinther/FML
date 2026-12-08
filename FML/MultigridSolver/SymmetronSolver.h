#ifndef SYMMETRONSOLVER_HEADER
#define SYMMETRONSOLVER_HEADER

#include <FML/FFTWGrid/FFTWGrid.h>
#include <FML/MPIGrid/ConvertMPIGridFFTWGrid.h>
#include <FML/MultigridSolver/MultiGridSolver.h>
#include <FML/Units/Units.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>


//======================================================================
/// Solver the symmetron gravity equation in a cosmological setting (Hinterbichler & Khoury 2010, arXiv:1001.4525),
/// generalised with the powers (N, M) of the
/// potential (Brax, Davis, Li, Winther & Zhao 2012, arXiv:1206.3568, eq. 57-58 and 68; even integers M > N >= 2,
/// (2, 4) is the original symmetron; the theory is FML/Cosmology/Perturbations/QuasiStaticGravity_Symmetron.h).
/// With chi = phi / phi_* (phi_* the vacuum value) and xi = H0 L / c the equation (box units) is
///   D^2 chi = norm [ chi^(N-1) ((a_ssb/a)^3 (1 + delta) - 1) + chi^(M-1) ],   norm = a^2 (H0 Box)^2 / ((M - N) xi^2)
/// with the background chi = (1 - (a_ssb/a)^3)^(1/(M-N)) (0 before symmetry breaking).
/// The solver returns PhiF = a^2 ln A / (H0 Box)^2 = forcenorm chi^N, forcenorm = 3 (M - N)/N OmegaM a^2 beta^2
/// (xi / H0Box)^2 / a_ssb^3, so that in a cosmological setting where PhiGR = a^2 Phi / (H0 Box)^2 we simply
/// have the total force = D(PhiGR + PhiF)
/// This class (kind of) assumes a LCDM cosmology
//======================================================================
template <int NDIM, typename SolverType = double>
class SymmetronSolverCosmology {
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

    /// Convergence criterion: residual < epsilon
    double epsilon{1e-6};
    /// Converged when residual < epsilon * rms(linear source) instead of residual < epsilon
    bool relative_criterion{false};

    /// Matter density parameter today
    double OmegaM{0.3};
    /// The symmetry breaking scalefactor
    double assb{0.5};
    /// The coupling strength
    double beta{1.0};
    /// The range in vacuum in Mpc/h
    double L_mpch{1.0};
    /// The powers of the potential (2, 4: the original symmetron)
    double N{2.0};
    double M{4.0};
    /// The dimensionless number H0 * Box / c
    double H0Box{};

    /// Print info as we go along
    bool verbose{true};

    /// The box is periodic?
    bool periodic{true};

    /// The number of V-cycles of the last solve
    int last_nvcycles{0};

    /// x^n for an integer n >= 0 (x can be negative)
    static double ipow(double x, int n) {
        double r = 1.0;
        for (int i = 0; i < n; i++)
            r *= x;
        return r;
    }

  public:
    /// The number of V-cycles of the last solve
    int get_number_of_vcycles() const { return last_nvcycles; }

    SymmetronSolverCosmology(double OmegaM,
                             double assb,
                             double beta,
                             double L_mpch,
                             double H0Box,
                             bool verbose,
                             double N = 2.0,
                             double M = 4.0)
        : OmegaM(OmegaM), assb(assb), beta(beta), L_mpch(L_mpch), N(N), M(M), H0Box(H0Box), verbose(verbose) {
        auto even = [](double x) { return x == std::round(x) and std::fmod(x, 2.0) == 0.0; };
        if (not(even(N) and even(M) and N >= 2.0 and M > N))
            throw std::invalid_argument("[SymmetronSolverCosmology] Need even integers M > N >= 2");
    }

    /// The factor forcenorm in the returned PhiF = forcenorm chi^N
    double get_forcenorm(double a) const {
        const double H0L = L_mpch / FML::UTILS::SI::c_over_H0_mpch;
        return 3.0 * (M - N) / N * OmegaM * a * a * beta * beta * (H0L / H0Box) * (H0L / H0Box) /
               (assb * assb * assb);
    }

    /// Set how many sweeps over the grid to use when solving a given level
    void set_ngs_steps(double _ngs_fine, double _ngs_coarse, double _ngs_first) {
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

    /// The cosmological background value chi = phi / phi_*
    double get_phi_background(double a) const {
        return a < assb ? 0.0 : std::pow(1.0 - (assb * assb * assb) / (a * a * a), 1.0 / (M - N));
    }

    /// Do the solving and return the fifth-force potential PhiF = forcenorm chi^N
    /// (Grid: FFTWGrid, or a grid with a domain such as PencilGrid: the solver then runs on its pencils)
    template <template <int> class Grid = FML::GRID::FFTWGrid>
    void solve(double a, Grid<NDIM> & overdensity_real, Grid<NDIM> & fifth_force_potential_real) {
        // The domain of the multigrid grids: none (the fiducial slabs) for an FFTWGrid
        const auto mg_domain = multigrid_domain_of(overdensity_real);

        Nmesh = overdensity_real.get_nmesh();

        if (FML::ThisTask == 0 and verbose) {
            std::cout << "\n";
            std::cout << "#=====================================================\n";
            std::cout << "# Running multigridsolver for symmetron\n";
            std::cout << "# Nmesh       : " << Nmesh << "\n";
            std::cout << "# a           : " << a << "\n";
            std::cout << "# OmegaM      : " << OmegaM << "\n";
            std::cout << "# assb        : " << assb << "\n";
            std::cout << "# beta        : " << beta << "\n";
            std::cout << "# L_mpch      : " << L_mpch << "\n";
            std::cout << "# (N, M)      : (" << N << ", " << M << ")\n";
            std::cout << "# H0Box       : " << H0Box << "\n";
            std::cout << "# phi/phi0(a) : " << get_phi_background(a) << "\n";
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
        const double H0L = L_mpch / FML::UTILS::SI::c_over_H0_mpch;
        const double norm = a * a * (H0Box * H0Box) / ((M - N) * H0L * H0L);
        // Integer powers (the field can be negative: the other branch of the symmetry breaking)
        const int iN = int(std::lround(N)), iM = int(std::lround(M));
        const double fac = (assb * assb * assb) / (a * a * a);

        // The background value of the field we solve for
        const double f0 = get_phi_background(a);

        // Set up solver
        MultiGridSolver<NDIM, SolverType> g =
            mg_domain ? MultiGridSolver<NDIM, SolverType>(Nmesh, *mg_domain, Nlevels, verbose, periodic, nleft, nright) :
                        MultiGridSolver<NDIM, SolverType>(Nmesh, Nlevels, verbose, periodic, nleft, nright);

        // Set some options
        g.set_epsilon(epsilon);
        g.set_ngs_sweeps(ngs_fine, ngs_coarse, ngs_first);
        g.set_epsilon(epsilon);

        // Set the initial guess
        g.set_initial_guess(f0);

        //======================================================================
        // Set the convergence criterion
        // (ConvergenceCriterionResidual is rms-residual < epsilon)
        //======================================================================
        // The linear source of the equation (norm fac phi_bar^(N-1) delta; zero before symmetry breaking, then the
        // absolute criterion is used)
        const double source_rms = norm * fac * ipow(f0, iN - 1) * density_multigrid.get_grid(0).norm();
        MultiGridConvCrit ConvergenceCriterion = [&](double rms_residual, double rms_residual_ini, int step_number) {
            if (relative_criterion and source_rms > 0.0)
                return rms_residual < epsilon * source_rms;
            return g.ConvergenceCriterionResidual(rms_residual, rms_residual_ini, step_number);
        };

        //======================================================================
        // Implement the equation to be solved
        //======================================================================
        MultiGridFunction<NDIM, double> Equation =
            [&](MultiGridSolver<NDIM, SolverType> * sol, int level, IndexInt index) {
                //======================================================================
                // Get a list of the index of the closest cells needed to compute
                // gradients and the laplacian
                //======================================================================
                auto index_list = sol->get_neighbor_gridindex(level, index);

                //======================================================================
                // The solution in the current cell
                //======================================================================
                const double f = sol->get_Field(level, index);

                //======================================================================
                // Set the (over) density field from formula
                //======================================================================
                auto delta = density_multigrid.get_y(level, index);

                //======================================================================
                // Calculate the kinetic termi
                //======================================================================
                auto kinetic = sol->get_Laplacian(level, index_list);
                auto dkinetic = sol->get_derivLaplacian(level, index_list);

                //======================================================================
                // The right hand side source and the derivative of it
                //======================================================================
                // ((N, M) = (2, 4): norm (fac (1 + delta) - 1 + f^2) f)
                const double fN2 = ipow(f, iN - 2);
                const double fM2 = ipow(f, iM - 2);
                const double source = norm * (fN2 * f * (fac * (1.0 + delta) - 1.0) + fM2 * f);
                const double dsource = norm * ((N - 1.0) * fN2 * (fac * (1.0 + delta) - 1.0) + (M - 1.0) * fM2);

                //======================================================================
                // Returns the equation and the derivative to the solver
                //======================================================================
                return std::pair<SolverType, SolverType>{kinetic - source, dkinetic - dsource};
            };

        // Solve the equation and fetch the solution
        g.solve(Equation, ConvergenceCriterion);
        last_nvcycles = g.get_number_of_vcycles();
        auto sol = g.get_grid(0);
        ConvertToGrid(sol, fifth_force_potential_real);

        // Convert to fifth-force potential
        const double forcenorm = get_forcenorm(a);

        FML::GRID::FloatType fmin = std::numeric_limits<FML::GRID::FloatType>::max();
        FML::GRID::FloatType fmax = -std::numeric_limits<FML::GRID::FloatType>::max();
        FML::GRID::FloatType fmean = 0.0;
#ifdef USE_OMP
#pragma omp parallel for reduction(max : fmax) reduction(min : fmin) reduction(+ : fmean)
#endif
        for (FML::IndexIntType irow = 0; irow < fifth_force_potential_real.get_local_nrows(); irow++) {
            for (auto && real_index : fifth_force_potential_real.get_real_range_of_rows(irow, irow + 1)) {
                auto value = fifth_force_potential_real.get_real_from_index(real_index);

                fmean += value;
                fmax = std::max(fmax, value);
                fmin = std::min(fmin, value);

                value = FML::GRID::FloatType(ipow(double(value), iN) * forcenorm);
                fifth_force_potential_real.set_real_from_index(real_index, value);
            }
        }
        FML::MinOverTasks(&fmin);
        FML::MaxOverTasks(&fmax);
        FML::SumOverTasks(&fmean);
        fmean /= std::pow(Nmesh, NDIM);

        if (FML::ThisTask == 0 and verbose) {
            std::cout << "#=====================================================\n";
            std::cout << "# The minimum value of phi/phi_* : " << fmin << "\n";
            std::cout << "# The mean value of phi/phi_*: " << fmean << "\n";
            std::cout << "# The maximum value phi/phi_*: " << fmax << "\n";
            std::cout << "# Background field value phi(a) : " << f0 << "\n";
            std::cout << "#=====================================================\n";
            std::cout << "\n";
        }
    }
};

#endif
