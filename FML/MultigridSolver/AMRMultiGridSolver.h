#ifndef AMRMULTIGRIDSOLVER_HEADER
#define AMRMULTIGRIDSOLVER_HEADER

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <FML/AdaptiveMPIGrid/AdaptiveMPIGrid.h>
#include <FML/Global/Global.h>

namespace FML {
    namespace SOLVERS {

        /// A multigrid solver for (non-linear) PDEs on an adaptively refined grid (AdaptiveMPIGrid).
        namespace AMRMULTIGRIDSOLVER {

            using IndexInt = FML::GRID::IndexInt;

            /// Outcome of the last solve
            enum class SolveStatus { NotStarted, Converged, MaxIterations, NonFinite };
            struct SolveResult {
                SolveStatus status = SolveStatus::NotStarted;
                double residual = std::numeric_limits<double>::quiet_NaN();
                double initial_residual = std::numeric_limits<double>::quiet_NaN();
                int iterations = 0; // Completed V-cycles
                bool converged() const { return status == SolveStatus::Converged; }
            };

            template <int NDIM>
            class AMRMultiGridSolver;

            /// The equation in the form L(f) = 0: given (solver, level, local cell index) return {L, dL/df} in the
            /// cell. Use the helpers of the solver (get_field, get_laplacian, get_external_field, get_position, ...)
            template <int NDIM>
            using AMREquation = std::function<std::pair<double, double>(const AMRMultiGridSolver<NDIM> &, int, IndexInt)>;

            /// Dirichlet boundary value at a point on a non-periodic boundary
            template <int NDIM>
            using AMRBoundaryFunction = std::function<double(const std::array<double, NDIM> &)>;

            /// A custom Gauss-Seidel update (set_custom_update, as MultiGridSolver::set_custom_update): given (solver,
            /// level, local cell index, source) return the new value of f in the cell, solving L(f) = source there with
            /// the neighbours fixed (source is the FAS source of the level, 0 on the grid itself, plus the mean
            /// residual with set_subtract_mean_residual). The Laplacian is affine in the cell's own value:
            /// get_laplacian gives D^2 f and its (constant) derivative, so D^2 f(f') = lap + dlap (f' - f). For
            /// equations where the Newton step of the default update is not robust (e.g. exponential non-linearities)
            template <int NDIM>
            using AMRUpdateFunction = std::function<double(const AMRMultiGridSolver<NDIM> &, int, IndexInt, double)>;

            /// Bytes allocated by a vector
            template <class V>
            size_t vector_bytes(const std::vector<V> & v) {
                return v.capacity() * sizeof(V);
            }

            //==========================================================================================
            ///
            /// The levels of the multigrid on the leaves of an AdaptiveMPIGrid: the truncated grids, the face
            /// neighbours of every cell, the cells relaxed on each level, the transfers between the levels and the
            /// sets of unknowns of partial solves. This depends only on the leaves, not on the equation, so solvers
            /// for several equations on the same leaves (the potential and a scalar field) can share one hierarchy
            /// (AMRMultiGridSolver(std::shared_ptr<const AMRMultiGridHierarchy>)) and keep only their fields. It is
            /// most of the memory of a solver.
            ///
            /// The hierarchy: level 0 is a copy of the leaf set (finest leaves at lmax), level 1 the grid with every
            /// leaf finer than lmax-1 replaced by its parent, ..., down to the base grid at levelmin and further to
            /// uniform grids coarser than the base grid, ending at the coarsest level.
            ///
            /// Memory layout: the local cell indices of a level fit in 32 bits (checked), so the faces and the lists
            /// of cells use int32_t. A face is stored as one byte (the relation to the neighbour and, across a
            /// coarser face, which half of the coarse cell we are in) and one int32_t: the neighbour (same level or
            /// coarser) or, for a finer face, the position of its 2^(NDIM-1) neighbours in a separate list (finer
            /// faces are only found at the edges of refined regions). This is 5 bytes per face instead of 20.
            ///
            /// Compact levels (compact = true). On level l (finest leaves at lmax - l, above the base level) only the
            /// cells at lmax - l are relaxed; the coarser cells are leaves that are the same cell on every level down
            /// to the one where they are relaxed, with the same value (the restriction and the injection of the
            /// correction copy it). Away from the refined regions such a cell is not used on level l at all: its
            /// equation there is the one on the next level (its FAS source is copied, its residual is not needed) and
            /// no stencil of a cell that is used reaches it. A compact level stores only the cells that are used: the
            /// cells with a full stencil (the relaxed cells, the cells whose residual or coarse source is needed and
            /// the cells next to a finer cell, whose gradient is needed), their face neighbours, and the cells stored
            /// on the next finer level (so a cell is stored on every level from the first that stores it down to the
            /// one where it is relaxed). A cell not stored on the finer level keeps its value in the restriction (it
            /// equals the value on level 0, from where it is filled when level 0 is set: from_leaves) and its source
            /// is 0 (the source of level 0, copied). The leaves of level 0 that level 1 does not store get the
            /// correction from the first level that stores them. Level 0, the base level and the coarser (uniform)
            /// levels are full. This removes the copies of the base grid on every level above it, most of the memory
            /// of a hierarchy. Full solves give the same results to the last bit, partial solves the same up to
            /// round-off (the residuals of the unknowns that are zero up to round-off are not computed: the coarse
            /// source of those cells is copied as in a full solve).
            ///
            /// Equations with a wider stencil (stencil_radius > 1: the Hessian of AMRMultiGridSolver::get_hessian, 3 face
            /// hops with the coarse/fine ghost gradients; with get_plaquette_squares 4) keep that many rings of face
            /// neighbours around the cells with a full stencil, and a cell has the same equation on the next level only
            /// if no cell within 2 face hops is at the finest level (the gradients of its neighbours use their
            /// neighbours; chains through coarser faces only reach coarser cells). On a compact level only the cells
            /// with all their face neighbours stored have a gradient (all_faces). For set_subtract_mean_residual every
            /// leaf of level 0 has a bit per level (leaf_same): set if it is the same cell with the same equation there
            /// as on level 0 (not in res_cells), so that its residual there is its residual on level 0. The mean of the
            /// residual on a compact level is that of res_cells plus that of those leaves on level 0.
            ///
            //==========================================================================================
            template <int NDIM>
            class AMRMultiGridHierarchy {
              public:
                using Grid = FML::GRID::AdaptiveMPIGrid<NDIM, char>;
                using Cell = typename Grid::Cell;
                using CellRef = FML::GRID::AMRCellRef;
                using Transfer = FML::GRID::AdaptiveMPIGridTransfer<NDIM>;
                using FaceNeighbors = typename Grid::FaceNeighbors;
                using LocalIndex = int32_t;

                static constexpr int NFACE = 2 * NDIM;
                static constexpr int NSUB = 1 << (NDIM - 1);

                /// A face of a local cell: the relation to the neighbours across it (FaceNeighbors::Relation), their
                /// number and indices (index >= 0 is local, < 0 is ghost -1-index) and, if the neighbour is coarser,
                /// bit t of tbits set if the cell is in the upper half of the coarse cell along t
                struct Face {
                    int8_t rel;
                    int8_t n;
                    uint8_t tbits;
                    const int32_t * nb;
                };

                struct Level {
                    Grid grid;
                    int lfine{0}; // Refinement level of the finest leaves

                    // NFACE faces per local cell (see face()): the relation + 2 and tbits << 2, and the neighbour or
                    // the position in finer_nb (NSUB entries per finer face)
                    std::vector<uint8_t> face_code;
                    std::vector<int32_t> face_nb;
                    std::vector<int32_t> finer_nb;

                    std::vector<LocalIndex> relax[2][2]; // Cells relaxed: [color][0: boundary cells, 1: interior]
                    std::vector<LocalIndex> coarse_side; // Cells with a finer face neighbour (need the gradient)
                    Transfer to_coarse;                  // This level -> the next coarser level
                    // A cell that is also a cell of the next coarser level, with the same face neighbours (and the
                    // same neighbours of a coarser face neighbour, whose gradient it uses) has the same equation
                    // there, so its FAS source there is its source here: S_c = L(f) + (S - L(f)) = S. Its residual is
                    // not needed for the coarse level. res_cells: the cells whose residual is needed; same_as_fine
                    // (on the coarse level): the cells whose source is copied
                    std::vector<LocalIndex> res_cells;
                    std::vector<char> same_as_fine;
                    // Compact level with stencil_radius > 1: the cells with all their face neighbours stored (1), the
                    // only ones with a gradient (empty: every cell)
                    std::vector<char> all_faces;
                    // Compact levels: the cells kept here but not on the next finer level get their values from the
                    // leaves of level 0 (they are leaves themselves) with this transfer (level 0 -> this level)
                    Transfer from_leaves;
                    bool has_from_leaves{false};

                    /// Face f = 2 * dim + (sign < 0 ? 0 : 1) of local cell i
                    Face face(IndexInt i, int f) const {
                        const size_t k = size_t(i) * NFACE + f;
                        const uint8_t code = face_code[k];
                        Face F;
                        F.rel = int8_t(code & 3) - 2;
                        F.tbits = uint8_t(code >> 2);
                        if (F.rel == FaceNeighbors::FINER) {
                            F.n = NSUB;
                            F.nb = &finer_nb[size_t(face_nb[k]) * NSUB];
                        } else {
                            F.n = F.rel == FaceNeighbors::BOUNDARY ? 0 : 1;
                            F.nb = &face_nb[k];
                        }
                        return F;
                    }
                };

                // Partial solve (AMRMultiGridSolver::solve(eq, min_active_level)): the unknowns are the leaves at
                // refinement level >= min_active_level and the cells of the coarser levels made only of them. All
                // other cells are fixed (Dirichlet values for the unknowns). Everything a V-cycle needs is listed
                // per level so that the work is proportional to the number of unknowns
                struct ActiveSet {
                    std::vector<std::vector<char>> act;            // Unknown (per level, local cells)
                    std::vector<std::vector<char>> sel;            // Contains an unknown leaf (restricted into)
                    std::vector<std::vector<LocalIndex>> act_list; // The unknowns
                    std::vector<std::vector<LocalIndex>> sel_list; // The cells containing an unknown leaf
                    std::vector<std::array<std::array<std::vector<LocalIndex>, 2>, 2>>
                        relax;                                      // relax lists, unknowns only
                    std::vector<std::vector<LocalIndex>> grad_list; // coarse_side cells with an unknown finer neighbour
                    std::vector<std::vector<LocalIndex>> rpairs;    // Level l -> l+1 local pairs into sel cells
                    std::vector<std::vector<LocalIndex>> gpairs;    // Level l -> l+1 local pairs from unknowns (at l)
                    std::vector<std::vector<LocalIndex>> lpairs;    // from_leaves pairs of unknown leaves (per level)
                    int top{0};                                     // Coarsest level with unknowns (global)
                };

                AMRMultiGridHierarchy() = default;

                /// The hierarchy on the leaves of grid (collective). coarsest_level is the refinement level of the
                /// coarsest grid (default: 2 if any axis is periodic, otherwise 1). compact: store only the cells near
                /// the refined regions on the levels between the grid and the base level (see the class description).
                /// stencil_radius: the face hops of the equation's stencil on a compact hierarchy (1: the Laplacian;
                /// 3: get_hessian, needed for set_gradient_field; 4: with get_plaquette_squares)
                template <class T>
                explicit AMRMultiGridHierarchy(const FML::GRID::AdaptiveMPIGrid<NDIM, T> & grid,
                                               int coarsest_level = -1,
                                               bool compact = false,
                                               int stencil_radius = 1);

                int get_n_levels() const { return int(_levels.size()); }
                const Level & level(int l) const { return _levels[l]; }
                bool any_nonperiodic() const { return _any_nonperiodic; }
                bool is_compact() const { return _compact; }
                int get_stencil_radius() const { return _stencil_radius; }
                /// Per leaf of level 0 (compact hierarchy): bit l set if the leaf is the same cell with the same equation
                /// on level l (see the class description)
                const std::vector<uint16_t> & leaf_same() const { return _leaf_same; }

                /// A face neighbour that a compact level does not store (never read by the solver)
                static constexpr int32_t MISSING = std::numeric_limits<int32_t>::min();

                /// The unknowns of a partial solve (built on first use and cached; collective on first use)
                const ActiveSet & active_set(int min_active_level) const;
                /// The unknowns of a partial solve for any set of unknown leaves (unknown[i] != 0 for local leaf i;
                /// collective, not cached). As for active_set(min_active_level), a coarse cell is an unknown only if
                /// all the leaves it contains are
                ActiveSet make_active_set(const std::vector<char> & unknown) const;

                /// Print the levels (collective, prints on task 0)
                void info() const;
                /// Bytes allocated on this task, by part (not summed over the tasks)
                std::map<std::string, double> memory_usage() const;

              private:
                std::vector<Level> _levels;
                bool _any_nonperiodic{false};
                bool _compact{false};
                int _stencil_radius{1};
                std::vector<uint16_t> _leaf_same;
                mutable std::map<int, ActiveSet> _active_sets;

                static int color_of(const Cell & c) {
                    int sum = 0;
                    for (int d = 0; d < NDIM; d++)
                        sum += int(c.anchor[d] >> (Grid::LMAX - c.level));
                    return sum & 1;
                }
                void build_level(Level & L, bool coarsest);
                static void find_unchanged_cells(Level & L, Level & C, const Transfer & to_coarse, int radius);
                static std::vector<char> cells_needed(const Level & L, int radius);
                static void dilate(const Level & L, std::vector<char> & mark, int hops);
                static Level compact_level(Level & L, const std::vector<char> & keep, std::vector<IndexInt> & index);
            };

            //==========================================================================================
            ///
            /// Full Approximation Storage (FAS) multigrid on an adaptively refined grid.
            ///
            /// The grid hierarchy is the user's grid truncated at every level (AMRMultiGridHierarchy):
            /// level 0 is the user's grid (finest leaves at lmax), level 1 the grid with every leaf finer than
            /// lmax-1 replaced by its parent, ..., down to the base grid at levelmin and further to uniform grids
            /// coarser than the base grid, ending at the coarsest level (4 cells per dimension if periodic).
            /// On every level only the finest cells are relaxed (Brandt's multi-level adaptive technique): the coarser
            /// cells are the same unknowns as on the next level, where they get the coarse grid correction. The FAS
            /// source of the coarse levels carries the effect of the refinement on the coarse cells.
            ///
            /// The Laplacian is the flux-conservative cell centred one: across a coarse/fine face the fine cell uses
            /// a ghost value at its own tangential position, the coarse value plus the coarse cell's gradient times
            /// the offset, and the coarse cell uses the sum of the fluxes through the fine sub-faces (so the
            /// volume integral of the Laplacian vanishes exactly on a periodic grid).
            ///
            /// Usage:
            ///   AMRMultiGridSolver<NDIM> solver(grid);        // any AdaptiveMPIGrid<NDIM, T>
            ///   int id = solver.add_external_field(delta);     // per local leaf of grid (restricted to all levels)
            ///   AMREquation<NDIM> eq = [id](auto & sol, int level, IndexInt i) {
            ///       auto [lap, dlap] = sol.get_laplacian(level, i);
            ///       return std::pair<double,double>{lap - sol.get_external_field(id, level, i), dlap};
            ///   };
            ///   solver.solve(eq);
            ///   auto & phi = solver.get_solution();           // per local leaf of grid (same indices)
            ///
            /// Several equations on the same leaves: build the hierarchy once and give it to each solver (it is most
            /// of the memory and of the setup time; each solver then only holds its fields)
            ///   auto h = std::make_shared<const AMRMultiGridHierarchy<NDIM>>(grid);
            ///   AMRMultiGridSolver<NDIM> poisson(h), scalar(h);
            ///
            /// Non-periodic axes have Dirichlet boundary conditions (set_boundary_value, default 0) on the face of
            /// the box. For periodic equations that only fix f up to a constant (Poisson) the source must have zero
            /// volume-weighted mean.
            ///
            //==========================================================================================
            template <int NDIM>
            class AMRMultiGridSolver {
              public:
                using Hierarchy = AMRMultiGridHierarchy<NDIM>;
                using Grid = typename Hierarchy::Grid;
                using Cell = typename Grid::Cell;
                using CellRef = FML::GRID::AMRCellRef;
                using Transfer = typename Hierarchy::Transfer;
                using Vec = std::array<double, NDIM>;
                using FaceVec = std::array<double, 2 * NDIM>;
                using FaceNeighbors = typename Grid::FaceNeighbors;

                static constexpr int NFACE = Hierarchy::NFACE;
                static constexpr int NSUB = Hierarchy::NSUB;

              private:
                using Face = typename Hierarchy::Face;
                using Level = typename Hierarchy::Level;
                using ActiveSet = typename Hierarchy::ActiveSet;

                // The fields of the solver on a level of the hierarchy
                struct Fields {
                    std::vector<double> f, fghost;        // The solution
                    std::vector<double> S;                // The FAS source (not stored on level 0, where it is 0)
                    std::vector<double> f0; // The restricted solution (to form the correction; not on level 0)
                    std::vector<Vec> grad, gradghost;     // Gradient of f in every cell (only with _gradient_all)
                    std::vector<FaceVec> fdiff, fdiffghost; // One-sided face differences (only with _face_differences)
                    double meanL{0.0};                    // Mean of L - S (when _subtract_mean)
                    std::vector<std::vector<double>> ext; // External fields
                    std::vector<double> bcval;            // Dirichlet value on each face (if any axis is non-periodic)
                };

                std::shared_ptr<const Hierarchy> _h;
                std::vector<Fields> _fields;
                // The gradient of f in the coarse_side cells of the level being worked on (without _gradient_all).
                // It is only read on the level it was computed for, right after update_gradients, so one buffer (the
                // size of the largest level) serves all the levels instead of one array per level
                std::vector<Vec> _grad, _gradghost;
                // Temporaries of vcycle (one set for all the levels)
                std::vector<double> _res_tmp, _rescoarse_tmp, _scopy_tmp;
                bool _verbose{true};

                // Parameters
                int _ngs_pre = 2;           // Pre-smoothing sweeps
                int _ngs_post = 2;          // Post-smoothing sweeps
                int _ngs_first = 0;         // Sweeps on level 0 before the first V-cycle
                int _ngs_coarsest_max = 1000; // Maximum number of sweeps on the coarsest level
                double _coarsest_reduction = 1e-3; // Residual reduction on the coarsest level
                int _maxsteps = 100;         // Maximum number of V-cycles
                double _eps_converge = 1e-8; // Convergence parameter
                bool _use_residual_criterion = false; // Residual < eps (true) or residual / initial < eps (false)
                bool _coarse_fine_gradient = true;    // Ghost value across coarse/fine faces with the coarse gradient
                bool _limit_coarse_fine_gradient = false; // That gradient limited (minmod)
                int _coarsest_solve_level = -1; // The V-cycles stop at the level whose finest cells are at this level
                int _truncation_level = -1;     // Solve only up to this refinement level, interpolate the finer leaves
                bool _truncated_current = false; // The field is that of the last truncated solve (no new guess since)
                bool _subtract_mean = false;          // Solve L(f) = <L(f)> (equations that fix f up to a constant)
                bool _gradient_all = false;           // Keep the gradient of f in every cell (for get_hessian)
                bool _face_differences = false; // Keep the face differences in every cell (for get_plaquette_squares)

                AMREquation<NDIM> _equation;
                AMRBoundaryFunction<NDIM> _boundary;
                AMRUpdateFunction<NDIM> _update; // Custom Gauss-Seidel update (empty: Newton)

                // Partial solve (solve(eq, min_active_level)): see AMRMultiGridHierarchy::ActiveSet. _as is the set
                // in use (nullptr: a full solve)
                const ActiveSet * _as{nullptr};
                std::unique_ptr<ActiveSet> _mask_as; // The set of the last solve(eq, unknown)
                bool _coarse_consistent{false}; // f on the coarse levels is the restriction of f on level 0
                bool is_active(int level, IndexInt i) const { return _as == nullptr or _as->act[level][i]; }
                bool partial() const { return _as != nullptr; }
                void refresh_coarse_levels(bool all);
                static double cell_volume(int level) { return std::ldexp(1.0, -NDIM * level); }
                SolveResult _last_result{};

                //======================================================================
                // Internals
                //======================================================================
                const Level & geo(int level) const { return _h->level(level); }
                template <class V>
                static double value(const std::vector<V> & v, const std::vector<V> & vg, IndexInt r) {
                    return r >= 0 ? v[r] : vg[-1 - r];
                }
                // The FAS source in a cell (0 on level 0)
                double source(int level, IndexInt i) const { return level == 0 ? 0.0 : _fields[level].S[i]; }
                // Where the gradient of f on a level is kept
                const std::vector<Vec> & grad(int level) const { return _gradient_all ? _fields[level].grad : _grad; }
                const std::vector<Vec> & gradghost(int level) const {
                    return _gradient_all ? _fields[level].gradghost : _gradghost;
                }

                void init_fields();
                double residual_for_coarse(int level, std::vector<double> & res);
                // Compact hierarchy with set_subtract_mean_residual: the volume integral of the residual (S - L) on a
                // level from res_cells and the level-0 residuals of the leaves with the same equation there (level 0:
                // computes every leaf's residual into res and the sums per level). Sets meanL to minus it
                void compact_mean_residual(int level, std::vector<double> & res);
                std::vector<double> _mean_bucket; // Per level: the volume integral of the level-0 residuals of leaf_same
                void compute_boundary_values();
                Vec cell_gradient(int level,
                                  IndexInt i,
                                  const std::vector<double> & v,
                                  const std::vector<double> & vg,
                                  bool homogeneous,
                                  bool limited = false,
                                  const std::vector<Vec> * gc = nullptr,
                                  const std::vector<Vec> * gcghost = nullptr) const;
                bool has_coarser_face(int level, IndexInt i) const;
                void coarse_fine_gradient_pass(int level,
                                               const std::vector<double> & v,
                                               const std::vector<double> & vg,
                                               std::vector<Vec> & G,
                                               std::vector<Vec> & GG,
                                               bool limited,
                                               const std::vector<typename Hierarchy::LocalIndex> * list) const;
                void update_gradients(int level);
                double newton_update(int level, IndexInt i);
                void gauss_seidel(int level, int nsweeps);
                // Relax these cells ([color][0: boundary, 1: interior]) instead of the level's relax lists
                using RelaxLists = std::array<std::array<std::vector<typename Hierarchy::LocalIndex>, 2>, 2>;
                void gauss_seidel(int level, int nsweeps, const RelaxLists * cells);
                double compute_residual(int level, std::vector<double> & res);
                double norm(int level, const std::vector<double> & res) const;
                void solve_coarsest(int level);
                void prolong_correction(int coarse_level);
                void vcycle(int level);
                SolveResult solve_impl(const AMREquation<NDIM> & equation);
                SolveResult solve_truncated(const AMREquation<NDIM> & equation);

              public:
                AMRMultiGridSolver() = default;

                /// The solver on the leaves of grid, with its own hierarchy. coarsest_level is the refinement level of
                /// the coarsest grid (default: 2 if any axis is periodic, otherwise 1)
                template <class T>
                AMRMultiGridSolver(const FML::GRID::AdaptiveMPIGrid<NDIM, T> & grid,
                                   int coarsest_level = -1,
                                   bool verbose = true);

                /// The solver on a hierarchy shared with other solvers (on the same leaves)
                explicit AMRMultiGridSolver(std::shared_ptr<const Hierarchy> hierarchy, bool verbose = true);

                //======================================================================
                // Setup
                //======================================================================
                /// An external field (per local leaf of the grid, e.g. the density). It is restricted (volume average)
                /// to all levels. Returns the id to use in get_external_field
                int add_external_field(const std::vector<double> & values);
                /// Replace the values of an external field (per local leaf of the grid) and restrict them to all levels
                void set_external_field(int id, const std::vector<double> & values);
                /// Dirichlet value on the non-periodic faces of the box (default 0)
                void set_boundary_value(const AMRBoundaryFunction<NDIM> & bc) {
                    _boundary = bc;
                    compute_boundary_values();
                }
                void set_initial_guess(double guess);
                void set_initial_guess(const std::vector<double> & guess);

                void set_epsilon(double eps) { _eps_converge = eps; }
                void set_maxsteps(int maxsteps) { _maxsteps = maxsteps; }
                void set_ngs_sweeps(int pre, int post, int first = 0) {
                    _ngs_pre = pre;
                    _ngs_post = post;
                    _ngs_first = first;
                }
                void set_coarsest_solve(double reduction, int max_sweeps) {
                    _coarsest_reduction = reduction;
                    _ngs_coarsest_max = max_sweeps;
                }
                /// true: converged when the (volume weighted rms) residual < eps. false (default): when the residual
                /// relative to the initial residual < eps
                void set_convergence_criterion_residual(bool use_residual) { _use_residual_criterion = use_residual; }
                void set_verbose(bool verbose) { _verbose = verbose; }
                /// Coarse/fine faces: the fine cell sees the coarse value plus the coarse gradient times the tangential
                /// offset (true, default) or just the coarse value (false: only first order at the interface)
                void set_coarse_fine_gradient(bool use_gradient) { _coarse_fine_gradient = use_gradient; }
                /// Limit the coarse gradient of the coarse/fine ghost values (minmod of the one-sided differences;
                /// default false). The ghost value then lies between the coarse value and that of its neighbour, so
                /// the Laplacian has non-negative neighbour weights and a positive field stays positive (a discrete
                /// maximum principle), at the cost of a first order ghost at extrema of f. For equations that need
                /// f > 0 with large contrasts (the dilaton). With set_gradient_field(true) get_hessian uses the
                /// limited gradient too
                void set_coarse_fine_limiter(bool limit) { _limit_coarse_fine_gradient = limit; }
                /// Stop the V-cycles at the multigrid level whose finest cells are at this refinement level (or the
                /// level 0 grid, if it is coarser): that level is solved by Gauss-Seidel sweeps as the coarsest one
                /// (residual reduced by set_coarsest_solve). -1 (default): all the levels of the hierarchy. For
                /// equations with a mass term m^2 f (a screened scalar with a short Compton wavelength): on grids with
                /// cells much larger than 1/m the operator is dominated by the mass term, the sweeps alone damp the
                /// error there, and the coarse corrections of such grids (which cannot represent the fine problem when
                /// the field has deep wells) can make the V-cycles stall (seen for f(R), AMRFofrSolver.h). Changing it
                /// needs no new hierarchy (e.g. AMRCode's solvers share one)
                void set_coarsest_solve_level(int refinement_level) { _coarsest_solve_level = refinement_level; }
                /// Level truncation (Barreira, Bose & Li 2015, arXiv:1511.08200; default -1: off): the equation is solved only
                /// on the multigrid level whose finest cells are at this refinement level (the composite grid of the
                /// leaves truncated there, with the external fields restricted to it: their volume averages), with the
                /// V-cycles starting from it, and the finer leaves get the solution by linear interpolation (the coarse
                /// value plus its gradient times the offset, level by level, as a coarse-grid correction is prolonged).
                /// Their fifth force is then the gradient of the interpolated field. For screened fifth forces, which
                /// are a small correction in the dense (refined) regions: the iterations on the finest levels, most of
                /// the cost, are skipped. A partial solve (solve(eq, min_active_level)) with all its unknowns finer than
                /// the truncation does nothing (the coarse solution and so the interpolation do not change); otherwise,
                /// and for solve(eq, unknown), a truncated full solve. Needs a full hierarchy (compact = false)
                void set_truncation_level(int refinement_level) { _truncation_level = refinement_level; }
                int get_truncation_level() const { return _truncation_level; }
                /// The multigrid level the truncated solve starts at (0: no truncation): the finest whose finest cells
                /// are at or below the truncation level
                int get_truncation_vcycle_level() const {
                    if (_truncation_level < 0)
                        return 0;
                    int T = 0;
                    while (T + 1 < get_n_levels() and geo(T).lfine > _truncation_level)
                        T++;
                    return T;
                }
                /// The multigrid level the V-cycles stop at (see set_coarsest_solve_level)
                int get_coarsest_vcycle_level() const {
                    int bottom = get_n_levels() - 1;
                    if (_coarsest_solve_level >= 0)
                        while (bottom > 0 and geo(bottom).lfine < _coarsest_solve_level)
                            bottom--;
                    return bottom;
                }
                /// For equations with L(f + const) = L(f) on a periodic grid (Poisson-like, DGP): a discretized
                /// non-linear term does not have exactly zero mean, so there is no exact solution. With this we solve
                /// L(f) = c instead, c the volume weighted mean of L - S on each level (as in MultiGridSolver)
                void set_subtract_mean_residual(bool subtract) { _subtract_mean = subtract; }
                /// Keep the gradient of f in every cell (before each sweep and residual), needed by get_hessian
                void set_gradient_field(bool keep) { _gradient_all = keep; }
                /// Keep the one-sided face differences of f in every cell too (with the gradient field, before each
                /// sweep and residual), needed by get_plaquette_squares
                void set_face_difference_field(bool keep) { _face_differences = keep; }
                /// Replace the Newton step of the Gauss-Seidel sweeps by a custom update (see AMRUpdateFunction; the
                /// equation is still used for the residuals and the FAS sources). An empty function restores Newton
                void set_custom_update(const AMRUpdateFunction<NDIM> & update) { _update = update; }

                //======================================================================
                // Solve
                //======================================================================
                SolveResult solve(const AMREquation<NDIM> & equation);
                /// Partial solve (e.g. for subcycling): only the leaves at refinement level >= min_active_level are
                /// unknowns. The coarser leaves keep their current values (from the initial guess or the last solve)
                /// and act as Dirichlet boundary values through the coarse/fine interface. The V-cycle still goes
                /// down to the coarsest level, relaxing only the coarse cells made entirely of unknown leaves (cells
                /// that also contain fixed leaves are boundary values), so the work in the sweeps scales with the
                /// number of unknown leaves (restriction and prolongation still pass over all leaves).
                /// min_active_level <= the base level is a full solve.
                /// set_subtract_mean_residual is ignored in a partial solve (the fixed cells fix the constant).
                /// Limitation: the coarse levels hold fixed every cell that mixes fixed and unknown leaves, so the
                /// boundary of the unknown region is moved by up to a coarse cell there. When a large unknown region
                /// lies next to the fixed cells this can make the V-cycle stagnate: the solve then stops early (3
                /// V-cycles reducing the residual by less than 0.8) without converging; do a full solve in that case.
                /// (A coarse operator that knows where the boundary is, Guillet & Teyssier 2011, would fix this)
                SolveResult solve(const AMREquation<NDIM> & equation, int min_active_level);
                /// Partial solve with any set of unknown leaves (unknown[i] != 0 for local leaf i; the others keep their
                /// values and act as Dirichlet values, as in solve(eq, min_active_level)), e.g. to leave out the leaves
                /// of screened regions (Barreira, Bose & Li 2015, arXiv:1511.08200; AMRFofrSolver.h). The set is built
                /// for this call (collective; not cached). All leaves unknown: a full solve
                SolveResult solve(const AMREquation<NDIM> & equation, const std::vector<char> & unknown);
                SolveResult get_solve_result() const { return _last_result; }

                /// The solution on the grid (per local leaf, same indices as the grid given to the constructor)
                const std::vector<double> & get_solution() const { return _fields[0].f; }
                /// The gradient of the solution in every local leaf
                std::vector<Vec> get_solution_gradient() const;
                /// The (volume weighted rms) residual on the grid for the current solution
                double get_residual();
                /// The same on a multigrid level (e.g. the level of a truncated solve, get_truncation_vcycle_level); it
                /// also updates the gradient field there
                double get_residual(int level) {
                    std::vector<double> res;
                    return compute_residual(level, res);
                }

                //======================================================================
                // Helpers for the equation (level 0 is the grid, higher levels are coarser)
                //======================================================================
                int get_n_levels() const { return _h->get_n_levels(); }
                const Grid & get_grid(int level) const { return geo(level).grid; }
                const Cell & get_cell(int level, IndexInt i) const { return geo(level).grid.get_cell(i); }
                double get_cell_size(int level, IndexInt i) const { return Grid::get_cell_size(get_cell(level, i).level); }
                Vec get_position(int level, IndexInt i) const { return Grid::get_cell_center(get_cell(level, i)); }
                double get_field(int level, IndexInt i) const { return _fields[level].f[i]; }
                double get_external_field(int id, int level, IndexInt i) const { return _fields[level].ext[id][i]; }
                /// The Laplacian of f in a cell and its derivative with respect to f in the cell
                std::pair<double, double> get_laplacian(int level, IndexInt i) const {
                    auto [comp, dlap] = get_laplacian_components(level, i);
                    double lap = 0.0;
                    for (int d = 0; d < NDIM; d++)
                        lap += comp[d];
                    return {lap, dlap};
                }
                /// The Laplacian split by direction (the flux difference along each axis, d^2f/dx_d^2) and the
                /// derivative of the Laplacian with respect to f in the cell
                std::pair<Vec, double> get_laplacian_components(int level, IndexInt i) const;
                /// The second derivatives d^2f/dx_a dx_b in a cell (needs set_gradient_field(true)). The diagonal is
                /// get_laplacian_components, the mixed ones are the (symmetrized) derivatives of the gradient field
                /// across the faces: on a uniform grid the usual (f[+,+] - f[+,-] - f[-,+] + f[-,-]) / 4h^2. The
                /// gradient field is computed before each sweep, so the mixed terms are lagged within a sweep (the
                /// result does not depend on the order of the cells or the number of tasks). dlap (if given) gets the
                /// derivative of the Laplacian with respect to f in the cell
                std::array<Vec, NDIM> get_hessian(int level, IndexInt i, double * dlap = nullptr) const;
                /// The one-sided (outward) differences of f across the faces of a cell, E[2d + s] = (f_face - f) / dist
                /// (s = 0 the lower, 1 the upper face; f_face and dist as in the Laplacian: the neighbour, the mean of
                /// the finer neighbours at 0.75 h, the coarse ghost value at 1.5 h, the Dirichlet value at 0.5 h).
                /// The Laplacian component along d is (E[2d] + E[2d + 1]) / h
                FaceVec get_face_differences(int level, IndexInt i) const;
                /// Sum over a != b of (d^2 f / dx_a dx_b)^2 from plaquette differences: for each pair the mean of the
                /// squares of (E_b(y) - E_b(x)) / dist over the faces of the cell along a (y the neighbour there, its
                /// E_b the lagged face-difference field, see set_face_difference_field) and the two faces along b,
                /// symmetrized in a and b. On a uniform grid these are the four plaquettes (f_x - f_{x+s e_a} -
                /// f_{x+t e_b} + f_{x+s e_a+t e_b}) / h^2, and with the compact diagonal (get_laplacian_components) the
                /// sum over the box of (D^2 f)^2 - sum_ab f_ab^2 is zero (summation by parts), as in the continuum
                /// where it is a total derivative (DGP, Galileons). Across refinement boundaries this holds only
                /// approximately. Needs set_gradient_field(true) and set_face_difference_field(true)
                double get_plaquette_squares(int level, IndexInt i) const;
                /// The gradient of f in a cell (centred, from the face neighbours). Across a coarser face the ghost value
                /// of the Laplacian (coarse value + the stored coarse gradient times the tangential offset; the coarse
                /// gradient is that of the last residual evaluation, as for the Laplacian), before any solve the
                /// coarse value
                Vec get_gradient(int level, IndexInt i) const {
                    const auto & F = _fields[level];
                    const auto & G = grad(level);
                    const auto & GG = gradghost(level);
                    if (_coarse_fine_gradient and G.size() == size_t(geo(level).grid.get_n_local()) and
                        GG.size() == size_t(geo(level).grid.get_n_ghost()))
                        return cell_gradient(level, i, F.f, F.fghost, false, false, &G, &GG);
                    return cell_gradient(level, i, F.f, F.fghost, false);
                }

                /// The face neighbour of cell i of a level across the face (dim, sign = -1 or +1) if it is a leaf at the
                /// same level: its index (>= 0 a local cell, < 0 the ghost -1 - index), otherwise
                /// std::numeric_limits<IndexInt>::min() (coarser, finer or the boundary of the box)
                IndexInt get_same_level_neighbor(int level, IndexInt i, int dim, int sign) const {
                    const Face F = geo(level).face(i, 2 * dim + (sign < 0 ? 0 : 1));
                    return F.rel == FaceNeighbors::SAME ? IndexInt(F.nb[0]) : std::numeric_limits<IndexInt>::min();
                }

                /// The hierarchy (to share it with another solver on the same leaves)
                std::shared_ptr<const Hierarchy> get_hierarchy() const { return _h; }

                /// Print the levels (collective, prints on task 0)
                void info() const { _h->info(); }
                /// Bytes allocated by the solver, by part, summed over the tasks (collective). With include_hierarchy
                /// false only the fields of this solver (for a hierarchy shared with other solvers, count it once)
                std::map<std::string, double> memory_usage(bool include_hierarchy = true) const;
            };

            //==========================================================================================
            // The hierarchy
            //==========================================================================================

            template <int NDIM>
            template <class T>
            AMRMultiGridHierarchy<NDIM>::AMRMultiGridHierarchy(const FML::GRID::AdaptiveMPIGrid<NDIM, T> & grid,
                                                               int coarsest_level,
                                                               bool compact,
                                                               int stencil_radius)
                : _compact(compact), _stencil_radius(stencil_radius) {
                assert_mpi(stencil_radius >= 1, "AMRMultiGridHierarchy: stencil_radius must be >= 1");
                // The finest level in use
                int lmax = grid.get_levelmin();
                for (IndexInt i = 0; i < grid.get_n_local(); i++)
                    lmax = std::max(lmax, int(grid.get_cell(i).level));
#ifdef USE_MPI
                MPI_Allreduce(MPI_IN_PLACE, &lmax, 1, MPI_INT, MPI_MAX, FML::communicator);
#endif
                bool periodic = false;
                for (int d = 0; d < NDIM; d++) {
                    periodic = periodic or grid.get_periodic()[d];
                    _any_nonperiodic = _any_nonperiodic or not grid.get_periodic()[d];
                }
                if (coarsest_level < 0)
                    coarsest_level = periodic ? 2 : 1;
                coarsest_level = std::min(coarsest_level, lmax);
                assert_mpi(coarsest_level >= (periodic ? 2 : 1), "AMRMultiGridHierarchy: coarsest level too small");
                const int levelmin = grid.get_levelmin();

                // The hierarchy: level 0 is a copy of the leaf set (same partition and local indices), level l the
                // grid truncated at lmax - l. The levels are made one at a time, finest first: level l is made in
                // full, and once level l + 1 exists (the transfer to it says which cells of level l have the same
                // equation on both) level l is compacted. So at most two full levels exist at a time
                const int nlevels = lmax - coarsest_level + 1;
                _levels.resize(nlevels);
                auto compacted = [&](int l) { return _compact and l >= 1 and lmax - l > levelmin; };

                Level cur; // Level l, full
                cur.grid = grid.template truncated<char>(lmax);
                cur.lfine = lmax;
                build_level(cur, nlevels == 1);
                std::vector<char> contains_kept; // Per cell of cur: contains a cell kept on level l - 1
                Transfer prev_to_cur;            // Level l - 1 (full indices) -> cur
                std::vector<char> prev_keep;     // Per cell of level l - 1 (full indices): kept
                std::vector<IndexInt> prev_index;
                IndexInt prev_n = 0;
                for (int l = 0; l < nlevels; l++) {
                    const IndexInt n = cur.grid.get_n_local();
                    Level next;
                    Transfer cur_to_next;
                    if (l + 1 < nlevels) {
                        next.grid = cur.grid.template truncated<char>(lmax - l - 1);
                        next.lfine = lmax - l - 1;
                        build_level(next, l + 1 == nlevels - 1);
                        cur_to_next = Transfer(cur.grid, next.grid);
                        find_unchanged_cells(cur, next, cur_to_next, _stencil_radius);
                    }

                    // The leaves of level 0 that are the same cell with the same equation on level l (not in res_cells;
                    // on the coarsest level every cell is computed)
                    if (_compact and l >= 1) {
                        assert_mpi(nlevels <= 16, "AMRMultiGridHierarchy: compact hierarchies have at most 16 levels");
                        std::vector<char> changed(n, 1), leaf_changed;
                        if (l + 1 < nlevels) {
                            changed.assign(n, 0);
                            for (auto i : cur.res_cells)
                                changed[i] = 1;
                        }
                        Transfer to_leaves(_levels[0].grid, cur.grid);
                        to_leaves.gather_from_coarse(changed, leaf_changed);
                        const auto & g0 = _levels[0].grid;
                        if (l == 1)
                            _leaf_same.assign(g0.get_n_local(), 0);
                        for (IndexInt i = 0; i < g0.get_n_local(); i++)
                            if (int(g0.get_cell(i).level) <= cur.lfine and not leaf_changed[i])
                                _leaf_same[i] |= uint16_t(1u << l);
                    }

                    // The cells kept on level l: all, or (compact) the cells used here and those kept on l - 1
                    std::vector<char> keep(n, 1);
                    if (compacted(l)) {
                        keep = cells_needed(cur, _stencil_radius);
                        for (IndexInt i = 0; i < n; i++)
                            keep[i] = keep[i] or contains_kept[i];
                    }
                    // The kept cells that level l - 1 (compact) does not keep get their values from level 0
                    const bool need_from_leaves = l >= 2 and compacted(l - 1);
                    std::vector<char> leaf_keep;
                    Transfer from_leaves;
                    if (need_from_leaves) {
                        std::vector<char> first(n, 0);
                        for (IndexInt i = 0; i < n; i++)
                            first[i] = keep[i] and not contains_kept[i];
                        from_leaves = Transfer(_levels[0].grid, cur.grid);
                        from_leaves.gather_from_coarse(first, leaf_keep);
                    }
                    // The cells of l + 1 that contain a kept cell of l (kept there too). Not for level 0 (or a full
                    // level): its leaves that level 1 does not keep get their values from the level that does
                    std::vector<char> next_contains;
                    if (l + 1 < nlevels) {
                        std::vector<double> ind(n), indc;
                        for (IndexInt i = 0; i < n; i++)
                            ind[i] = keep[i] and compacted(l) ? 1.0 : 0.0;
                        cur_to_next.restrict_average(ind, indc);
                        next_contains.resize(indc.size());
                        for (size_t j = 0; j < indc.size(); j++)
                            next_contains[j] = indc[j] > 0.0 ? 1 : 0;
                    }

                    // Compact level l and finish the transfer l - 1 -> l
                    std::vector<IndexInt> index;
                    Level L;
                    if (compacted(l)) {
                        L = compact_level(cur, keep, index);
                        if (_stencil_radius > 1) {
                            // The cells with all their face neighbours stored (the only ones with a gradient)
                            const IndexInt nk = L.grid.get_n_local();
                            L.all_faces.assign(nk, 1);
                            for (IndexInt i = 0; i < nk; i++)
                                for (int f = 0; f < NFACE and L.all_faces[i]; f++) {
                                    const Face F = L.face(i, f);
                                    for (int j = 0; j < F.n; j++)
                                        if (F.nb[j] == MISSING)
                                            L.all_faces[i] = 0;
                                }
                        }
                    } else {
                        index.resize(n);
                        for (IndexInt i = 0; i < n; i++)
                            index[i] = i;
                        L = std::move(cur);
                    }
                    const IndexInt nkept = L.grid.get_n_local();
                    if (l > 0) {
                        if (compacted(l - 1) or compacted(l)) {
                            // The fine cells kept on l - 1 whose coarse cell is kept on l (every kept cell if l - 1 is
                            // compact; level 0 keeps every leaf, but only those in the cells kept on level 1 are paired)
                            std::vector<char> coarse_kept;
                            prev_to_cur.gather_from_coarse(keep, coarse_kept);
                            for (size_t i = 0; i < prev_keep.size(); i++)
                                prev_keep[i] = prev_keep[i] and coarse_kept[i];
                            _levels[l - 1].to_coarse = prev_to_cur.filtered(prev_keep, prev_index, prev_n, index, nkept);
                        } else {
                            _levels[l - 1].to_coarse = std::move(prev_to_cur);
                        }
                    }
                    if (need_from_leaves) {
                        std::vector<IndexInt> leaf_index(_levels[0].grid.get_n_local());
                        for (size_t i = 0; i < leaf_index.size(); i++)
                            leaf_index[i] = IndexInt(i);
                        L.from_leaves =
                            from_leaves.filtered(leaf_keep, leaf_index, IndexInt(leaf_index.size()), index, nkept);
                        L.has_from_leaves = true;
                    }
                    _levels[l] = std::move(L);

                    prev_keep = std::move(keep);
                    prev_index = std::move(index);
                    prev_n = nkept;
                    prev_to_cur = std::move(cur_to_next);
                    contains_kept = std::move(next_contains);
                    cur = std::move(next);
                }
            }

            // The cells of a full level that a compact level keeps, besides those kept on the finer level (see the
            // class description). L has its faces, relaxed cells, coarse_side, res_cells and same_as_fine
            template <int NDIM>
            void AMRMultiGridHierarchy<NDIM>::dilate(const Level & L, std::vector<char> & mark, int hops) {
                // mark |= a face neighbour is marked, hops times (the relation is symmetric)
                const IndexInt n = L.grid.get_n_local();
                for (int h = 0; h < hops; h++) {
                    std::vector<char> ghost;
                    L.grid.communicate_ghosts(mark, ghost);
                    std::vector<char> out(mark);
                    for (IndexInt i = 0; i < n; i++) {
                        for (int f = 0; f < NFACE and not out[i]; f++) {
                            const Face F = L.face(i, f);
                            for (int j = 0; j < F.n; j++)
                                out[i] = out[i] or (F.nb[j] >= 0 ? mark[F.nb[j]] : ghost[-1 - F.nb[j]]);
                        }
                    }
                    mark.swap(out);
                }
            }

            template <int NDIM>
            std::vector<char> AMRMultiGridHierarchy<NDIM>::cells_needed(const Level & L, int radius) {
                const IndexInt n = L.grid.get_n_local();
                // The cells with a full stencil: relaxed (at the finest level), coarse source computed, residual
                // needed, gradient needed (next to a finer cell)
                std::vector<char> full(n, 0);
                for (IndexInt i = 0; i < n; i++)
                    full[i] = L.grid.get_cell(i).level == L.lfine or not L.same_as_fine[i];
                for (auto i : L.res_cells)
                    full[i] = 1;
                for (auto i : L.coarse_side)
                    full[i] = 1;
                // and their face neighbours, radius rings of them (the relation is symmetric: a cell is needed if one
                // of its own face neighbours has a full stencil)
                std::vector<char> keep(full);
                dilate(L, keep, radius);
                return keep;
            }

            // The kept cells of a full level, with the faces, lists and sets in the new indices (index: the new index
            // of every cell, -1 if dropped). A face neighbour that is not kept is MISSING: only the faces of the cells
            // with a full stencil are used, and those are checked to be complete
            template <int NDIM>
            typename AMRMultiGridHierarchy<NDIM>::Level
            AMRMultiGridHierarchy<NDIM>::compact_level(Level & L, const std::vector<char> & keep, std::vector<IndexInt> & index) {
                Level C;
                std::vector<IndexInt> gindex;
                C.grid = L.grid.subset(keep, &index, &gindex);
                C.lfine = L.lfine;
                auto ref = [&](int32_t r) -> int32_t {
                    const IndexInt k = r >= 0 ? index[r] : gindex[-1 - r];
                    return k < 0 ? MISSING : int32_t(r >= 0 ? k : -1 - k);
                };
                const IndexInt n = L.grid.get_n_local(), nc = C.grid.get_n_local();
                C.face_code.resize(size_t(nc) * NFACE);
                C.face_nb.resize(size_t(nc) * NFACE);
                for (IndexInt i = 0; i < n; i++) {
                    if (index[i] < 0)
                        continue;
                    for (int f = 0; f < NFACE; f++) {
                        const size_t k = size_t(i) * NFACE + f, kc = size_t(index[i]) * NFACE + f;
                        C.face_code[kc] = L.face_code[k];
                        const Face F = L.face(i, f);
                        if (F.rel == FaceNeighbors::FINER) {
                            C.face_nb[kc] = int32_t(C.finer_nb.size() / NSUB);
                            for (int j = 0; j < NSUB; j++)
                                C.finer_nb.push_back(ref(F.nb[j]));
                        } else if (F.rel != FaceNeighbors::BOUNDARY) {
                            C.face_nb[kc] = ref(F.nb[0]);
                        } else {
                            C.face_nb[kc] = 0;
                        }
                    }
                }
                C.finer_nb.shrink_to_fit();
                auto remap = [&](const std::vector<LocalIndex> & list) {
                    std::vector<LocalIndex> out;
                    out.reserve(list.size());
                    for (auto i : list) {
                        assert_mpi(index[i] >= 0, "AMRMultiGridHierarchy: a cell with a full stencil is not kept");
                        out.push_back(LocalIndex(index[i]));
                    }
                    return out;
                };
                for (int c = 0; c < 2; c++)
                    for (int b = 0; b < 2; b++)
                        C.relax[c][b] = remap(L.relax[c][b]);
                C.coarse_side = remap(L.coarse_side);
                C.res_cells = remap(L.res_cells);
                C.same_as_fine.resize(nc);
                for (IndexInt i = 0; i < n; i++)
                    if (index[i] >= 0)
                        C.same_as_fine[index[i]] = L.same_as_fine[i];
                // The cells with a full stencil must have all their face neighbours
                auto complete = [&](IndexInt i) {
                    for (int f = 0; f < NFACE; f++) {
                        const Face F = C.face(i, f);
                        for (int j = 0; j < F.n; j++)
                            assert_mpi(F.nb[j] != MISSING, "AMRMultiGridHierarchy: a needed face neighbour is not kept");
                    }
                };
                for (IndexInt i = 0; i < nc; i++)
                    if (C.grid.get_cell(i).level == C.lfine or not C.same_as_fine[i])
                        complete(i);
                for (auto i : C.res_cells)
                    complete(i);
                for (auto i : C.coarse_side)
                    complete(i);
                return C;
            }

            template <int NDIM>
            void AMRMultiGridHierarchy<NDIM>::build_level(Level & L, bool coarsest) {
                const auto & g = L.grid;
                const IndexInt n = g.get_n_local();
                assert_mpi(n + g.get_n_ghost() < IndexInt(std::numeric_limits<int32_t>::max()),
                           "AMRMultiGridHierarchy: too many cells on one task for 32 bit indices");
                L.face_code.assign(size_t(n) * NFACE, uint8_t(FaceNeighbors::BOUNDARY + 2));
                L.face_nb.assign(size_t(n) * NFACE, 0);
                L.finer_nb.clear();
                L.coarse_side.clear();
                for (int c = 0; c < 2; c++)
                    for (int b = 0; b < 2; b++)
                        L.relax[c][b].clear();

                std::vector<char> is_boundary(n, 0);
                for (auto i : g.get_boundary_cells())
                    is_boundary[i] = 1;

                auto ref = [](const CellRef & r) { return int32_t(r.is_local() ? r.index : -1 - r.index); };
                for (IndexInt i = 0; i < n; i++) {
                    const Cell & c = g.get_cell(i);
                    bool has_finer = false;
                    for (int d = 0; d < NDIM; d++) {
                        for (int s = 0; s < 2; s++) {
                            auto nb = g.get_face_neighbors(i, d, s == 0 ? -1 : +1);
                            const size_t k = size_t(i) * NFACE + 2 * d + s;
                            for (int j = 0; j < nb.n; j++)
                                assert_mpi(bool(nb.cells[j]), "AMRMultiGridHierarchy: missing face neighbour");
                            uint8_t tbits = 0;
                            switch (nb.relation) {
                                case FaceNeighbors::SAME:
                                    L.face_nb[k] = ref(nb.cells[0]);
                                    break;
                                case FaceNeighbors::COARSER: {
                                    L.face_nb[k] = ref(nb.cells[0]);
                                    const Cell & C = g.get_cell(nb.cells[0]);
                                    for (int t = 0; t < NDIM; t++)
                                        if (t != d and c.anchor[t] != C.anchor[t])
                                            tbits |= uint8_t(1u << t);
                                    break;
                                }
                                case FaceNeighbors::FINER:
                                    assert_mpi(nb.n == NSUB,
                                               "AMRMultiGridHierarchy: a finer face without all its sub-faces");
                                    has_finer = true;
                                    L.face_nb[k] = int32_t(L.finer_nb.size() / NSUB);
                                    for (int j = 0; j < NSUB; j++)
                                        L.finer_nb.push_back(ref(nb.cells[j]));
                                    break;
                                default:
                                    break;
                            }
                            L.face_code[k] = uint8_t((nb.relation + 2) | (tbits << 2));
                        }
                    }
                    if (has_finer)
                        L.coarse_side.push_back(LocalIndex(i));
                    // Relax the finest cells (on the coarsest level all of them)
                    if (coarsest or c.level == L.lfine)
                        L.relax[color_of(c)][is_boundary[i] ? 0 : 1].push_back(LocalIndex(i));
                }
                assert_mpi(L.finer_nb.size() / NSUB < size_t(std::numeric_limits<int32_t>::max()),
                           "AMRMultiGridHierarchy: too many finer faces on one task for 32 bit indices");
                L.finer_nb.shrink_to_fit();
                L.coarse_side.shrink_to_fit();
                for (int c = 0; c < 2; c++)
                    for (int b = 0; b < 2; b++)
                        L.relax[c][b].shrink_to_fit();
            }

            template <int NDIM>
            void AMRMultiGridHierarchy<NDIM>::find_unchanged_cells(Level & L,
                                                                   Level & C,
                                                                   const Transfer & to_coarse,
                                                                   int radius) {
                const auto & g = L.grid;
                const IndexInt n = g.get_n_local();
                const int lf = L.lfine; // Cells at lf are merged on the coarse level
                auto level_of = [&](IndexInt r) { return r >= 0 ? int(g.get_cell(r).level) : int(g.get_ghost_cell(-1 - r).level); };
                // A wider stencil (the Hessian): no cell at lf within 2 face hops either
                std::vector<char> near_fine;
                if (radius > 1) {
                    near_fine.assign(n, 0);
                    for (IndexInt i = 0; i < n; i++)
                        near_fine[i] = g.get_cell(i).level >= lf;
                    dilate(L, near_fine, 2);
                }
                std::vector<double> ind(n, 0.0);
                L.res_cells.clear();
                for (IndexInt i = 0; i < n; i++) {
                    bool same = g.get_cell(i).level < lf and (near_fine.empty() or not near_fine[i]);
                    for (int f = 0; f < NFACE and same; f++) {
                        const Face F = L.face(i, f);
                        for (int j = 0; j < F.n and same; j++)
                            same = level_of(F.nb[j]) < lf;
                        if (same and F.rel == FaceNeighbors::COARSER) {
                            // The gradient of the coarser neighbour (for our ghost value) uses its face neighbours
                            const IndexInt c = F.nb[0];
                            if (c < 0) {
                                same = false; // A ghost: not checked, so treated as changed
                            } else {
                                for (int f2 = 0; f2 < NFACE and same; f2++) {
                                    const Face F2 = L.face(c, f2);
                                    for (int j = 0; j < F2.n and same; j++)
                                        same = level_of(F2.nb[j]) < lf;
                                }
                            }
                        }
                    }
                    if (same)
                        ind[i] = 1.0;
                    else
                        L.res_cells.push_back(LocalIndex(i));
                }
                L.res_cells.shrink_to_fit();
                std::vector<double> indc;
                to_coarse.restrict_average(ind, indc);
                C.same_as_fine.resize(indc.size());
                for (size_t j = 0; j < indc.size(); j++)
                    C.same_as_fine[j] = indc[j] > 1.0 - 1e-12 ? 1 : 0;
            }

            template <int NDIM>
            const typename AMRMultiGridHierarchy<NDIM>::ActiveSet &
            AMRMultiGridHierarchy<NDIM>::active_set(int min_active_level) const {
                auto it = _active_sets.find(min_active_level);
                if (it != _active_sets.end())
                    return it->second;
                std::vector<char> unknown(_levels[0].grid.get_n_local());
                for (IndexInt i = 0; i < IndexInt(unknown.size()); i++)
                    unknown[i] = _levels[0].grid.get_cell(i).level >= min_active_level;
                return _active_sets.emplace(min_active_level, make_active_set(unknown)).first->second;
            }

            template <int NDIM>
            typename AMRMultiGridHierarchy<NDIM>::ActiveSet
            AMRMultiGridHierarchy<NDIM>::make_active_set(const std::vector<char> & unknown) const {
                assert_mpi(unknown.size() == size_t(_levels[0].grid.get_n_local()),
                           "AMRMultiGridHierarchy::make_active_set: unknown has the wrong size");
                // Level 0: the unknown leaves. Coarser levels: the cells made only of them (the
                // volume average of the indicator is 1). A coarse cell that also contains fixed leaves is fixed too:
                // relaxing it would treat the whole cell as free with its boundary a coarse cell away, while the
                // fixed values are inside it, which over-corrects thin unknown regions (and can diverge)
                ActiveSet A;
                const size_t nl = _levels.size();
                A.act.resize(nl);
                A.sel.resize(nl);
                A.act_list.resize(nl);
                A.sel_list.resize(nl);
                A.relax.resize(nl);
                A.grad_list.resize(nl);
                A.rpairs.resize(nl);
                A.gpairs.resize(nl);
                A.lpairs.resize(nl);
                std::vector<double> ind(_levels[0].grid.get_n_local()), indc;
                for (IndexInt i = 0; i < IndexInt(ind.size()); i++)
                    ind[i] = unknown[i] ? 1.0 : 0.0;
                const std::vector<double> ind0 = ind;
                std::vector<long long> nact(nl, 0);
                for (size_t l = 0; l < nl; l++) {
                    if (l > 0) {
                        _levels[l - 1].to_coarse.restrict_average(ind, indc);
                        ind.swap(indc);
                        // Compact levels: the cells not on the finer level are leaves
                        if (_levels[l].has_from_leaves)
                            _levels[l].from_leaves.restrict_average(ind0, ind);
                    }
                    const IndexInt n = IndexInt(ind.size());
                    A.act[l].assign(n, 0);
                    A.sel[l].assign(n, 0);
                    for (IndexInt i = 0; i < n; i++) {
                        A.act[l][i] = ind[i] > 1.0 - 1e-12 ? 1 : 0;
                        A.sel[l][i] = ind[i] > 0.0 ? 1 : 0;
                        if (A.act[l][i])
                            A.act_list[l].push_back(LocalIndex(i));
                        if (A.sel[l][i])
                            A.sel_list[l].push_back(LocalIndex(i));
                    }
                    nact[l] = (long long)A.act_list[l].size();
                    const auto & L = _levels[l];
                    for (int c = 0; c < 2; c++)
                        for (int b = 0; b < 2; b++)
                            for (auto i : L.relax[c][b])
                                if (A.act[l][i])
                                    A.relax[l][c][b].push_back(i);
                    // The coarse cells whose gradient an unknown fine neighbour uses for its ghost value
                    std::vector<char> actghost;
                    L.grid.communicate_ghosts(A.act[l], actghost);
                    for (auto i : L.coarse_side) {
                        bool need = false;
                        for (int f = 0; f < NFACE and not need; f++) {
                            const Face F = L.face(i, f);
                            if (F.rel != FaceNeighbors::FINER)
                                continue;
                            for (int j = 0; j < F.n; j++)
                                need = need or (F.nb[j] >= 0 ? A.act[l][F.nb[j]] : actghost[-1 - F.nb[j]]);
                        }
                        if (need)
                            A.grad_list[l].push_back(i);
                    }
                    A.act_list[l].shrink_to_fit();
                    A.sel_list[l].shrink_to_fit();
                    A.grad_list[l].shrink_to_fit();
                    for (int c = 0; c < 2; c++)
                        for (int b = 0; b < 2; b++)
                            A.relax[l][c][b].shrink_to_fit();
                }
#ifdef USE_MPI
                MPI_Allreduce(MPI_IN_PLACE, nact.data(), int(nl), MPI_LONG_LONG, MPI_SUM, FML::communicator);
#endif
                for (size_t l = 0; l + 1 < nl; l++) {
                    A.rpairs[l] = _levels[l].to_coarse.local_pairs_with_coarse(A.sel[l + 1]);
                    A.gpairs[l] = _levels[l].to_coarse.local_pairs_with_fine(A.act[l]);
                }
                for (size_t l = 0; l < nl; l++)
                    if (_levels[l].has_from_leaves)
                        A.lpairs[l] = _levels[l].from_leaves.local_pairs_with_fine(A.act[0]);
                A.top = 0;
                for (size_t l = 0; l < nl; l++)
                    if (nact[l] > 0)
                        A.top = int(l);
                return A;
            }

            template <int NDIM>
            void AMRMultiGridHierarchy<NDIM>::info() const {
                std::vector<long long> n(_levels.size()), nrelax(_levels.size());
                for (size_t l = 0; l < _levels.size(); l++) {
                    n[l] = _levels[l].grid.get_n_local();
                    for (int c = 0; c < 2; c++)
                        nrelax[l] += _levels[l].relax[c][0].size() + _levels[l].relax[c][1].size();
                }
#ifdef USE_MPI
                MPI_Allreduce(MPI_IN_PLACE, n.data(), int(n.size()), MPI_LONG_LONG, MPI_SUM, FML::communicator);
                MPI_Allreduce(MPI_IN_PLACE, nrelax.data(), int(n.size()), MPI_LONG_LONG, MPI_SUM, FML::communicator);
#endif
                if (FML::ThisTask == 0) {
                    std::cout << "AMRMultiGridSolver<" << NDIM << ">: " << _levels.size() << " levels\n";
                    for (size_t l = 0; l < _levels.size(); l++)
                        std::cout << "  level " << l << ": finest cells at refinement level " << _levels[l].lfine
                                  << ", " << n[l] << " cells, " << nrelax[l] << " relaxed\n";
                }
            }

            template <int NDIM>
            std::map<std::string, double> AMRMultiGridHierarchy<NDIM>::memory_usage() const {
                std::map<std::string, double> m;
                for (auto & L : _levels) {
                    m["grids"] += L.grid.memory_bytes();
                    m["faces"] += vector_bytes(L.face_code) + vector_bytes(L.face_nb) + vector_bytes(L.finer_nb);
                    for (int c = 0; c < 2; c++)
                        for (int b = 0; b < 2; b++)
                            m["lists"] += vector_bytes(L.relax[c][b]);
                    m["lists"] += vector_bytes(L.coarse_side) + vector_bytes(L.res_cells) + vector_bytes(L.same_as_fine) +
                                  vector_bytes(L.all_faces);
                    m["transfers"] += L.to_coarse.memory_bytes() + L.from_leaves.memory_bytes();
                }
                m["lists"] += vector_bytes(_leaf_same);
                for (auto & [k, A] : _active_sets) {
                    (void)k;
                    for (size_t l = 0; l < A.act.size(); l++) {
                        double b = vector_bytes(A.act[l]) + vector_bytes(A.sel[l]) + vector_bytes(A.act_list[l]) +
                                   vector_bytes(A.sel_list[l]) + vector_bytes(A.grad_list[l]) +
                                   vector_bytes(A.rpairs[l]) + vector_bytes(A.gpairs[l]);
                        for (int c = 0; c < 2; c++)
                            for (int bb = 0; bb < 2; bb++)
                                b += vector_bytes(A.relax[l][c][bb]);
                        m["active sets"] += b;
                    }
                }
                return m;
            }

            //==========================================================================================
            // Construction
            //==========================================================================================

            template <int NDIM>
            template <class T>
            AMRMultiGridSolver<NDIM>::AMRMultiGridSolver(const FML::GRID::AdaptiveMPIGrid<NDIM, T> & grid,
                                                         int coarsest_level,
                                                         bool verbose)
                : AMRMultiGridSolver(std::make_shared<const Hierarchy>(grid, coarsest_level), verbose) {}

            template <int NDIM>
            AMRMultiGridSolver<NDIM>::AMRMultiGridSolver(std::shared_ptr<const Hierarchy> hierarchy, bool verbose)
                : _h(std::move(hierarchy)), _verbose(verbose and FML::ThisTask == 0) {
                assert_mpi(_h != nullptr and _h->get_n_levels() > 0, "AMRMultiGridSolver: no hierarchy");
                init_fields();
                compute_boundary_values();
                if (verbose)
                    info(); // collective
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::init_fields() {
                _fields.resize(_h->get_n_levels());
                for (int l = 0; l < get_n_levels(); l++) {
                    auto & F = _fields[l];
                    const auto & g = geo(l).grid;
                    const IndexInt n = g.get_n_local();
                    F.f.assign(n, 0.0);
                    if (l > 0) {
                        F.f0.assign(n, 0.0);
                        F.S.assign(n, 0.0);
                    }
                    g.communicate_ghosts(F.f, F.fghost);
                }
            }

            // The residual where the coarse level needs it (0 elsewhere)
            template <int NDIM>
            double AMRMultiGridSolver<NDIM>::residual_for_coarse(int level, std::vector<double> & res) {
                update_gradients(level);
                res.assign(geo(level).grid.get_n_local(), 0.0);
                for (auto i : geo(level).res_cells)
                    res[i] = source(level, i) - _equation(*this, level, i).first;
                return 0.0;
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::compact_mean_residual(int level, std::vector<double> & res) {
                // In this gauge the coarse sources are those of the copy path (the residual restricted without its
                // mean, the source of 0 of level 0 copied) and meanL is minus the volume integral of S - L on the level:
                // the same equations as the full hierarchy, whose sources carry the means of the finer levels
                const auto & L = geo(level);
                const int nl = get_n_levels();
                double T = 0.0;
                if (level == 0) {
                    // Every leaf: the residual and its share of the levels where it has the same equation
                    update_gradients(0);
                    const IndexInt n = L.grid.get_n_local();
                    res.resize(n);
                    std::vector<double> sums(nl + 1, 0.0);
                    const auto & same = _h->leaf_same();
                    for (IndexInt i = 0; i < n; i++) {
                        res[i] = source(0, i) - _equation(*this, 0, i).first;
                        const double vr = res[i] * std::ldexp(1.0, -NDIM * L.grid.get_cell(i).level);
                        sums[nl] += vr;
                        if (same.empty())
                            continue;
                        for (uint16_t b = same[i], l = 0; b != 0; b >>= 1, l++)
                            if (b & 1u)
                                sums[l] += vr;
                    }
#ifdef USE_MPI
                    MPI_Allreduce(MPI_IN_PLACE, sums.data(), nl + 1, MPI_DOUBLE, MPI_SUM, FML::communicator);
#endif
                    T = sums[nl];
                    sums.resize(nl);
                    _mean_bucket = std::move(sums);
                } else {
                    residual_for_coarse(level, res);
                    for (auto i : L.res_cells)
                        T += res[i] * std::ldexp(1.0, -NDIM * L.grid.get_cell(i).level);
#ifdef USE_MPI
                    MPI_Allreduce(MPI_IN_PLACE, &T, 1, MPI_DOUBLE, MPI_SUM, FML::communicator);
#endif
                    T += _mean_bucket[level];
                }
                _fields[level].meanL = -T;
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::compute_boundary_values() {
                if (not _h->any_nonperiodic())
                    return;
                for (int l = 0; l < get_n_levels(); l++) {
                    const auto & L = geo(l);
                    auto & bcval = _fields[l].bcval;
                    const IndexInt n = L.grid.get_n_local();
                    bcval.assign(size_t(n) * NFACE, 0.0);
                    if (not _boundary)
                        continue;
                    for (IndexInt i = 0; i < n; i++) {
                        const Cell & c = L.grid.get_cell(i);
                        const double h = Grid::get_cell_size(c.level);
                        for (int d = 0; d < NDIM; d++)
                            for (int s = 0; s < 2; s++) {
                                if (L.face(i, 2 * d + s).rel != FaceNeighbors::BOUNDARY)
                                    continue;
                                auto x = Grid::get_cell_center(c);
                                x[d] += (s == 0 ? -0.5 : 0.5) * h;
                                bcval[i * NFACE + 2 * d + s] = _boundary(x);
                            }
                    }
                }
            }

            template <int NDIM>
            int AMRMultiGridSolver<NDIM>::add_external_field(const std::vector<double> & values) {
                assert_mpi(IndexInt(values.size()) == geo(0).grid.get_n_local(),
                           "AMRMultiGridSolver::add_external_field: wrong size");
                _fields[0].ext.push_back(values);
                for (int l = 1; l < get_n_levels(); l++) {
                    _fields[l].ext.emplace_back();
                    geo(l - 1).to_coarse.restrict_average(_fields[l - 1].ext.back(), _fields[l].ext.back());
                    if (geo(l).has_from_leaves)
                        geo(l).from_leaves.restrict_average(_fields[0].ext.back(), _fields[l].ext.back());
                }
                return int(_fields[0].ext.size()) - 1;
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::set_external_field(int id, const std::vector<double> & values) {
                assert_mpi(id >= 0 and id < int(_fields[0].ext.size()),
                           "AMRMultiGridSolver::set_external_field: bad id");
                assert_mpi(IndexInt(values.size()) == geo(0).grid.get_n_local(),
                           "AMRMultiGridSolver::set_external_field: wrong size");
                _fields[0].ext[id] = values;
                for (int l = 1; l < get_n_levels(); l++) {
                    geo(l - 1).to_coarse.restrict_average(_fields[l - 1].ext[id], _fields[l].ext[id]);
                    if (geo(l).has_from_leaves)
                        geo(l).from_leaves.restrict_average(_fields[0].ext[id], _fields[l].ext[id]);
                }
            }

            // Make f on the coarse levels the restriction of f on level 0 (all cells, or only those containing an
            // unknown of the current partial solve, the only ones that can have changed)
            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::refresh_coarse_levels(bool all) {
                for (int l = 0; l + 1 < get_n_levels(); l++) {
                    auto & F = _fields[l];
                    auto & C = _fields[l + 1];
                    if (all or not _as) {
                        geo(l).to_coarse.restrict_average(F.f, C.f);
                        // Compact levels: the cells not on the finer level are leaves (their value on level 0)
                        if (geo(l + 1).has_from_leaves)
                            geo(l + 1).from_leaves.restrict_average(_fields[0].f, C.f);
                    } else {
                        // (the cells not on the finer level are not changed by a partial solve, see vcycle)
                        geo(l).to_coarse.restrict_average_selected(F.f, C.f, _as->sel[l + 1], _as->rpairs[l]);
                    }
                    geo(l + 1).grid.communicate_ghosts(C.f, C.fghost);
                }
                _coarse_consistent = true;
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::set_initial_guess(double guess) {
                auto & F = _fields[0];
                F.f.assign(geo(0).grid.get_n_local(), guess);
                geo(0).grid.communicate_ghosts(F.f, F.fghost);
                _coarse_consistent = false;
                _truncated_current = false;
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::set_initial_guess(const std::vector<double> & guess) {
                auto & F = _fields[0];
                assert_mpi(IndexInt(guess.size()) == geo(0).grid.get_n_local(),
                           "AMRMultiGridSolver::set_initial_guess: wrong size");
                F.f = guess;
                geo(0).grid.communicate_ghosts(F.f, F.fghost);
                _coarse_consistent = false;
                _truncated_current = false;
            }

            //==========================================================================================
            // Discretization
            //==========================================================================================

            template <int NDIM>
            typename AMRMultiGridSolver<NDIM>::Vec
            AMRMultiGridSolver<NDIM>::cell_gradient(int level,
                                                    IndexInt i,
                                                    const std::vector<double> & v,
                                                    const std::vector<double> & vg,
                                                    bool homogeneous,
                                                    bool limited,
                                                    const std::vector<Vec> * gc,
                                                    const std::vector<Vec> * gcghost) const {
                // Second order (non-uniform) centred difference from the value on each side and its distance.
                // A finer side uses the mean of the sub-face cells (centred on the line), a coarser side the coarse
                // cell, a boundary the Dirichlet value on the face. With the gradients gc (and their ghosts) the
                // coarser side is the ghost value at the cell's tangential position (coarse value + coarse gradient
                // times the offset, as in the Laplacian); without, the tangential offset is ignored, which is an O(1)
                // error in the normal component (a fraction ~ 0.13 of the tangential gradient)
                const Level & L = geo(level);
                const Cell & c = L.grid.get_cell(i);
                const double h = Grid::get_cell_size(c.level);
                const double fi = v[i];
                Vec g{};
                for (int d = 0; d < NDIM; d++) {
                    double val[2], dist[2];
                    for (int s = 0; s < 2; s++) {
                        const Face F = L.face(i, 2 * d + s);
                        switch (F.rel) {
                        case FaceNeighbors::SAME:
                            val[s] = value(v, vg, F.nb[0]);
                            dist[s] = h;
                            break;
                        case FaceNeighbors::FINER: {
                            double sum = 0.0;
                            for (int j = 0; j < F.n; j++)
                                sum += value(v, vg, F.nb[j]);
                            val[s] = sum / F.n;
                            dist[s] = 0.75 * h;
                            break;
                        }
                        case FaceNeighbors::COARSER: {
                            const IndexInt C = F.nb[0];
                            val[s] = value(v, vg, C);
                            if (gc and _coarse_fine_gradient) {
                                const Vec & gC = C >= 0 ? (*gc)[C] : (*gcghost)[-1 - C];
                                for (int t = 0; t < NDIM; t++)
                                    if (t != d)
                                        val[s] += gC[t] * ((F.tbits >> t) & 1 ? 0.5 : -0.5) * h;
                            }
                            dist[s] = 1.5 * h;
                            break;
                        }
                        default:
                            val[s] = homogeneous ? 0.0 : _fields[level].bcval[i * NFACE + 2 * d + s];
                            dist[s] = 0.5 * h;
                        }
                    }
                    const double dm = dist[0], dp = dist[1];
                    if (limited) {
                        // minmod of the one-sided differences
                        const double sm = (fi - val[0]) / dm, sp = (val[1] - fi) / dp;
                        g[d] = sm * sp <= 0.0 ? 0.0 : (std::abs(sm) < std::abs(sp) ? sm : sp);
                    } else {
                        g[d] = dm / (dp * (dp + dm)) * (val[1] - fi) + dp / (dm * (dp + dm)) * (fi - val[0]);
                    }
                }
                return g;
            }

            template <int NDIM>
            std::pair<typename AMRMultiGridSolver<NDIM>::Vec, double>
            AMRMultiGridSolver<NDIM>::get_laplacian_components(int level, IndexInt i) const {
                const Level & L = geo(level);
                const Fields & Fl = _fields[level];
                const Cell & c = L.grid.get_cell(i);
                const double h = Grid::get_cell_size(c.level);
                const double h2 = h * h;
                const double fi = Fl.f[i];
                Vec lap{};
                double dlap = 0.0;
                for (int d = 0; d < NDIM; d++) {
                    for (int s = 0; s < 2; s++) {
                        const Face F = L.face(i, 2 * d + s);
                        switch (F.rel) {
                        case FaceNeighbors::SAME:
                            lap[d] += (value(Fl.f, Fl.fghost, F.nb[0]) - fi) / h2;
                            dlap -= 1.0 / h2;
                            break;
                        case FaceNeighbors::FINER: {
                            // Sum of the fluxes through the sub-faces (each between the fine cell and the ghost value
                            // the fine cell sees; the gradient terms cancel in the sum)
                            double sum = 0.0;
                            for (int j = 0; j < F.n; j++)
                                sum += value(Fl.f, Fl.fghost, F.nb[j]) - fi;
                            lap[d] += sum / F.n / (0.75 * h2);
                            dlap -= 1.0 / (0.75 * h2);
                            break;
                        }
                        case FaceNeighbors::COARSER: {
                            // Ghost value at our tangential position: coarse value + coarse gradient * offset
                            const IndexInt C = F.nb[0];
                            const Vec & gC = C >= 0 ? grad(level)[C] : gradghost(level)[-1 - C];
                            double ghost = value(Fl.f, Fl.fghost, C);
                            for (int t = 0; t < NDIM and _coarse_fine_gradient; t++)
                                if (t != d)
                                    ghost += gC[t] * ((F.tbits >> t) & 1 ? 0.5 : -0.5) * h;
                            lap[d] += (ghost - fi) / (1.5 * h2);
                            dlap -= 1.0 / (1.5 * h2);
                            break;
                        }
                        default:
                            // Dirichlet value on the face of the box
                            lap[d] += (Fl.bcval[i * NFACE + 2 * d + s] - fi) / (0.5 * h2);
                            dlap -= 1.0 / (0.5 * h2);
                        }
                    }
                }
                return {lap, dlap};
            }

            template <int NDIM>
            bool AMRMultiGridSolver<NDIM>::has_coarser_face(int level, IndexInt i) const {
                const Level & L = geo(level);
                for (int f = 0; f < NFACE; f++)
                    if (L.face(i, f).rel == FaceNeighbors::COARSER)
                        return true;
                return false;
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::coarse_fine_gradient_pass(int level,
                                                                     const std::vector<double> & v,
                                                                     const std::vector<double> & vg,
                                                                     std::vector<Vec> & G,
                                                                     std::vector<Vec> & GG,
                                                                     bool limited,
                                                                     const std::vector<typename Hierarchy::LocalIndex> * list) const {
                // Recompute the gradient of the cells with a coarser face from the ghost value there (with the coarse
                // gradients of the first pass, G and its ghosts GG), then exchange the ghosts again. All tasks call
                // this (the exchange is collective)
                const Level & L = geo(level);
                std::vector<std::pair<IndexInt, Vec>> upd;
                const auto & AF = L.all_faces;
                auto one = [&](IndexInt i) {
                    if ((AF.empty() or AF[i]) and has_coarser_face(level, i))
                        upd.emplace_back(i, cell_gradient(level, i, v, vg, false, limited, &G, &GG));
                };
                if (list) {
                    for (auto i : *list)
                        one(i);
                } else {
                    for (IndexInt i = 0; i < L.grid.get_n_local(); i++)
                        one(i);
                }
                for (auto & [i, g] : upd)
                    G[i] = g;
                L.grid.communicate_ghosts(G, GG);
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::update_gradients(int level) {
                // Needs up to date ghosts of f. Only the cells in the lists are computed: the others are not read
                // (a coarser face neighbour of a cell is in coarse_side, or in grad_list if the cell is an unknown)
                const auto & L = geo(level);
                const auto & Fl = _fields[level];
                auto & G = _gradient_all ? _fields[level].grad : _grad;
                auto & GG = _gradient_all ? _fields[level].gradghost : _gradghost;
                G.resize(L.grid.get_n_local());
                // On a compact level (stencil_radius > 1) only the cells with all their face neighbours stored
                const auto & AF = L.all_faces;
                if (_gradient_all) {
                    for (IndexInt i = 0; i < L.grid.get_n_local(); i++)
                        G[i] = (AF.empty() or AF[i]) ? cell_gradient(level, i, Fl.f, Fl.fghost, false, _limit_coarse_fine_gradient)
                                                    : Vec{};
                } else {
                    for (auto i : (_as ? _as->grad_list[level] : L.coarse_side))
                        G[i] = cell_gradient(level, i, Fl.f, Fl.fghost, false, _limit_coarse_fine_gradient);
                }
                L.grid.communicate_ghosts(G, GG);
                // The cells with a coarser face again, now with the ghost value there (needs the coarse gradient)
                if (_coarse_fine_gradient)
                    coarse_fine_gradient_pass(level,
                                              Fl.f,
                                              Fl.fghost,
                                              G,
                                              GG,
                                              _limit_coarse_fine_gradient,
                                              _gradient_all ? nullptr : (_as ? &_as->grad_list[level] : &L.coarse_side));
                // The face differences (the coarse ghost values use the gradient above)
                if (_gradient_all and _face_differences) {
                    auto & E = _fields[level].fdiff;
                    E.resize(L.grid.get_n_local());
                    for (IndexInt i = 0; i < L.grid.get_n_local(); i++)
                        E[i] = (AF.empty() or AF[i]) ? get_face_differences(level, i) : FaceVec{};
                    L.grid.communicate_ghosts(E, _fields[level].fdiffghost);
                }
            }

            template <int NDIM>
            typename AMRMultiGridSolver<NDIM>::FaceVec AMRMultiGridSolver<NDIM>::get_face_differences(int level,
                                                                                                   IndexInt i) const {
                // As get_laplacian_components, face by face
                const Level & L = geo(level);
                const Fields & Fl = _fields[level];
                const Cell & c = L.grid.get_cell(i);
                const double h = Grid::get_cell_size(c.level);
                const double fi = Fl.f[i];
                FaceVec E{};
                for (int d = 0; d < NDIM; d++) {
                    for (int s = 0; s < 2; s++) {
                        const Face F = L.face(i, 2 * d + s);
                        double e = 0.0;
                        switch (F.rel) {
                        case FaceNeighbors::SAME:
                            e = (value(Fl.f, Fl.fghost, F.nb[0]) - fi) / h;
                            break;
                        case FaceNeighbors::FINER: {
                            double sum = 0.0;
                            for (int j = 0; j < F.n; j++)
                                sum += value(Fl.f, Fl.fghost, F.nb[j]) - fi;
                            e = sum / F.n / (0.75 * h);
                            break;
                        }
                        case FaceNeighbors::COARSER: {
                            const IndexInt C = F.nb[0];
                            const Vec & gC = C >= 0 ? grad(level)[C] : gradghost(level)[-1 - C];
                            double ghost = value(Fl.f, Fl.fghost, C);
                            for (int t = 0; t < NDIM and _coarse_fine_gradient; t++)
                                if (t != d)
                                    ghost += gC[t] * ((F.tbits >> t) & 1 ? 0.5 : -0.5) * h;
                            e = (ghost - fi) / (1.5 * h);
                            break;
                        }
                        default:
                            e = (Fl.bcval[i * NFACE + 2 * d + s] - fi) / (0.5 * h);
                        }
                        E[2 * d + s] = e;
                    }
                }
                return E;
            }

            template <int NDIM>
            double AMRMultiGridSolver<NDIM>::get_plaquette_squares(int level, IndexInt i) const {
                assert_mpi(_gradient_all and _face_differences,
                           "AMRMultiGridSolver::get_plaquette_squares: needs set_gradient_field(true) and "
                           "set_face_difference_field(true)");
                const Level & L = geo(level);
                const Fields & Fl = _fields[level];
                const double h = Grid::get_cell_size(L.grid.get_cell(i).level);
                auto Eof = [&](IndexInt r) -> const FaceVec & { return r >= 0 ? Fl.fdiff[r] : Fl.fdiffghost[-1 - r]; };
                // The cell's own differences with the current f (the neighbours' are lagged within a sweep)
                const FaceVec Ex = get_face_differences(level, i);
                // Q(a, b): mean over the faces along a and the two faces along b of the squared plaquette difference
                auto Q = [&](int a, int b) {
                    double sum = 0.0;
                    int count = 0;
                    for (int s = 0; s < 2; s++) {
                        const Face F = L.face(i, 2 * a + s);
                        double Ey[2]{}, dist = h;
                        switch (F.rel) {
                        case FaceNeighbors::SAME:
                            for (int t = 0; t < 2; t++)
                                Ey[t] = Eof(F.nb[0])[2 * b + t];
                            break;
                        case FaceNeighbors::FINER:
                            for (int j = 0; j < F.n; j++)
                                for (int t = 0; t < 2; t++)
                                    Ey[t] += Eof(F.nb[j])[2 * b + t] / F.n;
                            dist = 0.75 * h;
                            break;
                        case FaceNeighbors::COARSER:
                            for (int t = 0; t < 2; t++)
                                Ey[t] = Eof(F.nb[0])[2 * b + t];
                            dist = 1.5 * h;
                            break;
                        default:
                            continue; // Boundary of the box: the other side only
                        }
                        for (int t = 0; t < 2; t++) {
                            const double p = (Ey[t] - Ex[2 * b + t]) / dist;
                            sum += p * p;
                            count++;
                        }
                    }
                    return count > 0 ? sum / count : 0.0;
                };
                double result = 0.0;
                for (int a = 0; a < NDIM; a++)
                    for (int b = a + 1; b < NDIM; b++)
                        result += Q(a, b) + Q(b, a); // 2 * (Q(a,b) + Q(b,a)) / 2
                return result;
            }

            template <int NDIM>
            std::array<typename AMRMultiGridSolver<NDIM>::Vec, NDIM> AMRMultiGridSolver<NDIM>::get_hessian(int level,
                                                                                                          IndexInt i,
                                                                                                          double * dlap) const {
                assert_mpi(_gradient_all, "AMRMultiGridSolver::get_hessian: needs set_gradient_field(true)");
                const Level & L = geo(level);
                const Cell & c = L.grid.get_cell(i);
                const double h = Grid::get_cell_size(c.level);
                const auto & Gl = grad(level);
                const auto & GGl = gradghost(level);
                auto G = [&](IndexInt r) -> const Vec & { return r >= 0 ? Gl[r] : GGl[-1 - r]; };
                const Vec & gi = Gl[i];

                // dg[d][j] = d g_j / dx_d from the face neighbours along d (as in cell_gradient; one-sided at a
                // non-periodic boundary)
                std::array<Vec, NDIM> dg{};
                for (int d = 0; d < NDIM; d++) {
                    Vec val[2]{};
                    double dist[2]{1.0, 1.0};
                    bool have[2]{false, false};
                    for (int s = 0; s < 2; s++) {
                        const Face F = L.face(i, 2 * d + s);
                        have[s] = true;
                        switch (F.rel) {
                        case FaceNeighbors::SAME:
                            val[s] = G(F.nb[0]);
                            dist[s] = h;
                            break;
                        case FaceNeighbors::FINER:
                            val[s] = Vec{};
                            for (int j = 0; j < F.n; j++)
                                for (int k = 0; k < NDIM; k++)
                                    val[s][k] += G(F.nb[j])[k] / F.n;
                            dist[s] = 0.75 * h;
                            break;
                        case FaceNeighbors::COARSER:
                            val[s] = G(F.nb[0]);
                            dist[s] = 1.5 * h;
                            break;
                        default:
                            have[s] = false;
                        }
                    }
                    const double dm = dist[0], dp = dist[1];
                    for (int k = 0; k < NDIM; k++) {
                        if (have[0] and have[1])
                            dg[d][k] = dm / (dp * (dp + dm)) * (val[1][k] - gi[k]) + dp / (dm * (dp + dm)) * (gi[k] - val[0][k]);
                        else if (have[1])
                            dg[d][k] = (val[1][k] - gi[k]) / dp;
                        else if (have[0])
                            dg[d][k] = (gi[k] - val[0][k]) / dm;
                    }
                }

                std::array<Vec, NDIM> H{};
                const auto [comp, dl] = get_laplacian_components(level, i);
                if (dlap)
                    *dlap = dl;
                for (int a = 0; a < NDIM; a++) {
                    H[a][a] = comp[a];
                    for (int b = a + 1; b < NDIM; b++)
                        H[a][b] = H[b][a] = 0.5 * (dg[a][b] + dg[b][a]);
                }
                return H;
            }

            //==========================================================================================
            // Multigrid
            //==========================================================================================

            template <int NDIM>
            double AMRMultiGridSolver<NDIM>::newton_update(int level, IndexInt i) {
                auto & Fl = _fields[level];
                if (_update) {
                    Fl.f[i] = _update(*this, level, i, source(level, i) + Fl.meanL);
                    return 0.0;
                }
                const auto [l, dl] = _equation(*this, level, i);
                const double r = l - source(level, i) - Fl.meanL;
                if (dl != 0.0)
                    Fl.f[i] -= r / dl;
                return r;
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::gauss_seidel(int level, int nsweeps) {
                gauss_seidel(level, nsweeps, nullptr);
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::gauss_seidel(int level, int nsweeps, const RelaxLists * cells) {
                // Red-black Newton-Gauss-Seidel over the relaxed cells. The ghost exchange after each color is
                // overlapped with the interior cells. Assumes (and leaves) the ghosts of f up to date.
                const auto & L = geo(level);
                auto & Fl = _fields[level];
                for (int sweep = 0; sweep < nsweeps; sweep++) {
                    update_gradients(level);
                    for (int color = 0; color < 2; color++) {
                        const auto & boundary =
                            cells ? (*cells)[color][0] : (_as ? _as->relax[level][color][0] : L.relax[color][0]);
                        const auto & interior =
                            cells ? (*cells)[color][1] : (_as ? _as->relax[level][color][1] : L.relax[color][1]);
                        for (auto i : boundary)
                            newton_update(level, i);
                        auto h = L.grid.begin_communicate_ghosts(Fl.f, Fl.fghost);
                        for (auto i : interior)
                            newton_update(level, i);
                        h.wait();
                    }
                }
            }

            template <int NDIM>
            double AMRMultiGridSolver<NDIM>::norm(int level, const std::vector<double> & res) const {
                const auto & g = geo(level).grid;
                double sum = 0.0;
                if (_as) {
                    for (auto i : _as->act_list[level])
                        sum += res[i] * res[i] * cell_volume(g.get_cell(i).level);
                } else {
                    for (IndexInt i = 0; i < g.get_n_local(); i++)
                        sum += res[i] * res[i] * cell_volume(g.get_cell(i).level);
                }
#ifdef USE_MPI
                MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, FML::communicator);
#endif
                return std::sqrt(sum);
            }

            template <int NDIM>
            double AMRMultiGridSolver<NDIM>::compute_residual(int level, std::vector<double> & res) {
                const auto & L = geo(level);
                update_gradients(level);
                const IndexInt n = L.grid.get_n_local();
                if (_as) {
                    res.assign(n, 0.0);
                    for (auto i : _as->act_list[level])
                        res[i] = source(level, i) - _equation(*this, level, i).first;
                    return norm(level, res);
                }
                res.resize(n);
                for (IndexInt i = 0; i < n; i++)
                    res[i] = source(level, i) - _equation(*this, level, i).first;
                if (_subtract_mean and not partial()) {
                    // Every level covers the unit box, so the volume weighted mean is the volume integral
                    double mean = 0.0;
                    for (IndexInt i = 0; i < n; i++)
                        mean += res[i] * std::ldexp(1.0, -NDIM * L.grid.get_cell(i).level);
#ifdef USE_MPI
                    MPI_Allreduce(MPI_IN_PLACE, &mean, 1, MPI_DOUBLE, MPI_SUM, FML::communicator);
#endif
                    for (auto & r : res)
                        r -= mean;
                    _fields[level].meanL = -mean;
                }
                return norm(level, res);
            }

            template <int NDIM>
            double AMRMultiGridSolver<NDIM>::get_residual() {
                std::vector<double> res;
                return compute_residual(0, res);
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::solve_coarsest(int level) {
                std::vector<double> res;
                const double r0 = compute_residual(level, res);
                if (r0 == 0.0)
                    return;
                // A level above the coarsest of the hierarchy (set_coarsest_solve_level) relaxes only its finest cells
                // in a V-cycle (the others are relaxed on the coarser levels): here it is the bottom, so relax all its
                // cells (the unknowns in a partial solve)
                RelaxLists all;
                const bool bottom_above_coarsest = level < (_as ? _as->top : get_n_levels() - 1);
                if (bottom_above_coarsest) {
                    const auto & g = geo(level).grid;
                    std::vector<char> is_boundary(g.get_n_local(), 0);
                    for (auto i : g.get_boundary_cells())
                        is_boundary[i] = 1;
                    auto add = [&](IndexInt i) {
                        // The red-black colour of the cell (as in the hierarchy)
                        const auto & c = g.get_cell(i);
                        int color = 0;
                        for (int d = 0; d < NDIM; d++)
                            color += int(c.anchor[d] >> (Grid::LMAX - c.level));
                        all[color & 1][is_boundary[i] ? 0 : 1].push_back(typename Hierarchy::LocalIndex(i));
                    };
                    if (_as) {
                        for (auto i : _as->act_list[level])
                            add(i);
                    } else {
                        for (IndexInt i = 0; i < g.get_n_local(); i++)
                            add(i);
                    }
                }
                const int check_every = 5;
                for (int sweep = 0; sweep < _ngs_coarsest_max; sweep += check_every) {
                    gauss_seidel(level, check_every, bottom_above_coarsest ? &all : nullptr);
                    const double r = compute_residual(level, res);
                    if (r < _coarsest_reduction * r0 or not std::isfinite(r))
                        break;
                }
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::prolong_correction(int coarse_level) {
                // The correction e = f - Rf on the coarse level, prolonged linearly (with the gradient of e) to the
                // children of the coarse cells. The cells that exist on both levels (relaxed on the coarse one) get
                // the coarse value itself: f + (f_c - Rf) with Rf = f is the same in exact arithmetic but loses all the
                // digits when the cell changed by many orders of magnitude (the dilaton: 1 + (1e-20 - 1) = 0)
                const auto & CL = geo(coarse_level);
                const auto & FL = geo(coarse_level - 1);
                auto & C = _fields[coarse_level];
                auto & F = _fields[coarse_level - 1];
                const IndexInt nc = CL.grid.get_n_local();
                struct Correction {
                    double e;
                    Vec g;
                    double f;
                };
                std::vector<double> e, eghost;
                std::vector<Correction> ce, fe;
                if (_as) {
                    // Only the cells containing unknowns can have a correction (e = 0 elsewhere); the gradient is only
                    // needed in the coarse cells that have children (cells at the finest level of C)
                    e.assign(nc, 0.0);
                    for (auto j : _as->sel_list[coarse_level])
                        e[j] = C.f[j] - C.f0[j];
                    CL.grid.communicate_ghosts(e, eghost);
                    ce.resize(nc);
                    for (auto j : _as->sel_list[coarse_level])
                        ce[j] = {e[j],
                                 CL.grid.get_cell(j).level == CL.lfine ?
                                     cell_gradient(coarse_level, j, e, eghost, true) :
                                     Vec{},
                                 C.f[j]};
                    FL.to_coarse.gather_from_coarse_selected(ce,
                                                             fe,
                                                             _as->act[coarse_level - 1],
                                                             _as->gpairs[coarse_level - 1]);
                } else {
                    e.resize(nc);
                    for (IndexInt j = 0; j < nc; j++)
                        e[j] = C.f[j] - C.f0[j];
                    CL.grid.communicate_ghosts(e, eghost);
                    ce.resize(nc);
                    for (IndexInt j = 0; j < nc; j++)
                        ce[j] = {e[j],
                                 CL.grid.get_cell(j).level == CL.lfine ?
                                     cell_gradient(coarse_level, j, e, eghost, true) :
                                     Vec{},
                                 C.f[j]};
                    FL.to_coarse.gather_from_coarse(ce, fe);
                }

                auto correct = [&](IndexInt i) {
                    const Cell & c = FL.grid.get_cell(i);
                    if (c.level <= CL.lfine) {
                        F.f[i] = fe[i].f;
                        return;
                    }
                    double corr = fe[i].e;
                    const double h = Grid::get_cell_size(c.level);
                    for (int d = 0; d < NDIM; d++)
                        corr += fe[i].g[d] * (((c.anchor[d] >> (Grid::LMAX - c.level)) & 1) ? 0.5 : -0.5) * h;
                    F.f[i] += corr;
                };
                if (_as) {
                    for (auto i : _as->act_list[coarse_level - 1])
                        correct(i);
                } else {
                    for (IndexInt i = 0; i < FL.grid.get_n_local(); i++)
                        correct(i);
                }
                // Compact levels: the leaves of level 0 that level 1 does not store (their value above is not used)
                // get the value of the first level that stores them, the same as the injection through the levels
                // in between would give
                if (coarse_level == 1) {
                    for (int m = 2; m < get_n_levels(); m++) {
                        if (not geo(m).has_from_leaves)
                            continue;
                        if (_as)
                            geo(m).from_leaves.gather_from_coarse_selected(_fields[m].f, F.f, _as->act[0], _as->lpairs[m]);
                        else
                            geo(m).from_leaves.gather_from_coarse(_fields[m].f, F.f);
                    }
                }
                FL.grid.communicate_ghosts(F.f, F.fghost);
            }

            template <int NDIM>
            void AMRMultiGridSolver<NDIM>::vcycle(int level) {
                if (level >= std::min(_as ? _as->top : get_n_levels() - 1, get_coarsest_vcycle_level())) {
                    solve_coarsest(level);
                    return;
                }
                const auto & L = geo(level);
                const auto & CL = geo(level + 1);
                auto & Fl = _fields[level];
                auto & C = _fields[level + 1];

                gauss_seidel(level, _ngs_pre);

                // FAS: coarse source S_c = L_c(R f) + R(S - L(f)). The temporaries are buffers of the solver, reused on
                // every level: they are not needed after the coarse source is set, so the levels do not each hold
                // their own during the recursion (and they are not allocated anew in every V-cycle)
                std::vector<double> & res = _res_tmp;
                std::vector<double> & rescoarse = _rescoarse_tmp;
                std::vector<double> & Scopy = _scopy_tmp;
                if (_as and _h->is_compact()) {
                    // Compact levels: as in a full solve, the residual only where it is needed (the unknowns among
                    // res_cells; the others have the same equation on the coarse level, where their source is copied)
                    update_gradients(level);
                    res.assign(L.grid.get_n_local(), 0.0);
                    for (auto i : L.res_cells)
                        if (_as->act[level][i])
                            res[i] = source(level, i) - _equation(*this, level, i).first;
                    Scopy.assign(CL.grid.get_n_local(), 0.0);
                    rescoarse.assign(CL.grid.get_n_local(), 0.0);
                    L.to_coarse.restrict_average_selected(Fl.f, C.f, _as->sel[level + 1], _as->rpairs[level]);
                    L.to_coarse.restrict_average_selected(res, rescoarse, _as->sel[level + 1], _as->rpairs[level]);
                    if (level > 0)
                        L.to_coarse.restrict_average_selected(Fl.S, Scopy, _as->sel[level + 1], _as->rpairs[level]);
                    CL.grid.communicate_ghosts(C.f, C.fghost);
                    for (auto j : _as->sel_list[level + 1])
                        C.f0[j] = C.f[j];
                    update_gradients(level + 1);
                    for (auto j : _as->act_list[level + 1])
                        C.S[j] = CL.same_as_fine[j] ? Scopy[j] : _equation(*this, level + 1, j).first + rescoarse[j];
                    C.meanL = 0.0;
                    vcycle(level + 1);
                    prolong_correction(level + 1);
                    gauss_seidel(level, _ngs_post);
                    return;
                }
                // The copy path (cells with the same equation on both levels get their source copied): always on a
                // compact hierarchy (with set_subtract_mean_residual in the gauge of compact_mean_residual), on a full
                // one unless the residual has its mean subtracted or the equation uses the gradient field
                const bool copy_path = not _as and (_h->is_compact() or (not _subtract_mean and not _gradient_all));
                if (copy_path and _subtract_mean)
                    compact_mean_residual(level, res);
                else if (_as or _subtract_mean or _gradient_all)
                    compute_residual(level, res);
                else
                    residual_for_coarse(level, res);
                if (_as) {
                    rescoarse.assign(CL.grid.get_n_local(), 0.0);
                    L.to_coarse.restrict_average_selected(Fl.f, C.f, _as->sel[level + 1], _as->rpairs[level]);
                    L.to_coarse.restrict_average_selected(res, rescoarse, _as->sel[level + 1], _as->rpairs[level]);
                    CL.grid.communicate_ghosts(C.f, C.fghost);
                    for (auto j : _as->sel_list[level + 1])
                        C.f0[j] = C.f[j];
                    update_gradients(level + 1);
                    for (auto j : _as->act_list[level + 1])
                        C.S[j] = _equation(*this, level + 1, j).first + rescoarse[j];
                } else if (copy_path) {
                    // Cells with the same equation on both levels get their source copied (the source of level 0 is 0)
                    L.to_coarse.restrict_average(Fl.f, C.f);
                    rescoarse.assign(CL.grid.get_n_local(), 0.0);
                    L.to_coarse.restrict_average(res, rescoarse);
                    Scopy.assign(CL.grid.get_n_local(), 0.0);
                    if (level > 0)
                        L.to_coarse.restrict_average(Fl.S, Scopy);
                    CL.grid.communicate_ghosts(C.f, C.fghost);
                    C.f0 = C.f;
                    update_gradients(level + 1);
                    for (IndexInt j = 0; j < CL.grid.get_n_local(); j++)
                        C.S[j] = CL.same_as_fine[j] ? Scopy[j] : _equation(*this, level + 1, j).first + rescoarse[j];
                } else {
                    L.to_coarse.restrict_average(Fl.f, C.f);
                    rescoarse.assign(CL.grid.get_n_local(), 0.0);
                    L.to_coarse.restrict_average(res, rescoarse);
                    CL.grid.communicate_ghosts(C.f, C.fghost);
                    C.f0 = C.f;
                    update_gradients(level + 1);
                    for (IndexInt j = 0; j < CL.grid.get_n_local(); j++)
                        C.S[j] = _equation(*this, level + 1, j).first + rescoarse[j];
                }
                // The restricted residual has zero mean; in the gauge of compact_mean_residual the coarse level starts
                // with the integral of the residual of this level
                C.meanL = (copy_path and _subtract_mean) ? Fl.meanL : 0.0;

                vcycle(level + 1);

                prolong_correction(level + 1);
                gauss_seidel(level, _ngs_post);
            }

            template <int NDIM>
            SolveResult AMRMultiGridSolver<NDIM>::solve(const AMREquation<NDIM> & equation, int min_active_level) {
                // Level truncation: nothing to do if all the unknowns are interpolated, else a truncated full solve
                if (const int T = get_truncation_vcycle_level(); T > 0) {
                    if (min_active_level > geo(T).lfine and _truncated_current) {
                        _equation = equation;
                        SolveResult skipped;
                        skipped.status = SolveStatus::Converged;
                        _last_result = skipped;
                        return skipped;
                    }
                    return solve_truncated(equation);
                }
                // A full solve if every leaf is an unknown
                int lmin = geo(0).grid.get_levelmin();
                if (min_active_level <= lmin)
                    return solve(equation);
                const auto & A = _h->active_set(min_active_level);
                // The fixed cells are read on the coarse levels: they must be the restriction of level 0
                if (not _coarse_consistent) {
                    _as = nullptr;
                    geo(0).grid.communicate_ghosts(_fields[0].f, _fields[0].fghost);
                    refresh_coarse_levels(true);
                }
                _as = &A;
                auto result = solve_impl(equation);
                refresh_coarse_levels(false);
                return result;
            }

            template <int NDIM>
            SolveResult AMRMultiGridSolver<NDIM>::solve(const AMREquation<NDIM> & equation,
                                                        const std::vector<char> & unknown) {
                if (get_truncation_vcycle_level() > 0)
                    return solve_truncated(equation);
                const IndexInt n = geo(0).grid.get_n_local();
                assert_mpi(unknown.size() == size_t(n), "AMRMultiGridSolver::solve: unknown has the wrong size");
                long long nfixed = 0;
                for (IndexInt i = 0; i < n; i++)
                    nfixed += unknown[i] ? 0 : 1;
                FML::SumOverTasks(&nfixed);
                if (nfixed == 0)
                    return solve(equation);
                _as = nullptr;
                _mask_as = std::make_unique<ActiveSet>(_h->make_active_set(unknown));
                if (not _coarse_consistent) {
                    geo(0).grid.communicate_ghosts(_fields[0].f, _fields[0].fghost);
                    refresh_coarse_levels(true);
                }
                _as = _mask_as.get();
                auto result = solve_impl(equation);
                refresh_coarse_levels(false);
                return result;
            }

            template <int NDIM>
            SolveResult AMRMultiGridSolver<NDIM>::solve(const AMREquation<NDIM> & equation) {
                if (get_truncation_vcycle_level() > 0)
                    return solve_truncated(equation);
                _as = nullptr;
                // Compact levels: the cells not stored on the finer level are not restricted in the V-cycle (they keep
                // the value of level 0), so after a new initial guess they must be set first
                if (_h->is_compact() and not _coarse_consistent) {
                    geo(0).grid.communicate_ghosts(_fields[0].f, _fields[0].fghost);
                    refresh_coarse_levels(true);
                }
                auto result = solve_impl(equation);
                refresh_coarse_levels(true);
                return result;
            }

            template <int NDIM>
            SolveResult AMRMultiGridSolver<NDIM>::solve_truncated(const AMREquation<NDIM> & equation) {
                assert_mpi(not _h->is_compact(),
                           "AMRMultiGridSolver: set_truncation_level needs a full hierarchy (AMRMultiGridHierarchy with "
                           "compact = false)");
                const int T = get_truncation_vcycle_level();
                _as = nullptr;
                _equation = equation;
                for (auto & F : _fields)
                    F.meanL = 0.0;
                // Start from the restriction of the current field (warm start); level T is solved as a grid of its own,
                // so it has no FAS source
                geo(0).grid.communicate_ghosts(_fields[0].f, _fields[0].fghost);
                refresh_coarse_levels(true);
                _fields[T].S.assign(geo(T).grid.get_n_local(), 0.0);

                SolveResult result;
                if (_ngs_first > 0)
                    gauss_seidel(T, _ngs_first);
                std::vector<double> res;
                result.initial_residual = compute_residual(T, res);
                result.residual = result.initial_residual;
                if (_verbose)
                    std::cout << "AMRMultiGridSolver: truncated at refinement level " << geo(T).lfine << " (multigrid level "
                              << T << "), initial residual " << std::scientific << std::setprecision(4)
                              << result.initial_residual << "\n";
                auto converged = [&](double r) {
                    if (_use_residual_criterion)
                        return r < _eps_converge;
                    return result.initial_residual == 0.0 or r / result.initial_residual < _eps_converge;
                };
                result.status = converged(result.residual) ? SolveStatus::Converged : SolveStatus::MaxIterations;
                while (result.status != SolveStatus::Converged and result.iterations < _maxsteps) {
                    const double rold = result.residual;
                    vcycle(T);
                    result.iterations++;
                    result.residual = compute_residual(T, res);
                    if (_verbose)
                        std::cout << "  V-cycle " << std::right << std::setw(3) << result.iterations << "  residual "
                                  << result.residual << "  ratio " << std::fixed << std::setprecision(4)
                                  << result.residual / rold << std::scientific << "\n";
                    if (not std::isfinite(result.residual)) {
                        result.status = SolveStatus::NonFinite;
                        break;
                    }
                    if (converged(result.residual))
                        result.status = SolveStatus::Converged;
                }
                if (_verbose)
                    std::cout << std::defaultfloat;

                // The finer levels: the solution interpolated level by level (a correction f_c - 0 prolonged into a
                // zero field: the coarse value where the cell exists on both levels, else the linear interpolation)
                for (int l = T - 1; l >= 0; l--) {
                    _fields[l].f.assign(geo(l).grid.get_n_local(), 0.0);
                    _fields[l + 1].f0.assign(geo(l + 1).grid.get_n_local(), 0.0);
                    prolong_correction(l + 1);
                    geo(l).grid.communicate_ghosts(_fields[l].f, _fields[l].fghost);
                }
                // The restriction of the interpolated field is not the solution on level T
                _coarse_consistent = false;
                _truncated_current = true;
                _last_result = result;
                return result;
            }

            template <int NDIM>
            SolveResult AMRMultiGridSolver<NDIM>::solve_impl(const AMREquation<NDIM> & equation) {
                // The gradient field on a compact hierarchy needs its wider band (get_hessian: 3 face hops, with the face
                // differences of get_plaquette_squares 4)
                assert_mpi(not _h->is_compact() or not _gradient_all or
                               _h->get_stencil_radius() >= (_face_differences ? 4 : 3),
                           "AMRMultiGridSolver: set_gradient_field on a compact hierarchy needs stencil_radius >= 3 (>= 4 with "
                           "set_face_difference_field)");
                _equation = equation;
                for (auto & F : _fields)
                    F.meanL = 0.0;
                geo(0).grid.communicate_ghosts(_fields[0].f, _fields[0].fghost);

                SolveResult result;
                if (_ngs_first > 0)
                    gauss_seidel(0, _ngs_first);
                std::vector<double> res;
                result.initial_residual = compute_residual(0, res);
                result.residual = result.initial_residual;
                if (_verbose)
                    std::cout << "AMRMultiGridSolver: initial residual " << std::scientific << std::setprecision(4)
                              << result.initial_residual << "\n";

                auto converged = [&](double r) {
                    if (_use_residual_criterion)
                        return r < _eps_converge;
                    return result.initial_residual == 0.0 or r / result.initial_residual < _eps_converge;
                };

                result.status = converged(result.residual) ? SolveStatus::Converged : SolveStatus::MaxIterations;
                int nslow = 0;
                while (result.status != SolveStatus::Converged and result.iterations < _maxsteps) {
                    const double rold = result.residual;
                    vcycle(0);
                    result.iterations++;
                    result.residual = compute_residual(0, res);
                    if (_verbose)
                        std::cout << "  V-cycle " << std::right << std::setw(3) << result.iterations << "  residual "
                                  << result.residual << "  ratio " << std::fixed << std::setprecision(4)
                                  << result.residual / rold << std::scientific << "\n";
                    if (not std::isfinite(result.residual)) {
                        result.status = SolveStatus::NonFinite;
                        break;
                    }
                    if (converged(result.residual))
                        result.status = SolveStatus::Converged;
                    // A partial solve can stagnate when large unknown regions lie next to fixed cells: the coarse
                    // levels hold the cells that mix fixed and unknown leaves fixed, which puts the boundary up to a
                    // coarse cell away from where it is. Give up early (status MaxIterations) so the caller can do a
                    // full solve instead
                    nslow = (_as and result.residual > 0.8 * rold) ? nslow + 1 : 0;
                    if (nslow >= 3 and result.status != SolveStatus::Converged)
                        break;
                }
                if (_verbose)
                    std::cout << std::defaultfloat;
                _last_result = result;
                return result;
            }

            template <int NDIM>
            std::vector<typename AMRMultiGridSolver<NDIM>::Vec> AMRMultiGridSolver<NDIM>::get_solution_gradient() const {
                const Level & L = geo(0);
                const auto & F = _fields[0];
                const IndexInt n = L.grid.get_n_local();
                std::vector<Vec> g(n);
                for (IndexInt i = 0; i < n; i++)
                    g[i] = cell_gradient(0, i, F.f, F.fghost, false);
                // Across coarser faces from the ghost value of the Laplacian (collective): the coarse gradient as in
                // update_gradients (limited with set_coarse_fine_limiter, and itself from the ghost value across its
                // coarser faces), the cell's own gradient unlimited
                if (_coarse_fine_gradient) {
                    std::vector<Vec> gc(n), gcghost;
                    for (IndexInt i = 0; i < n; i++)
                        gc[i] = _limit_coarse_fine_gradient ? cell_gradient(0, i, F.f, F.fghost, false, true) : g[i];
                    L.grid.communicate_ghosts(gc, gcghost);
                    coarse_fine_gradient_pass(0, F.f, F.fghost, gc, gcghost, _limit_coarse_fine_gradient, nullptr);
                    for (IndexInt i = 0; i < n; i++)
                        if (has_coarser_face(0, i))
                            g[i] = cell_gradient(0, i, F.f, F.fghost, false, false, &gc, &gcghost);
                }
                return g;
            }

            template <int NDIM>
            std::map<std::string, double> AMRMultiGridSolver<NDIM>::memory_usage(bool include_hierarchy) const {
                std::map<std::string, double> m;
                if (include_hierarchy)
                    m = _h->memory_usage();
                for (auto & F : _fields) {
                    m["fields"] += vector_bytes(F.f) + vector_bytes(F.fghost) + vector_bytes(F.S) + vector_bytes(F.f0) +
                                   vector_bytes(F.bcval);
                    for (auto & e : F.ext)
                        m["fields"] += vector_bytes(e);
                    m["gradients"] += vector_bytes(F.grad) + vector_bytes(F.gradghost) + vector_bytes(F.fdiff) +
                                      vector_bytes(F.fdiffghost);
                }
                m["gradients"] += vector_bytes(_grad) + vector_bytes(_gradghost);
                m["fields"] += vector_bytes(_res_tmp) + vector_bytes(_rescoarse_tmp) + vector_bytes(_scopy_tmp);
                double total = 0.0;
                for (auto & [k, v] : m) {
                    (void)k;
                    FML::SumOverTasks(&v);
                    total += v;
                }
                m["total"] = total;
                return m;
            }

        } // namespace AMRMULTIGRIDSOLVER
    } // namespace SOLVERS
} // namespace FML

#endif
