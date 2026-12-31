#ifndef NBODY_HEADER
#define NBODY_HEADER

#ifdef USE_MPI
#include <mpi.h>
#endif

#ifdef USE_OMP
#include <omp.h>
#endif

#include <FML/FFTWGrid/FFTWGrid.h>
#include <FML/FFTWGrid/GridInterface.h>
#include <FML/Global/Global.h>
#include <FML/NBody/ForceOptions.h>
#include <FML/NBody/LatticeGreensFunction.h>
#include <FML/Interpolation/DistributedDeposit.h>
#include <FML/Interpolation/ParticleGridInterpolation.h>
#include <FML/LPT/DisplacementFields.h>
#include <FML/MPIParticles/MPIParticles.h>
#include <FML/ODESolver/ODESolver.h>
#include <FML/ParticleTypes/ReflectOnParticleMethods.h>
#include <FML/RandomFields/GaussianRandomField.h>
#include <FML/RandomFields/NonLocalGaussianRandomField.h>
#include <FML/Smoothing/SmoothingFourier.h>
#include <FML/Timing/Timings.h>

#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace FML {

    /// This namespace deals with N-body simulations. Computing forces, moving particles
    /// and generating initial conditions.
    namespace NBODY {

        // Type aliases
        template <int N>
        using FFTWGrid = FML::GRID::FFTWGrid<N>;
        using FML::GRID::make_grid_like;
        template <class T>
        using MPIParticles = FML::PARTICLE::MPIParticles<T>;

        template <int N, class T>
        void DriftParticles(FML::PARTICLE::MPIParticles<T> & part, double delta_time, bool periodic_box = true);

        template <int N, class T>
        void DriftParticles(T * p, size_t NumPart, double delta_time, bool periodic_box = true);

        template <int N, class T, template <int> class Grid = FFTWGrid>
        void KickParticles(std::array<Grid<N>, N> & force_grid,
                           MPIParticles<T> & part,
                           double delta_time,
                           std::string interpolation_method,
                           double velocity_scale = 1.0);

        template <int N, class T, template <int> class Grid = FFTWGrid>
        void KickParticles(std::array<Grid<N>, N> & force_grid,
                           T * p,
                           size_t NumPart,
                           double delta_time,
                           std::string interpolation_method,
                           double velocity_scale = 1.0);

        template <int N, class T, template <int> class Grid = FFTWGrid>
        void KickParticlesAnyDomain(std::array<Grid<N>, N> & force_grid,
                                    MPIParticles<T> & part,
                                    double delta_time,
                                    std::string interpolation_method,
                                    double velocity_scale = 1.0);

        /// v -> velocity_scale * v for all the particles
        template <int N, class T>
        void ScaleVelocities(T * p, size_t NumPart, double velocity_scale);

        template <int N, template <int> class Grid = FFTWGrid>
        void compute_force_from_density_real(const Grid<N> & density_grid_real,
                                             std::array<Grid<N>, N> & force_real,
                                             std::string density_assignment_method_used,
                                             double norm_poisson_equation,
                                             const ForceOptions & options = {});

        template <int N, template <int> class Grid = FFTWGrid>
        void compute_force_from_density_fourier(const Grid<N> & density_grid_fourier,
                                                std::array<Grid<N>, N> & force_real,
                                                std::string density_assignment_method_used,
                                                double norm_poisson_equation,
                                                const ForceOptions & options = {});

        inline double gradient_kernel_fourier(double k_j, int Nmesh, int KERNEL);

        template <int NDIM>
        double
        greens_function_laplace_operator_fourier(double kmag2, std::array<double, NDIM> & kvec, int Nmesh, int KERNEL);

        /// The finite difference stencils implemented in compute_force_from_potential_real
        inline bool is_valid_finite_difference_stencil_order(int stencil_order) {
            return stencil_order == 2 or stencil_order == 4 or stencil_order == 6;
        }

        template <int N, template <int> class Grid = FFTWGrid>
        void compute_force_from_potential_real(Grid<N> & potential_real,
                                               std::array<Grid<N>, N> & force_grid_real,
                                               std::string force_interpolation_method,
                                               int stencil_order,
                                               const ForceOptions & options = {});

        template <int N, template <int> class Grid = FFTWGrid>
        void compute_potential_real_from_density_fourier(const Grid<N> & density_grid_fourier,
                                                         Grid<N> & potential_real,
                                                         double norm_poisson_equation,
                                                         int n_boundary_slices_to_be_allocated,
                                                         const ForceOptions & options = {});

        //===================================================================================
        /// @brief Take a N-body step with a simple Kick-Drift-Kick method (this
        /// method serves mainly as an example for how one can do this).
        /// 1. Particles to grid to get \f$ \delta \f$
        /// 2. Compute the Newtonian potential via \f$ \nabla^2 \Phi = {\rm norm} \cdot \delta \f$
        /// 3. Compute the force  \f$ F = \nabla \Phi \f$
        /// 4. Move the particles using \f$ x \to x + v \Delta t \f$ and \f$ v \to v + F \Delta t \f$
        /// This method assumes that the velocities are in units of (boxsize / time-step-unit), in other words that \f$
        /// v\Delta t\f$ gives rise to a shift in [0,1). For cosmological N-body norm_poisson_equation depends on a and
        /// it should be set at the correct time. If one does simple sims with fixed time-step then the last kick of the
        /// previous step can be combined with the first kick of the current step to save one force evaluation per step
        /// (so basically two times as fast).
        ///
        /// @tparam N The dimension of the grid.
        /// @tparam T The particle class.
        ///
        /// @param[in] Nmesh The gridsize to use for computing the density and force.
        /// @param[out] part The particles
        /// @param[in] delta_time The time \f$ \Delta t \f$ we move forward.
        /// @param[in] density_assignment_method The density assignment method (NGP, CIC, TSC, PCS or PQS).
        /// @param[in] norm_poisson_equation A possible prefactor to the Poisson equation
        ///
        //===================================================================================
        template <int N, class T>
        void KickDriftKickNBodyStep(int Nmesh,
                                    MPIParticles<T> & part,
                                    double delta_time,
                                    std::string density_assignment_method,
                                    double norm_poisson_equation,
                                    const ForceOptions & options = {}) {
            // The particles on the global slabs, the grid an FFTWGrid with the extra slices of the method
            auto nleftright = FML::INTERPOLATION::get_extra_slices(density_assignment_method);
            FFTWGrid<N> density_grid_real(Nmesh, nleftright.first, nleftright.second);
            density_grid_real.add_memory_label("FFTWGrid::KickDriftKickNBodyStep::density_grid_real");
            KickDriftKickNBodyStep<N, T>(std::move(density_grid_real),
                                         part,
                                         delta_time,
                                         density_assignment_method,
                                         norm_poisson_equation,
                                         options);
        }

        /// @brief The same step for any grid (FFTWGrid, PencilGrid, ...): density_grid_real is the work grid, made
        /// with the layout to use and the extra cells of the method (get_extra_slices). Particles on the partition of
        /// the grid (FML::GRID::particle_domain_of(grid)) are deposited and kicked locally; particles on another
        /// domain (e.g. a PeanoHilbertDomain) with the deposit and interpolation for any domain
        /// (Interpolation/DistributedDeposit.h)
        template <int N, class T, template <int> class Grid>
        void KickDriftKickNBodyStep(Grid<N> density_grid_real,
                                    MPIParticles<T> & part,
                                    double delta_time,
                                    std::string density_assignment_method,
                                    double norm_poisson_equation,
                                    const ForceOptions & options = {}) {
            options.validate();
            const bool local = FML::same_partition(part.get_domain(), density_grid_real.decomposition());

            const bool periodic_box = true;

            // Particles -> density field
            auto deposit = [&]() {
                density_grid_real.set_grid_status_real(true);
                if (local)
                    FML::INTERPOLATION::particles_to_grid<N, T>(part.get_particles_ptr(),
                                                                part.get_npart(),
                                                                part.get_npart_total(),
                                                                density_grid_real,
                                                                density_assignment_method);
                else
                    FML::INTERPOLATION::particles_to_grid_any_domain<N, T>(part.get_particles_ptr(),
                                                                           part.get_npart(),
                                                                           part.get_npart_total(),
                                                                           density_grid_real,
                                                                           density_assignment_method);
            };
            auto kick = [&](std::array<Grid<N>, N> & force_real, double dt) {
                if (local)
                    KickParticles<N, T, Grid>(force_real, part, dt, density_assignment_method);
                else
                    KickParticlesAnyDomain<N, T, Grid>(force_real, part, dt, density_assignment_method);
            };
            deposit();

            // Density field -> force
            std::array<Grid<N>, N> force_real;
            compute_force_from_density_real<N, Grid>(density_grid_real,
                                                     force_real,
                                                     density_assignment_method,
                                                     norm_poisson_equation,
                                                     options);

            // Update velocity of particles
            kick(force_real, delta_time * 0.5);

            // Move particles (this does communication)
            DriftParticles<N, T>(part, delta_time, periodic_box);

            // Particles -> density field
            deposit();

            // Density field -> force
            compute_force_from_density_real<N, Grid>(density_grid_real,
                                                     force_real,
                                                     density_assignment_method,
                                                     norm_poisson_equation,
                                                     options);

            // Update velocity of particles
            kick(force_real, delta_time * 0.5);
        }

        //===================================================================================
        /// @brief Take a N-body step with a 4th order symplectic Yoshida method. This method is mainly an illustration,
        /// for using this with cosmology we should take into account that norm_poisson_equation is a function of time
        ///
        /// @tparam N The dimension of the grid.
        /// @tparam T The particle class.
        ///
        /// @param[in] Nmesh The gridsize to use for computing the density and force.
        /// @param[out] part The particles
        /// @param[in] delta_time The time \f$ \Delta t \f$ we move forward.
        /// @param[in] density_assignment_method The density assignment method (NGP, CIC, TSC, PCS or PQS).
        /// @param[in] norm_poisson_equation A possible prefactor to the Poisson equation
        ///
        //===================================================================================
        template <int N, class T>
        void YoshidaNBodyStep(int Nmesh,
                              MPIParticles<T> & part,
                              double delta_time,
                              std::string density_assignment_method,
                              double norm_poisson_equation,
                              const ForceOptions & options = {}) {
            options.validate();

            const bool periodic_box = true;

            // The Yoshida coefficients
            const double w1 = 1.0 / (2 - std::pow(2.0, 1.0 / 3.0));
            const double w0 = 1.0 - 2.0 * w1;
            const double c1 = w1 / 2.0, c4 = c1;
            const double c2 = (w0 + w1) / 2.0, c3 = c2;
            const double d1 = w1, d3 = d1;
            const double d2 = w0;

            // They must sum to unity
            assert(std::fabs(c1 + c2 + c3 + c4 - 1.0) < 1e-10);
            assert(std::fabs(d1 + d2 + d3 - 1.0) < 1e-10);

            // Set up a density grid to use
            auto nleftright = FML::INTERPOLATION::get_extra_slices(density_assignment_method);
            FFTWGrid<N> density_grid_real(Nmesh, nleftright.first, nleftright.second);
            density_grid_real.add_memory_label("FFTWGrid::YoshidaNBodyStep::density_grid_real");
            density_grid_real.set_grid_status_real(true);

            // Perform one step: delta_time_pos is the advance for pos positions and delta_time_vel is for velocity
            auto one_step = [&](double delta_time_pos, double delta_time_vel, double norm_poisson) {
                // Move particles (this does communication)
                DriftParticles<N, T>(part, delta_time_pos, periodic_box);

                // Particles -> density field
                FML::INTERPOLATION::particles_to_grid<N, T>(part.get_particles_ptr(),
                                                            part.get_npart(),
                                                            part.get_npart_total(),
                                                            density_grid_real,
                                                            density_assignment_method);
                // Density field -> force
                std::array<FFTWGrid<N>, N> force_real;
                compute_force_from_density_real<N>(density_grid_real,
                                                   force_real,
                                                   density_assignment_method,
                                                   norm_poisson,
                                                   options);

                // Update velocity of particles
                KickParticles(force_real, part, delta_time_vel, density_assignment_method);
            };

            // The norm_poisson_equation in a cosmo sim depends on [aexp] so this should be changed
            one_step(delta_time * c1, delta_time * d1, norm_poisson_equation);
            one_step(delta_time * c2, delta_time * d2, norm_poisson_equation);
            one_step(delta_time * c3, delta_time * d3, norm_poisson_equation);

            // Move particles (this does communication)
            DriftParticles<N, T>(part, delta_time * c4, periodic_box);
        }

        //===================================================================================
        /// @brief Take a density grid in real space and returns the force \f$ \nabla \phi \f$  where
        /// \f$ \nabla^2 \phi = {\rm norm} \cdot \delta \f$
        /// Different choices for what kernel to use for \f$ \nabla / \nabla^2\f$ are available through ForceOptions.
        /// Fiducial choice is the continuous greens function \f$ D^2 =-k^2\f$, and gradient \f$ D = i\vec{k}\f$. We can
        /// also choose to deconvole the density assignment and force interpolation (ala Gadget). Set
        /// ForceOptions::deconvolve to enable this. With a force grid finer than the particle grid (particles of a
        /// lattice on grid nodes) use a discrete gradient kernel; see the warning in ForceOptions.h.
        ///
        /// @tparam N The dimension of the grid
        ///
        /// @param[in] density_grid_real The density contrast in real space.
        /// @param[out] force_real The force in real space.
        /// @param[in] density_assignment_method_used The density assignment we used to compute the density field.
        /// @param[in] norm_poisson_equation The prefactor (norm) to the Poisson equation.
        ///
        //===================================================================================
        template <int N, template <int> class Grid>
        void compute_force_from_density_real(const Grid<N> & density_grid_real,
                                             std::array<Grid<N>, N> & force_real,
                                             std::string density_assignment_method_used,
                                             double norm_poisson_equation,
                                             const ForceOptions & options) {
            options.validate();

            Grid<N> density_grid_fourier = density_grid_real;
            density_grid_fourier.add_memory_label("FFTWGrid::compute_force_from_density_real::density_grid_fourier");
            density_grid_fourier.set_grid_status_real(true);
            density_grid_fourier.fftw_r2c();
            compute_force_from_density_fourier<N, Grid>(density_grid_fourier,
                                                  force_real,
                                                  density_assignment_method_used,
                                                  norm_poisson_equation,
                                                  options);
        }

        //===================================================================================
        /// @brief Take a density grid in fourier space and returns the force \f$ \nabla \phi \f$  where
        /// \f$ \nabla^2 \phi = {\rm norm} \cdot \delta \f$
        /// Different choices for what kernel to use for \f$ \nabla / \nabla^2\f$ are available through ForceOptions.
        /// Fiducial choice is the continuous greens function \f$ D^2 =-k^2\f$, and gradient \f$ D = i\vec{k}\f$. We can
        /// also choose to deconvole the density assignment and force interpolation (ala Gadget). Set
        /// ForceOptions::deconvolve to enable this. With a force grid finer than the particle grid (particles of a
        /// lattice on grid nodes) use a discrete gradient kernel; see the warning in ForceOptions.h.
        ///
        /// @tparam N The dimension of the grid
        ///
        /// @param[in] density_grid_fourier The density contrast in fourier space.
        /// @param[out] force_real The force in real space.
        /// @param[in] density_assignment_method_used The density assignment we used to compute the density field.
        /// @param[in] norm_poisson_equation The prefactor (norm) to the Poisson equation.
        ///
        //===================================================================================
        template <int N, template <int> class Grid>
        void compute_force_from_density_fourier(const Grid<N> & density_grid_fourier,
                                                std::array<Grid<N>, N> & force_real,
                                                std::string density_assignment_method_used,
                                                double norm_poisson_equation,
                                                const ForceOptions & options) {
            options.validate();

            const int LAPLACE_KERNEL = options.laplace_kernel;
            const int GRADIENT_KERNEL = options.gradient_kernel;

            auto Nmesh = density_grid_fourier.get_nmesh();
            // The fast path below is for FFTWGrid<3> (it decodes the slab indices); other grids use the general loop
            constexpr bool is_fftwgrid = std::is_same_v<Grid<N>, FFTWGrid<N>>;

            // Should we deconvolve the density+force-assignment?
            // We set this to false as standard
            // If we do so we need the window function for the density assignment
            const bool DECONVOLVE = options.deconvolve;
            const int order = FML::INTERPOLATION::interpolation_order_from_name(density_assignment_method_used);
            const double knyquist = M_PI * Nmesh;
            [[maybe_unused]] auto window_function = [&](std::array<double, N> & kvec) -> double {
                double w = 1.0;
                for (int idim = 0; idim < N; idim++) {
                    const double koverkny = M_PI / 2. * (kvec[idim] / knyquist);
                    w *= koverkny == 0.0 ? 1.0 : std::sin(koverkny) / (koverkny);
                }
                // res = pow(w,p);
                double res = 1;
                for (int i = 0; i < order; i++)
                    res *= w;
                return res;
            };

            // Make the force-kernel (D/i)_j = k_j for the continuous case (zero for the Nyquist component of an even
            // mesh)
            std::vector<double> gradient_kernel(2 * (Nmesh / 2 + 1), 0.0);
            for (int i = -Nmesh / 2; i <= Nmesh / 2; i++) {
                double k_j = 2.0 * M_PI * i;
                gradient_kernel[Nmesh / 2 + i] = gradient_kernel_fourier(k_j, Nmesh, GRADIENT_KERNEL);
            }

            // The force grids get the layout of the density grid. The general loop below works in place on copies of
            // the density; the fast path only reads the density, so it only needs the grids allocated (and keeps
            // grids that already have the layout, e.g. the PM workspace of the simulation: no copies of the density)
            bool aliased = false;
            for (int idim = 0; idim < N; idim++)
                aliased = aliased or (&force_real[idim] == &density_grid_fourier);
            const bool fast_path = (N == 3) and is_fftwgrid and not aliased;
            for (int idim = 0; idim < N; idim++) {
                if (fast_path) {
                    if constexpr (is_fftwgrid) {
                        auto & g = force_real[idim];
                        if (g.get_nmesh() != Nmesh or
                            g.get_n_extra_slices_left() != density_grid_fourier.get_n_extra_slices_left() or
                            g.get_n_extra_slices_right() != density_grid_fourier.get_n_extra_slices_right())
                            g = FFTWGrid<N>(Nmesh,
                                            density_grid_fourier.get_n_extra_slices_left(),
                                            density_grid_fourier.get_n_extra_slices_right());
                        g.set_grid_status_real(false);
                    }
                } else {
                    force_real[idim] = density_grid_fourier;
                    force_real[idim].set_grid_status_real(idim == 0);
                }
                force_real[idim].add_memory_label("FFTWGrid::compute_force_from_density_fourier::force_real_" +
                                                  std::to_string(idim));
            }

            // Fast path for N = 3: the same operations in the same order as the general loop below (identical
            // results) without decoding every Fourier index and with a table for the window function
            if constexpr (N == 3 and is_fftwgrid)
                if (fast_path) {
                    const auto Local_nx = density_grid_fourier.get_local_nx();
                    const auto Local_x_start = density_grid_fourier.get_local_x_start();
                    const bool has_dc_mode = Local_x_start == 0;
                    const FML::INTERPOLATION::WindowFunctionTable<N> window_table(density_assignment_method_used,
                                                                                  Nmesh);
                    const int nover2 = Nmesh / 2;
                    const int nover2plus1 = Nmesh / 2 + 1;
                    const double twopi = 2.0 * M_PI;
                    if (options.lattice_greens)
                        options.lattice_greens->prepare(Local_x_start, Local_nx);
                // OpenMP over the rows (islice, iy): a task can have fewer slices than threads
#ifdef USE_OMP
#pragma omp parallel for collapse(2)
#endif
                for (int islice = 0; islice < Local_nx; islice++) {
                    for (int iy = 0; iy < Nmesh; iy++) {
                        std::array<double, N> kvec;
                        std::array<int, N> k_vec_integer;
                        std::complex<FML::GRID::FloatType> I(0, 1);
                        const int ix = islice + int(Local_x_start);
                        k_vec_integer[0] = ix <= nover2 ? ix : ix - Nmesh;
                        kvec[0] = twopi * double(k_vec_integer[0]);
                        k_vec_integer[1] = iy <= nover2 ? iy : iy - Nmesh;
                        kvec[1] = twopi * double(k_vec_integer[1]);
                        size_t fourier_index = (size_t(islice) * Nmesh + iy) * nover2plus1;
                        for (int iz = 0; iz < nover2plus1; iz++, fourier_index++) {
                            if (has_dc_mode and fourier_index == 0) {
                                for (int idim = 0; idim < N; idim++)
                                    force_real[idim].set_fourier_from_index(0, 0.0);
                                continue; // DC mode (k=0)
                            }
                            k_vec_integer[2] = iz <= nover2 ? iz : iz - Nmesh;
                            kvec[2] = twopi * double(k_vec_integer[2]);
                            const double kmag2 = kvec[0] * kvec[0] + kvec[1] * kvec[1] + kvec[2] * kvec[2];
                            auto value = density_grid_fourier.get_fourier_from_index(fourier_index);
                            if (LAPLACE_KERNEL == CONTINUOUS_GREENS_FUNCTION) {
                                value *= -1.0 / kmag2;
                            } else {
                                value *=
                                    greens_function_laplace_operator_fourier<N>(kmag2, kvec, Nmesh, LAPLACE_KERNEL);
                            }
                            if (options.lattice_greens)
                                value *= options.lattice_greens->correction(k_vec_integer);
                            if (DECONVOLVE) {
                                double W = window_table(kvec);
                                value /= (options.deconvolve_window_power == 2 ? W * W : (options.deconvolve_window_power == 1 ? W : 1.0));
                            }
                            for (int idim = 0; idim < N; idim++) {
                                force_real[idim].set_fourier_from_index(
                                    fourier_index,
                                    I * value *
                                        FML::GRID::FloatType(gradient_kernel[Nmesh / 2 + k_vec_integer[idim]] *
                                                             norm_poisson_equation));
                            }
                        }
                    }
                }
                for (int idim = 0; idim < N; idim++)
                    force_real[idim].fftw_c2r();
                return;
                }

            if (options.lattice_greens and N != 3)
                throw std::runtime_error("[compute_force_from_density_fourier] lattice_greens is 3D only");

            // Loop over all local fourier grid cells
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < FML::IndexIntType(force_real[0].get_local_nrows_fourier()); irow++) {
                std::array<double, N> kvec;
                std::complex<FML::GRID::FloatType> I(0, 1);
                for (auto && fourier_index : force_real[0].get_fourier_range_of_rows(irow, irow + 1)) {
                    // Fetch k_vec_integer (k = 0: the DC mode)
                    auto k_vec_integer = force_real[0].get_fourier_integer_wavevector_from_index(fourier_index);
                    bool dc_mode = true;
                    for (int idim = 0; idim < N; idim++)
                        dc_mode = dc_mode and k_vec_integer[idim] == 0;
                    if (dc_mode) {
                        for (int idim = 0; idim < N; idim++)
                            force_real[idim].set_fourier_from_index(fourier_index, 0.0);
                        continue; // DC mode (k=0)
                    }

                    double kmag2 = 0.0;
                    for (int idim = 0; idim < N; idim++) {
                        kvec[idim] = k_vec_integer[idim] * 2.0 * M_PI;
                        kmag2 += kvec[idim] * kvec[idim];
                    }
                    auto value = force_real[0].get_fourier_from_index(fourier_index);

                    force_real[0].get_fourier_wavevector_and_norm2_by_index(fourier_index, kvec, kmag2);

                    // Apply kernel 1/D^2
                    if (LAPLACE_KERNEL == CONTINUOUS_GREENS_FUNCTION) {
                        value *= -1.0 / kmag2;
                    } else {
                        value *= greens_function_laplace_operator_fourier<N>(kmag2, kvec, Nmesh, LAPLACE_KERNEL);
                    }

                    // The lattice-calibrated factor (3D only)
                    if constexpr (N == 3)
                        if (options.lattice_greens)
                            value *= options.lattice_greens->correction(
                                {int(k_vec_integer[0]), int(k_vec_integer[1]), int(k_vec_integer[2])});

                    // Deconvolve the density assignment?
                    if (DECONVOLVE) {
                        double W = window_function(kvec);
                        value /= (options.deconvolve_window_power == 2 ? W * W : (options.deconvolve_window_power == 1 ? W : 1.0));
                    }

                    // Apply kernel for D to get force so in the end we have
                    // -ik/k^2 delta(k) for continuous kernels
                    for (int idim = 0; idim < N; idim++) {
                        force_real[idim].set_fourier_from_index(
                            fourier_index,
                            I * value *
                                FML::GRID::FloatType(gradient_kernel[Nmesh / 2 + k_vec_integer[idim]] *
                                                     norm_poisson_equation));
                    }
                }
            }

            // Fourier transform back to real space
            for (int idim = 0; idim < N; idim++)
                force_real[idim].fftw_c2r();
        }

        //===================================================================================
        /// @brief This moves the particles according to \f$ x_{\rm new} = x + v \Delta t \f$. Note that we assume the
        /// velocities are in such units that \f$ v \Delta t\f$ is a dimensionless shift in [0,1).
        ///
        /// @tparam N The dimension of the grid
        /// @tparam T The particle class
        ///
        /// @param[out] part MPIParticles containing the particles.
        /// @param[in] delta_time The size of the timestep.
        /// @param[in] periodic_box Is the box periodic?
        ///
        //===================================================================================
        template <int N, class T>
        void DriftParticles(MPIParticles<T> & part, double delta_time, bool periodic_box) {
            // NB: no early return for tasks without particles: the drift and the communication of the particles
            // are collective so all tasks have to take part (delta_time is the same on all tasks)
            if (delta_time == 0.0)
                return;

            // Sanity check on particle
            assert_mpi(FML::PARTICLE::GetNDIM(T()) == N,
                       "[DriftParticles] NDIM of particles and of grid does not match");

            DriftParticles<N, T>(part.get_particles_ptr(), part.get_npart(), delta_time, periodic_box);

            // Particles might have left the current task
            part.communicate_particles();
        }

        //===================================================================================
        /// @brief This moves the particles according to \f$ x_{\rm new} = x + v \Delta t \f$. Note that we assume the
        /// velocities are in such units that \f$ v \Delta t\f$ is a dimensionless shift in [0,1). NB: after this
        /// methods is done the particles might have left the current task and must be communicated (this is done
        /// automatically if you use the MPIParticles version of this method).
        ///
        /// @tparam N The dimension of the grid
        /// @tparam T The particle class
        ///
        /// @param[out] p Pointer to the first particle.
        /// @param[in] NumPart The number of local particles.
        /// @param[in] delta_time The size of the timestep.
        /// @param[in] periodic_box Is the box periodic?
        ///
        //===================================================================================
        template <int N, class T>
        void DriftParticles(T * p, size_t NumPart, double delta_time, bool periodic_box) {
            // NB: no early return if NumPart == 0 as MaxOverTasks below is collective
            if (delta_time == 0.0)
                return;

            // Sanity check on particle
            assert_mpi(FML::PARTICLE::GetNDIM(T()) == N,
                       "[DriftParticles] NDIM of particles and of grid does not match");
            static_assert(FML::PARTICLE::has_get_pos<T>(),
                          "[DriftParticles] Particle class must have a get_pos method to use this method");
            static_assert(FML::PARTICLE::has_get_vel<T>(),
                          "[DriftParticles] Particle class must have a get_vel method to use this method");

            double max_disp = 0.0;
#ifdef USE_OMP
#pragma omp parallel for reduction(max : max_disp)
#endif
            for (size_t i = 0; i < NumPart; i++) {
                auto * pos = FML::PARTICLE::GetPos(p[i]);
                auto * vel = FML::PARTICLE::GetVel(p[i]);
                for (int idim = 0; idim < N; idim++) {
                    double disp = vel[idim] * delta_time;
                    pos[idim] += disp;
                    max_disp = std::max(max_disp, std::abs(disp));

                    // Periodic wrap (to [0,1) also for displacements larger than the box)
                    if (periodic_box)
                        pos[idim] = FML::PARTICLE::wrap_coordinate_periodic(pos[idim]);
                }
            }
            FML::MaxOverTasks(&max_disp);

            if (FML::ThisTask == 0)
                std::cout << "[Drift] Max displacement: " << max_disp << "\n";
        }

        //===================================================================================
        /// @brief This moves the particle velocities according to \f$ v_{\rm new} = v + F \Delta t \f$. This method
        /// assumes the force is normalized such that \f$ F \Delta t \f$ has the same units as your v.
        /// If the flag free_force_grids is set in the source then we free up memory of the force grids after we have
        /// used them. The default is false.
        ///
        /// @tparam N The dimension of the grid
        /// @tparam T The particle class
        ///
        /// @param[in] force_grid Grid containing the force.
        /// @param[out] part MPIParticles containing the particles.
        /// @param[in] delta_time The size of the timestep.
        /// @param[in] interpolation_method The interpolation method for interpolating the force to the particle
        /// positions.
        /// @param[in] velocity_scale Multiply the velocities by this before the kick (default 1)
        ///
        //===================================================================================
        template <int N, class T, template <int> class Grid>
        void KickParticles(std::array<Grid<N>, N> & force_grid,
                           MPIParticles<T> & part,
                           double delta_time,
                           std::string interpolation_method,
                           double velocity_scale) {
            KickParticles<N, T, Grid>(force_grid,
                                part.get_particles_ptr(),
                                part.get_npart(),
                                delta_time,
                                interpolation_method,
                                velocity_scale);
        }

        /// @brief As KickParticles (v -> velocity_scale v - F delta_time) for particles on any task (e.g. a
        /// PeanoHilbertDomain): the force is gathered from the tasks that hold its cells
        /// (interpolate_grids_to_particles_any_domain). Collective
        template <int N, class T, template <int> class Grid>
        void KickParticlesAnyDomain(std::array<Grid<N>, N> & force_grid,
                                    MPIParticles<T> & part,
                                    double delta_time,
                                    std::string interpolation_method,
                                    double velocity_scale) {
            static_assert(FML::PARTICLE::has_get_vel<T>(),
                          "[KickParticlesAnyDomain] Particle must have velocity to use this method");
            T * p = part.get_particles_ptr();
            const size_t NumPart = part.get_npart();
            std::array<const Grid<N> *, N> grids;
            for (int idim = 0; idim < N; idim++)
                grids[idim] = &force_grid[idim];
            std::vector<std::array<double, N>> force;
            FML::INTERPOLATION::interpolate_grids_to_particles_any_domain<N, N, T, Grid>(grids,
                                                                                         p,
                                                                                         NumPart,
                                                                                         force,
                                                                                         interpolation_method);
            double max_dvel = 0.0;
            for (size_t i = 0; i < NumPart; i++) {
                auto * vel = FML::PARTICLE::GetVel(p[i]);
                for (int idim = 0; idim < N; idim++) {
                    // (the force rounded to the grid value type, as in KickParticles)
                    const double dvel = -double(FML::GRID::FloatType(force[i][idim])) * delta_time;
                    max_dvel = std::max(max_dvel, std::abs(dvel));
                    if (velocity_scale != 1.0)
                        vel[idim] *= velocity_scale;
                    vel[idim] += dvel;
                }
            }
            FML::MaxOverTasks(&max_dvel);
            if (FML::ThisTask == 0)
                std::cout << "[Kick] Max delta_vel : " << max_dvel << "\n";
        }

        template <int N, class T>
        void ScaleVelocities(T * p, size_t NumPart, double velocity_scale) {
            if (velocity_scale == 1.0)
                return;
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (size_t i = 0; i < NumPart; i++) {
                auto * vel = FML::PARTICLE::GetVel(p[i]);
                for (int idim = 0; idim < N; idim++)
                    vel[idim] *= velocity_scale;
            }
        }

        //===================================================================================
        /// @brief This moves the particle velocities according to \f$ v_{\rm new} = v + F \Delta t \f$. This method
        /// assumes the force is normalized such that \f$ F \Delta t \f$ has the same units as your v.
        /// If the flag free_force_grids is set in the source then we free up memory of the force grids after we have
        /// used them. The default is false.
        ///
        /// @tparam N The dimension of the grid
        /// @tparam T The particle class
        ///
        /// @param[in] force_grid The force \f$ \nabla \Phi \f$.
        /// @param[out] p Pointer to the first particle.
        /// @param[in] NumPart The number of local particles.
        /// @param[in] delta_time The size of the timestep.
        /// @param[in] interpolation_method The interpolation method for interpolating the force to the particle
        /// positions.
        /// @param[in] velocity_scale Multiply the velocities by this before the kick (default 1)
        ///
        //===================================================================================
        template <int N, class T, template <int> class Grid>
        void KickParticles(std::array<Grid<N>, N> & force_grid,
                           T * p,
                           size_t NumPart,
                           double delta_time,
                           std::string interpolation_method,
                           double velocity_scale) {

            // Only the velocity scaling if delta_time = 0.0
            if (delta_time == 0.0)
                return ScaleVelocities<N, T>(p, NumPart, velocity_scale);

            // Sanity check on particle
            assert_mpi(FML::PARTICLE::GetNDIM(T()) == N, "[KickParticles] Dimension of particle and grid do not match");
            static_assert(FML::PARTICLE::has_get_vel<T>(),
                          "[KickParticles] Particle must have velocity to use this method");

            // Deallocate the force grids (after interpolating to the particles we don't need it here and probably
            // not elsewhere so lets save some memory)
            constexpr bool free_force_grids = false;

            // Interpolate force to particle positions
            for (int idim = 0; idim < N; idim++) {
                force_grid[idim].communicate_boundaries();
            }
            // Gather, round to the grid value type as before, and kick immediately. Only one particle's
            // force vector is on the stack; no N x NumPart temporary force arrays are needed.
            auto kick = [&](size_t index, const std::array<FML::GRID::FloatType, N> & force) {
                auto * vel = FML::PARTICLE::GetVel(p[index]);
                double max_change = 0.0;
                for (int idim = 0; idim < N; idim++) {
                    const double dvel = -force[idim] * delta_time;
                    max_change = std::max(max_change, std::abs(dvel));
                    if (velocity_scale != 1.0)
                        vel[idim] *= velocity_scale;
                    vel[idim] += dvel;
                }
                return max_change;
            };
            double max_dvel =
                FML::INTERPOLATION::interpolate_grid_vector_to_particle_positions_apply<N, T>(force_grid,
                                                                                              p,
                                                                                              NumPart,
                                                                                              interpolation_method,
                                                                                              kick);
            if (free_force_grids) {
                for (int idim = 0; idim < N; idim++) {
                    force_grid[idim].free();
                }
            }

            FML::MaxOverTasks(&max_dvel);

            if (FML::ThisTask == 0)
                std::cout << "[Kick] Max delta_vel : " << max_dvel << "\n";
        }

        //===================================================================================
        /// @brief The density contrast in Fourier space -> the potential in real space, D^2 Phi = norm delta, in the same
        /// grid. With the deconvolution and the lattice-calibrated factor of the options, as in
        /// compute_force_from_density_fourier. For KickParticlesFromPotential
        //===================================================================================
        inline void density_fourier_to_potential_real_in_place(FFTWGrid<3> & grid,
                                                               const std::string & density_assignment_method_used,
                                                               double norm_poisson_equation,
                                                               const ForceOptions & options) {
            options.validate();
            const int Nmesh = grid.get_nmesh();
            const int nover2 = Nmesh / 2, nover2plus1 = Nmesh / 2 + 1;
            const int Local_nx = int(grid.get_local_nx()), Local_x_start = int(grid.get_local_x_start());
            const FML::INTERPOLATION::WindowFunctionTable<3> window_table(density_assignment_method_used, Nmesh);
            if (options.lattice_greens)
                options.lattice_greens->prepare(Local_x_start, Local_nx);
#ifdef USE_OMP
#pragma omp parallel for collapse(2)
#endif
            for (int islice = 0; islice < Local_nx; islice++) {
                for (int iy = 0; iy < Nmesh; iy++) {
                    const int ix = islice + Local_x_start;
                    std::array<int, 3> n{ix <= nover2 ? ix : ix - Nmesh, iy <= nover2 ? iy : iy - Nmesh, 0};
                    std::array<double, 3> kvec{2.0 * M_PI * n[0], 2.0 * M_PI * n[1], 0.0};
                    size_t index = (size_t(islice) * Nmesh + iy) * nover2plus1;
                    for (int iz = 0; iz < nover2plus1; iz++, index++) {
                        n[2] = iz;
                        kvec[2] = 2.0 * M_PI * iz;
                        const double kmag2 = kvec[0] * kvec[0] + kvec[1] * kvec[1] + kvec[2] * kvec[2];
                        if (kmag2 == 0.0) {
                            grid.set_fourier_from_index(index, 0.0);
                            continue;
                        }
                        double factor = norm_poisson_equation;
                        if (options.laplace_kernel == CONTINUOUS_GREENS_FUNCTION)
                            factor *= -1.0 / kmag2;
                        else
                            factor *= greens_function_laplace_operator_fourier<3>(
                                kmag2, kvec, Nmesh, options.laplace_kernel);
                        if (options.lattice_greens)
                            factor *= options.lattice_greens->correction(n);
                        if (options.deconvolve)
                            for (int i = 0; i < options.deconvolve_window_power; i++)
                                factor /= window_table(kvec);
                        grid.set_fourier_from_index(
                            index, grid.get_fourier_from_index(index) * FML::GRID::FloatType(factor));
                    }
                }
            }
            grid.fftw_c2r();
        }

        //===================================================================================
        /// @brief As KickParticles (v -> velocity_scale v - D Phi delta_time), but from the potential in real space and not
        /// from three force grids: the finite differences of the potential are taken at the particles
        /// (interpolate_grid_gradient_to_particle_positions_apply). The force is the same as that of
        /// compute_force_from_potential_real, or of compute_force_from_density_fourier with the gradient kernel
        /// discrete_2pt or discrete_4pt. With density_fourier_to_potential_real_in_place a step then needs one grid and
        /// two Fourier transforms, and not four and four
        ///
        /// @param[in] potential_real The potential, with stencil_order/2 more extra slices on both sides than the
        /// interpolation method needs
        /// @param[in] stencil_order 2, 4 or 6
        //===================================================================================
        template <class T>
        void KickParticlesFromPotential(FFTWGrid<3> & potential_real,
                                        MPIParticles<T> & part,
                                        double delta_time,
                                        const std::string & interpolation_method,
                                        int stencil_order,
                                        double velocity_scale = 1.0) {
            auto * p = part.get_particles_ptr();
            if (delta_time == 0.0)
                return ScaleVelocities<3, T>(p, part.get_npart(), velocity_scale);
            potential_real.communicate_boundaries();
            double max_dvel = FML::INTERPOLATION::interpolate_grid_gradient_to_particle_positions_apply<T>(
                potential_real,
                p,
                part.get_npart(),
                interpolation_method,
                stencil_order,
                [&](size_t index, const std::array<FML::GRID::FloatType, 3> & force) {
                    auto * vel = FML::PARTICLE::GetVel(p[index]);
                    double max_change = 0.0;
                    for (int idim = 0; idim < 3; idim++) {
                        const double dvel = -force[idim] * delta_time;
                        max_change = std::max(max_change, std::abs(dvel));
                        if (velocity_scale != 1.0)
                            vel[idim] *= velocity_scale;
                        vel[idim] += dvel;
                    }
                    return max_change;
                });
            FML::MaxOverTasks(&max_dvel);
            if (FML::ThisTask == 0)
                std::cout << "[Kick] Max delta_vel : " << max_dvel << "\n";
        }

        /// Options of the LPT fields of NBodyInitialConditions
        struct LPTInitialConditionsOptions {
            /// Dealiasing of the nonlinear (2LPT, 3LPT) sources: Padding computes them on a 3N/2 (2LPT) or 2N (3LPT)
            /// work mesh, so the products of the modes do not alias back onto the grid (LPT/Dealiasing.h)
            FML::COSMOLOGY::LPT::Dealiasing dealiasing{FML::COSMOLOGY::LPT::Dealiasing::None};
            /// Optional factors, functions of \f$ kB \f$, that multiply the 2LPT, 3LPTa and 3LPTb potentials. The
            /// potentials are made with the Einstein-de Sitter growth factors (D2 = -3/7 D1^2, D3a = -1/3 D1^3,
            /// D3b = 5/21 D1^3); with these factors the displacements, the velocities and the returned potentials
            /// have the growth factors of the model at zini instead (e.g. D2(k, zini) / (-3/7 D1(k, zini)^2))
            std::function<double(double)> potential_norm_2LPT_of_kBox{nullptr};
            std::function<double(double)> potential_norm_3LPTa_of_kBox{nullptr};
            std::function<double(double)> potential_norm_3LPTb_of_kBox{nullptr};
        };

        template <int N, class T, template <int> class Grid = FFTWGrid>
        void NBodyInitialConditions(MPIParticles<T> & part,
                                    int Npart_1D,
                                    double buffer_factor,

                                    const Grid<N> & delta_fourier,
                                    std::vector<Grid<N>> & phi_nLPT_potentials,
                                    int LPT_order,

                                    double box,
                                    double zini,
                                    std::vector<double> velocity_norms,
                                    std::function<double(double)> velocity_norm_1LPT_of_kBox = nullptr,
                                    const FML::GRID::non_deduced_t<Grid<N>> * delta_fourier_2LPT_source = nullptr,
                                    const FML::GRID::non_deduced_t<Grid<N>> * delta_fourier_1LPT_stored = nullptr,
                                    const FML::GRID::non_deduced_t<Grid<N>> * mass_contrast_fourier = nullptr,
                                    std::function<double(double)> velocity_norm_2LPT_of_kBox = nullptr,
                                    const LPTInitialConditionsOptions & lpt_options = {});

        //=====================================================================
        /// @brief Generate particles from a given power-spectrum using Lagrangian perturbation theory.
        /// We generate particles in [0,1) and velocities are given by \f$ v_{\rm code} = \frac{a^2 \frac{dx}{dt}}{H_0
        /// B} \f$
        ///
        /// @tparam N The dimension we are working in.
        /// @tparam T The particle class. Must have methods get_pos, get_vel, get_D_1LPT and get_D_2LPT. But only
        /// get_pos data is required to exist. Return a nullptr if the data does not exist in the particle.
        ///
        /// @param[out] part Particle container for particles we are to create.
        /// @param[in] Npart_1D Number of particles per dimension (i.e. total is \f$ {\rm Npart}_{\rm 1D}^N \f$)
        /// @param[in] buffer_factor How many more particles to allocate?
        /// @param[in] Nmesh The grid to generate the IC on
        /// @param[in] fix_amplitude Amplitude fixed? Only random phases if true.
        /// @param[in] rng Random number generator
        /// @param[in] Pofk_of_kBox_over_Pofk_primordal The ratio of the power-spectrum (for delta) at the time you
        /// want the density field to be created at to the primordial one (the function above).
        /// @param[in] Pofk_of_kBox_over_volume_primordial The dimensionless function \f$ P/V\f$ where \f$ V = B^N\f$
        /// is the box volume as function of the dimensionless wavenumber \f$ kB \f$ where \f$ B \f$ is the boxsize and
        /// \f$ P(k) \f$ is the primordial power-spectrum for \f$\Phi\f$.
        /// @param[in] LPT_order The LPT order (1 or 2)
        /// @param[in] type_of_random_field What random field: gaussian, local, equilateral, orthogonal
        /// @param[in] fNL If non-gaussianity the value of fNL
        /// @param[in] box The boxsize (only for printing maximum displacement)
        /// @param[in] zini The initial redshift
        /// @param[in] velocity_norms A vector of the factors we need to multiply the nLPT displacement fields by to get
        /// velocities. E.g. \f$ 100 {\rm Box_in_Mpch} f_i(z_{\rm ini}) H(z_{\rm ini})/H_0 \cdot a_{\rm ini} \f$ to
        /// get peculiar velocities in km/s and \f$ f_i(z_{\rm ini}) H(z_{\rm ini})/H_0 \cdot a_{\rm ini}^2 \f$ to get
        /// the velocities we use as the fiducial choice in N-body. The order is: 1LPT, 2LPT, 3LPTa, 3LPTb
        ///
        //=====================================================================
        template <int N, class T>
        void NBodyInitialConditions(MPIParticles<T> & part,
                                    int Npart_1D,
                                    double buffer_factor,

                                    int Nmesh,
                                    bool fix_amplitude,
                                    FML::RANDOM::RandomGenerator * rng,
                                    std::function<double(double)> Pofk_of_kBox_over_Pofk_primordal,
                                    std::function<double(double)> Pofk_of_kBox_over_volume_primordial,
                                    int LPT_order,
                                    std::string type_of_random_field,
                                    double fNL,

                                    double box,
                                    double zini,
                                    std::vector<double> velocity_norms) {

            // Some sanity checks
            assert_mpi(Npart_1D > 0 and Nmesh > 0 and zini >= 0.0 and rng != nullptr and box > 0.0,
                       "[NBodyInitialConditions] Invalid parameters");

            // Generate the random field first
            auto nextra = FML::INTERPOLATION::get_extra_slices("CIC");
            FFTWGrid<N> delta_fourier(Nmesh, nextra.first, nextra.second);
            delta_fourier.add_memory_label("FFTWGrid::NBodyInitialConditions::delta_fourier");
            delta_fourier.set_grid_status_real(false);

            // Make a gaussian or non-local non-gaussian random field in fourier space
            if (type_of_random_field == "gaussian") {
                auto Pofk_of_kBox_over_volume = [&](double kBox) {
                    if (kBox == 0.0)
                        return 0.0;
                    return Pofk_of_kBox_over_Pofk_primordal(kBox) * Pofk_of_kBox_over_volume_primordial(kBox);
                };
                FML::RANDOM::GAUSSIAN::generate_gaussian_random_field_fourier(delta_fourier,
                                                                              rng,
                                                                              Pofk_of_kBox_over_volume,
                                                                              fix_amplitude);
            } else {
                FML::RANDOM::NONGAUSSIAN::generate_nonlocal_gaussian_random_field_fourier_cosmology(
                    delta_fourier,
                    rng,
                    Pofk_of_kBox_over_Pofk_primordal,
                    Pofk_of_kBox_over_volume_primordial,
                    fix_amplitude,
                    fNL,
                    type_of_random_field);
            }

            // Generate IC from a given fourier grid
            std::vector<FFTWGrid<N>> phi_nLPT_potentials;
            NBodyInitialConditions<N, T>(part,
                                         Npart_1D,
                                         buffer_factor,
                                         delta_fourier,
                                         phi_nLPT_potentials,
                                         LPT_order,
                                         box,
                                         zini,
                                         velocity_norms);
        }

        //=====================================================================
        /// @brief Generate particles from a given initial density field using Lagrangian perturbation theory.
        /// We generate particles in [0,1) and velocities are given by \f$ v_{\rm code} = \frac{a^2 \frac{dx}{dt}}{H_0
        /// B} \f$
        ///
        /// @tparam N The dimension we are working in.
        /// @tparam T The particle class. Must have methods get_pos, get_vel, get_D_1LPT and get_D_2LPT. But only
        /// get_pos data is required to exist. Return a nullptr if the data does not exist in the particle.
        ///
        /// @param[out] part Particle container for particles we are to create.
        /// @param[in] Npart_1D Number of particles per dimension (i.e. total is \f$ {\rm Npart}_{\rm 1D}^N \f$)
        /// @param[in] buffer_factor How many more particles to allocate?
        /// @param[in] delta_fourier The initial density field \f$ \delta(k,z_{\rm ini})\f$ in fourier space
        /// @param[in] phi_nLPT_potentials Return the LPT potentials: 2LPT, 3LPTa, 3LPTb, ... If the vector has zero
        /// size then nothing will be returned.
        /// @param[in] LPT_order The LPT order (1 or 2)
        /// @param[in] box The boxsize (only for printing maximum displacement)
        /// @param[in] zini The initial redshift
        /// @param[in] velocity_norms A vector of the factors we need to multiply the nLPT displacement fields by to get
        /// velocities. E.g. \f$ 100 {\rm Box_in_Mpch} f_i(z_{\rm ini}) H(z_{\rm ini})/H_0 \cdot a_{\rm ini} \f$ to
        /// get peculiar velocities in km/s and \f$ f_i(z_{\rm ini}) H(z_{\rm ini})/H_0 \cdot a_{\rm ini}^2 \f$ to get
        /// the velocities we use as the fiducial choice in N-body.
        /// @param[in] velocity_norm_1LPT_of_kBox Optional. If set the 1LPT velocity is computed with this
        /// scale-dependent factor (a function of \f$ kB \f$) instead of velocity_norms[0], i.e.
        /// \f$ v_{\rm 1LPT}(k) = {\rm norm}(k) \Psi_{\rm 1LPT}(k) \f$ (e.g. for a scale-dependent growth rate)
        /// @param[in] delta_fourier_2LPT_source Optional. If set the 2LPT potential is computed from this density
        /// field instead of delta_fourier (e.g. the total matter density when making the IC for one of several
        /// species). Only for LPT_order <= 2
        /// @param[in] delta_fourier_1LPT_stored Optional. If set the 1LPT displacement field stored in the particles
        /// (for COLA) is that of this density field instead of the one the particles are displaced with (e.g. the
        /// total matter density when several species share the same COLA frame)
        /// @param[in] mass_contrast_fourier Optional. If set the particles get the masses m = 1 + eps(q) where eps is
        /// this field (in fourier space) at their Lagrangian (lattice) position. The particle class must have a
        /// set_mass method
        /// @param[in] velocity_norm_2LPT_of_kBox Optional. As velocity_norm_1LPT_of_kBox for the 2LPT velocity
        /// (instead of velocity_norms[1]): \f$ v_{\rm 2LPT}(k) = {\rm norm}(k) \Psi_{\rm 2LPT}(k) \f$ with \f$ k \f$
        /// the wavenumber of the 2LPT field
        /// @param[in] lpt_options Optional. Dealiasing of the nonlinear LPT sources and factors that give the 2LPT and
        /// 3LPT fields the growth factors of the model (see LPTInitialConditionsOptions)
        ///
        //=====================================================================
        template <int N, class T, template <int> class Grid>
        void NBodyInitialConditions(MPIParticles<T> & part,
                                    int Npart_1D,
                                    double buffer_factor,

                                    const Grid<N> & delta_fourier,
                                    std::vector<Grid<N>> & phi_nLPT_potentials,
                                    int LPT_order,

                                    double box,
                                    double zini,
                                    std::vector<double> velocity_norms,
                                    std::function<double(double)> velocity_norm_1LPT_of_kBox,
                                    const FML::GRID::non_deduced_t<Grid<N>> * delta_fourier_2LPT_source,
                                    const FML::GRID::non_deduced_t<Grid<N>> * delta_fourier_1LPT_stored,
                                    const FML::GRID::non_deduced_t<Grid<N>> * mass_contrast_fourier,
                                    std::function<double(double)> velocity_norm_2LPT_of_kBox,
                                    const LPTInitialConditionsOptions & lpt_options) {

            T tmp{};
            if (FML::ThisTask == 0) {
                std::cout << "\n";
                std::cout << "#=====================================================\n";
                std::cout << "#\n";
                std::cout << "#                .___  _________   \n";
                std::cout << "#                |   | \\_   ___ \\  \n";
                std::cout << "#                |   | /    \\  \\/  \n";
                std::cout << "#                |   | \\     \\____ \n";
                std::cout << "#                |___|  \\______  / \n";
                std::cout << "#                              \\/  \n";
                std::cout << "#\n";
                std::cout << "# Generating initial conditions for N-body\n";
                std::cout << "# Order in LPT = " << LPT_order << "\n";
                std::cout << "# The boxsize is " << box << " comoving Mpc/h\n";
                std::cout << "# The initial redshift zini = " << zini << "\n";
                if (FML::PARTICLE::has_get_pos<T>())
                    std::cout << "# Particle has [Position] x_code = x / Box ("
                              << sizeof(FML::PARTICLE::GetPos(tmp)[0]) * N << " bytes)\n";
                if (FML::PARTICLE::has_get_vel<T>())
                    std::cout << "# Particle has [Velocity] v_code = a^2 dxdt / (H0 Box) ("
                              << sizeof(FML::PARTICLE::GetVel(tmp)[0]) * N << " bytes)\n";
                if (FML::PARTICLE::has_set_mass<T>())
                    std::cout << "# Particle has [Mass] (" << sizeof(FML::PARTICLE::GetMass(tmp)) << " bytes)\n";
                if (FML::PARTICLE::has_set_id<T>())
                    std::cout << "# Particle has [ID] (" << sizeof(FML::PARTICLE::GetID(tmp)) << " bytes)\n";
                if (FML::PARTICLE::has_get_D_1LPT<T>())
                    std::cout << "# Particle has [1LPT Displacement field] ("
                              << sizeof(FML::PARTICLE::GetD_1LPT(tmp)[0]) * N << " bytes)\n";
                if (FML::PARTICLE::has_get_D_2LPT<T>())
                    std::cout << "# Particle has [2LPT Displacement field] ("
                              << sizeof(FML::PARTICLE::GetD_2LPT(tmp)[0]) * N << " bytes)\n";
                if (FML::PARTICLE::has_get_D_3LPTa<T>())
                    std::cout << "# Particle has [3LPTa Displacement field] ("
                              << sizeof(FML::PARTICLE::GetD_3LPTa(tmp)[0]) * N << " bytes)\n";
                if (FML::PARTICLE::has_get_D_3LPTb<T>())
                    std::cout << "# Particle has [3LPTb Displacement field] ("
                              << sizeof(FML::PARTICLE::GetD_3LPTb(tmp)[0]) * N << " bytes)\n";
                if (FML::PARTICLE::has_get_q<T>())
                    std::cout << "# Particle has [Lagrangian position] ("
                              << sizeof(FML::PARTICLE::GetLagrangianPos(tmp)[0]) * N << " bytes)\n";
                std::cout << "# Total size of particle is " << FML::PARTICLE::GetSize(tmp) << " bytes\n";
                std::cout << "# We will make " << Npart_1D << "^" << N << " particles\n";
                std::cout << "# Plus a buffer with room for " << (buffer_factor - 1.0) * 100.0 << "% more particles\n";
                std::cout << "# We will allocate ~"
                          << buffer_factor * double(FML::PARTICLE::GetSize(tmp)) * double(FML::power(Npart_1D, N)) /
                                 1e6 / double(FML::NTasks)
                          << " MB per task for the particles\n";
                std::cout << "#\n";
                std::cout << "#=====================================================\n";
                std::cout << "\n";
            }

            // Sanity checks
            const auto Nmesh = delta_fourier.get_nmesh();
            assert_mpi(Nmesh > 0, "[NBodyInitialConditions] delta_fourier has to be already allocated");
            assert_mpi(delta_fourier_2LPT_source == nullptr or LPT_order <= 2,
                       "[NBodyInitialConditions] A separate 2LPT source is only implemented for LPT_order <= 2");
            assert_mpi(LPT_order == 1 or LPT_order == 2 or LPT_order == 3,
                       "[NBodyInitialConditions] Only 1LPT, 2LPT and 3LPT implemented so valid choices here are "
                       "LPT_order = 1, 2 or 3");
            // One velocity factor per displacement field: 1LPT, 2LPT, 3LPTa, 3LPTb
            const size_t n_velocity_norms_needed = LPT_order == 3 ? 4 : size_t(LPT_order);
            assert_mpi(velocity_norms.size() >= n_velocity_norms_needed,
                       "[NBodyInitialConditions] velocity_norms must have (at least) one factor per displacement "
                       "field: 1 for LPT_order = 1, 2 for LPT_order = 2 and 4 (1LPT, 2LPT, 3LPTa, 3LPTb) for "
                       "LPT_order = 3");
            const std::string interpolation_method = "CIC"; // We use n-linear interpolation below
            const auto nextra_cic = FML::INTERPOLATION::get_extra_slices(interpolation_method);
            assert_mpi(delta_fourier.get_n_extra_slices_left() >= nextra_cic.first and
                           delta_fourier.get_n_extra_slices_right() >= nextra_cic.second,
                       "[NBodyInitialConditions] We use CIC interpolation in this routine so the grid needs to have "
                       "at least one extra slice on the right");

            // Sanity check on particle
            assert_mpi(FML::PARTICLE::GetNDIM(T()) == N,
                       "[NBodyInitialConditions] NDIM of particles and of grid does not match");
            assert_mpi(FML::PARTICLE::has_get_pos<T>(),
                       "[NBodyInitialConditions] Particle class must have a get_pos method");

            // The scalefactor and log(a) at the initial time
            const double aini = 1.0 / (1.0 + zini);

            Grid<N> phi_1LPT;
            Grid<N> phi_2LPT;
            Grid<N> phi_3LPTa;
            Grid<N> phi_3LPTb;
            if (LPT_order == 1) {
                // Generate the 1LPT potential phi_1LPT = delta(k)/k^2
                FML::COSMOLOGY::LPT::compute_1LPT_potential_fourier(delta_fourier, phi_1LPT);
            } else if (LPT_order == 2) {
                // Generate the 1LPT potential phi_1LPT = delta(k)/k^2
                FML::COSMOLOGY::LPT::compute_1LPT_potential_fourier(delta_fourier, phi_1LPT);
                // Generate the 2LPT potential phi_2LPT = -1/2k^2 F[phi_ii phi_jj - phi_ij^2]
                FML::COSMOLOGY::LPT::compute_2LPT_potential_fourier(
                    delta_fourier_2LPT_source ? *delta_fourier_2LPT_source : delta_fourier,
                    phi_2LPT,
                    lpt_options.dealiasing);
            } else if (LPT_order == 3) {
                // Generate the 3LPT potentials phi_3LPTa, phi_3LPTb plus 3LPT curl term
                // We ignore the curl term in this implementation for simplicity
                const bool ignore_3LPT_curl_term = true;
                std::array<Grid<N>, N> phi_3LPT_Avec_fourier;
                FML::COSMOLOGY::LPT::compute_3LPT_potential_fourier<N>(delta_fourier,
                                                                       phi_1LPT,
                                                                       phi_2LPT,
                                                                       phi_3LPTa,
                                                                       phi_3LPTb,
                                                                       phi_3LPT_Avec_fourier,
                                                                       ignore_3LPT_curl_term,
                                                                       lpt_options.dealiasing);
            }

            // The growth factors of the model at zini instead of the Einstein-de Sitter ones (lpt_options)
            auto scale_potential = [&](Grid<N> & phi, const std::function<double(double)> & norm_of_kBox) {
                if (not norm_of_kBox or phi.get_nmesh() == 0)
                    return;
#ifdef USE_OMP
#pragma omp parallel for
#endif
                for (FML::IndexIntType irow = 0; irow < phi.get_local_nrows_fourier(); irow++) {
                    [[maybe_unused]] double kmag;
                    [[maybe_unused]] std::array<double, N> kvec;
                    for (auto && fourier_index : phi.get_fourier_range_of_rows(irow, irow + 1)) {
                        phi.get_fourier_wavevector_and_norm_by_index(fourier_index, kvec, kmag);
                        if (kmag == 0.0)
                            continue;
                        phi.set_fourier_from_index(fourier_index,
                                                   phi.get_fourier_from_index(fourier_index) *
                                                       FML::GRID::FloatType(norm_of_kBox(kmag)));
                    }
                }
            };
            if (LPT_order >= 2)
                scale_potential(phi_2LPT, lpt_options.potential_norm_2LPT_of_kBox);
            if (LPT_order >= 3) {
                scale_potential(phi_3LPTa, lpt_options.potential_norm_3LPTa_of_kBox);
                scale_potential(phi_3LPTb, lpt_options.potential_norm_3LPTb_of_kBox);
            }

            //================================================================
            // Function to compute the displacement from a LPT potential
            // Frees the memory of phi_nLPT after its used
            //================================================================
            auto comp_displacement = [&]([[maybe_unused]] int nLPT,
                                         Grid<N> & phi_nLPT,
                                         std::array<std::vector<FML::GRID::FloatType>, N> & displacements_nLPT) {
                // Generate Psi from phi
                std::array<Grid<N>, N> Psi_nLPT_vector;
                FML::COSMOLOGY::LPT::from_LPT_potential_to_displacement_vector<N>(phi_nLPT, Psi_nLPT_vector);
                for (int idim = 0; idim < N; idim++) {
                    Psi_nLPT_vector[idim].communicate_boundaries();
                }
                phi_nLPT.free();

                // Interpolate it to particle Lagrangian positions
                FML::INTERPOLATION::interpolate_grid_vector_to_particle_positions<N, T>(Psi_nLPT_vector,
                                                                                        part.get_particles_ptr(),
                                                                                        part.get_npart(),
                                                                                        displacements_nLPT,
                                                                                        interpolation_method);
            };

            // The 1LPT displacement field we store in the particles (if it is not the one we displace with)
            std::array<std::vector<FML::GRID::FloatType>, N> stored_1LPT;

            auto add_displacement = [&]([[maybe_unused]] int nLPT,
                                        char type,
                                        std::array<std::vector<FML::GRID::FloatType>, N> & displacements_nLPT,
                                        double vfac_nLPT,
                                        const std::array<std::vector<FML::GRID::FloatType>, N> * velocities_nLPT =
                                            nullptr) -> void {
                // Generate Psi from phi
                // Add displacement to particle position
                double max_disp_nLPT = 0.0;
                double max_vel_nLPT = 0.0;
                auto * part_ptr = part.get_particles_ptr();
#ifdef USE_OMP
#pragma omp parallel for reduction(max : max_disp_nLPT, max_vel_nLPT)
#endif
                for (size_t ind = 0; ind < part.get_npart(); ind++) {

                    // Fetch displacement
                    std::array<double, N> disp;
                    for (int idim = 0; idim < N; idim++) {
                        disp[idim] = displacements_nLPT[idim][ind];
                    }

                    // Add to position (particle must have position)
                    auto * pos = FML::PARTICLE::GetPos(part_ptr[ind]);
                    if (ind == 0 and FML::ThisTask == 0)
                        std::cout << "Adding " << std::to_string(nLPT) << "LPT position to particle\n";
                    for (int idim = 0; idim < N; idim++) {
                        const double dpos_nLPT = disp[idim];
                        pos[idim] += dpos_nLPT;

                        // Periodic BC
                        pos[idim] = FML::PARTICLE::wrap_coordinate_periodic(pos[idim]);

                        // Compute maximum displacement
                        if (std::fabs(dpos_nLPT) > max_disp_nLPT)
                            max_disp_nLPT = std::fabs(dpos_nLPT);
                    }

                    // Add to velocity (if it exists)
                    if constexpr (FML::PARTICLE::has_get_vel<T>()) {
                        if (ind == 0 and FML::ThisTask == 0)
                            std::cout << "Adding " << std::to_string(nLPT) << "LPT velocity to particle\n";
                        auto * vel = FML::PARTICLE::GetVel(part_ptr[ind]);
                        for (int idim = 0; idim < N; idim++) {
                            const double dvel =
                                velocities_nLPT ? double((*velocities_nLPT)[idim][ind]) : vfac_nLPT * disp[idim];
                            vel[idim] += dvel;

                            if (std::fabs(dvel) > max_vel_nLPT)
                                max_vel_nLPT = std::fabs(dvel);
                        }
                    }

                    // Store displacement fields at particle (if it exists)
                    // This is needed if we want to do COLA
                    if (nLPT == 1) {
                        if constexpr (FML::PARTICLE::has_get_D_1LPT<T>()) {
                            if (ind == 0 and FML::ThisTask == 0)
                                std::cout << "Storing 1LPT displacement field in particle\n";
                            auto * D = FML::PARTICLE::GetD_1LPT(part_ptr[ind]);
                            for (int idim = 0; idim < N; idim++) {
                                D[idim] = delta_fourier_1LPT_stored ? stored_1LPT[idim][ind] : disp[idim];
                            }
                        }
                    }

                    if (nLPT == 2) {
                        if constexpr (FML::PARTICLE::has_get_D_2LPT<T>()) {
                            if (ind == 0 and FML::ThisTask == 0)
                                std::cout << "Storing 2LPT displacement field in particle\n";
                            auto * D2 = FML::PARTICLE::GetD_2LPT(part_ptr[ind]);
                            for (int idim = 0; idim < N; idim++) {
                                D2[idim] = disp[idim];
                            }
                        }
                    }

                    if (nLPT == 3 and type == 'a') {
                        if constexpr (FML::PARTICLE::has_get_D_3LPTa<T>()) {
                            if (ind == 0 and FML::ThisTask == 0)
                                std::cout << "Storing 3LPTa displacement field in particle\n";
                            auto * D3a = FML::PARTICLE::GetD_3LPTa(part_ptr[ind]);
                            for (int idim = 0; idim < N; idim++) {
                                D3a[idim] = disp[idim];
                            }
                        }
                    }

                    if (nLPT == 3 and type == 'b') {
                        if constexpr (FML::PARTICLE::has_get_D_3LPTb<T>()) {
                            if (ind == 0 and FML::ThisTask == 0)
                                std::cout << "Storing 3LPTb displacement field in particle\n";
                            auto * D3b = FML::PARTICLE::GetD_3LPTb(part_ptr[ind]);
                            for (int idim = 0; idim < N; idim++) {
                                D3b[idim] = disp[idim];
                            }
                        }
                    }
                }

                // Output the maximum displacement and velocity
                FML::MaxOverTasks(&max_disp_nLPT);
                FML::MaxOverTasks(&max_vel_nLPT);
                if (FML::ThisTask == 0)
                    std::cout << "Maximum " << std::to_string(nLPT) << "LPT displacements: " << max_disp_nLPT * box
                              << " Mpc/h\n";
                if (FML::ThisTask == 0)
                    std::cout << "Maximum " << std::to_string(nLPT)
                              << "LPT velocity: " << max_vel_nLPT * 100.0 * box / aini << " km/s peculiar\n";
            };

            // Create particles
            part.create_particle_grid(Npart_1D, buffer_factor);
            part.info();

            // Set unique IDs if we have that available in the particles
            if constexpr (FML::PARTICLE::has_set_id<T>()) {
                if (FML::ThisTask == 0)
                    std::cout << "Storing unique ID in particle\n";
                // The ID is the index of the lattice point (x slowest, the last coordinate fastest), so it does not
                // depend on the domain decomposition (for slabs it is the count of the particles in task order)
                for (auto & p : part) {
                    const auto * pos = FML::PARTICLE::GetPos(p);
                    long long int id = 0;
                    for (int idim = 0; idim < N; idim++) {
                        long long int c = std::llround(double(pos[idim]) * Npart_1D);
                        if (c >= Npart_1D)
                            c -= Npart_1D;
                        id = id * Npart_1D + c;
                    }
                    FML::PARTICLE::SetID(p, id);
                }
            }

            // Set mass if we have that available in the particles
            if constexpr (FML::PARTICLE::has_set_mass<T>()) {
                if (FML::ThisTask == 0)
                    std::cout << "Storing Mass (1.0) in particle\n";
                for (auto & p : part) {
                    FML::PARTICLE::SetMass(p, 1.0);
                }
            }

            // Set Lagrangian position of the particle if we have that available
            if constexpr (FML::PARTICLE::has_get_q<T>()) {
                if (FML::ThisTask == 0)
                    std::cout << "Storing Lagrangian position q in particle\n";
                for (auto & p : part) {
                    auto pos = FML::PARTICLE::GetPos(p);
                    auto q = FML::PARTICLE::GetLagrangianPos(p);
                    for (int idim = 0; idim < N; idim++)
                        q[idim] = pos[idim];
                }
            }

            // Masses m = 1 + eps(q) from the mass contrast field at the lattice (before the particles are displaced)
            if (mass_contrast_fourier) {
                if constexpr (FML::PARTICLE::has_set_mass<T>()) {
                    Grid<N> eps = *mass_contrast_fourier;
                    eps.fftw_c2r();
                    eps.communicate_boundaries();
                    std::vector<FML::GRID::FloatType> eps_at_part;
                    FML::INTERPOLATION::interpolate_grid_to_particle_positions<N, T>(eps,
                                                                                     part.get_particles_ptr(),
                                                                                     part.get_npart(),
                                                                                     eps_at_part,
                                                                                     interpolation_method);
                    double eps_min = 1e100, eps_max = -1e100, eps_mean = 0.0;
                    size_t ind = 0;
                    for (auto & p : part) {
                        const double e = eps_at_part[ind++];
                        FML::PARTICLE::SetMass(p, 1.0 + e);
                        eps_min = std::min(eps_min, e);
                        eps_max = std::max(eps_max, e);
                        eps_mean += e;
                    }
                    FML::MinOverTasks(&eps_min);
                    FML::MaxOverTasks(&eps_max);
                    FML::SumOverTasks(&eps_mean);
                    eps_mean /= double(part.get_npart_total());
                    if (FML::ThisTask == 0)
                        std::cout << "Storing Mass 1 + eps(q) in particle: eps in [" << eps_min << ", " << eps_max
                                  << "], mean " << eps_mean << "\n";
                } else {
                    assert_mpi(false, "[NBodyInitialConditions] mass_contrast_fourier needs particles with set_mass");
                }
            }

            // The velocity norm(k) Psi_nLPT(k) for a scale-dependent velocity norm (e.g. a scale-dependent growth rate)
            auto comp_scaledependent_velocity = [&](int nLPT,
                                                    const Grid<N> & phi_nLPT,
                                                    const std::function<double(double)> & norm_of_kBox,
                                                    std::array<std::vector<FML::GRID::FloatType>, N> & velocities) {
                Grid<N> phi_vel = phi_nLPT;
#ifdef USE_OMP
#pragma omp parallel for
#endif
                for (FML::IndexIntType irow = 0; irow < phi_vel.get_local_nrows_fourier(); irow++) {
                    [[maybe_unused]] double kmag;
                    [[maybe_unused]] std::array<double, N> kvec;
                    for (auto && fourier_index : phi_vel.get_fourier_range_of_rows(irow, irow + 1)) {
                        phi_vel.get_fourier_wavevector_and_norm_by_index(fourier_index, kvec, kmag);
                        const double norm = kmag > 0.0 ? norm_of_kBox(kmag) : 0.0;
                        phi_vel.set_fourier_from_index(fourier_index,
                                                       phi_vel.get_fourier_from_index(fourier_index) *
                                                           FML::GRID::FloatType(norm));
                    }
                }
                comp_displacement(nLPT, phi_vel, velocities);
            };

            // Compute and add displacements
            // NB: we must do this in one go as add_displacement changes the position of the particles
            std::array<std::vector<FML::GRID::FloatType>, N> displacements_1LPT;
            std::array<std::vector<FML::GRID::FloatType>, N> velocities_1LPT;
            if (LPT_order >= 1) {
                const int nLPT = 1;
                // Scale-dependent 1LPT velocity: the displacement of phi_1LPT(k) * norm(k)
                if (velocity_norm_1LPT_of_kBox)
                    comp_scaledependent_velocity(nLPT, phi_1LPT, velocity_norm_1LPT_of_kBox, velocities_1LPT);
                comp_displacement(nLPT, phi_1LPT, displacements_1LPT);
                if (delta_fourier_1LPT_stored and FML::PARTICLE::has_get_D_1LPT<T>()) {
                    Grid<N> phi_stored;
                    FML::COSMOLOGY::LPT::compute_1LPT_potential_fourier(*delta_fourier_1LPT_stored, phi_stored);
                    comp_displacement(nLPT, phi_stored, stored_1LPT);
                }
            }

            std::array<std::vector<FML::GRID::FloatType>, N> displacements_2LPT;
            std::array<std::vector<FML::GRID::FloatType>, N> velocities_2LPT;
            if (LPT_order >= 2) {
                const int nLPT = 2;
                // Store potential if asked for
                if (phi_nLPT_potentials.size() > 0)
                    phi_nLPT_potentials[0] = phi_2LPT;
                // Scale-dependent 2LPT velocity: the displacement of phi_2LPT(k) * norm(k)
                if (velocity_norm_2LPT_of_kBox)
                    comp_scaledependent_velocity(nLPT, phi_2LPT, velocity_norm_2LPT_of_kBox, velocities_2LPT);
                comp_displacement(nLPT, phi_2LPT, displacements_2LPT);
            }

            std::array<std::vector<FML::GRID::FloatType>, N> displacements_3LPTa;
            if (LPT_order >= 3) {
                const int nLPT = 3;
                // Store potential if asked for
                if (phi_nLPT_potentials.size() > 1)
                    phi_nLPT_potentials[1] = phi_3LPTa;
                comp_displacement(nLPT, phi_3LPTa, displacements_3LPTa);
            }

            std::array<std::vector<FML::GRID::FloatType>, N> displacements_3LPTb;
            if (LPT_order >= 3) {
                const int nLPT = 3;
                // Store potential if asked for
                if (phi_nLPT_potentials.size() > 2)
                    phi_nLPT_potentials[2] = phi_3LPTb;
                comp_displacement(nLPT, phi_3LPTb, displacements_3LPTb);
            }

            if (LPT_order >= 1) {
                const int nLPT = 1;
                add_displacement(nLPT,
                                 0,
                                 displacements_1LPT,
                                 velocity_norms[0],
                                 velocity_norm_1LPT_of_kBox ? &velocities_1LPT : nullptr);
                for (auto & d : displacements_1LPT) {
                    d.clear();
                    d.shrink_to_fit();
                }
                for (auto & d : velocities_1LPT) {
                    d.clear();
                    d.shrink_to_fit();
                }
            }

            if (LPT_order >= 2) {
                const int nLPT = 2;
                add_displacement(nLPT,
                                 0,
                                 displacements_2LPT,
                                 velocity_norms[1],
                                 velocity_norm_2LPT_of_kBox ? &velocities_2LPT : nullptr);
                for (auto & d : displacements_2LPT) {
                    d.clear();
                    d.shrink_to_fit();
                }
                for (auto & d : velocities_2LPT) {
                    d.clear();
                    d.shrink_to_fit();
                }
            }

            if (LPT_order >= 3) {
                const int nLPT = 3;
                add_displacement(nLPT, 'a', displacements_3LPTa, velocity_norms[2]);
                for (auto & d : displacements_3LPTa) {
                    d.clear();
                    d.shrink_to_fit();
                }
            }

            if (LPT_order >= 3) {
                const int nLPT = 3;
                add_displacement(nLPT, 'b', displacements_3LPTb, velocity_norms[3]);
                for (auto & d : displacements_3LPTb) {
                    d.clear();
                    d.shrink_to_fit();
                }
            }

            // Communicate particles (they might have left the current task)
            part.communicate_particles();
        }

        //===================================================================================
        /// @brief This method computes the fifth-force potential for modified gravity models using the linear
        /// approximation This computes \f$ \delta_{\rm MG}(k) \f$ where the total force in fourier space is
        /// \f$ F(k) \propto \frac{\vec{k}}{k^2}[\delta(k) + \delta_{\rm MG}(k)] \f$ by solving
        /// \f$ \nabla^2 \phi = m^2 \phi + F^{-1}[g(k) \delta(k)] \f$ where \f$ \delta_{\rm MG}(k) = -k^2\phi(k) \f$.
        /// For example in \f$ f(R) \f$ gravity we have \f$ g(k) = \frac{1}{3}\frac{k^2}{k^2 + m^2}\f$ and in DGP
        /// we have \f$ g(k) = \frac{1}{3\beta} \f$ (independent of scale).
        ///
        /// @tparam N The dimension we work in.
        ///
        /// @param[in] density_fourier The density contrast in fourier space.
        /// @param[out] density_mg_fourier The force potential.
        /// @param[in] coupling_factor_of_kBox The coupling factor \f$ g(k) \f$
        ///
        //===================================================================================
        template <int N, template <int> class Grid = FFTWGrid>
        void compute_delta_fifth_force(const Grid<N> & density_fourier,
                                       Grid<N> & density_mg_fourier,
                                       std::function<double(double)> coupling_factor_of_kBox) {

            auto coupling_factor_of_kBox_spline =
                density_fourier.make_fourier_spline(coupling_factor_of_kBox, "MG coupling(k)");
            density_mg_fourier = density_fourier;
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < density_mg_fourier.get_local_nrows_fourier(); irow++) {
                [[maybe_unused]] double kmag;
                [[maybe_unused]] std::array<double, N> kvec;
                for (auto && fourier_index : density_mg_fourier.get_fourier_range_of_rows(irow, irow + 1)) {
                    // Get wavevector and magnitude
                    density_mg_fourier.get_fourier_wavevector_and_norm_by_index(fourier_index, kvec, kmag);

                    // Compute coupling
                    auto coupling = coupling_factor_of_kBox_spline(kmag);

                    // Multiply by coupling
                    auto value = density_mg_fourier.get_fourier_from_index(fourier_index);
                    density_mg_fourier.set_fourier_from_index(fourier_index, value * FML::GRID::FloatType(coupling));
                }
            }
        }

        //===================================================================================
        /// @brief This method computes the fifth-force potential for modified gravity models which has a screening
        /// mechanism using the approximate method of Winther & Ferreira 2015. This computes \f$ \delta_{\rm MG}(k) \f$
        /// where the total force in fourier is given by \f$ F(k) \propto \frac{\vec{k}}{k^2}[\delta(k) + \delta_{\rm
        /// MG}(k)] \f$ by solving \f$ \nabla^2 \phi = m^2 \phi + f(\Phi)F^{-1}[g(k) \delta(k)] \f$ where \f$
        /// \delta_{\rm MG}(k) = -k^2\phi(k) \f$ For example in \f$ f(R) \f$ gravity we have \f$ g(k) =
        /// \frac{1}{3}\frac{k^2}{k^2 + m^2} \f$ and the screening function is \f$ f(\Phi) = \min(1,
        /// \left|\frac{3f_R}{2\Phi}\right|) \f$ If you don't want screening then simply pass the function \f$ f \equiv
        /// 1
        /// \f$ and the equation reduces to the one in the linear regime
        ///
        /// @tparam N The dimension we work in.
        ///
        /// @param[in] density_fourier The density contrast in fourier space.
        /// @param[out] density_mg_fourier The force potential.
        /// @param[in] coupling_factor_of_kBox The coupling factor \f$g(k)\f$
        /// @param[in] screening_factor_of_newtonian_potential The screening factor \f$ f(\Phi_N) \f$ Should be in
        /// \f$ [0,1] \f$ and go to 1 for \f$ \Phi_N \to 0 \f$ and 0 for very large \f$ \Phi_N \f$
        /// @param[in] poisson_norm The factor \f$ C \f$ in \f$ \nabla^2\Phi = C\delta \f$ to get the potential in the
        /// metric (not the code-potential) so \f$ C = \frac{3}{2}\Omega_M a \frac{(H_0B)^2}{a^2} \f$
        ///
        //===================================================================================
        template <int N, template <int> class Grid = FFTWGrid>
        void compute_delta_fifth_force_potential_screening(
            const Grid<N> & density_fourier,
            Grid<N> & density_mg_fourier,
            std::function<double(double)> coupling_factor_of_kBox,
            std::function<double(double)> screening_factor_of_newtonian_potential,
            double poisson_norm) {

            const bool has_dc_mode = FML::GRID::has_dc_mode(density_fourier);

            // Make copy of density grid
            density_mg_fourier = density_fourier;

            // Transform to Newtonian potential
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < density_mg_fourier.get_local_nrows_fourier(); irow++) {
                [[maybe_unused]] double kmag2;
                [[maybe_unused]] std::array<double, N> kvec;
                for (auto && fourier_index : density_mg_fourier.get_fourier_range_of_rows(irow, irow + 1)) {

                    auto value = density_mg_fourier.get_fourier_from_index(fourier_index);
                    density_mg_fourier.get_fourier_wavevector_and_norm2_by_index(fourier_index, kvec, kmag2);
                    value *= -poisson_norm / kmag2;

                    density_mg_fourier.set_fourier_from_index(fourier_index, value);
                }
            }

            // Set DC mode
            if (has_dc_mode)
                density_mg_fourier.set_fourier_from_index(0, 0.0);

            // Take another copy of the density field as we need it in real space
            auto delta_real = density_fourier;

            // Transform to real space: Phi(x) and delta(x)
            density_mg_fourier.fftw_c2r();
            delta_real.fftw_c2r();

            // Apply screening function
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < density_mg_fourier.get_local_nrows(); irow++) {
                for (auto && real_index : density_mg_fourier.get_real_range_of_rows(irow, irow + 1)) {
                    auto phi_newton = density_mg_fourier.get_real_from_index(real_index);
                    auto delta = delta_real.get_real_from_index(real_index);
                    auto screening_factor = screening_factor_of_newtonian_potential(phi_newton);
                    density_mg_fourier.set_real_from_index(real_index, delta * screening_factor);
                }
            }

            // Back to fourier space: delta(k)
            density_mg_fourier.fftw_r2c();

            // Apply coupling
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < density_mg_fourier.get_local_nrows_fourier(); irow++) {
                [[maybe_unused]] double kmag;
                [[maybe_unused]] std::array<double, N> kvec;
                for (auto && fourier_index : density_mg_fourier.get_fourier_range_of_rows(irow, irow + 1)) {
                    auto value = density_mg_fourier.get_fourier_from_index(fourier_index);

                    // Get wavevector and magnitude
                    density_mg_fourier.get_fourier_wavevector_and_norm_by_index(fourier_index, kvec, kmag);

                    // Compute coupling
                    auto coupling = coupling_factor_of_kBox(kmag);

                    // Multiply by coupling
                    density_mg_fourier.set_fourier_from_index(fourier_index, value * FML::GRID::FloatType(coupling));
                }
            }
        }

        //===================================================================================
        /// @brief This method computes the fifth-force potential for modified gravity models which has a screening
        /// mechanism using the approximate method of Winther & Ferreira 2015. This computes \f$ \delta_{\rm MG}(k) \f$
        /// where the total force in fourier space is \f$ F(k) \propto \frac{\vec{k}}{k^2}[\delta(k) + \delta_{\rm
        /// MG}(k)] \f$ by solving \f$ \nabla^2 \phi = m^2 \phi + f(\rho)F^{-1}[g(k) \delta(k)] \f$ where \f$
        /// \delta_{\rm MG}(k) = -k^2\phi(k) \f$ and \f$ \rho \f$ is the density in units of the mean density. For
        /// example in DGP gravity we have \f$ g(k) = \frac{1}{3\beta} \f$ (independent of scale) and the screening
        /// function is \f$ f(\rho) = 2\frac{\sqrt{1 + C} - 1}{C} \f$ where \f$ C =
        /// \frac{8\Omega_M(r_cH_0)^2}{9\beta^2}\rho \f$ If you don't want screening then simply pass the function \f$ f
        /// \equiv 1 \f$ and the equation reduces to the one in the linear regime.
        ///
        /// @tparam N The dimension we work in.
        ///
        /// @param[in] density_fourier The density contrast in fourier space.
        /// @param[out] density_mg_fourier The force potential.
        /// @param[in] coupling_factor_of_kBox The coupling factor \f$ g(k) \f$
        /// @param[in] screening_factor_of_density The screening factor \f$ f(\rho) \f$ Should be in \f$ [0,1] \f$ and
        /// go to 1 for \f$ \rho \to 0 \f$ and to 0 for \f$ \rho \to \infty \f$.
        /// @param[in] smoothing_scale The smoothing radius in units of the boxsize.
        /// @param[in] smoothing_method The k-space smoothing filter (gaussian, tophat, sharpk).
        ///
        //===================================================================================
        template <int N, template <int> class Grid = FFTWGrid>
        void compute_delta_fifth_force_density_screening(const Grid<N> & density_fourier,
                                                         Grid<N> & density_mg_fourier,
                                                         std::function<double(double)> coupling_factor_of_kBox,
                                                         std::function<double(double)> screening_factor_of_density,
                                                         double smoothing_scale,
                                                         std::string smoothing_method) {


            // Copy over
            density_mg_fourier = density_fourier;

            // Smooth density field
            if (smoothing_scale > 0.0)
                FML::GRID::smoothing_filter_fourier_space(density_mg_fourier, smoothing_scale, smoothing_method);

            // To real space density field
            density_mg_fourier.fftw_c2r();

            // Apply screening function
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < density_mg_fourier.get_local_nrows(); irow++) {
                for (auto && real_index : density_mg_fourier.get_real_range_of_rows(irow, irow + 1)) {
                    auto delta = density_mg_fourier.get_real_from_index(real_index);
                    auto screening_factor = screening_factor_of_density(1.0 + delta);
                    density_mg_fourier.set_real_from_index(real_index, delta * screening_factor);
                }
            }

            // To fourier spacce
            density_mg_fourier.fftw_r2c();

            // Apply coupling
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < density_mg_fourier.get_local_nrows_fourier(); irow++) {
                [[maybe_unused]] double kmag;
                [[maybe_unused]] std::array<double, N> kvec;
                for (auto && fourier_index : density_mg_fourier.get_fourier_range_of_rows(irow, irow + 1)) {
                    auto value = density_mg_fourier.get_fourier_from_index(fourier_index);

                    // Get wavevector and magnitude
                    density_mg_fourier.get_fourier_wavevector_and_norm_by_index(fourier_index, kvec, kmag);

                    // Compute coupling
                    auto coupling = coupling_factor_of_kBox(kmag);

                    // Multiply by coupling
                    density_mg_fourier.set_fourier_from_index(fourier_index, value * FML::GRID::FloatType(coupling));
                }
            }
        }

        //===================================================================================
        /// @brief Compute the force DPhi from the potential using finite differencing
        /// If options.deconvolve is set we deconvolve the density assignment and the force
        /// interpolation (the window function of force_interpolation_method squared) exactly as in
        /// compute_force_from_density_fourier (we do this on a copy of the potential in Fourier space before taking
        /// the finite differences). The potential must have at least stencil_order/2 extra slices on the left and
        /// on the right (see compute_potential_real_from_density_fourier).
        ///
        /// @param[in]  potential_real The gravitational potential in real-space
        /// @param[out] force_grid_real Grids containing the gradient
        /// @param[in]  force_interpolation_method Used to set the number of extra slices we allocated on the left and
        /// right
        /// @param[in]  stencil_order The order of the (symmetric) stencil. E.g. 2 is for 2-point stencil [phi(i+1) -
        /// phi(i-1)] / 2h,
        ///             4 for 4-point stencil using phi(+/-1), phi(+/-2). We also have 6 implemented.
        ///
        //===================================================================================
        template <int N, template <int> class Grid>
        void compute_force_from_potential_real(Grid<N> & potential_real,
                                               std::array<Grid<N>, N> & force_grid_real,
                                               std::string force_interpolation_method,
                                               int stencil_order,
                                               const ForceOptions & options) {
            options.validate();

            // Validate the input before any (OpenMP) parallel region: throwing inside it calls std::terminate
            assert_mpi(is_valid_finite_difference_stencil_order(stencil_order),
                       "[compute_force_from_potential_real] Unknown stencil_order: only 2, 4 and 6 are implemented");
            assert_mpi(potential_real.get_n_extra_slices_left() >= stencil_order / 2 and
                           potential_real.get_n_extra_slices_right() >= stencil_order / 2,
                       "[compute_force_from_potential_real] The potential needs at least stencil_order/2 extra slices "
                       "on the left and on the right (n_boundary_slices_to_be_allocated in "
                       "compute_potential_real_from_density_fourier)");

            const auto Nmesh = potential_real.get_nmesh();
            const bool has_dc_mode = FML::GRID::has_dc_mode(potential_real);
            const double one_over_h = double(Nmesh);

            // Deconvolve the density assignment + force interpolation (as in compute_force_from_density_fourier)
            Grid<N> potential_deconvolved;
            if (options.deconvolve) {
                const FML::INTERPOLATION::WindowFunctionTable<N> window_table(force_interpolation_method, Nmesh);
                potential_deconvolved = potential_real;
                potential_deconvolved.add_memory_label(
                    "FFTWGrid::compute_force_from_potential_real::potential_deconvolved");
                potential_deconvolved.fftw_r2c();
#ifdef USE_OMP
#pragma omp parallel for
#endif
                for (FML::IndexIntType irow = 0; irow < potential_deconvolved.get_local_nrows_fourier(); irow++) {
                    double kmag2;
                    std::array<double, N> kvec;
                    for (auto && fourier_index : potential_deconvolved.get_fourier_range_of_rows(irow, irow + 1)) {
                        if (has_dc_mode and fourier_index == 0)
                            continue; // DC mode (k=0)
                        potential_deconvolved.get_fourier_wavevector_and_norm2_by_index(fourier_index, kvec, kmag2);
                        const double W = window_table(kvec);
                        auto value = potential_deconvolved.get_fourier_from_index(fourier_index);
                        value /= (options.deconvolve_window_power == 2 ? W * W : (options.deconvolve_window_power == 1 ? W : 1.0));
                        potential_deconvolved.set_fourier_from_index(fourier_index, value);
                    }
                }
                potential_deconvolved.fftw_c2r();
            }
            Grid<N> & potential = options.deconvolve ? potential_deconvolved : potential_real;

            // Make sure boundaries are set
            potential.communicate_boundaries();

            // Allocate grid
            auto nextra = FML::INTERPOLATION::get_extra_slices(force_interpolation_method);
            for (int idim = 0; idim < N; idim++)
                force_grid_real[idim] = make_grid_like(potential_real, Nmesh, nextra.first, nextra.second);

            // Adds iplus to idim of (i,j,k,...) and does periodic wrap
            // Used to compute Phi(i+1,j,k), Phi(i,j,k-2) etc.
            // (periodic along an axis the task has all of, else into the extra cells)
            std::array<bool, N> whole_axis;
            for (int idim = 0; idim < N; idim++)
                whole_axis[idim] = potential.get_local_range(idim)[1] == Nmesh;
            auto add_to_coord = [=](std::array<int, N> & coord, int idim, int iplus) {
                coord[idim] += iplus;
                if (whole_axis[idim]) {
                    if (coord[idim] >= Nmesh)
                        coord[idim] -= Nmesh;
                    if (coord[idim] < 0)
                        coord[idim] += Nmesh;
                }
            };

#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < potential.get_local_nrows(); irow++) {
                for (auto && real_index : potential.get_real_range_of_rows(irow, irow + 1)) {
                    const auto coord = potential.get_coord_from_index(real_index);

                    [[maybe_unused]] std::array<FML::GRID::FloatType, N> dPhidx_pm1{};
                    [[maybe_unused]] std::array<FML::GRID::FloatType, N> dPhidx_pm2{};
                    [[maybe_unused]] std::array<FML::GRID::FloatType, N> dPhidx_pm3{};

                    // Compute (Phi(i+1) - Phi(i-1))/2
                    if (stencil_order >= 2) {
                        for (int idim = 0; idim < N; idim++) {

                            // Add +/- 1 and do periodic wrap
                            auto coord_plus = coord;
                            add_to_coord(coord_plus, idim, +1);
                            auto coord_minus = coord;
                            add_to_coord(coord_minus, idim, -1);

                            // Fetch values and compute derivative
                            auto Phi_i_plus_one = potential.get_real(coord_plus);
                            auto Phi_i_minus_one = potential.get_real(coord_minus);
                            dPhidx_pm1[idim] = (Phi_i_plus_one - Phi_i_minus_one) / 2.0;
                        }
                    }

                    // Compute (Phi(i+2) - Phi(i-2))/4
                    if (stencil_order >= 4) {
                        for (int idim = 0; idim < N; idim++) {

                            // Add +/- 2 and do periodic wrap
                            auto coord_plus = coord;
                            add_to_coord(coord_plus, idim, +2);
                            auto coord_minus = coord;
                            add_to_coord(coord_minus, idim, -2);

                            // Fetch values and compute derivative
                            auto Phi_i_plus_two = potential.get_real(coord_plus);
                            auto Phi_i_minus_two = potential.get_real(coord_minus);
                            dPhidx_pm2[idim] = (Phi_i_plus_two - Phi_i_minus_two) / 4.0;
                        }
                    }

                    // Compute (Phi(i+3) - Phi(i-3))/26
                    if (stencil_order >= 6) {
                        for (int idim = 0; idim < N; idim++) {

                            // Add +/- 3 and do periodic wrap
                            auto coord_plus = coord;
                            add_to_coord(coord_plus, idim, +3);
                            auto coord_minus = coord;
                            add_to_coord(coord_minus, idim, -3);

                            // Fetch values and compute derivative
                            auto Phi_i_plus_three = potential.get_real(coord_plus);
                            auto Phi_i_minus_three = potential.get_real(coord_minus);
                            dPhidx_pm3[idim] = (Phi_i_plus_three - Phi_i_minus_three) / 6.0;
                        }
                    }

                    // Compute and store the derivative
                    if (stencil_order == 2) {
                        for (int idim = 0; idim < N; idim++) {
                            auto DPhi = dPhidx_pm1[idim] * one_over_h;
                            force_grid_real[idim].set_real_from_index(real_index, DPhi);
                        }
                    } else if (stencil_order == 4) {
                        for (int idim = 0; idim < N; idim++) {
                            auto DPhi = (4.0 / 3.0 * dPhidx_pm1[idim] - dPhidx_pm2[idim] / 3.0) * one_over_h;
                            force_grid_real[idim].set_real_from_index(real_index, DPhi);
                        }
                    } else if (stencil_order == 6) {
                        for (int idim = 0; idim < N; idim++) {
                            auto DPhi =
                                (0.1 * dPhidx_pm3[idim] - 0.6 * dPhidx_pm2[idim] + 1.5 * dPhidx_pm1[idim]) * one_over_h;
                            force_grid_real[idim].set_real_from_index(real_index, DPhi);
                        }
                    }
                }
            }
        }

        //===================================================================================
        /// @brief This function returns the equivalent of -1/k^2 for different kernels
        ///
        /// @tparam N The dimension of the grid
        ///
        /// @param[in] kmag2 The norm of the fourier wavevector
        /// @param[in] kvec The fourier wavevector
        /// @param[in] Nmesh The grid size
        /// @param[in] KERNEL The kernel to use for the Greens Function
        ///            (see enum GreensFunctionLaplaceOperatorKernels for options)
        ///
        //===================================================================================
        template <int NDIM>
        double
        greens_function_laplace_operator_fourier(double kmag2, std::array<double, NDIM> & kvec, int Nmesh, int KERNEL) {
            const double dx = 1.0 / double(Nmesh);
            switch (KERNEL) {
                case CONTINUOUS_GREENS_FUNCTION: {
                    return -1.0 / kmag2;
                    break;
                }
                case DISCRETE_GREENS_FUNCTION_FROM_TWO_POINT: {
                    double sum1 = 0.0;
                    for (int idim = 0; idim < NDIM; idim++) {
                        double _sin_over_two = std::sin(kvec[idim] * dx / 2.0);
                        sum1 += _sin_over_two * _sin_over_two;
                    }
                    sum1 *= 4.0 / (dx * dx);
                    if (sum1 == 0.0)
                        return 0.0;
                    return -1.0 / sum1;
                    break;
                }
                case DISCRETE_GREENS_FUNCTION_FROM_FOUR_POINT: {
                    // The standard 4th-order (5-point) stencil for D^2 in each direction,
                    // [-phi(i+2) + 16 phi(i+1) - 30 phi(i) + 16 phi(i-1) - phi(i-2)] / (12 dx^2), i.e. in Fourier space
                    // D^2 = -(15 - 16 cos(k dx) + cos(2 k dx)) / (6 dx^2) = -k^2 (1 + O(k dx)^4): the 4th-order
                    // counterpart of the 3-point stencil of discrete_2pt. It used to be minus the square of the
                    // 4-point gradient, which vanishes at the Nyquist frequency: the potential of the modes near it was
                    // up to ~10^4 times too large and simulations with this kernel blew up (backlog item 59).
                    // The stencil vanishes only for k = 0 (at the Nyquist frequency it is 32 / (6 dx^2) per direction)
                    double sum = 0.0;
                    for (int idim = 0; idim < NDIM; idim++) {
                        const double kdx = kvec[idim] * dx;
                        sum += 15.0 - 16.0 * std::cos(kdx) + std::cos(2.0 * kdx);
                    }
                    // For k = 0 the sum is zero up to rounding; otherwise it is at least ~ 6 (2pi/Nmesh)^2 > 1e-16 for
                    // any Nmesh < 10^8
                    if (sum < 1e-20)
                        return 0.0;
                    return -6.0 * dx * dx / sum;
                    break;
                }
                default: {
                    FML::assert_mpi(false, "Unknown KERNEL in greens_function_laplace_operator_fourier");
                    return 0.0;
                    break;
                }
            }
        }


        //===================================================================================
        /// @brief This function returns the equivalent of D/i = k_vec for different kernels
        ///
        /// All kernels are zero for the Nyquist component \f$ |k_j| = k_{\rm Ny} \f$ of an even mesh (see the
        /// continuous kernel below).
        ///
        /// @tparam N The dimension of the grid
        ///
        /// @param[in] k_j The component of the fourier wavevector
        /// @param[in] Nmesh The grid size
        /// @param[in] KERNEL The kernel to use for the gradient
        ///            (see enum GradientKernels for options)
        ///
        //===================================================================================
        inline double gradient_kernel_fourier(double k_j, int Nmesh, int KERNEL) {
            const double dx = 1.0 / double(Nmesh);
            switch (KERNEL) {
                case CONTINUOUS_GRADIENT: {
                    // On an even mesh the Nyquist mode k_j = k_Ny is its own mirror image k_j = -k_Ny, so i k_j of it
                    // depends on the sign we pick (FFTWGrid uses +k_Ny) and the force of a reflected density field
                    // would not be the reflected force. The gradient of the band-limited field is zero there (as
                    // for the discrete kernels, sin(k_Ny dx) = 0, and the LPT displacements)
                    return FML::COSMOLOGY::LPT::detail::odd_derivative_wavevector<1>({k_j}, Nmesh)[0];
                    break;
                }
                case DISCRETE_TWO_POINT_GRADIENT: {
                    return std::sin(k_j * dx) / dx;
                    break;
                }
                case DISCRETE_FOUR_POINT_GRADIENT: {
                    return (8.0 * std::sin(k_j * dx) - std::sin(2.0 * k_j * dx)) / (6.0 * dx);
                    break;
                }
                default: {
                    FML::assert_mpi(false, "Unknown KERNEL in gradient_kernel_fourier");
                    return 0.0;
                    break;
                }
            }
        }


        //===================================================================================
        /// @brief Compute Phi(x) from the density field in fourier space Phi = F^-1( 1/D^2 * delta * norm )
        /// The kernel used for 1/D^2 is options.laplace_kernel (as in
        /// compute_force_from_density_fourier). The deconvolution of the density assignment and force interpolation
        /// (options.deconvolve) is not done here (we don't know the assignment method), but in
        /// compute_force_from_potential_real.
        ///
        /// @param[in]  density_grid_fourier The density field (already in fourier space)
        /// @param[out] potential_real The gravitational potential in real-space
        /// @param[in]  norm_poisson_equation The prefactor to the Poisson equation D^2 Phi = delta * norm
        /// @param[in]  n_boundary_slices_to_be_allocated For the potential we compute allocate n extra
        ///             slices on the left and right (useful if we later want to compute finite difference gradients to
        ///             get forces)
        ///
        //===================================================================================
        template <int N, template <int> class Grid>
        void compute_potential_real_from_density_fourier(const Grid<N> & density_grid_fourier,
                                                         Grid<N> & potential_real,
                                                         double norm_poisson_equation,
                                                         int n_boundary_slices_to_be_allocated,
                                                         const ForceOptions & options) {
            options.validate();

            const int LAPLACE_KERNEL = options.laplace_kernel;
            const auto Nmesh = density_grid_fourier.get_nmesh();
            const bool has_dc_mode = FML::GRID::has_dc_mode(density_grid_fourier);

            // Allocate grid with n_boundary_slices_to_be_allocated extra
            // cells on the left and right
            potential_real = make_grid_like(
                density_grid_fourier, Nmesh, n_boundary_slices_to_be_allocated, n_boundary_slices_to_be_allocated);

            // Loop over all local fourier grid cells
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (FML::IndexIntType irow = 0; irow < density_grid_fourier.get_local_nrows_fourier(); irow++) {
                double kmag2;
                std::array<double, N> kvec;
                for (auto && fourier_index : density_grid_fourier.get_fourier_range_of_rows(irow, irow + 1)) {
                    if (has_dc_mode and fourier_index == 0) {
                        potential_real.set_fourier_from_index(0, 0.0);
                        continue; // DC mode (k=0)
                    }

                    // Compute potential (1/D^2) * delta(k) * norm (with 1/D^2 = -1/k^2 for the continuous kernel)
                    density_grid_fourier.get_fourier_wavevector_and_norm2_by_index(fourier_index, kvec, kmag2);
                    auto value = density_grid_fourier.get_fourier_from_index(fourier_index);
                    if (LAPLACE_KERNEL == CONTINUOUS_GREENS_FUNCTION) {
                        value *= -1.0 / kmag2;
                    } else {
                        value *= greens_function_laplace_operator_fourier<N>(kmag2, kvec, Nmesh, LAPLACE_KERNEL);
                    }
                    potential_real.set_fourier_from_index(fourier_index,
                                                          value * FML::GRID::FloatType(norm_poisson_equation));
                }
            }

            // Fourier transform back to real space
            potential_real.fftw_c2r();
        }

#ifdef USE_GSL

        //===================================================================================
        /// @brief This computes the standard deviation of linear fluctuations smoothed over a sphere of radius, \f$
        /// \sigma(R) \f$, by integrating the power-spectrum convolved with a top-hat windowfunction of radius \f$ R
        /// \f$. We do this by solving \f$ \sigma^2(R) = \int \frac{k^3P(k)}{2\pi^2} |W(kR)|^2 d\log k \f$
        ///
        /// @param[in] Pofk_of_kBox_over_volume Dimensionless power-spectrum \f$ P / V \f$ as function of the
        /// dimensionless scale \f$ kB \f$ where \f$B\f$ is the boxsize and \f$V = B^3\f$ is the box volume.
        /// @param[in] R_mpch R in units of Mpc/h
        /// @param[in] boxsize_mpch Boxsize in units of Mpc/h
        /// @param[in] kmin_hmpc, kmax_hmpc The range of the integral in h/Mpc (e.g. the range of a P(k) table)
        ///
        //===================================================================================
        inline double compute_sigma_of_R(std::function<double(double)> Pofk_of_kBox_over_volume,
                                         double R_mpch,
                                         double boxsize_mpch,
                                         double kmin_hmpc = 1e-5,
                                         double kmax_hmpc = 1e2) {
            using ODEFunction = FML::SOLVERS::ODESOLVER::ODEFunction;
            using DVector = FML::SOLVERS::ODESOLVER::DVector;
            using ODESolver = FML::SOLVERS::ODESOLVER::ODESolver;

            const double kBoxmin = kmin_hmpc * boxsize_mpch;
            const double kBoxmax = kmax_hmpc * boxsize_mpch;

            ODEFunction deriv = [&](double logkBox, [[maybe_unused]] const double * sigma2, double * dsigma2dlogk) {
                const double kBox = std::exp(logkBox);
                const double dimless_pofk = kBox * kBox * kBox / (2.0 * M_PI * M_PI) * Pofk_of_kBox_over_volume(kBox);
                const double kR = kBox * R_mpch / boxsize_mpch;
                const double window = kR > 0.0 ? 3.0 * (std::sin(kR) - kR * std::cos(kR)) / (kR * kR * kR) : 1.0;
                dsigma2dlogk[0] = dimless_pofk * window * window;
                return GSL_SUCCESS;
            };

            // The initial conditions
            DVector sigmaini{0.0};
            DVector logkarr{std::log(kBoxmin), std::log(kBoxmax)};

            // Solve the ODE
            ODESolver ode(1e-3, 1e-10, 1e-10);
            ode.solve(deriv, logkarr, sigmaini);
            auto sigma2 = ode.get_final_data_by_component(0);

            return std::sqrt(sigma2);
        }
#endif

        //=================================================================================
        // Several particle species from one density field (e.g. CDM and baryons, massive neutrinos)
        //=================================================================================

        /// Make the particles of a species i from the CDM+baryon density field delta_cb(k,zini): delta_i(k) =
        /// delta_cb(k) ratio(kB) with ratio = T_i / T_cb, LPT displacements and velocities (1LPT velocity
        /// velocity_norm_1LPT(kB) Psi, the rest from velocity_norms; see FML::NBODY::NBodyInitialConditions). With
        /// LPT_order >= 2 the 2LPT term is that of the total field delta_cb. The particles start from the lattice
        /// offset by lattice_shift (in units of the box) in each direction: the fields are evaluated at the offset
        /// positions and the particles moved there. id_offset is added to the IDs. With store_cb_LPT_fields the LPT
        /// displacement fields stored in the particles (for COLA) are those of delta_cb, i.e. all the species share the
        /// COLA frame of the total CDM+baryon field. With mass_contrast_of_kBox the particles get the masses
        /// m = 1 + eps(q) with eps(k) = delta_cb(k) mass_contrast(kB) (the mass-encoded baryon-CDM relative mode).
        /// With velocity_norm_2LPT_of_kBox the 2LPT velocity is velocity_norm_2LPT(kB) Psi_2LPT (instead of
        /// velocity_norms[1] Psi_2LPT). Returns delta_i(k) (shifted).
        //=============================================================================
        template <int NDIM, class P, template <int> class Grid = FFTWGrid>
        Grid<NDIM> generate_species_from_delta_cb(MPIParticles<P> & particles,
                                                      const Grid<NDIM> & delta_cb_fourier,
                                                      const std::function<double(double)> & ratio_of_kBox,
                                                      std::function<double(double)> velocity_norm_1LPT_of_kBox,
                                                      const std::vector<double> & velocity_norms,
                                                      int LPT_order,
                                                      int Npart_1D,
                                                      double allocation_factor,
                                                      double boxsize,
                                                      double zini,
                                                      double lattice_shift,
                                                      long long int id_offset,
                                                      bool store_cb_LPT_fields = false,
                                                      std::function<double(double)> mass_contrast_of_kBox = nullptr,
                                                      std::function<double(double)> velocity_norm_2LPT_of_kBox = nullptr,
                                                      const LPTInitialConditionsOptions & lpt_options = {}) {
            std::array<double, NDIM> shift_vec;
            shift_vec.fill(lattice_shift);

            // delta_i(k) on the (offset) lattice: f(q) -> f(q + shift) so that the particle created at q gets the
            // displacement at q + shift (and is then moved there)
            Grid<NDIM> delta = delta_cb_fourier;
            const bool need_total = LPT_order >= 2 or store_cb_LPT_fields;
            Grid<NDIM> delta_total;
            if (need_total)
                delta_total = delta_cb_fourier;
            FML::GRID::multiply_fourier_by_function_of_k<NDIM>(delta, ratio_of_kBox);
            if (lattice_shift != 0.0) {
                FML::GRID::shift_grid_fourier<NDIM>(delta, shift_vec, +1.0);
                if (need_total)
                    FML::GRID::shift_grid_fourier<NDIM>(delta_total, shift_vec, +1.0);
            }

            // The mass contrast eps(k) = delta_cb(k) mass_contrast(kB) (on the same offset lattice)
            Grid<NDIM> mass_contrast;
            if (mass_contrast_of_kBox) {
                mass_contrast = delta_cb_fourier;
                FML::GRID::multiply_fourier_by_function_of_k<NDIM>(mass_contrast, mass_contrast_of_kBox);
                if (lattice_shift != 0.0)
                    FML::GRID::shift_grid_fourier<NDIM>(mass_contrast, shift_vec, +1.0);
            }

            std::vector<Grid<NDIM>> no_potentials;
            NBodyInitialConditions<NDIM, P>(particles,
                                                        Npart_1D,
                                                        allocation_factor,
                                                        delta,
                                                        no_potentials,
                                                        LPT_order,
                                                        boxsize,
                                                        zini,
                                                        velocity_norms,
                                                        velocity_norm_1LPT_of_kBox,
                                                        LPT_order >= 2 ? &delta_total : nullptr,
                                                        store_cb_LPT_fields ? &delta_total : nullptr,
                                                        mass_contrast_of_kBox ? &mass_contrast : nullptr,
                                                        velocity_norm_2LPT_of_kBox,
                                                        lpt_options);

            for (auto & p : particles) {
                auto * pos = FML::PARTICLE::GetPos(p);
                for (int idim = 0; idim < NDIM; idim++) {
                    pos[idim] += lattice_shift;
                    pos[idim] = FML::PARTICLE::wrap_coordinate_periodic(pos[idim]);
                }
                if constexpr (FML::PARTICLE::has_get_q<P>()) {
                    auto * q = FML::PARTICLE::GetLagrangianPos(p);
                    for (int idim = 0; idim < NDIM; idim++) {
                        q[idim] += lattice_shift;
                        q[idim] = FML::PARTICLE::wrap_coordinate_periodic(q[idim]);
                    }
                }
                if constexpr (FML::PARTICLE::has_set_id<P>())
                    FML::PARTICLE::SetID(p, FML::PARTICLE::GetID(p) + id_offset);
            }
            particles.communicate_particles();
            return delta;
        }

    } // namespace NBODY
} // namespace FML
#endif
