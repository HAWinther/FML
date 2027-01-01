#ifndef SIMULATION_FORCECORRECTION_HEADER
#define SIMULATION_FORCECORRECTION_HEADER

#include <FML/FFTWGrid/FFTWGrid.h>
#include <FML/Smoothing/SmoothingFourier.h>
#include <FML/Global/Global.h>

#include <algorithm>
#include <cmath>
#include <iostream>

namespace SIMCODE {

    /// An empirical boost of the force on small scales, for what a cheap simulation (coarse mesh, few steps) misses
    /// (force_correction_filter; in the spirit of Lanzieri, Lanusse & Starck 2022, arXiv:2207.05509, with a fixed form).
    /// The density of the force is multiplied by
    ///
    ///   1 + A t^4 / (1 + t^4),   t = u / u_s,   u = |k| / (sqrt(3) k_Ny) with k_Ny of the force grid,
    ///   A = amplitude s^amplitude_power,   u_s = scale s^scale_power,   s = sigma8(a) / 0.8
    ///
    /// with the linear sigma8(a) = sigma8 D(a) / D(1), so that one set of numbers can be used for other times and
    /// cosmologies. The numbers are fitted to a better simulation from the same initial conditions, for one force
    /// resolution (in units of the mean particle separation and in Mpc/h) and one number of steps.
    /// Not a physical force: large scales are untouched (t^4), and the kick is still a gradient.
    struct ForceCorrection {
        double amplitude, amplitude_power, scale, scale_power;

        /// The factor at u = |k| / (sqrt(3) k_Ny) when the linear sigma8 is sigma8_of_a
        double factor(double u, double sigma8_of_a) const {
            const double s = sigma8_of_a / 0.8;
            const double t = u / (scale * std::pow(s, scale_power));
            const double t4 = t * t * t * t;
            return 1.0 + amplitude * std::pow(s, amplitude_power) * t4 / (1.0 + t4);
        }

        /// Multiply the density in Fourier space by the factor
        /// (FFTWGrid or PencilGrid)
        template <int N, template <int> class Grid>
        void apply(Grid<N> & density_fourier, double sigma8_of_a) const {
            const double kmax = M_PI * density_fourier.get_nmesh() * std::sqrt(3.0);
            FML::GRID::for_each_fourier_mode<N>(density_fourier, [&](size_t fourier_index, double kmag) {
                density_fourier.set_fourier_from_index(
                    fourier_index,
                    density_fourier.get_fourier_from_index(fourier_index) *
                        FML::GRID::FloatType(factor(std::min(kmag / kmax, 1.0), sigma8_of_a)));
            });
            if (FML::ThisTask == 0)
                std::cout << "# Force correction filter: sigma8(a) = " << sigma8_of_a << ", factor at k_Ny/4, k_Ny/2, k_Ny = "
                          << factor(0.25 / std::sqrt(3.0), sigma8_of_a) << " " << factor(0.5 / std::sqrt(3.0), sigma8_of_a)
                          << " " << factor(1.0 / std::sqrt(3.0), sigma8_of_a) << "\n";
        }
    };

} // namespace SIMCODE
#endif
