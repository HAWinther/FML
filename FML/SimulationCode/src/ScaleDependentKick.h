#ifndef SIMULATION_SCALEDEPENDENTKICK_HEADER
#define SIMULATION_SCALEDEPENDENTKICK_HEADER

#include <FML/FFTWGrid/FFTWGrid.h>
#include <FML/Global/Global.h>
#include <FML/NBody/TimeStepping.h>
#include <FML/Spline/Spline.h>

#include "Cosmology.h"
#include "GravityModel.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace SIMCODE {

    /// FastPM, BullFrog and PowerFrog with a kick factor per k (timestep_scaledependent_kick, experimental):
    /// Zel'dovich-consistent at every k for any model whose linear growth D(k, a) depends on scale (G_eff(k, a), massive
    /// neutrinos, ...).
    ///
    /// These methods follow a linear mode x = q + D Psi exactly for any step size when the growth does not depend on k.
    /// If it does, the drift x += d v cannot be exact: d is one number per step and each mode needs its own D(k, a_n+1) -
    /// D(k, a_n). The kick can depend on k since the force is computed in Fourier space. We follow the displacement X(k)
    /// and the velocity V(k) of the linear mode through the steps of the simulation (v = s v + kappa F, x += d v with s:
    /// velocity_scale, kappa: delta_time_kick, d: delta_time_drift) and multiply the force of each kick by
    ///
    ///   R(k) = (V_after(k) - s V(k)) / (kappa G_f(k, a) X(k) / D(k, a)),    V_after(k) = (X_target(k) - X(k)) / d
    ///
    /// where G_f(k, a) Psi is the force on a linear mode with X = D and X_target the wanted displacement after the drift:
    /// D(k, a) at the end of the drift. The velocities between the kicks are then effective ones. At the outputs (the end
    /// of the steps given to start_interval) both X = D and V = G_p = a^3 E dD/da are wanted:
    ///
    ///   FastPM (KDK): the last step only kicks, V_after = G_p.
    ///   BullFrog, PowerFrog (DKD): the last step drifts from the last kick to the output with the output velocity, so
    ///   the kick before it aims at X_target = D(k, a_output) - d_last G_p(k, a_output), and the last one gives G_p. With
    ///   only one kick in the interval the displacement is exact and the velocity is not.
    ///
    /// The first drift of the DKD methods has no kick before it: X is not D after it, which the first kick corrects.
    ///
    /// G_f is the right hand side of the growth equation of the code (GravityModel::compute_growth_factors,
    /// LPTGrowthFactors):
    ///
    ///   D'' + (2 + dlogE/dloga) D' = 1.5 Omega_m(a) G_eff/G(a, k) S(a, k) D   =>   G_f(k, a) = 1.5 a Omega_m(a) E^2 a^3
    ///   G_eff/G(a, k) S(a, k) D(k, a)
    ///
    /// with S = source_factor_1LPT (massive neutrinos, interacting dark energy), so R only assumes that the force of
    /// the model on a linear mode is the one of its growth equation. R(k) multiplies the density of the force of the
    /// step (all of it: the force is linear in the density). Without scale-dependent growth R = 1 and nothing is done.
    /// Only the linear order is exact at every k. The second order of BullFrog has the coefficients of the k = 0 growth.
    ///
    /// Not with velocity friction (the friction term of the growth equation is not in the kick factor), the N-body
    /// gauge source, COLA, or CDM and baryons or neutrinos as separate particles (one factor for one growth).
    template <int NDIM>
    class ScaleDependentKick {
      public:
        using Step = FML::NBODY::TimeStepping::Step;

        ScaleDependentKick(std::shared_ptr<Cosmology> cosmo, std::shared_ptr<GravityModel<NDIM>> grav)
            : cosmo(cosmo), grav(grav) {
            if (grav->has_velocity_friction())
                throw std::runtime_error("timestep_scaledependent_kick: not with velocity friction");
            // k in h/Mpc: beyond the range of the growth tables (1e-4 to 100) the growth is constant
            const int nk = 1000;
            const double kmin = 1e-4, kmax = 200.0;
            for (int i = 0; i < nk; i++)
                logk.push_back(std::log(kmin) + std::log(kmax / kmin) * i / double(nk - 1));
        }

        /// Does it change anything (scale-dependent growth)?
        bool active() const { return grav->is_growth_scaledependent(); }

        /// The factors of all the steps till the next output. The particles are at steps.front().apos. In the first call
        /// their velocities are physical, later they are what the previous interval left
        void start_interval(const std::vector<Step> & steps) {
            if (not active() or steps.empty())
                return;
            const size_t nsteps = steps.size(), nk = logk.size();
            istep = 0;
            factors.assign(nsteps, {});
            for (auto & R : factors)
                R.assign(nk, 1.0);
            const bool first = V.empty();
            X.resize(nk);
            V.resize(nk);
            const Step & last = steps.back();
            const bool drift_after_last_kick = not is_synchronizing(last);
            double max_dv = 0.0;
            for (size_t ik = 0; ik < nk; ik++) {
                const double k = std::exp(logk[ik]);
                X[ik] = D(steps.front().apos, k);
                if (first)
                    V[ik] = Gp(steps.front().avel, k);
                for (size_t i = 0; i < nsteps; i++) {
                    const Step & s = steps[i];
                    if (s.delta_time_kick != 0.0) {
                        double V_after;
                        if (is_synchronizing(s)) {
                            V_after = Gp(s.avel_new, k);
                        } else {
                            double X_target = D(s.apos_new, k);
                            if (drift_after_last_kick and i + 2 == nsteps)
                                X_target = D(last.apos_new, k) - last.delta_time_drift * Gp(last.avel_new, k);
                            V_after = (X_target - X[ik]) / s.delta_time_drift;
                        }
                        const double force = Gf(s.apos, k) * X[ik] / D(s.apos, k);
                        factors[i][ik] = (V_after - s.velocity_scale * V[ik]) / (s.delta_time_kick * force);
                        V[ik] = V_after;
                    }
                    if (not is_synchronizing(s))
                        X[ik] += s.delta_time_drift * V[ik];
                }
                max_dv = std::max(max_dv, std::abs(V[ik] / Gp(last.avel_new, k) - 1.0));
            }
            if (FML::ThisTask == 0)
                std::cout << "# Scale-dependent kick: " << nsteps << " steps till a = " << last.apos_new
                          << ", linear velocities at the end within " << max_dv << " of the growing mode\n";
        }

        /// Multiply the density (Fourier space, k in units of 1/boxsize) of the force of the current step by R(k)
        /// (FFTWGrid or PencilGrid)
        template <template <int> class Grid>
        void apply(Grid<NDIM> & density_fourier, double boxsize) const {
            if (not active())
                return;
            const auto & R = factors.at(istep);
            FML::INTERPOLATION::SPLINE::Spline Rspline(logk, R, "scale-dependent kick factor");
            if (FML::ThisTask == 0) {
                const auto [lo, hi] = std::minmax_element(R.begin(), R.end());
                std::cout << "# Scale-dependent kick: R(k) between " << *lo << " and " << *hi << "\n";
            }
            FML::GRID::for_each_fourier_mode<NDIM>(density_fourier, [&](size_t fourier_index, double kmag) {
                if (kmag == 0.0)
                    return;
                const double lk = std::clamp(std::log(kmag / boxsize), logk.front(), logk.back());
                density_fourier.set_fourier_from_index(fourier_index,
                                                       density_fourier.get_fourier_from_index(fourier_index) *
                                                           FML::GRID::FloatType(Rspline(lk)));
            });
        }

        /// After each step
        void after_step() { istep++; }

        /// The factors R of all the steps of the interval at logk_grid() = log(k / (h/Mpc)) (for tests)
        const std::vector<std::vector<double>> & get_factors() const { return factors; }
        const std::vector<double> & logk_grid() const { return logk; }

        /// The linear growth, its momentum a^3 E dD/da and its force (the right hand side of the growth equation)
        double D(double a, double k) const { return grav->get_D_1LPT(a, k / grav->H0_hmpc); }
        double Gp(double a, double k) const {
            return a * a * cosmo->HoverH0_of_a(a) * grav->get_f_1LPT(a, k / grav->H0_hmpc) * D(a, k);
        }
        double Gf(double a, double k) const {
            const double koverH0 = k / grav->H0_hmpc;
            return 1.5 * a * cosmo->Omega_m_a3(a) * grav->GeffOverG(a, koverH0) * grav->source_factor_1LPT(a, koverH0) *
                   D(a, k);
        }

      private:
        std::shared_ptr<Cosmology> cosmo;
        std::shared_ptr<GravityModel<NDIM>> grav;

        std::vector<double> logk;                 // log(k / (h/Mpc))
        std::vector<double> X, V;                 // The linear mode at the end of the interval
        std::vector<std::vector<double>> factors; // R(k) of every step of the interval
        size_t istep{0};                          // The current step

        // The last step of a KDK sequence only kicks (apos_new can differ from apos by round-off)
        static bool is_synchronizing(const Step & s) { return std::abs(s.apos_new / s.apos - 1.0) < 1e-10; }
    };

} // namespace SIMCODE
#endif
