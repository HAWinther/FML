#ifndef FML_TRANSFER_PROVIDER_H
#define FML_TRANSFER_PROVIDER_H
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
namespace FML::INITIALCONDITIONS {
    enum class Species { CDM, Baryon, CDMBaryon, MassiveNeutrino, TotalMatter };
    /// NBody: the N-body gauge (Fidler et al. 2015, 2016): the CDM+baryon particles follow the Newtonian equations
    /// of motion to linear order in GR, with the extra source nbody_gauge_source in the Poisson equation
    enum class Gauge { Newtonian, SynchronousCDM, NBody };
    /// Outside the k-range of the tables: Reject (an error) or SourceExtrapolation (a power law above k_max, the value
    /// at k_min below it). Outside the redshift range of the tables a query is always an error: the value at the end of
    /// the tables is not the transfer function at another time (initial conditions from tables that end after zini
    /// would get the amplitude of the earliest table: P too large by ((1 + zini) / (1 + z_max))^2)
    enum class RangePolicy { Reject, SourceExtrapolation };
    struct TransferRange {
        double kmin_hmpc, kmax_hmpc, amin, amax;
        bool contains(double k_hmpc, double a) const {
            const double eps = 16 * std::numeric_limits<double>::epsilon();
            return k_hmpc >= kmin_hmpc * (1 - eps) && k_hmpc <= kmax_hmpc * (1 + eps) && a >= amin * (1 - eps) &&
                   a <= amax * (1 + eps);
        }
    };
    /// All transfers refer to unit adiabatic primordial curvature in the CAMB sign convention.
    /// k is in h/Mpc; P_R and P_s are dimensional spectra in (Mpc/h)^3.
    /// Density is delta_s/R. Velocity is theta_s/(aH R), theta = div(u), u = a dx/dt.
    /// Density derivatives are NOT velocity transfers; the metric terms depend on gauge.
    class TransferProvider {
      public:
        virtual ~TransferProvider() = default;
        virtual double h() const = 0;
        virtual TransferRange range() const = 0;
        virtual Gauge density_gauge() const = 0;
        virtual Gauge velocity_gauge() const { return Gauge::Newtonian; }
        virtual bool has_density(Species species) const = 0;
        virtual bool has_velocity(Species) const { return false; }
        virtual RangePolicy range_policy() const { return RangePolicy::Reject; }
        virtual double density_transfer(Species species, double k_hmpc, double a) const = 0;
        /// Compatibility representation T_delta/k_Mpc^2, in Mpc^2. CAMB adapter avoids a round trip.
        virtual double density_over_k_mpc2(Species species, double k_hmpc, double a) const {
            const double k_mpc = k_hmpc * h();
            return density_transfer(species, k_hmpc, a) / (k_mpc * k_mpc);
        }
        virtual double density_growth_rate(Species, double, double) const {
            throw std::runtime_error("[TransferProvider] Density growth rate is unavailable");
        }
        virtual double velocity_divergence_transfer(Species, double, double) const {
            throw std::runtime_error("[TransferProvider] Direct velocity transfer is unavailable");
        }
        /// The N-body gauge source delta_extra(k, a) (per unit R, as density_transfer): the CDM+baryon density obeys
        /// delta_cb'' + calH delta_cb' = 4 pi G a^2 rho_cb (delta_cb + delta_extra) in the N-body gauge
        virtual bool has_nbody_gauge_source() const { return false; }
        virtual double nbody_gauge_source(double, double) const {
            throw std::runtime_error("[TransferProvider] The N-body gauge source is unavailable");
        }
        virtual double primordial_power(double k_hmpc) const = 0;
        virtual void rescale_primordial_power(double) {
            throw std::runtime_error("[TransferProvider] This source owns its primordial normalization externally");
        }
        virtual double power(Species species, double k_hmpc, double a) const {
            const double transfer = density_transfer(species, k_hmpc, a);
            return transfer * transfer * primordial_power(k_hmpc);
        }
        void check_query(Species species, double k_hmpc, double a, bool velocity = false) const {
            if (!(k_hmpc > 0) || !(a > 0) || !std::isfinite(k_hmpc) || !std::isfinite(a))
                throw std::invalid_argument("[TransferProvider] k_hmpc and a must be positive and finite");
            if (!(velocity ? has_velocity(species) : has_density(species)))
                throw std::invalid_argument("[TransferProvider] Requested species/quantity is unavailable");
            check_scale_factor(a);
            if (range_policy() == RangePolicy::Reject && !range().contains(k_hmpc, a))
                throw std::out_of_range("[TransferProvider] Query outside the supported k/a range");
        }
        /// A scale factor outside the redshift range of the tables is an error with every RangePolicy
        void check_scale_factor(double a) const {
            const auto r = range();
            const double eps = 16 * std::numeric_limits<double>::epsilon();
            if (a >= r.amin * (1 - eps) && a <= r.amax * (1 + eps))
                return;
            throw std::out_of_range("[TransferProvider] z = " + std::to_string(1.0 / a - 1.0) +
                                    " is outside the redshift range of the transfer functions (z = " +
                                    std::to_string(1.0 / r.amax - 1.0) + " - " + std::to_string(1.0 / r.amin - 1.0) +
                                    "); they are only extrapolated in k. Make tables that reach the initial redshift");
        }
        /// The particle initial conditions need CDM-synchronous densities (or the N-body gauge, whose densities the
        /// particles then follow with the N-body gauge source)
        void require_ic_density_gauge() const {
            if (density_gauge() != Gauge::SynchronousCDM and density_gauge() != Gauge::NBody)
                throw std::invalid_argument(
                    "[TransferProvider] Particle ICs require CDM-synchronous or N-body gauge density transfers");
        }
    };
} // namespace FML::INITIALCONDITIONS
#endif
