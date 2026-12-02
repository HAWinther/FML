#ifndef SIMCODE_NEUTRINOS_HEADER
#define SIMCODE_NEUTRINOS_HEADER

#include <FML/Cosmology/Background/Species.h>
#include <FML/Units/Units.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

//=============================================================================
/// Helpers for massive neutrino particles (delta-f method, Elbers et al. 2021, arXiv:2010.07321)
///
/// Units: the code velocity of a neutrino particle is its comoving momentum q / (m H0 B) (B the boxsize), which is
/// the usual code velocity a^2 dx/dt / (H0 B) in the non-relativistic limit. With u = q / (a m c) = v / (a c_code)
/// (c_code = c / (H0 B)) the equations of motion are
///   dx/dt_drift = v / sqrt(1 + u^2)
///   dv/dt_kick  = -F (1 + 2u^2) / sqrt(1 + u^2)
/// where dt_drift, dt_kick and F are the same as for the CDM particles (the relativistic correction to the
/// geodesic equation in the Newtonian gauge, eq. 2.10 of Elbers et al. 2021).
/// The thermal momentum is q = y k_B T_nu0 / c with y drawn from the relativistic Fermi-Dirac distribution
/// y^2 / (e^y + 1) (BACKGROUND::FermiDiracMomentumSampler), so v_thermal = y c_code / M_today with M_today =
/// m c^2 / (k_B T_nu0) of the background's species (MassiveNeutrinoSpecies::M_today).
//=============================================================================
namespace SIMCODE {
    namespace NEUTRINOS {

        /// The speed of light in units of H0 B (B in Mpc/h)
        inline double c_code(double boxsize) { return FML::UTILS::SI::c_over_H0_mpch / boxsize; }

        /// The massive neutrino species of the background (Background/Species.h)
        using MassiveNeutrinoList = std::vector<FML::COSMOLOGY::BACKGROUND::MassiveNeutrinoSpecies>;

        /// The mean energy per mass <E/m>(a) of the unperturbed massive neutrinos (all species): their energy density
        /// over their mass density, sum_i m_i <E/m>_i / sum_i m_i with <E/m>_i = <sqrt(1 + u^2)> over the
        /// Fermi-Dirac distribution (u = y T_nu0 / (a m_i); -> 1 when non-relativistic). The same energy density as
        /// the background (MassiveNeutrinoSpecies::mean_energy_per_mass)
        inline double mean_energy_factor(const MassiveNeutrinoList & nus, double a) {
            if (nus.empty())
                return 1.0;
            const double x = std::log(a);
            if (std::all_of(nus.begin(), nus.end(), [&](auto & nu) { return nu.mass_eV() == nus.front().mass_eV(); }))
                return nus.front().mean_energy_per_mass(x);
            double num = 0.0, den = 0.0;
            for (auto & nu : nus) {
                num += nu.mass_eV() * nu.mean_energy_per_mass(x);
                den += nu.mass_eV();
            }
            return num / den;
        }

        /// The SuperEasy linear response of the massive neutrinos (Chen, Upadhye & Wong 2021, arXiv:2011.12504): the
        /// neutrino density from the CDM+baryon density, with no transfer functions. Each species i (mass m_i, a
        /// fraction m_i / sum m of the neutrino density) follows the total matter, delta_nu_i = g_i delta_m with
        ///   g_i = k_FS,i^2 / (k + k_FS,i)^2,   k_FS,i(a) = sqrt(3/2 Omega_m0 / a) H0 / c_nu,i(a),
        ///   c_nu,i(a) = sqrt(3 zeta(3) / (2 ln 2)) T_nu0 / (a m_i)   (~ 81 km/s (eV / m_i) / a)
        /// (eqs. 3.10, 3.11 and A.1-A.3; k_FS ~ 1.5 sqrt(a Omega_m0) m / eV h/Mpc), the interpolation between
        /// clustering (delta_nu = delta_m for k << k_FS) and free streaming (delta_nu = (k_FS / k)^2 delta_m for k >>
        /// k_FS). With delta_m = (1 - f_nu) delta_cb + f_nu sum_i w_i delta_nu_i this gives
        ///   delta_m / delta_cb = (1 - f_nu) / (1 - f_nu sum_i w_i g_i)
        /// (eq. 3.19 for one species, the solution of the linear system of appendix A for several). Its accuracy
        /// (paper): sub-percent in delta_m for f_nu up to 0.075; delta_nu itself is off by up to ~20% near k_FS. It
        /// assumes non-relativistic neutrinos
        class SuperEasyResponse {
          public:
            SuperEasyResponse() = default;
            /// masses_eV: the massive species (massless ones are skipped), f_nu = Omega_nu / Omega_m today
            SuperEasyResponse(const std::vector<double> & masses_eV, double OmegaM, double Tnu0_eV, double f_nu)
                : fnu(f_nu) {
                const double H0_hmpc = 1.0 / FML::UTILS::SI::c_over_H0_mpch;
                const double sound_speed_factor = std::sqrt(3.0 * 1.2020569031595942 / (2.0 * std::log(2.0)));
                double msum = 0.0;
                for (double m : masses_eV)
                    msum += m > 0.0 ? m : 0.0;
                for (double m : masses_eV) {
                    if (not(m > 0.0))
                        continue;
                    // k_FS,i(a) = kfs_at_a1 sqrt(a) (c_nu in units of c is sound_speed_factor Tnu0 / (a m))
                    kfs_at_a1.push_back(std::sqrt(1.5 * OmegaM) * H0_hmpc * m / (sound_speed_factor * Tnu0_eV));
                    weight.push_back(m / msum);
                }
            }
            /// Is there a response (massive neutrinos)?
            bool active() const { return fnu > 0.0 and not weight.empty(); }
            /// The free-streaming wavenumber of species i in h/Mpc
            double kfs(size_t i, double a) const { return kfs_at_a1[i] * std::sqrt(a); }
            /// delta_m / delta_cb at k (h/Mpc) and a: 1 at k = 0, 1 - f_nu for k >> k_FS
            double total_over_cb(double k, double a) const {
                if (not active())
                    return 1.0;
                double sum = 0.0;
                for (size_t i = 0; i < weight.size(); i++) {
                    const double kf = kfs(i, a);
                    sum += weight[i] * kf * kf / ((k + kf) * (k + kf));
                }
                return (1.0 - fnu) / (1.0 - fnu * sum);
            }
            /// delta_nu / delta_cb at k (h/Mpc) and a (the neutrino density contrast of all species): 1 at k = 0, ->
            /// (k_FS / k)^2 for k >> k_FS. delta_m / delta_cb = (1 - f_nu) + f_nu nu_over_cb
            double nu_over_cb(double k, double a) const {
                if (not active())
                    return 0.0;
                return (total_over_cb(k, a) - (1.0 - fnu)) / fnu;
            }

          private:
            double fnu{0.0};
            std::vector<double> kfs_at_a1; // k_FS,i at a = 1 (h/Mpc)
            std::vector<double> weight;    // m_i / sum m
        };

        /// The drift and kick factors for u = q / (a m c)
        inline double drift_factor(double u2) { return 1.0 / std::sqrt(1.0 + u2); }
        inline double kick_factor(double u2) { return (1.0 + 2.0 * u2) / std::sqrt(1.0 + u2); }

        /// A counter-based random generator (splitmix64): the numbers for a particle depend only on (seed, id)
        /// and not on the number of tasks or threads
        inline uint64_t splitmix64(uint64_t x) {
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        }
        struct ParticleRNG {
            uint64_t state;
            ParticleRNG(uint64_t seed, uint64_t id) : state(splitmix64(splitmix64(seed) ^ splitmix64(id + 1))) {}
            // Uniform in (0,1)
            double uniform() {
                state = splitmix64(state);
                return ((state >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            }
        };

    } // namespace NEUTRINOS
} // namespace SIMCODE

#endif
