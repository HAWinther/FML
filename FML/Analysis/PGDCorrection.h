#ifndef FML_ANALYSIS_PGDCORRECTION_H
#define FML_ANALYSIS_PGDCORRECTION_H

#include <FML/Analysis/AnalysisContext.h>
#include <FML/MPIParticles/MPIParticles.h>
#include <FML/PGD/PotentialGradientDecent.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

//=============================================================================
// Potential gradient descent (Dai, Feng & Seljak 2018, FML/PGD) of the particles of a PM snapshot, with the names and the
// calibration of the pgd_ parameters of SimulationCode
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys pgd_<name>
        struct PGDSettings {
            static constexpr const char * prefix = "pgd_";
            double alpha, alpha_a_power, klowpass, khighpass;
            int nmesh;
            std::string density_assignment_method;

            PGDSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("alpha",
                  alpha,
                  0.0,
                  "The strength at z = 0; 0: calibrated for COLA with a 2x CIC force grid and 40 steps, "
                  "0.0044 (Delta / 0.977 Mpc/h)^2.69 with Delta the mean particle separation (fitted at 1 and 2 Mpc/h)");
                f("alpha_a_power", alpha_a_power, -1.25, "alpha(a) = pgd_alpha a^pgd_alpha_a_power");
                f("klowpass", klowpass, 1.5, "k_l (h/Mpc) of the filter exp(-k_l^2/k^2) that removes the large scales");
                f("khighpass",
                  khighpass,
                  0.0,
                  "k_s (h/Mpc) of the filter exp(-k^4/k_s^4) that removes the small scales; 0: 6 / Delta");
                f("nmesh", nmesh, 0, "Grid of the PGD force; 0: twice the number of particles per dimension");
                f("density_assignment_method",
                  density_assignment_method,
                  std::string("CIC"),
                  "Density assignment of the PGD force");
            }

            void validate() const {
                if (not(alpha >= 0.0) or not(klowpass > 0.0) or not(khighpass >= 0.0) or nmesh < 0)
                    throw std::runtime_error("pgd: need pgd_alpha >= 0, pgd_klowpass > 0, pgd_khighpass >= 0, pgd_nmesh >= 0");
            }
        };

        /// Displace the particles. Collective
        template <class P>
        void apply_pgd(FML::PARTICLE::MPIParticles<P> & particles, const PGDSettings & s, const AnalysisContext & context) {
            s.validate();
            context.validate();
            const double side = std::cbrt(double(particles.get_npart_total())), separation = context.boxsize / side;
            const double alpha = (s.alpha > 0.0 ? s.alpha : 0.0044 * std::pow(separation / 0.977, 2.69)) *
                                 std::pow(context.scale_factor, s.alpha_a_power);
            const double ks = s.khighpass > 0.0 ? s.khighpass : 6.0 / separation;
            const int nmesh = s.nmesh > 0 ? s.nmesh : 2 * int(std::lround(side));
            if (FML::ThisTask == 0)
                std::cout << "PGD: alpha = " << alpha << ", k_l = " << s.klowpass << " h/Mpc, k_s = " << ks
                          << " h/Mpc, grid " << nmesh << "^3\n";
            FML::PGD::potential_gradient_decent_method<3, P>(particles,
                                                             s.klowpass * context.boxsize,
                                                             ks * context.boxsize,
                                                             alpha,
                                                             1.5 * context.background.Omega_m0,
                                                             nmesh,
                                                             s.density_assignment_method);
        }
    } // namespace ANALYSIS
} // namespace FML
#endif
