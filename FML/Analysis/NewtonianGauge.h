#ifndef FML_ANALYSIS_NEWTONIANGAUGE_H
#define FML_ANALYSIS_NEWTONIANGAUGE_H

#include <FML/Analysis/Comparison.h>

//=============================================================================
// From the coordinates of a simulation to those of the Newtonian gauge. The positions of an N-body code are those of
// the N-body gauge (Fidler et al. 2015, arXiv:1505.04756), where the density is the count of the particles. The
// positions in the Newtonian gauge are x_N = x - grad L, nabla^2 L = -3 R with the comoving curvature perturbation R.
// With Poisson's equation, the linear velocity divergence -f aH delta and matter that dominates the perturbations
// (radiation and neutrinos neglected in R: late times)
//   Phi = -(3/2) Omega_m(a) (aH/k)^2 delta,   R = Phi (1 + 2 f / (3 Omega_m(a)))
// so that the displacement is i k A delta / k^4 with A = (aH)^2 (9/2 Omega_m + 3 f). It is smooth and the same for all the
// particles of a halo. The spectra are
//   P_counts:    the count of the displaced particles, delta (1 + A / k^2)
//   P_newtonian: the density per physical volume, delta_counts + 3 Phi = delta (1 + 3 f (aH/k)^2)
// The difference is of order (aH/k)^2 and matters for k < 0.01 h/Mpc only.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys newtonian_gauge_<name>
        struct NewtonianGaugeSettings {
            static constexpr const char * prefix = "newtonian_gauge_";
            int nmesh;
            bool interlacing;
            std::string density_assignment_method;
            int nbins;
            bool log_binning;
            double growth_rate;
            bool first;

            NewtonianGaugeSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("nmesh", nmesh, 256, "Grid size (the displacement field and the spectra)");
                f("interlacing", interlacing, true, "Use interlaced grids to reduce aliasing");
                f("density_assignment_method",
                  density_assignment_method,
                  std::string("PCS"),
                  "Density assignment method (NGP, CIC, TSC, PCS, PQS)");
                f("nbins", nbins, 0, "Number of k-bins (0: nmesh/2 linear bins of width 2pi/Box from 2pi/Box)");
                f("log_binning", log_binning, false, "Logarithmic bins (nbins > 0) from 2pi/Box to the Nyquist k");
                f("growth_rate", growth_rate, 0.0, "f = dlnD/dlna (0: Omega_m(a)^0.55)");
                f("first",
                  first,
                  false,
                  "Displace the particles before the other analyses (false: after them, they see the simulation's gauge)");
            }

            void validate() const {
                detail::validate_spectrum_settings(prefix, nmesh, nbins, density_assignment_method);
                if (not(growth_rate >= 0.0) or not std::isfinite(growth_rate))
                    throw std::runtime_error("newtonian_gauge_growth_rate must be >= 0");
            }
        };

        /// k_s^2 in units of (H0/c)^2: the density of the counts is delta (1 + k_s^2 / k^2), so with positions in the
        /// Newtonian gauge Poisson's equation becomes (nabla^2 - k_s^2) Phi = 4 pi G a^2 rho delta_counts (the
        /// screening of Hahn & Paranjape 2016, arXiv:1602.07699)
        inline double newtonian_gauge_screening(double a, double E, double Omega_m, double growth_rate) {
            return a * a * E * E * (4.5 * Omega_m + 3.0 * growth_rate);
        }

        struct NewtonianGaugeResult {
            FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> pofk{1}, pofk_counts{1}, pofk_newtonian{1};
            double Omega_m{0.0}, growth_rate{0.0};
            double hubble_scale_hmpc{0.0};      // aH/c in h/Mpc
            double rms_displacement_mpch{0.0};  // per component
        };

        /// Displace the particles to their positions in the Newtonian gauge and measure the spectra before and after
        /// (nothing subtracted). Collective
        template <class P>
        NewtonianGaugeResult to_newtonian_gauge(FML::PARTICLE::MPIParticles<P> & particles,
                                                const NewtonianGaugeSettings & settings,
                                                const AnalysisContext & context) {
            settings.validate();
            context.validate();
            NewtonianGaugeResult r;
            const double a = context.scale_factor;
            r.Omega_m = context.background.Omega_m(a);
            r.growth_rate = settings.growth_rate > 0.0 ? settings.growth_rate : std::pow(r.Omega_m, 0.55);
            r.hubble_scale_hmpc = a * context.background.E(a) / FML::UTILS::SI::c_over_H0_mpch;
            const double aH2 = std::pow(r.hubble_scale_hmpc * context.boxsize, 2); // box units, as k
            const double A = newtonian_gauge_screening(a, context.background.E(a), r.Omega_m, r.growth_rate) *
                             std::pow(context.boxsize / FML::UTILS::SI::c_over_H0_mpch, 2);
            const double B = -4.5 * r.Omega_m * aH2; // 3 Phi = B delta / k^2
            const double knyquist = M_PI * settings.nmesh * (1.0 - 1e-10);

            double unused;
            auto delta = detail::shifted_density_fourier(
                particles.get_particles_ptr(), particles.get_npart(), std::array<double, 3>{}, settings, unused);
            const auto binning = detail::make_binning<3>(settings.nmesh, settings.nbins, settings.log_binning);
            r.pofk = r.pofk_counts = r.pofk_newtonian = binning;
            FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(delta, r.pofk);

            // The displacement is smooth: PCS interpolation from the same mesh
            const std::string method = "PCS";
            const auto extra = FML::INTERPOLATION::get_extra_slices(method);
            std::array<std::vector<FML::GRID::FloatType>, 3> shift;
            for (int c = 0; c < 3; c++) {
                auto psi = make_analysis_grid<3>(settings.nmesh, extra.first, extra.second);
                psi.set_grid_status_real(false);
                double k2;
                std::array<double, 3> k;
                for (auto && index : delta.get_fourier_range()) {
                    delta.get_fourier_wavevector_and_norm2_by_index(index, k, k2);
                    FML::GRID::ComplexType value(0.0, 0.0);
                    if (k2 > 0.0 and std::abs(k[size_t(c)]) < knyquist) {
                        const auto d = delta.get_fourier_from_index(index);
                        const double q = k[size_t(c)] * A / (k2 * k2);
                        value = FML::GRID::ComplexType(FML::GRID::FloatType(-q * d.imag()),
                                                       FML::GRID::FloatType(q * d.real()));
                    }
                    psi.set_fourier_from_index(index, value);
                }
                psi.fftw_c2r();
                psi.communicate_boundaries();
                FML::INTERPOLATION::interpolate_grid_to_particle_positions<3, P>(
                    psi, particles.get_particles_ptr(), particles.get_npart(), shift[size_t(c)], method);
            }
            double sum2 = 0.0;
            auto * part = particles.get_particles_ptr();
            for (size_t i = 0; i < particles.get_npart(); i++) {
                auto * x = FML::PARTICLE::GetPos(part[i]);
                for (int c = 0; c < 3; c++) {
                    const double s = double(shift[size_t(c)][i]);
                    sum2 += s * s;
                    double u = double(x[c]) + s;
                    u -= std::floor(u);
                    x[c] = u < 1.0 ? u : 0.0;
                }
            }
            FML::SumOverTasks(&sum2);
            r.rms_displacement_mpch = std::sqrt(sum2 / 3.0 / double(particles.get_npart_total())) * context.boxsize;
            redistribute_particles(particles);

            auto counts = detail::shifted_density_fourier(
                particles.get_particles_ptr(), particles.get_npart(), std::array<double, 3>{}, settings, unused);
            FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(counts, r.pofk_counts);
            {
                double k2;
                std::array<double, 3> k;
                for (auto && index : delta.get_fourier_range()) {
                    delta.get_fourier_wavevector_and_norm2_by_index(index, k, k2);
                    if (k2 > 0.0)
                        counts.set_fourier_from_index(index,
                                                      counts.get_fourier_from_index(index) +
                                                          delta.get_fourier_from_index(index) *
                                                              FML::GRID::FloatType(B / k2));
                }
            }
            FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(counts, r.pofk_newtonian);
            for (auto * p : {&r.pofk, &r.pofk_counts, &r.pofk_newtonian})
                p->scale(context.boxsize);
            return r;
        }

        inline void
        write_newtonian_gauge(const std::string & filename, const NewtonianGaugeResult & r, const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "# Omega_m(a) = " << r.Omega_m << ", growth rate f = " << r.growth_rate
                   << ", aH/c (h/Mpc) = " << r.hubble_scale_hmpc
                   << "\n# rms displacement per component (Mpc/h) = " << r.rms_displacement_mpch
                   << "\n# P (Mpc/h)^3, nothing subtracted: the simulation, the count of the particles at the positions of the "
                      "Newtonian gauge, the density in the Newtonian gauge\n"
                   << "#  k (h/Mpc)   modes   P   P_counts   P_newtonian\n"
                   << std::setprecision(10);
                for (int i = 0; i < r.pofk.n; i++) {
                    for (double v : {double(r.pofk.kbin[i]),
                                     double(r.pofk.count[i]),
                                     double(r.pofk.pofk[i]),
                                     double(r.pofk_counts.pofk[i]),
                                     double(r.pofk_newtonian.pofk[i])})
                        fp << std::setw(18) << v << " ";
                    fp << "\n";
                }
            });
        }

    } // namespace ANALYSIS
} // namespace FML
#endif
