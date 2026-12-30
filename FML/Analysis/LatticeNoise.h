#ifndef FML_ANALYSIS_LATTICENOISE_H
#define FML_ANALYSIS_LATTICENOISE_H

#include <FML/Analysis/Comparison.h>

//=============================================================================
// The shot noise of particles that started on a lattice. It is far below
// 1/n until the structures the particles sample have become non-linear, so it has to be measured:
//   - the true noise of a sparser particle set: every step-th particle in each direction (a sublattice S, 1 in step^3)
//     against all the particles F of the same simulation, <|delta_S - delta_F|^2>;
//   - an estimate that needs no denser set: the two halves A, B of a checkerboard, <|delta_A - delta_B|^2> / 4, given
//     for the sublattice (to compare with the true noise) and for all the particles.
// Not for a glass: all of its particles together have little noise, but a part of them does not (a part of a glass is not
// a glass), so that both numbers are far too large.
// IDs: as for the comparison with a reference (Comparison.h).
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys shotnoise_<name>
        struct LatticeNoiseSettings {
            static constexpr const char * prefix = "shotnoise_";
            int nmesh;
            bool interlacing;
            std::string density_assignment_method;
            int nbins;
            bool log_binning;
            int step;
            int id_tile;

            LatticeNoiseSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("nmesh", nmesh, 256, "Grid size");
                f("interlacing", interlacing, true, "Use interlaced grids to reduce aliasing");
                f("density_assignment_method",
                  density_assignment_method,
                  std::string("PCS"),
                  "Density assignment method (NGP, CIC, TSC, PCS, PQS)");
                f("nbins", nbins, 0, "Number of k-bins (0: nmesh/2 linear bins of width 2pi/Box from 2pi/Box)");
                f("log_binning", log_binning, false, "Logarithmic bins (nbins > 0) from 2pi/Box to the Nyquist k");
                f("step", step, 2, "The sublattice: every step-th particle in each direction");
                f("id_tile", id_tile, 0, "0: IDs in lattice order; T: 2LPTic order, blocks of T^3 (often 64)");
            }

            void validate() const {
                detail::validate_spectrum_settings(prefix, nmesh, nbins, density_assignment_method);
                if (step < 2)
                    throw std::runtime_error("shotnoise_step must be at least 2");
                if (id_tile < 0)
                    throw std::runtime_error("shotnoise_id_tile must be >= 0");
            }
        };

        struct LatticeNoise {
            FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> pofk{1}; // All the particles, nothing subtracted
            std::vector<double> pofk_sub, noise_sub, checkerboard_sub, checkerboard; // (Mpc/h)^3
            double poisson{0.0}, poisson_sub{0.0};                                   // 1/n, (Mpc/h)^3
        };

        /// Collective
        template <class P>
        LatticeNoise
        measure_lattice_noise(P * part, size_t npart, const LatticeNoiseSettings & settings, const AnalysisContext & context) {
            settings.validate();
            const auto lattice = detail::lattice_ids(part, npart, settings.id_tile, "input");
            const long long int step = settings.step;
            if (lattice.N % (2 * step) != 0)
                throw std::runtime_error("shotnoise: the lattice (" + std::to_string(lattice.N) +
                                         "^3) must be a multiple of 2 shotnoise_step");
            const auto binning = detail::make_binning<3>(settings.nmesh, settings.nbins, settings.log_binning);
            // delta(k) of the particles with keep(lattice point)
            auto density = [&](auto && keep) {
                std::vector<detail::ComparisonParticle> some;
                for (size_t i = 0; i < npart; i++) {
                    if (not keep(lattice((long long int)FML::PARTICLE::GetID(part[i]))))
                        continue;
                    const auto * x = FML::PARTICLE::GetPos(part[i]);
                    some.push_back({{double(x[0]), double(x[1]), double(x[2])}, 1.0});
                }
                double unused;
                return detail::shifted_density_fourier(
                    some.data(), some.size(), std::array<double, 3>{}, settings, unused);
            };
            using Point = std::array<long long int, 3>;
            auto power = [&](const auto & a, const auto & b) {
                auto p = binning;
                if (&a == &b)
                    FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(a, p);
                else
                    FML::CORRELATIONFUNCTIONS::bin_up_cross_power_spectrum<3>(a, b, p);
                p.scale(context.boxsize);
                return p;
            };
            // <|a - b|^2>
            auto difference = [&](const auto & a, const auto & b) {
                const auto aa = power(a, a), bb = power(b, b), ab = power(a, b);
                std::vector<double> d;
                for (int i = 0; i < aa.n; i++)
                    d.push_back(aa.pofk[i] + bb.pofk[i] - 2.0 * ab.pofk[i]);
                return d;
            };
            auto in_sub = [&](const Point & q) { return q[0] % step == 0 and q[1] % step == 0 and q[2] % step == 0; };

            LatticeNoise out;
            {
                const auto full = density([](const Point &) { return true; });
                const auto sub = density(in_sub);
                out.pofk = power(full, full);
                const auto p = power(sub, sub);
                for (int i = 0; i < p.n; i++)
                    out.pofk_sub.push_back(p.pofk[i]);
                out.noise_sub = difference(sub, full);
            }
            auto checkerboard = [&](long long int s) {
                auto half = [&](int parity) {
                    return density([&, parity](const Point & q) {
                        return q[0] % s == 0 and q[1] % s == 0 and q[2] % s == 0 and
                               (q[0] / s + q[1] / s + q[2] / s) % 2 == parity;
                    });
                };
                const auto a = half(0), b = half(1);
                auto d = difference(a, b);
                for (auto & x : d)
                    x *= 0.25;
                return d;
            };
            out.checkerboard_sub = checkerboard(step);
            out.checkerboard = checkerboard(1);
            out.poisson = std::pow(context.boxsize / double(lattice.N), 3);
            out.poisson_sub = out.poisson * double(step * step * step);
            return out;
        }

        inline void
        write_lattice_noise(const std::string & filename, const LatticeNoise & r, const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "# 1/n (Mpc/h)^3 = " << r.poisson << ", of the sublattice = " << r.poisson_sub << "\n"
                   << "# All in (Mpc/h)^3, nothing subtracted. Noise_sub: <|delta_sub - delta|^2>; Checkerboard: "
                      "<|delta_A - delta_B|^2>/4\n"
                   << "#  k (h/Mpc)   modes   P   P_sub   Noise_sub   Checkerboard_sub   Checkerboard\n";
                for (int i = 0; i < r.pofk.n; i++) {
                    const size_t j = size_t(i);
                    for (double v : {double(r.pofk.kbin[i]),
                                     double(r.pofk.count[i]),
                                     double(r.pofk.pofk[i]),
                                     r.pofk_sub[j],
                                     r.noise_sub[j],
                                     r.checkerboard_sub[j],
                                     r.checkerboard[j]})
                        fp << std::setw(18) << v << " ";
                    fp << "\n";
                }
            });
        }

    } // namespace ANALYSIS
} // namespace FML
#endif
