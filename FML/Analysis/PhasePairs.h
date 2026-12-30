#ifndef FML_ANALYSIS_PHASEPAIRS_H
#define FML_ANALYSIS_PHASEPAIRS_H

#include <FML/Analysis/Comparison.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

//=============================================================================
// The first- and second-order parts of the motion, from two simulations whose initial fields differ only in sign
// (delta and -delta). With Psi = x - q of the same particle in the two simulations
//
//   Psi_odd  = (Psi_+ - Psi_-) / 2 = first order + third order + ...
//   Psi_even = (Psi_+ + Psi_-) / 2 = second order + fourth order + ...
//
// and the same for the velocities. Compared with a reference pair (many steps, or a better force) this shows
// which order an integrator gets wrong: a wrong second order is hidden in the power spectrum below the first.
//
// The spectra are those of the displacement on the lattice of the particles, sum_c |Psi_c(k)|^2; there is no
// particle-mesh assignment. The mean over the box (the offset of the lattice) is removed.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys phasepair_<name>
        struct PhasePairSettings {
            static constexpr const char * prefix = "phasepair_";
            std::string opposite_snapshot;
            std::string reference_snapshot;
            std::string reference_opposite_snapshot;
            int nbins;
            bool log_binning;
            int id_tile;

            PhasePairSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("opposite_snapshot",
                  opposite_snapshot,
                  std::string(""),
                  "The snapshot of the same simulation with the opposite sign of the initial field");
                f("reference_snapshot",
                  reference_snapshot,
                  std::string(""),
                  "A reference for snapshot_input (empty: only the spectra of the two orders)");
                f("reference_opposite_snapshot",
                  reference_opposite_snapshot,
                  std::string(""),
                  "The reference with the opposite sign of the initial field");
                f("nbins", nbins, 0, "Number of k-bins (0: N/2 linear bins of width 2pi/Box, N^3 particles)");
                f("log_binning", log_binning, false, "Logarithmic bins (nbins > 0) from 2pi/Box to the Nyquist k");
                f("id_tile", id_tile, 0, "The order of the IDs of the snapshots, as compare_id_tile");
            }

            void validate() const {
                if (opposite_snapshot.empty())
                    throw std::runtime_error("phasepair = true needs phasepair_opposite_snapshot");
                if (reference_snapshot.empty() != reference_opposite_snapshot.empty())
                    throw std::runtime_error("phasepair_reference_snapshot and phasepair_reference_opposite_snapshot: "
                                             "give both or none");
                if (nbins < 0 or (log_binning and nbins == 0))
                    throw std::runtime_error("phasepair_nbins must be >= 0, and > 0 with phasepair_log_binning");
                if (id_tile < 0)
                    throw std::runtime_error("phasepair_id_tile must be >= 0");
            }
        };

        /// The displacements (box units) and velocities (code units) of one snapshot on its lattice, slab by slab
        struct LatticeMotion {
            int N{0};
            std::vector<detail::MatchRecord> records; // This task's slab, in the order of the lattice
        };

        struct PhasePairResult {
            using Binning = FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3>;
            struct Part {
                std::string name;
                double unit{1.0}; // To Mpc/h or km/s
                double rms{0.0}, rms_reference{0.0}, rms_difference{0.0}; // Of the 3D vector, in that unit
                Binning pofk{1}, pofk_reference{1}, pofk_difference{1};   // unit^2 (Mpc/h)^3
            };
            std::vector<Part> parts; // Displacement odd, even; velocity odd, even
            bool has_reference{false};
            int N{0};
        };

        /// Collective. The number of tasks must divide N
        template <class P>
        LatticeMotion lattice_motion(P * part, size_t npart, int id_tile, const std::string & name) {
            const auto lattice = detail::lattice_ids(part, npart, id_tile, name);
            if (lattice.N % FML::NTasks != 0)
                throw std::runtime_error("phasepair: the number of tasks must divide N = " + std::to_string(lattice.N) +
                                         " (N^3 particles)");
            const auto mean = detail::mean_displacement(part, npart, lattice);
            const long long int nlocal = lattice.N / FML::NTasks * lattice.N * lattice.N;
            LatticeMotion out;
            out.N = int(lattice.N);
            out.records = detail::common_lattice_records(
                part, npart, lattice, mean, lattice.N, nlocal * FML::ThisTask, nlocal);
            return out;
        }

        namespace detail {
            /// Sum over the components of the spectra of get(i, c), a vector field on the lattice; its 3D rms. Collective
            template <class Get>
            double vector_spectrum(int N, FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> & pofk, Get && get) {
                double sum = 0.0;
                std::vector<double> total(static_cast<size_t>(pofk.n), 0.0);
                for (int c = 0; c < 3; c++) {
                    auto grid = make_analysis_grid<3>(N);
                    const int nx = int(grid.get_local_nx());
                    // The mean (of the velocities; that of the displacements is zero already)
                    double mean = 0.0;
                    const size_t nlocal = size_t(nx) * size_t(N) * size_t(N);
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : mean)
#endif
                    for (size_t i = 0; i < nlocal; i++)
                        mean += get(i, c);
                    FML::SumOverTasks(&mean);
                    mean /= std::pow(double(N), 3);
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : sum)
#endif
                    for (int ix = 0; ix < nx; ix++)
                        for (int iy = 0; iy < N; iy++)
                            for (int iz = 0; iz < N; iz++) {
                                const double v = get((size_t(ix) * size_t(N) + size_t(iy)) * size_t(N) + size_t(iz), c) - mean;
                                sum += v * v;
                                grid.set_real({ix, iy, iz}, FML::GRID::FloatType(v));
                            }
                    grid.fftw_r2c();
                    auto one = pofk;
                    FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(grid, one);
                    for (int i = 0; i < pofk.n; i++)
                        total[size_t(i)] += one.pofk[i];
                    if (c == 2) {
                        pofk = one;
                        for (int i = 0; i < pofk.n; i++)
                            pofk.pofk[i] = total[size_t(i)];
                    }
                }
                FML::SumOverTasks(&sum);
                return std::sqrt(sum / std::pow(double(N), 3));
            }
        } // namespace detail

        /// plus, minus: the two signs; reference_plus and reference_minus may be empty (N = 0). Collective
        inline PhasePairResult measure_phase_pairs(const LatticeMotion & plus,
                                                   const LatticeMotion & minus,
                                                   const LatticeMotion & reference_plus,
                                                   const LatticeMotion & reference_minus,
                                                   const PhasePairSettings & settings,
                                                   const AnalysisContext & context) {
            PhasePairResult out;
            out.N = plus.N;
            out.has_reference = reference_plus.N > 0;
            if (minus.N != plus.N or
                (out.has_reference and (reference_plus.N != plus.N or reference_minus.N != plus.N)))
                throw std::runtime_error("phasepair: the snapshots have different numbers of particles");
            // Half the sum or difference of the two signs
            auto part = [](const LatticeMotion & p, const LatticeMotion & m, bool velocity, double sign, size_t i, int c) {
                const auto &a = p.records[i], &b = m.records[i];
                return velocity ? 0.5 * (double(a.vel[c]) + sign * double(b.vel[c])) :
                                  0.5 * (double(a.dx[c]) + sign * double(b.dx[c]));
            };
            for (bool velocity : {false, true})
                for (double sign : {-1.0, 1.0}) {
                    PhasePairResult::Part r;
                    r.name = std::string(velocity ? "velocity" : "displacement") + (sign < 0.0 ? "_odd" : "_even");
                    r.unit = velocity ? context.velocity_to_kms : context.boxsize;
                    r.pofk = r.pofk_reference = r.pofk_difference =
                        detail::make_binning<3>(out.N, settings.nbins, settings.log_binning);
                    auto a = [&](size_t i, int c) { return part(plus, minus, velocity, sign, i, c); };
                    auto b = [&](size_t i, int c) {
                        return part(reference_plus, reference_minus, velocity, sign, i, c);
                    };
                    r.rms = r.unit * detail::vector_spectrum(out.N, r.pofk, a);
                    if (out.has_reference) {
                        r.rms_reference = r.unit * detail::vector_spectrum(out.N, r.pofk_reference, b);
                        r.rms_difference = r.unit * detail::vector_spectrum(
                                                        out.N, r.pofk_difference, [&](size_t i, int c) {
                                                            return a(i, c) - b(i, c);
                                                        });
                    }
                    for (auto * p : {&r.pofk, &r.pofk_reference, &r.pofk_difference}) {
                        p->scale(context.boxsize);
                        for (int i = 0; i < p->n; i++)
                            p->pofk[i] *= r.unit * r.unit;
                    }
                    out.parts.push_back(std::move(r));
                }
            return out;
        }

        /// k, modes, and for each part P; with a reference also P_ref, sqrt(P / P_ref) - 1 and sqrt(P_diff / P_ref)
        inline void
        write_phase_pairs(const std::string & filename, const PhasePairResult & r, const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "# Lattice N = " << r.N << ". odd = (+ - -)/2: first order; even = (+ + -)/2: second order\n";
                fp << "# Units: displacement Mpc/h, velocity km/s; P: unit^2 (Mpc/h)^3, summed over the components\n";
                for (const auto & p : r.parts) {
                    fp << "# " << p.name << ": rms = " << p.rms;
                    if (r.has_reference)
                        fp << " rms_reference = " << p.rms_reference << " rms_difference = " << p.rms_difference;
                    fp << "\n";
                }
                fp << "#  k (h/Mpc)   modes   then for " << r.parts.size() << " parts: P"
                   << (r.has_reference ? "   P_ref   sqrt(P/P_ref)-1   sqrt(P_difference/P_ref)" : "") << "\n";
                const auto & first = r.parts.front().pofk;
                for (int i = 0; i < first.n; i++) {
                    auto col = [&](double v) { fp << std::setw(15) << v << " "; };
                    col(first.kbin[i]);
                    col(first.count[i]);
                    for (const auto & p : r.parts) {
                        col(p.pofk.pofk[i]);
                        if (not r.has_reference)
                            continue;
                        const double ref = p.pofk_reference.pofk[i];
                        col(ref);
                        col(ref > 0.0 ? std::sqrt(p.pofk.pofk[i] / ref) - 1.0 : 0.0);
                        col(ref > 0.0 ? std::sqrt(p.pofk_difference.pofk[i] / ref) : 0.0);
                    }
                    fp << "\n";
                }
            });
        }
    } // namespace ANALYSIS
} // namespace FML
#endif
