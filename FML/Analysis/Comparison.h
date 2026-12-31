#ifndef FML_ANALYSIS_COMPARISON_H
#define FML_ANALYSIS_COMPARISON_H

#include <FML/Analysis/AnalysisContext.h>
#include <FML/Analysis/AnalysisGrid.h>
#include <FML/Analysis/HybridBias.h>
#include <FML/Analysis/Output.h>
#include <FML/Analysis/ParticleUtils.h>
#include <FML/Analysis/PowerSpectrum.h>
#include <FML/ComputePowerSpectra/ComputePowerSpectrum.h>
#include <FML/Interpolation/ParticleGridInterpolation.h>
#include <FML/MPIParticles/MPIParticles.h>
#include <FML/ParticleTypes/ReflectOnParticleMethods.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

//=============================================================================
// Comparison of two particle sets with the same initial phases (a simulation and a reference), which may have
// different particle numbers:
//   - the power spectra P and P_ref, the cross spectrum P_x, P / P_ref - 1 and 1 - r^2, r = P_x / sqrt(P P_ref), in
//     the same bins and from the same mesh;
//   - (particles = true) the particles matched by their lattice point: rms, largest difference and correlation of the
//     displacements and the velocities.
//
// The lattice offset. Two codes may put the initial lattice at different positions in the cell, and lattices with
// different spacings that start in the middle of a cell are not aligned. This is a translation of the whole
// simulation, and would destroy the correlation. With lattice_offset = true the mean of x - q over all the particles
// (q = i / N, the lattice point from the ID) is subtracted from each set before the comparison. The mean displacement
// of a periodic box is zero (no k = 0 mode), so this is the offset of the lattice (+ any net drift).
//
// The lattice point from the ID: id - (the smallest ID) = (ix N + iy) N + iz, or with id_tile = T > 0 the order of
// 2LPTic, which tiles a T^3 block: ((tx M + ty) M + tz) T^3 + (ix T + iy) T + iz with M = N / T.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys compare_<name>
        struct ComparisonSettings {
            static constexpr const char * prefix = "compare_";
            std::string reference_snapshot;
            std::string reference_format;
            double reference_length_unit_mpch;
            int nmesh;
            bool interlacing;
            std::string density_assignment_method;
            int nbins;
            bool log_binning;
            bool lattice_offset;
            bool particles;
            int id_tile;
            int reference_id_tile;
            bool use_reference_velocities;

            ComparisonSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("reference_snapshot", reference_snapshot, std::string(""), "File prefix of the reference snapshot");
                f("reference_format",
                  reference_format,
                  std::string(""),
                  "gadget or gadget_hdf5 (empty: the format of the snapshot)");
                f("reference_length_unit_mpch",
                  reference_length_unit_mpch,
                  1.0,
                  "The length unit of the reference snapshot in Mpc/h (0.001 for kpc/h)");
                f("nmesh", nmesh, 256, "Grid size");
                f("interlacing", interlacing, true, "Use interlaced grids to reduce aliasing");
                f("density_assignment_method",
                  density_assignment_method,
                  std::string("CIC"),
                  "Density assignment method (NGP, CIC, TSC, PCS, PQS)");
                f("nbins", nbins, 0, "Number of k-bins (0: nmesh/2 linear bins of width 2pi/Box from 2pi/Box)");
                f("log_binning", log_binning, false, "Logarithmic bins (nbins > 0) from 2pi/Box to the Nyquist k");
                f("lattice_offset",
                  lattice_offset,
                  true,
                  "Subtract the offset of the particle lattice (from the IDs) of each snapshot");
                f("particles", particles, false, "Also compare the particles one by one (matched by lattice point)");
                f("id_tile", id_tile, 0, "0: IDs in lattice order; T: 2LPTic order, blocks of T^3 (often 64)");
                f("reference_id_tile", reference_id_tile, 0, "The same for the reference snapshot");
                f("use_reference_velocities",
                  use_reference_velocities,
                  false,
                  "Before all measurements, give every particle the velocity of its partner in the reference (matched by "
                  "lattice point; the same number of particles), e.g. to see whether positions or velocities are at fault");
            }

            void validate() const {
                detail::validate_spectrum_settings(prefix, nmesh, nbins, density_assignment_method);
                if (reference_snapshot.empty())
                    throw std::runtime_error("compare = true needs compare_reference_snapshot");
                if (reference_format != "" and reference_format != "gadget" and reference_format != "gadget_hdf5")
                    throw std::runtime_error("compare_reference_format must be empty, gadget or gadget_hdf5");
                if (not(reference_length_unit_mpch > 0.0))
                    throw std::runtime_error("compare_reference_length_unit_mpch must be positive");
                if (id_tile < 0 or reference_id_tile < 0)
                    throw std::runtime_error("compare_id_tile and compare_reference_id_tile must be >= 0");
            }
        };

        /// Differences of a vector (all three components together) between matched particles
        struct VectorComparison {
            double rms{0.0};           // 3D rms
            double rms_reference{0.0}; // 3D rms in the reference
            double rms_difference{0.0};
            double max_difference{0.0}; // Largest difference of a component
            double correlation{0.0};
        };

        struct ComparisonResult {
            FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> pofk{1};
            FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> pofk_reference{1};
            FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> pofk_cross{1};
            double shotnoise{0.0}, shotnoise_reference{0.0}; // (Mpc/h)^3, not subtracted
            long long int npart{0}, npart_reference{0};
            bool has_offset{false};
            std::array<double, 3> offset{}, offset_reference{}; // Units of the lattice spacing of each set
            bool has_particles{false};
            long long int nmatched{0};
            VectorComparison displacement; // Mpc/h
            VectorComparison velocity;     // km/s
        };

        namespace detail {
            /// Positions and masses only: a copy that can be shifted
            struct ComparisonParticle {
                double pos[3];
                double mass;
                double * get_pos() { return pos; }
                const double * get_pos() const { return pos; }
                double get_mass() const { return mass; }
                int get_ndim() const { return 3; }
            };

            struct MatchRecord {
                long long int lattice;
                float dx[3];
                float vel[3];
            };

            /// The lattice of a particle set: N and the smallest ID, checked against the number of particles
            struct LatticeIDs {
                long long int N{0}, first{0}, tile{0};

                std::array<long long int, 3> operator()(long long int id) const {
                    long long int i = id - first;
                    if (tile == 0)
                        return {i / (N * N), i / N % N, i % N};
                    const long long int M = N / tile, T3 = tile * tile * tile, block = i / T3;
                    i %= T3;
                    return {block / (M * M) * tile + i / (tile * tile),
                            block / M % M * tile + i / tile % tile,
                            block % M * tile + i % tile};
                }
            };

            template <class P>
            LatticeIDs lattice_ids(P * part, size_t npart, int tile, const std::string & name) {
                static_assert(FML::PARTICLE::has_get_id<P>(), "Comparison: the particles need IDs");
                long long int ntot = (long long int)npart;
                FML::SumOverTasks(&ntot);
                LatticeIDs lattice;
                lattice.N = std::llround(std::cbrt(double(ntot)));
                lattice.tile = tile;
                const std::string error = "Comparison: the " + name + " snapshot has ";
                if (lattice.N * lattice.N * lattice.N != ntot)
                    throw std::runtime_error(error + std::to_string(ntot) + " particles, not a lattice N^3 (use "
                                             "compare_lattice_offset = false and compare_particles = false)");
                if (tile > 0 and lattice.N % tile != 0)
                    throw std::runtime_error(error + "a lattice that is not a multiple of its id_tile");
                double idmin = std::numeric_limits<double>::max(), idmax = -idmin;
#ifdef USE_OMP
#pragma omp parallel for reduction(min : idmin) reduction(max : idmax)
#endif
                for (size_t i = 0; i < npart; i++) {
                    const double id = double(FML::PARTICLE::GetID(part[i])); // exact below 2^53
                    idmin = std::min(idmin, id);
                    idmax = std::max(idmax, id);
                }
                FML::MinOverTasks(&idmin);
                FML::MaxOverTasks(&idmax);
                lattice.first = (long long int)idmin;
                if (idmax - idmin + 1.0 != double(ntot))
                    throw std::runtime_error(error + "IDs from " + std::to_string((long long int)idmin) + " to " +
                                             std::to_string((long long int)idmax) + ", not N^3 consecutive numbers");
                return lattice;
            }

            /// x - q (box units, nearest periodic image)
            template <class P>
            std::array<double, 3> lattice_displacement(P & p, const LatticeIDs & lattice) {
                const auto q = lattice((long long int)FML::PARTICLE::GetID(p));
                const auto * x = FML::PARTICLE::GetPos(p);
                std::array<double, 3> d;
                for (int c = 0; c < 3; c++) {
                    d[c] = double(x[c]) - double(q[c]) / double(lattice.N);
                    d[c] -= std::floor(d[c] + 0.5);
                }
                return d;
            }

            /// The mean of x - q (box units). Collective
            template <class P>
            std::array<double, 3> mean_displacement(P * part, size_t npart, const LatticeIDs & lattice) {
                double sx = 0.0, sy = 0.0, sz = 0.0;
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : sx, sy, sz)
#endif
                for (size_t i = 0; i < npart; i++) {
                    const auto d = lattice_displacement(part[i], lattice);
                    sx += d[0];
                    sy += d[1];
                    sz += d[2];
                }
                std::array<double, 3> mean{sx, sy, sz};
                FML::SumArrayOverTasks(mean.data(), 3);
                for (auto & m : mean)
                    m /= std::pow(double(lattice.N), 3);
                return mean;
            }

            /// delta(k) of the particles shifted by -offset, window deconvolved. Collective
            template <class P, class Settings>
            AnalysisGrid<3> shifted_density_fourier(P * part,
                                                    size_t npart,
                                                    const std::array<double, 3> & offset,
                                                    const Settings & settings,
                                                    double & shotnoise) {
                std::vector<ComparisonParticle> copy(npart);
#ifdef USE_OMP
#pragma omp parallel for
#endif
                for (size_t i = 0; i < npart; i++) {
                    const auto * x = FML::PARTICLE::GetPos(part[i]);
                    for (int c = 0; c < 3; c++) {
                        double u = double(x[c]) - offset[size_t(c)];
                        u -= std::floor(u);
                        copy[i].pos[c] = u < 1.0 ? u : 0.0;
                    }
                    copy[i].mass = FML::PARTICLE::GetMass(part[i]);
                }
                FML::PARTICLE::MPIParticles<ComparisonParticle> shifted;
                shifted.create(copy, npart + npart / 20 + 16, FML::PARTICLE::Input::Local);
                std::vector<ComparisonParticle>().swap(copy);
                redistribute_particles(shifted);

                const auto & method = settings.density_assignment_method;
                const auto extra = FML::INTERPOLATION::get_extra_slices(method);
                auto delta =
                    make_analysis_grid<3>(settings.nmesh, extra.first, extra.second + (settings.interlacing ? 1 : 0));
                FML::INTERPOLATION::particles_to_fourier_grid(shifted.get_particles_ptr(),
                                                              shifted.get_npart(),
                                                              shifted.get_npart_total(),
                                                              delta,
                                                              method,
                                                              settings.interlacing);
                FML::INTERPOLATION::deconvolve_window_function_fourier<3>(delta, method);
                shotnoise = FML::CORRELATIONFUNCTIONS::particle_shotnoise(
                                shifted.get_particles_ptr(), shifted.get_npart(), shifted.get_npart_total())
                                .first;
                return delta;
            }

            /// Displacements (offset removed) and velocities of the particles on the lattice points common to both
            /// sets (every (N / Ncommon)-th in each direction), in the order of the lattice. Collective
            template <class P>
            std::vector<MatchRecord> common_lattice_records(P * part,
                                                            size_t npart,
                                                            const LatticeIDs & lattice,
                                                            const std::array<double, 3> & offset,
                                                            long long int Ncommon,
                                                            long long int first,
                                                            long long int nlocal) {
                const long long int step = lattice.N / Ncommon, n3 = Ncommon * Ncommon * Ncommon;
                const long long int per_task = (n3 + FML::NTasks - 1) / FML::NTasks;
                std::vector<std::vector<MatchRecord>> out(static_cast<size_t>(FML::NTasks));
                for (size_t i = 0; i < npart; i++) {
                    const auto q = lattice((long long int)FML::PARTICLE::GetID(part[i]));
                    if (q[0] % step or q[1] % step or q[2] % step)
                        continue;
                    MatchRecord r;
                    r.lattice = (q[0] / step * Ncommon + q[1] / step) * Ncommon + q[2] / step;
                    const auto d = lattice_displacement(part[i], lattice);
                    const auto * v = FML::PARTICLE::GetVel(part[i]);
                    for (int c = 0; c < 3; c++) {
                        r.dx[c] = float(d[size_t(c)] - offset[size_t(c)]);
                        r.vel[c] = float(v[c]);
                    }
                    out[size_t(r.lattice / per_task)].push_back(r);
                }
                const auto received = exchange_records(out);
                std::vector<std::vector<MatchRecord>>().swap(out);
                std::vector<MatchRecord> sorted(static_cast<size_t>(nlocal));
                std::vector<char> found(static_cast<size_t>(nlocal), 0);
                long long int bad = 0;
                for (const auto & r : received) {
                    char & f = found[size_t(r.lattice - first)];
                    bad += f;
                    f = 1;
                    sorted[size_t(r.lattice - first)] = r;
                }
                for (char f : found)
                    bad += f == 0;
                FML::SumOverTasks(&bad);
                if (bad > 0)
                    throw std::runtime_error("Comparison: " + std::to_string(bad) +
                                             " lattice points do not have exactly one particle (IDs)");
                return sorted;
            }

            /// Compare the vectors get(a), get(b) (float[3]) of matched records, times unit. Collective
            template <class Get>
            VectorComparison compare_vectors(const std::vector<MatchRecord> & a,
                                             const std::vector<MatchRecord> & b,
                                             long long int ntot,
                                             double unit,
                                             Get && get) {
                double aa = 0.0, bb = 0.0, ab = 0.0, dd = 0.0, dmax = 0.0;
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : aa, bb, ab, dd) reduction(max : dmax)
#endif
                for (size_t i = 0; i < a.size(); i++) {
                    const float *x = get(a[i]), *y = get(b[i]);
                    for (int c = 0; c < 3; c++) {
                        const double u = x[c], v = y[c];
                        double d = u - v;
                        aa += u * u;
                        bb += v * v;
                        ab += u * v;
                        dd += d * d;
                        dmax = std::max(dmax, std::abs(d));
                    }
                }
                std::array<double, 4> sum{aa, bb, ab, dd};
                FML::SumArrayOverTasks(sum.data(), 4);
                FML::MaxOverTasks(&dmax);
                VectorComparison r;
                r.rms = unit * std::sqrt(sum[0] / double(ntot));
                r.rms_reference = unit * std::sqrt(sum[1] / double(ntot));
                r.rms_difference = unit * std::sqrt(sum[3] / double(ntot));
                r.max_difference = unit * dmax;
                r.correlation = sum[0] > 0.0 and sum[1] > 0.0 ? sum[2] / std::sqrt(sum[0] * sum[1]) : 0.0;
                return r;
            }
        } // namespace detail

        /// Give every particle the velocity of the particle at the same lattice point in the reference. Both sets need the
        /// same number of particles and the same velocity unit. Collective
        template <class P, class Q>
        void use_reference_velocities(P * part,
                                      size_t npart,
                                      Q * reference,
                                      size_t npart_reference,
                                      const ComparisonSettings & settings) {
            struct Request {
                long long int lattice;
                long long int index;
                int task;
            };
            struct Answer {
                long long int index;
                float vel[3];
            };
            const auto lattice = detail::lattice_ids(part, npart, settings.id_tile, "input");
            const auto lattice_reference =
                detail::lattice_ids(reference, npart_reference, settings.reference_id_tile, "reference");
            const long long int N = lattice.N;
            if (lattice_reference.N != N)
                throw std::runtime_error("compare_use_reference_velocities: the snapshots have different numbers of "
                                         "particles");
            const long long int n3 = N * N * N, per_task = (n3 + FML::NTasks - 1) / FML::NTasks;
            const long long int first = std::min(n3, per_task * FML::ThisTask);
            const long long int nlocal = std::min(n3, first + per_task) - first;
            const auto velocities = detail::common_lattice_records(
                reference, npart_reference, lattice_reference, std::array<double, 3>{}, N, first, nlocal);

            std::vector<std::vector<Request>> requests(static_cast<size_t>(FML::NTasks));
            for (size_t i = 0; i < npart; i++) {
                const auto q = lattice((long long int)FML::PARTICLE::GetID(part[i]));
                const long long int l = (q[0] * N + q[1]) * N + q[2];
                requests[size_t(l / per_task)].push_back({l, (long long int)i, FML::ThisTask});
            }
            const auto received = detail::exchange_records(requests);
            std::vector<std::vector<Request>>().swap(requests);
            std::vector<std::vector<Answer>> answers(static_cast<size_t>(FML::NTasks));
            for (const auto & r : received) {
                const float * v = velocities[size_t(r.lattice - first)].vel;
                answers[size_t(r.task)].push_back({r.index, {v[0], v[1], v[2]}});
            }
            for (const auto & a : detail::exchange_records(answers)) {
                auto * v = FML::PARTICLE::GetVel(part[a.index]);
                for (int c = 0; c < 3; c++)
                    v[c] = a.vel[c];
            }
        }

        /// Compare particles with a reference (positions in box units). Neither set is changed. Collective
        template <class P, class Q>
        ComparisonResult compare_particles(P * part,
                                           size_t npart,
                                           Q * reference,
                                           size_t npart_reference,
                                           const ComparisonSettings & settings,
                                           const AnalysisContext & context) {
            settings.validate();
            ComparisonResult out;
            out.npart = (long long int)npart;
            out.npart_reference = (long long int)npart_reference;
            FML::SumOverTasks(&out.npart);
            FML::SumOverTasks(&out.npart_reference);
            if (out.npart == 0 or out.npart_reference == 0)
                throw std::runtime_error("Comparison: no particles");

            std::array<double, 3> offset{}, offset_reference{};
            detail::LatticeIDs lattice, lattice_reference;
            if (settings.lattice_offset or settings.particles) {
                lattice = detail::lattice_ids(part, npart, settings.id_tile, "input");
                lattice_reference =
                    detail::lattice_ids(reference, npart_reference, settings.reference_id_tile, "reference");
            }
            if (settings.lattice_offset) {
                offset = detail::mean_displacement(part, npart, lattice);
                offset_reference = detail::mean_displacement(reference, npart_reference, lattice_reference);
                out.has_offset = true;
                for (size_t c = 0; c < 3; c++) {
                    out.offset[c] = offset[c] * double(lattice.N);
                    out.offset_reference[c] = offset_reference[c] * double(lattice_reference.N);
                }
            }

            {
                const auto delta = detail::shifted_density_fourier(part, npart, offset, settings, out.shotnoise);
                const auto delta_reference = detail::shifted_density_fourier(
                    reference, npart_reference, offset_reference, settings, out.shotnoise_reference);
                const auto binning = detail::make_binning<3>(settings.nmesh, settings.nbins, settings.log_binning);
                out.pofk = out.pofk_reference = out.pofk_cross = binning;
                FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(delta, out.pofk);
                FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(delta_reference, out.pofk_reference);
                FML::CORRELATIONFUNCTIONS::bin_up_cross_power_spectrum<3>(delta, delta_reference, out.pofk_cross);
                for (auto * p : {&out.pofk, &out.pofk_reference, &out.pofk_cross})
                    p->scale(context.boxsize);
                const double volume = std::pow(context.boxsize, 3);
                out.shotnoise *= volume;
                out.shotnoise_reference *= volume;
            }

            if (settings.particles) {
                const long long int N = std::min(lattice.N, lattice_reference.N);
                if (lattice.N % N != 0 or lattice_reference.N % N != 0)
                    throw std::runtime_error("compare_particles: one lattice must be a multiple of the other (" +
                                             std::to_string(lattice.N) + " and " +
                                             std::to_string(lattice_reference.N) + ")");
                const long long int n3 = N * N * N, per_task = (n3 + FML::NTasks - 1) / FML::NTasks;
                const long long int first = std::min(n3, per_task * FML::ThisTask);
                const long long int nlocal = std::min(n3, first + per_task) - first;
                const auto a = detail::common_lattice_records(part, npart, lattice, offset, N, first, nlocal);
                const auto b = detail::common_lattice_records(
                    reference, npart_reference, lattice_reference, offset_reference, N, first, nlocal);
                out.has_particles = true;
                out.nmatched = n3;
                out.displacement = detail::compare_vectors(
                    a, b, n3, context.boxsize, [](const detail::MatchRecord & r) { return r.dx; });
                out.velocity = detail::compare_vectors(
                    a, b, n3, context.velocity_to_kms, [](const detail::MatchRecord & r) { return r.vel; });
            }
            return out;
        }

        /// Write k (h/Mpc), P, P_ref, P_x ((Mpc/h)^3), P/P_ref - 1, 1 - r^2 and the number of modes; the offsets, shot
        /// noise and particle comparison in the header. Collective
        inline void
        write_comparison(const std::string & filename, const ComparisonResult & r, const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "# Particles = " << r.npart << ", reference = " << r.npart_reference << "\n";
                fp << "# Shotnoise (not subtracted) (Mpc/h)^3 = " << r.shotnoise << ", reference = "
                   << r.shotnoise_reference << "\n";
                if (r.has_offset)
                    fp << "# LatticeOffset (subtracted, lattice spacings) = " << r.offset[0] << " " << r.offset[1] << " "
                       << r.offset[2] << ", reference = " << r.offset_reference[0] << " " << r.offset_reference[1] << " "
                       << r.offset_reference[2] << "\n";
                if (r.has_particles) {
                    fp << "# MatchedParticles = " << r.nmatched << "\n";
                    auto line = [&](const char * name, const VectorComparison & v) {
                        fp << "# " << name << ": rms = " << v.rms << " rms_reference = " << v.rms_reference
                           << " rms_difference = " << v.rms_difference << " max_difference = " << v.max_difference
                           << " 1-correlation = " << 1.0 - v.correlation << "\n";
                    };
                    line("Displacement (Mpc/h)", r.displacement);
                    line("Velocity (km/s)", r.velocity);
                }
                fp << "#  k (h/Mpc)       P (Mpc/h)^3   Pref (Mpc/h)^3   Pcross (Mpc/h)^3   P/Pref-1   1-r^2   modes\n";
                for (int i = 0; i < r.pofk.n; i++) {
                    const double p = r.pofk.pofk[i], q = r.pofk_reference.pofk[i], x = r.pofk_cross.pofk[i];
                    const bool ok = p > 0.0 and q > 0.0;
                    for (double v : {double(r.pofk.kbin[i]),
                                     p,
                                     q,
                                     x,
                                     ok ? p / q - 1.0 : 0.0,
                                     ok ? 1.0 - x * x / (p * q) : 0.0,
                                     double(r.pofk.count[i])})
                        fp << std::setw(18) << v << " ";
                    fp << "\n";
                }
            });
        }

    } // namespace ANALYSIS
} // namespace FML
#endif
