#ifndef FML_ANALYSIS_BULKVELOCITIES_H
#define FML_ANALYSIS_BULKVELOCITIES_H

#include <FML/Analysis/Halos.h>
#include <FML/Analysis/Images.h>
#include <FML/Analysis/PowerSpectrum.h>
#include <FML/FriendsOfFriends/FoF.h>
#include <FML/FriendsOfFriends/RelaxedFoF.h>
#include <FML/Interpolation/ParticleGridInterpolation.h>
#include <FML/Smoothing/SmoothingFourier.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

//=============================================================================
// Redshift-space multipoles of the particles without the virial motions, in two ways:
//   - halos: each particle in a (relaxed) FoF halo gets the mean velocity of the halo, the others keep their own. This is the
//     "central distortion" of the hybrid bias model in redshift space of Pellejero-Ibanez et al. (arXiv:2109.08699),
//     who take the velocity of the main subhalo;
//   - smoothing: each particle gets the mass-weighted velocity field smoothed over R, at its position:
//     v_R(x) = [W_R * (rho v)](x) / [W_R * rho](x).
// The positions in real space are unchanged. The Finger-of-God damping is then added in the model.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys bulkvelocity_<name>
        struct BulkVelocitySettings {
            static constexpr const char * prefix = "bulkvelocity_";
            std::vector<double> halo_mass_min;
            std::vector<double> smoothing_mpch;
            std::string smoothing_filter;
            int smoothing_nmesh;

            BulkVelocitySettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("halo_mass_min",
                  halo_mass_min,
                  std::vector<double>{0.0},
                  "The velocity of the halo for particles in FoF halos (settings fof_) above this mass (Msun/h), one "
                  "measurement for each; empty: not done");
                f("smoothing_mpch",
                  smoothing_mpch,
                  std::vector<double>{},
                  "The velocity field smoothed over these radii (Mpc/h) for all particles, one measurement for each");
                f("smoothing_filter", smoothing_filter, std::string("gaussian"), "gaussian (exp(-k^2R^2/2)) or tophat");
                f("smoothing_nmesh", smoothing_nmesh, 512, "Grid of the smoothing (cells well below the radius)");
            }

            void validate() const {
                if (halo_mass_min.empty() and smoothing_mpch.empty())
                    throw std::runtime_error("bulkvelocity: give bulkvelocity_halo_mass_min or bulkvelocity_smoothing_mpch");
                for (double m : halo_mass_min)
                    if (not(m >= 0.0))
                        throw std::runtime_error("bulkvelocity_halo_mass_min must be >= 0");
                for (double r : smoothing_mpch)
                    if (not(r > 0.0))
                        throw std::runtime_error("bulkvelocity_smoothing_mpch must be positive");
                if (smoothing_filter != "gaussian" and smoothing_filter != "tophat")
                    throw std::runtime_error("bulkvelocity_smoothing_filter must be gaussian or tophat");
                if (smoothing_nmesh < 2)
                    throw std::runtime_error("bulkvelocity_smoothing_nmesh must be at least 2");
            }
        };

        /// A particle with its own velocity and that of its halo; get_vel is the one for redshift space
        struct BulkVelocityParticle {
            double pos[3];
            float vel[3], own[3], halo[3];
            float mass, halo_mass; // halo_mass in Msun/h, < 0 outside halos
            size_t fofid;
            long long int tag; // Anything the caller wants to know the particle by
            double * get_pos() { return pos; }
            const double * get_pos() const { return pos; }
            float * get_vel() { return vel; }
            const float * get_vel() const { return vel; }
            double get_mass() const { return mass; }
            void set_fofid(size_t id) { fofid = id; }
            size_t get_fofid() const { return fofid; }
            constexpr int get_ndim() const { return 3; }
        };

        struct BulkVelocityMultipoles {
            std::string name;                 // halo<i> or smooth<i>
            std::string description;
            double changed{0.0};              // Fraction of the particles with a new velocity
            double sigma_own{0.0}, sigma{0.0}; // rms velocity in one dimension before and after, km/s
            std::vector<FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3>> pell;
        };

        namespace detail {
            /// The velocities of the halos for the particles in them (halo and halo_mass). Collective
            inline void find_halo_velocities(FML::PARTICLE::MPIParticles<BulkVelocityParticle> & particles,
                                             const HaloSettings & fof,
                                             const AnalysisContext & context) {
                struct Halo {
                    size_t id;
                    double vel[3], mass;
                };
                std::vector<Halo> halos;
                auto add = [&](const auto & groups) {
                    for (const auto & g : groups)
                        halos.push_back({size_t(g.id), {g.vel[0], g.vel[1], g.vel[2]}, g.mass * context.mass_to_msunh});
                };
                const double buffer = fof.buffer_length_mpch / context.boxsize;
                if (fof.relaxed) {
                    add(FML::FOF::RelaxedFriendsOfFriends<BulkVelocityParticle, 3>(
                        particles.get_particles_ptr(),
                        particles.get_npart(),
                        fof.relaxed_parameters(),
                        context.redshift(),
                        context.background.E(context.scale_factor),
                        context.mass_to_msunh,
                        context.velocity_to_kms,
                        true,
                        buffer,
                        nullptr,
                        nullptr,
                        0.0,
                        fof.nmesh_max));
                } else {
                    std::vector<FML::FOF::FoFHalo<BulkVelocityParticle, 3>> groups;
                    FML::FOF::FriendsOfFriends<BulkVelocityParticle, 3>(particles.get_particles_ptr(),
                                                                        particles.get_npart(),
                                                                        fof.linking_length,
                                                                        fof.nmin_per_halo,
                                                                        true,
                                                                        buffer,
                                                                        groups,
                                                                        fof.nmesh_max);
                    add(groups);
                }
                halos = FML::COMMUNICATION::gather_records_checked(halos, true);
                std::sort(halos.begin(), halos.end(), [](const Halo & a, const Halo & b) { return a.id < b.id; });

                long long int missing = 0;
                auto * part = particles.get_particles_ptr();
                const size_t npart = particles.get_npart();
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : missing)
#endif
                for (size_t i = 0; i < npart; i++) {
                    auto & p = part[i];
                    p.halo_mass = -1.0f;
                    if (p.fofid == FML::FOF::no_FoF_ID)
                        continue;
                    const auto it = std::lower_bound(
                        halos.begin(), halos.end(), p.fofid, [](const Halo & h, size_t id) { return h.id < id; });
                    if (it == halos.end() or it->id != p.fofid) {
                        missing++;
                        continue;
                    }
                    p.halo_mass = float(it->mass);
                    for (int c = 0; c < 3; c++)
                        p.halo[c] = float(it->vel[c]);
                }
                FML::SumOverTasks(&missing);
                if (missing > 0)
                    throw std::runtime_error("bulkvelocity: particles in unknown halos (increase fof_buffer_length_mpch)");
            }

            /// vel = the smoothed velocity field at the particles. Returns how many (all tasks) keep their own velocity
            /// because the smoothed density is not positive there (tophat). Collective
            inline long long int smooth_velocities(FML::PARTICLE::MPIParticles<BulkVelocityParticle> & particles,
                                                   double radius, // Box units
                                                   const BulkVelocitySettings & settings) {
                using Grid = AnalysisGrid<3>;
                const std::string method = "CIC";
                const int nmesh = settings.smoothing_nmesh;
                auto * part = particles.get_particles_ptr();
                const size_t npart = particles.get_npart(), ntot = particles.get_npart_total();
                std::vector<WeightedPoint> points(npart);
                auto set_weights = [&](auto && f) {
#ifdef USE_OMP
#pragma omp parallel for
#endif
                    for (size_t i = 0; i < npart; i++)
                        points[i].weight = f(part[i]);
                };
                for (size_t i = 0; i < npart; i++)
                    for (int c = 0; c < 3; c++)
                        points[i].pos[c] = part[i].pos[c];
                set_weights([](const auto &) { return 1.0; });
                const auto nextra = FML::INTERPOLATION::get_extra_slices(method);
                auto number = FML::GRID::make_grid<Grid>(nmesh, nextra.first, nextra.second, FML::default_particle_domain);
                FML::INTERPOLATION::particles_to_grid(points.data(), points.size(), ntot, number, method);

                // The smoothed field with these weights at the particles
                auto smoothed_at_particles = [&]() {
                    auto grid = deposit_weights<Grid>(points, ntot, nmesh, method, number);
                    grid.fftw_r2c();
                    FML::GRID::smoothing_filter_fourier_space(grid, radius, settings.smoothing_filter);
                    grid.fftw_c2r();
                    grid.communicate_boundaries();
                    std::vector<FML::GRID::FloatType> values;
                    FML::INTERPOLATION::interpolate_grid_to_particle_positions(
                        grid, points.data(), points.size(), values, method);
                    return values;
                };
                set_weights([](const auto & p) { return double(p.mass); });
                double mean = 0.0; // The mean of the mass field (the units of deposit_weights)
                for (const auto & p : points)
                    mean += p.weight;
                FML::SumOverTasks(&mean);
                mean /= double(ntot);
                const auto mass = smoothed_at_particles();
                long long int kept = 0;
                for (int c = 0; c < 3; c++) {
                    set_weights([c](const auto & p) { return double(p.mass) * double(p.own[c]); });
                    const auto momentum = smoothed_at_particles();
                    for (size_t i = 0; i < npart; i++) {
                        const bool good = double(mass[i]) > 1e-4 * mean;
                        part[i].vel[c] = good ? float(double(momentum[i]) / double(mass[i])) : part[i].own[c];
                        kept += c == 0 and not good;
                    }
                }
                FML::SumOverTasks(&kept);
                return kept;
            }
        } // namespace detail

        /// Calls use(particles, r), r with the name and description but no spectra, for every choice of the velocities in the settings (halo<i>,
        /// smooth<i>), with these as get_vel of the particles (MPIParticles<BulkVelocityParticle>). The particles given
        /// are not changed (it works on a copy). tag(i) is stored in the copy of particle i. Collective
        template <class P, class Tag, class Measure>
        void for_each_bulk_velocity(const P * part,
                                    size_t npart,
                                    Tag && tag,
                                    const BulkVelocitySettings & settings,
                                    const HaloSettings & fof,
                                    const AnalysisContext & context,
                                    double allocation_factor,
                                    Measure && use) {
            settings.validate();
            context.validate();
            FML::PARTICLE::MPIParticles<BulkVelocityParticle> particles;
            {
                std::vector<BulkVelocityParticle> local(npart);
#ifdef USE_OMP
#pragma omp parallel for
#endif
                for (size_t i = 0; i < npart; i++) {
                    auto & source = const_cast<P &>(part[i]);
                    auto & p = local[i];
                    p = BulkVelocityParticle{};
                    const auto * x = FML::PARTICLE::GetPos(source);
                    const auto * v = FML::PARTICLE::GetVel(source);
                    for (int c = 0; c < 3; c++) {
                        p.pos[c] = double(x[c]);
                        p.vel[c] = p.own[c] = float(v[c]);
                    }
                    p.mass = float(FML::PARTICLE::GetMass(source));
                    p.halo_mass = -1.0f;
                    p.fofid = FML::FOF::no_FoF_ID;
                    p.tag = (long long int)tag(i);
                }
                particles.create(local, size_t(double(npart) * allocation_factor) + 16, FML::PARTICLE::Input::Local);
            }

            auto measure = [&](const std::string & name, const std::string & description, long long int changed) {
                BulkVelocityMultipoles r;
                r.name = name;
                double sum[2] = {0.0, 0.0};
                for (const auto & p : particles)
                    for (int c = 0; c < 3; c++) {
                        sum[0] += double(p.own[c]) * p.own[c];
                        sum[1] += double(p.vel[c]) * p.vel[c];
                    }
                FML::SumArrayOverTasks(sum, 2);
                const double n = double(particles.get_npart_total());
                r.changed = double(changed) / n;
                r.sigma_own = std::sqrt(sum[0] / (3.0 * n)) * context.velocity_to_kms;
                r.sigma = std::sqrt(sum[1] / (3.0 * n)) * context.velocity_to_kms;
                std::ostringstream text;
                text << "# " << description << "\n# Fraction of the particles with a new velocity = " << r.changed
                     << "\n# rms velocity in one dimension before and after (km/s) = " << r.sigma_own << " " << r.sigma
                     << "\n";
                r.description = text.str();
                use(particles, std::move(r));
            };

            if (not settings.halo_mass_min.empty())
                detail::find_halo_velocities(particles, fof, context);
            for (size_t i = 0; i < settings.halo_mass_min.size(); i++) {
                const double mmin = settings.halo_mass_min[i];
                long long int changed = 0;
                for (auto & p : particles) {
                    const bool in = p.halo_mass >= 0.0f and double(p.halo_mass) >= mmin;
                    for (int c = 0; c < 3; c++)
                        p.vel[c] = in ? p.halo[c] : p.own[c];
                    changed += in;
                }
                FML::SumOverTasks(&changed);
                std::ostringstream text;
                if (fof.relaxed)
                    text << "Particles in relaxed FoF halos (l1 = " << fof.relaxed_l1 << ", a1 = " << fof.relaxed_a1
                         << ", l6 = " << fof.relaxed_l6 << ", a2 = " << fof.relaxed_a2 << ", at least " << fof.relaxed_nmin;
                else
                    text << "Particles in FoF halos (b = " << fof.linking_length << ", at least " << fof.nmin_per_halo;
                text << " particles) with M >= " << mmin << " Msun/h have the velocity of the halo";
                measure("halo" + std::to_string(i), text.str(), changed);
            }
            for (size_t i = 0; i < settings.smoothing_mpch.size(); i++) {
                const double r = settings.smoothing_mpch[i];
                const auto kept = detail::smooth_velocities(particles, r / context.boxsize, settings);
                std::ostringstream text;
                text << "Particles have the velocity field smoothed with a " << settings.smoothing_filter << " of R = " << r
                     << " Mpc/h (mesh " << settings.smoothing_nmesh << "^3)";
                measure("smooth" + std::to_string(i), text.str(), (long long int)particles.get_npart_total() - kept);
            }
        }

        /// P_ell(k) with the velocity of the halo or the smoothed velocity field for each particle. Collective
        template <class P>
        std::vector<BulkVelocityMultipoles> measure_bulk_velocity_multipoles(const P * part,
                                                                             size_t npart,
                                                                             const BulkVelocitySettings & settings,
                                                                             const HaloSettings & fof,
                                                                             const PowerSpectrumMultipoleSettings & multipoles,
                                                                             const AnalysisContext & context,
                                                                             double allocation_factor = 1.25) {
            std::vector<BulkVelocityMultipoles> out;
            for_each_bulk_velocity(
                part,
                npart,
                [](size_t) { return 0; },
                settings,
                fof,
                context,
                allocation_factor,
                [&](FML::PARTICLE::MPIParticles<BulkVelocityParticle> & particles, BulkVelocityMultipoles && r) {
                    r.pell = measure_power_spectrum_multipoles<3>(particles, multipoles, context);
                    out.push_back(std::move(r));
                });
            return out;
        }
    } // namespace ANALYSIS
} // namespace FML
#endif
