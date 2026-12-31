#ifndef FML_ANALYSIS_GALAXYMOCKS_H
#define FML_ANALYSIS_GALAXYMOCKS_H

#include <FML/Analysis/HaloStatistics.h>
#include <FML/Analysis/PowerSpectrum.h>
#include <FML/HOD/HOD.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

//=============================================================================
// Galaxies in halos with a halo occupation distribution (FML/HOD, Zheng et al. 2007) and their power spectra in real
// and redshift space:
//   - the mass of a halo is that of the catalogue or, with a reference catalogue, the mass of the reference halo of the
//     same rank (abundance matching): the ranking is by the mass of the catalogue;
//   - centrals at the center of the halo with its velocity; satellites follow an NFW profile with the concentration of
//     Duffy et al. 2008 (doi:10.1111/j.1745-3933.2008.00537.x, M_200m, full sample) and Gaussian velocities with the
//     dispersion sqrt(G M / 2 R). Both come from the mass, so the (poorly resolved) inside of the halo is not used;
//   - or (satellites = particles) satellites are random particles of the simulation within the radius of the halo in the
//     catalogue, with their velocities;
//   - with number_density, log10 Mmin, M0 and M1 are shifted together until the expected number of galaxies is this;
//   - the spectra are averaged over realizations of the occupation, which are independent of the number of tasks.
// The masses must be M_200m (or converted to it). Halos are few: every task gets all of them.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys hod_<name>
        struct GalaxyMockSettings {
            static constexpr const char * prefix = "hod_";
            double log10_mmin, sigma_log10_mass, log10_m0, log10_m1, alpha;
            std::string mass_definition;
            std::string reference_catalogue;
            double number_density;
            std::string satellites;
            double satellite_velocity_bias;
            int nrealizations;
            int seed;
            int nmesh;
            bool interlacing;
            std::string density_assignment_method;
            int nbins;
            bool log_binning;
            bool output_galaxies;

            GalaxyMockSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("log10_mmin", log10_mmin, 13.0, "log10 of the mass (Msun/h) at which half the halos have a central");
                f("sigma_log10_mass", sigma_log10_mass, 0.3, "Width of this transition in log10 M");
                f("log10_m0", log10_m0, 13.0, "log10 of the mass below which there are no satellites");
                f("log10_m1", log10_m1, 14.0, "Mean number of satellites ((M - M0) / M1)^alpha if there is a central");
                f("alpha", alpha, 1.0, "The slope of this relation");
                f("mass_definition",
                  mass_definition,
                  std::string("so"),
                  "The mass of the halos (with reference_catalogue: for their rank): fof or so (without overlapping "
                  "halos)");
                f("reference_catalogue",
                  reference_catalogue,
                  std::string(""),
                  "Abundance matching: the n-th halo gets the mass of the n-th most massive halo of this halos_z<z>.txt "
                  "(the first SO definition, or the FoF mass)");
                f("number_density",
                  number_density,
                  0.0,
                  "> 0: add the same number to log10 Mmin, M0 and M1, so that the expected number density of galaxies "
                  "is this, (h/Mpc)^3");
                f("satellites",
                  satellites,
                  std::string("nfw"),
                  "nfw: NFW profile and Gaussian velocities from the mass; particles: random particles within the radius "
                  "of the halo (needs the snapshot of the halos)");
                f("satellite_velocity_bias", satellite_velocity_bias, 1.0, "Factor on the velocities in the halo");
                f("nrealizations", nrealizations, 1, "Average the spectra over this many realizations of the occupation");
                f("seed", seed, 1234, "Seed of the realizations");
                f("nmesh", nmesh, 256, "Grid size");
                f("interlacing", interlacing, true, "Use interlaced grids to reduce aliasing");
                f("density_assignment_method",
                  density_assignment_method,
                  std::string("PCS"),
                  "Density assignment method (NGP, CIC, TSC, PCS, PQS)");
                f("nbins", nbins, 0, "Number of k-bins (0: nmesh/2 linear bins of width 2pi/Box from 2pi/Box)");
                f("log_binning", log_binning, false, "Logarithmic bins (nbins > 0) from 2pi/Box to the Nyquist k");
                f("output_galaxies", output_galaxies, false, "Write the galaxies of the first realization");
            }

            void validate() const {
                detail::validate_spectrum_settings(prefix, nmesh, nbins, density_assignment_method);
                if (mass_definition != "fof" and mass_definition != "so")
                    throw std::runtime_error("hod_mass_definition must be fof or so");
                if (satellites != "nfw" and satellites != "particles")
                    throw std::runtime_error("hod_satellites must be nfw or particles");
                if (not(number_density >= 0.0))
                    throw std::runtime_error("hod_number_density must be >= 0");
                if (not(sigma_log10_mass > 0.0) or not(alpha > 0.0))
                    throw std::runtime_error("hod_sigma_log10_mass and hod_alpha must be positive");
                if (not(satellite_velocity_bias >= 0.0) or nrealizations < 1 or seed < 0)
                    throw std::runtime_error(
                        "hod_satellite_velocity_bias and hod_seed must be >= 0, hod_nrealizations >= 1");
            }
        };

        struct MockGalaxy {
            double pos[3]; // Box units
            double vel[3]; // km/s
            double halo_mass;
            int central;
            double * get_pos() { return pos; }
            const double * get_pos() const { return pos; }
            double * get_vel() { return vel; }
            const double * get_vel() const { return vel; }
            constexpr int get_ndim() const { return 3; }
        };

        struct GalaxyMock {
            long long int nhalos{0}, nmatched{0};                  // Halos of the catalogue; those with a mass
            double number_density{0.0}, satellite_fraction{0.0};   // Means over the realizations, (h/Mpc)^3
            double expected_number_density{0.0};                   // From the mean occupation, (h/Mpc)^3
            double log10_mass_shift{0.0};                          // Added to log10 Mmin, M0 and M1 (number_density)
            std::vector<double> k, modes;
            std::array<std::vector<double>, 4> mean, error;        // P (real space), P0, P2, P4; error of the mean
            std::vector<MockGalaxy> galaxies;                      // The first realization, on the root task
        };

        /// Duffy et al. 2008, M_200m
        inline double concentration_duffy_200m(double mass_msunh, double redshift) {
            return 10.14 * std::pow(mass_msunh / 2e12, -0.081) * std::pow(1.0 + redshift, -1.01);
        }

        /// The halos with the masses for the occupation, heaviest first, on all tasks. The ID is the rank, so that a
        /// simulation and its reference draw from the same random numbers. catalogue_radius: the radii of the catalogue
        /// (box units; those in the halos are of the assigned mass). Collective
        inline std::vector<FML::HOD::Halo> occupation_halos(const HaloPoints & points,
                                                            const GalaxyMockSettings & settings,
                                                            const AnalysisContext & context,
                                                            std::vector<double> * catalogue_radius = nullptr) {
            const bool so = settings.mass_definition == "so";
            if (so and not points.has_so)
                throw std::runtime_error("hod_mass_definition = so: the halos have no SO masses");
            auto collect = [](const HaloPoints & p, bool use_so) {
                auto mass = [&](const HaloPoint & h) { return use_so ? h.mass_so : h.mass_fof; };
                std::vector<HaloPoint> v;
                for (const auto & h : p.halos)
                    if (mass(h) > 0.0 and not(use_so and h.overlap))
                        v.push_back(h);
                v = FML::COMMUNICATION::gather_records_checked(v, true);
                std::sort(v.begin(), v.end(), [&](const HaloPoint & a, const HaloPoint & b) {
                    return std::make_tuple(-mass(a), a.center[0], a.center[1], a.center[2]) <
                           std::make_tuple(-mass(b), b.center[0], b.center[1], b.center[2]);
                });
                return v;
            };
            const auto halos = collect(points, so);
            std::vector<double> mass;
            if (settings.reference_catalogue.empty()) {
                for (const auto & h : halos)
                    mass.push_back(so ? h.mass_so : h.mass_fof);
            } else {
                const auto reference = read_halo_points(settings.reference_catalogue, context);
                for (const auto & h : collect(reference, reference.has_so))
                    mass.push_back(reference.has_so ? h.mass_so : h.mass_fof);
            }
            // Halos beyond the end of the reference have no mass and get no galaxies
            std::vector<FML::HOD::Halo> out(std::min(halos.size(), mass.size()));
            const double mass_box = detail::mean_matter_mass(context);
            constexpr double G = 4.30091e-9; // Mpc (km/s)^2 / Msun
            for (size_t i = 0; i < out.size(); i++) {
                auto & h = out[i];
                h.id = i;
                h.mass = mass[i];
                h.radius = detail::radius_200m(mass[i], mass_box);
                h.concentration = concentration_duffy_200m(mass[i], context.redshift());
                h.velocity_dispersion =
                    std::sqrt(G * mass[i] / (2.0 * context.scale_factor * h.radius * context.boxsize));
                const auto & x = so ? halos[i].center : halos[i].pos;
                for (size_t c = 0; c < 3; c++) {
                    h.position[c] = x[c];
                    h.velocity[c] = halos[i].vel[c];
                }
            }
            if (catalogue_radius) {
                catalogue_radius->clear();
                for (size_t i = 0; i < out.size(); i++)
                    catalogue_radius->push_back(halos[i].radius);
            }
            return out;
        }

        namespace detail {
            struct SatelliteCandidate {
                long long int halo;
                std::uint64_t key;
                double pos[3], vel[3];
            };

            /// A number that depends only on the particle, the halo and the seed, not on the tasks
            inline std::uint64_t candidate_key(const double * x, std::uint64_t halo, std::uint64_t seed) {
                auto mix = [](std::uint64_t z) { // The finalizer of splitmix64
                    z += 0x9E3779B97F4A7C15ULL;
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    return z ^ (z >> 31);
                };
                std::uint64_t key = mix(mix(seed) ^ halo);
                for (int c = 0; c < 3; c++) {
                    std::uint64_t bits;
                    std::memcpy(&bits, x + c, sizeof(bits));
                    key = mix(key ^ bits);
                }
                return key;
            }

            /// Random particles within the radii around the halos (all of them, on all tasks), about number[i] of halo i
            /// or all it has; sorted by halo and key, on all tasks. Collective
            template <class P>
            std::vector<SatelliteCandidate> satellite_candidates(const P * part,
                                                                 size_t npart,
                                                                 const std::vector<FML::HOD::Halo> & halos,
                                                                 const std::vector<double> & radius,
                                                                 const std::vector<double> & number,
                                                                 std::uint64_t seed,
                                                                 const AnalysisContext & context) {
                for (double r : radius)
                    if (r >= 0.5)
                        throw std::runtime_error("hod_satellites = particles: a halo is larger than half the box");
                const SphereIndex spheres(
                    halos.size(),
                    [&](size_t i) { return halos[i].position.data(); },
                    [&](size_t i) { return number[i] > 0.0 ? radius[i] : 0.0; });
                // f(halo, position of the particle, particle, thread) for all pairs
                auto for_pairs = [&](auto && f) {
#ifdef USE_OMP
#pragma omp parallel for schedule(dynamic, 4096)
#endif
                    for (size_t ip = 0; ip < npart; ip++) {
                        const auto * pos = FML::PARTICLE::GetPos(const_cast<P &>(part[ip]));
                        const double x[3] = {double(pos[0]), double(pos[1]), double(pos[2])};
                        for (const int ih : spheres.near(x)) {
                            const size_t i = size_t(ih);
                            double r2 = 0.0;
                            for (size_t c = 0; c < 3; c++) {
                                double d = x[c] - halos[i].position[c];
                                d -= std::floor(d + 0.5);
                                r2 += d * d;
                            }
                            if (number[i] > 0.0 and r2 <= radius[i] * radius[i])
                                f(i, x, ip);
                        }
                    }
                };
                std::vector<double> count(halos.size(), 0.0);
                for_pairs([&](size_t i, const double *, size_t) {
#ifdef USE_OMP
#pragma omp atomic
#endif
                    count[i] += 1.0;
                });
                FML::SumArrayOverTasks(count.data(), int(count.size()));

                std::vector<std::vector<SatelliteCandidate>> found(size_t(std::max(1, FML::NThreads)));
                for_pairs([&](size_t i, const double * x, size_t ip) {
                    const std::uint64_t key = candidate_key(x, i, seed);
                    if (double(key) * 0x1p-64 * count[i] >= number[i])
                        return;
                    SatelliteCandidate s{};
                    s.halo = (long long int)i;
                    s.key = key;
                    const auto * v = FML::PARTICLE::GetVel(const_cast<P &>(part[ip]));
                    for (int c = 0; c < 3; c++) {
                        s.pos[c] = x[c];
                        s.vel[c] = double(v[c]) * context.velocity_to_kms;
                    }
                    size_t thread = 0;
#ifdef USE_OMP
                    thread = size_t(omp_get_thread_num());
#endif
                    found[thread].push_back(s);
                });
                std::vector<SatelliteCandidate> all;
                for (auto & f : found) {
                    all.insert(all.end(), f.begin(), f.end());
                    std::vector<SatelliteCandidate>().swap(f);
                }
                all = FML::COMMUNICATION::gather_records_checked(all, true);
                std::sort(all.begin(), all.end(), [](const SatelliteCandidate & a, const SatelliteCandidate & b) {
                    return std::tie(a.halo, a.key, a.pos[0], a.vel[0]) < std::tie(b.halo, b.key, b.pos[0], b.vel[0]);
                });
                return all;
            }
        } // namespace detail

        /// The particles are only used with satellites = particles. Collective
        template <class P>
        GalaxyMock make_galaxy_mock(const P * part,
                                    size_t npart,
                                    const HaloPoints & points,
                                    const GalaxyMockSettings & settings,
                                    const AnalysisContext & context) {
            settings.validate();
            const double volume = std::pow(context.boxsize, 3);
            GalaxyMock out;
            out.nhalos = (long long int)points.halos.size();
            FML::SumOverTasks(&out.nhalos);
            const bool particles = settings.satellites == "particles";
            FML::HOD::Zheng07 occupation; // (the masses are set below)
            occupation.sigma_log_mass = settings.sigma_log10_mass;
            occupation.alpha = settings.alpha;
            std::vector<FML::HOD::Halo> mine;
            {
                std::vector<double> radius;
                auto all = occupation_halos(points, settings, context, &radius);
                out.nmatched = (long long int)all.size();
                auto expected = [&](double shift) { // Number of galaxies
                    occupation.log10_mmin = settings.log10_mmin + shift;
                    occupation.m0 = std::pow(10.0, settings.log10_m0 + shift);
                    occupation.m1 = std::pow(10.0, settings.log10_m1 + shift);
                    double n = 0.0;
                    for (const auto & h : all) {
                        const auto mean = occupation(h);
                        n += mean.central_probability * (1.0 + mean.satellites_if_central);
                    }
                    return n;
                };
                if (settings.number_density > 0.0) {
                    const double want = settings.number_density * volume;
                    double low = -2.0, high = 2.0; // The number falls with the shift
                    if (expected(low) < want or expected(high) > want)
                        throw std::runtime_error("hod_number_density needs masses shifted by more than a factor of 100");
                    for (int i = 0; i < 50; i++) {
                        const double middle = 0.5 * (low + high);
                        (expected(middle) > want ? low : high) = middle;
                    }
                    out.log10_mass_shift = 0.5 * (low + high);
                }
                out.expected_number_density = expected(out.log10_mass_shift) / volume;
                if (particles) {
                    // Enough particles for all the realizations, not all of the halo
                    std::vector<double> number;
                    for (const auto & h : all) {
                        const auto mean = occupation(h);
                        const double n = mean.central_probability * mean.satellites_if_central;
                        number.push_back(n > 0.0 ? 32.0 + n * settings.nrealizations : 0.0);
                    }
                    const auto candidates = detail::satellite_candidates(
                        part, npart, all, radius, number, std::uint64_t(settings.seed), context);
                    for (const auto & c : candidates) {
                        if (c.halo % FML::NTasks != FML::ThisTask)
                            continue;
                        FML::HOD::Member m;
                        auto & members = all[size_t(c.halo)].members;
                        m.id = members.size();
                        for (size_t d = 0; d < 3; d++) {
                            m.position[d] = c.pos[d];
                            m.velocity[d] = c.vel[d];
                        }
                        members.push_back(m);
                    }
                    int bad = 0;
                    for (size_t i = size_t(FML::ThisTask); i < all.size(); i += size_t(FML::NTasks))
                        bad += number[i] > 0.0 and all[i].members.empty();
                    FML::SumOverTasks(&bad);
                    if (bad > 0)
                        throw std::runtime_error("hod_satellites = particles: " + std::to_string(bad) +
                                                 " halos have no particles (another snapshot than that of the halos?)");
                }
                for (size_t i = size_t(FML::ThisTask); i < all.size(); i += size_t(FML::NTasks))
                    mine.push_back(std::move(all[i]));
            }
            std::vector<double> halo_mass(size_t(out.nmatched), 0.0);
            for (const auto & h : mine)
                halo_mass[size_t(h.id)] = h.mass;
            const FML::HOD::PreparedCatalog prepared(std::move(mine));
            FML::HOD::Options hod;
            hod.seed = std::uint64_t(settings.seed);
            hod.boxsize = 1.0;
            if (particles)
                hod.profile = FML::HOD::SatelliteProfile::Particles;
            hod.satellite_velocity_bias = settings.satellite_velocity_bias;

            AnalysisContext galaxy_context = context;
            galaxy_context.velocity_to_kms = 1.0; // The galaxies have km/s
            PowerSpectrumMultipoleSettings multipoles;
            multipoles.nmesh = settings.nmesh;
            multipoles.interlacing = settings.interlacing;
            multipoles.density_assignment_method = settings.density_assignment_method;
            multipoles.nbins = settings.nbins;
            multipoles.log_binning = settings.log_binning;
            multipoles.subtract_shotnoise = false;
            multipoles.ellmax = 4;

            for (int realization = 0; realization < settings.nrealizations; realization++) {
                hod.stream = std::uint32_t(realization);
                const auto mock = FML::HOD::populate(prepared, occupation, hod);
                std::vector<MockGalaxy> local;
                std::array<long long int, 2> count{};
                for (const auto & g : mock.galaxies) {
                    MockGalaxy p{};
                    for (size_t c = 0; c < 3; c++) {
                        p.pos[c] = detail::wrap_unit(g.position[c]);
                        p.vel[c] = g.velocity[c];
                    }
                    p.halo_mass = halo_mass[size_t(g.halo_id)];
                    p.central = g.central;
                    count[0]++;
                    count[1] += not g.central;
                    local.push_back(p);
                }
                FML::SumArrayOverTasks(count.data(), 2);
                if (count[0] == 0)
                    throw std::runtime_error("hod: there are no galaxies (hod_log10_mmin too high?)");
                const double shotnoise = volume / double(count[0]);
                out.number_density += 1.0 / shotnoise / settings.nrealizations;
                out.satellite_fraction += double(count[1]) / double(count[0]) / settings.nrealizations;
                if (realization == 0 and settings.output_galaxies) {
                    out.galaxies = FML::COMMUNICATION::gather_records_checked(local, false);
                    std::sort(out.galaxies.begin(), out.galaxies.end(), [](const MockGalaxy & a, const MockGalaxy & b) {
                        return std::make_tuple(-a.halo_mass, -a.central, a.pos[0], a.pos[1], a.pos[2]) <
                               std::make_tuple(-b.halo_mass, -b.central, b.pos[0], b.pos[1], b.pos[2]);
                    });
                }

                double unused = 0.0;
                const auto delta =
                    detail::shifted_density_fourier(local.data(), local.size(), {0.0, 0.0, 0.0}, settings, unused);
                auto pofk = detail::make_binning<3>(settings.nmesh, settings.nbins, settings.log_binning);
                FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(delta, pofk);
                pofk.scale(context.boxsize);

                FML::PARTICLE::MPIParticles<MockGalaxy> galaxies;
                // (room for all the galaxies: the redshift-space displacements move them between the tasks)
                galaxies.create(local, size_t(count[0]) + 16, FML::PARTICLE::Input::Local);
                redistribute_particles(galaxies);
                if (galaxies.get_particles().size() < size_t(count[0]) + 16)
                    galaxies.get_particles().resize(size_t(count[0]) + 16);
                const auto pell = measure_power_spectrum_multipoles<3>(galaxies, multipoles, galaxy_context);

                const size_t n = size_t(pofk.n);
                if (realization == 0) {
                    out.k = pofk.kbin;
                    out.modes = pofk.count;
                    for (auto * a : {&out.mean, &out.error})
                        for (auto & v : *a)
                            v.assign(n, 0.0);
                }
                for (size_t s = 0; s < 4; s++)
                    for (size_t i = 0; i < n; i++) {
                        const double p = (s == 0 ? pofk.pofk[i] : pell[2 * (s - 1)].pofk[i]) - (s < 2 ? shotnoise : 0.0);
                        // Welford: running mean and sum of the squared deviations
                        const double d = p - out.mean[s][i];
                        out.mean[s][i] += d / double(realization + 1);
                        out.error[s][i] += d * (p - out.mean[s][i]);
                    }
            }
            const double nr = settings.nrealizations;
            for (auto & v : out.error)
                for (auto & e : v)
                    e = nr > 1 ? std::sqrt(std::max(0.0, e) / (nr - 1.0) / nr) : 0.0;
            return out;
        }

        /// k (h/Mpc), modes, P in real space, P0, P2, P4 (shot noise subtracted), and the errors of these means
        inline void write_galaxy_power_spectra(const std::string & filename,
                                               const GalaxyMock & r,
                                               const GalaxyMockSettings & settings,
                                               const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "# HOD: log10 Mmin = " << settings.log10_mmin
                   << ", sigma = " << settings.sigma_log10_mass << ", log10 M0 = " << settings.log10_m0
                   << ", log10 M1 = " << settings.log10_m1 << ", alpha = " << settings.alpha
                   << ", satellites = " << settings.satellites
                   << ", satellite velocity bias = " << settings.satellite_velocity_bias
                   << ", realizations = " << settings.nrealizations << "\n";
                fp << "# Halos = " << r.nhalos << ", with a mass = " << r.nmatched << "\n";
                fp << "# Shift of log10 Mmin, M0 and M1 = " << r.log10_mass_shift
                   << "\n# Expected number density (h/Mpc)^3 = " << r.expected_number_density << "\n";
                fp << "# Number density (h/Mpc)^3 = " << r.number_density
                   << "\n# Satellite fraction = " << r.satellite_fraction << "\n";
                fp << "#  k (h/Mpc)   modes   P (real space)   P0   P2   P4 (Mpc/h)^3 (shot noise subtracted; mean over "
                      "the realizations and three lines of sight)   errors of the means from the realizations\n";
                for (size_t i = 0; i < r.k.size(); i++) {
                    auto col = [&](double v) { fp << std::setw(15) << v << " "; };
                    col(r.k[i]);
                    col(r.modes[i]);
                    for (const auto & v : r.mean)
                        col(v[i]);
                    for (const auto & v : r.error)
                        col(v[i]);
                    fp << "\n";
                }
            });
        }

        /// x y z (Mpc/h), vx vy vz (peculiar, km/s), mass of the halo (Msun/h), 1 for centrals and 0 for satellites
        inline void write_galaxies(const std::string & filename,
                                   const GalaxyMock & r,
                                   const AnalysisContext & context,
                                   const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "#  pos[] (Mpc/h)   vel[] (peculiar km/s)   halo mass (Msun/h)   central\n";
                for (const auto & g : r.galaxies) {
                    for (double x : g.pos)
                        fp << std::setw(15) << x * context.boxsize << " ";
                    for (double v : g.vel)
                        fp << std::setw(15) << v << " ";
                    fp << std::setw(15) << g.halo_mass << " " << g.central << "\n";
                }
            });
        }
    } // namespace ANALYSIS
} // namespace FML
#endif
