#ifndef FML_ANALYSIS_VELOCITYKICK_H
#define FML_ANALYSIS_VELOCITYKICK_H

#include <FML/Analysis/Halos.h>
#include <FML/Analysis/HybridBias.h> // growth_ratio
#include <FML/Analysis/Images.h>
#include <FML/Analysis/VelocityKickSettings.h>
#include <FML/FriendsOfFriends/FoF.h>
#include <FML/FriendsOfFriends/RelaxedFoF.h>
#include <FML/Interpolation/ParticleGridInterpolation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

//=============================================================================
// Velocity correction for PM simulations. The particles in PM halos move too slowly. The kick adds the missing velocity
// dispersion at an output (it does not change the positions, so it works together with PGD):
//   - particles in halos (>= the smallest FoF halo): a random velocity that raises the radial and tangential dispersion
//     at x = r / R200m to that of the halos with the same number of particles in a converged simulation. The added
//     variance is T(N, x) - S(N, x), in units of the expected dispersion^2 of the halo (Evrard et al. 2008), with T from
//     a table and S the stacked profiles of the simulation itself. The random velocities are a Gaussian field with
//     correlation length correlation_length R200m within each halo. The mean velocity of each halo is unchanged;
//   - particles outside halos: independent Gaussian velocities that raise the dispersion about the local mean velocity
//     (CIC) as function of 1 + delta to that of the table.
// The table is measured by the same code from the converged simulation (measure_velocity_kick_table), with the same halo
// finder and the same mean particle separation. For another cosmology it is scaled: halos with V200m^2 at fixed N and x,
// the field with (a H f sigma8(z))^2 at fixed 1 + delta.
// The halos depend on the FoF settings: the table stores them, and they must agree.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Dispersion profiles of halos (in units of the expected dispersion) and of the particles outside halos
        struct VelocityKickTable {
            static constexpr int nx = 11, nd = 20;
            std::vector<double> n_edges; // The last bin is open: n_edges.size() bins
            // Per (halo bin, x bin): particles, sums of v_r, v_r^2 and v_t^2 (two components) in units of sigma_E, sigma_E^2
            std::vector<double> count, vr, vr2, vt2;
            std::vector<double> nhalo;
            // Per bin of 1 + delta: particles and the sum of the 1D dispersion^2 (km/s)^2
            std::vector<double> field_count, field_s2;
            // What it was measured from
            double scale_factor{0}, separation{0}, particle_mass{0}, Omega_m0{0}, E{0}, field_velocity{0};
            std::string halo_definition;

            void init(const std::vector<double> & edges) {
                n_edges = edges;
                for (auto * v : {&count, &vr, &vr2, &vt2})
                    v->assign(edges.size() * nx, 0.0);
                nhalo.assign(edges.size(), 0.0);
                field_count.assign(nd, 0.0);
                field_s2.assign(nd, 0.0);
            }

            /// Edges in x = r / R200m: 0, 0.02, then 10 logarithmic bins up to 2
            static double x_edge(int i) { return i == 0 ? 0.0 : 0.02 * std::pow(100.0, (i - 1) / 10.0); }
            static int x_bin(double x) {
                int i = nx - 1;
                while (i > 0 and x < x_edge(i))
                    i--;
                return i;
            }
            /// Edges in 1 + delta, 10^-1.5 to 10^2.5; the first and last bin are open
            static double d_edge(int i) { return std::pow(10.0, -1.5 + 4.0 * i / nd); }
            static int d_bin(double one_plus_delta) {
                if (not(one_plus_delta > 0.0))
                    return 0;
                return std::min(std::max(int(std::floor((std::log10(one_plus_delta) + 1.5) * nd / 4.0)), 0), nd - 1);
            }
            /// -1: smaller than the first bin
            int n_bin(double n) const {
                return int(std::upper_bound(n_edges.begin(), n_edges.end(), n) - n_edges.begin()) - 1;
            }

            /// Radial and tangential dispersion^2 (one component) in units of sigma_E^2, < 0 for an empty bin; about
            /// the mean v_r of the bin (infall)
            std::array<double, 2> dispersion2(int ib, int ix) const {
                const size_t k = size_t(ib) * nx + ix;
                if (not(count[k] > 0.0))
                    return {-1.0, -1.0};
                const double m = vr[k] / count[k];
                return {vr2[k] / count[k] - m * m, 0.5 * vt2[k] / count[k]};
            }

            void write(const std::string & filename, const std::string & comment) const {
                if (FML::ThisTask != 0)
                    return;
                std::ofstream fp(filename);
                fp.precision(10);
                fp << comment << "# Velocity dispersions for velocity_kick (FML/Analysis/VelocityKick.h)\n"
                   << "scale_factor " << scale_factor << "\nseparation_mpch " << separation << "\nparticle_mass_msunh "
                   << particle_mass << "\nOmega_m0 " << Omega_m0 << "\nE " << E << "\nfield_velocity_kms "
                   << field_velocity << "\nhalo_definition " << halo_definition << "\n"
                   << "# H: halos: Nmin Nmax(-1: open) nhalo x_lo x_hi(r/R200m) nparticles <v_r> <v_r^2> <v_t^2>/2 in units "
                      "of the expected dispersion sigma_E = 1082.9 km/s (E M / 1e15 Msun/h)^0.3361\n";
                for (size_t b = 0; b < n_edges.size(); b++)
                    for (int ix = 0; ix < nx; ix++) {
                        const size_t k = b * nx + ix;
                        const double c = std::max(count[k], 1.0);
                        fp << "H " << n_edges[b] << " " << (b + 1 < n_edges.size() ? n_edges[b + 1] : -1.0) << " "
                           << nhalo[b] << " " << x_edge(ix) << " " << x_edge(ix + 1) << " " << count[k] << " "
                           << vr[k] / c << " " << vr2[k] / c << " " << 0.5 * vt2[k] / c << "\n";
                    }
                fp << "# F: outside halos: 1+delta_lo 1+delta_hi nparticles sigma_1D^2 (km/s)^2 about the local mean\n";
                for (int i = 0; i < nd; i++)
                    fp << "F " << d_edge(i) << " " << d_edge(i + 1) << " " << field_count[i] << " "
                       << field_s2[i] / std::max(field_count[i], 1.0) << "\n";
                fp.close();
                if (not fp)
                    throw std::runtime_error("Cannot write " + filename);
            }

            static VelocityKickTable read(const std::string & filename) {
                std::ifstream fp(filename);
                if (not fp)
                    throw std::runtime_error("velocity_kick_table: cannot open " + filename);
                VelocityKickTable t;
                std::vector<std::array<double, 9>> h;
                std::vector<std::array<double, 4>> f;
                std::string line, key;
                while (std::getline(fp, line)) {
                    std::istringstream is(line);
                    if (not(is >> key) or key[0] == '#')
                        continue;
                    bool good = true;
                    if (key == "H") {
                        std::array<double, 9> r{};
                        for (auto & v : r)
                            good = good and bool(is >> v);
                        h.push_back(r);
                    } else if (key == "F") {
                        std::array<double, 4> r{};
                        for (auto & v : r)
                            good = good and bool(is >> v);
                        f.push_back(r);
                    } else if (key == "scale_factor")
                        good = bool(is >> t.scale_factor);
                    else if (key == "separation_mpch")
                        good = bool(is >> t.separation);
                    else if (key == "particle_mass_msunh")
                        good = bool(is >> t.particle_mass);
                    else if (key == "Omega_m0")
                        good = bool(is >> t.Omega_m0);
                    else if (key == "E")
                        good = bool(is >> t.E);
                    else if (key == "field_velocity_kms")
                        good = bool(is >> t.field_velocity);
                    else if (key == "halo_definition")
                        std::getline(is >> std::ws, t.halo_definition);
                    if (not good)
                        throw std::runtime_error("velocity_kick_table: cannot read the line '" + line + "' of " + filename);
                }
                if (h.empty() or h.size() % nx != 0 or f.size() != size_t(nd) or not(t.scale_factor > 0.0) or
                    not(t.separation > 0.0) or not(t.particle_mass > 0.0) or not(t.Omega_m0 > 0.0) or not(t.E > 0.0))
                    throw std::runtime_error("velocity_kick_table: " + filename + " is not complete");
                std::vector<double> edges;
                for (size_t i = 0; i < h.size(); i += nx)
                    edges.push_back(h[i][0]);
                t.init(edges);
                for (size_t k = 0; k < h.size(); k++) {
                    t.nhalo[k / nx] = h[k][2];
                    t.count[k] = h[k][5];
                    t.vr[k] = h[k][6] * h[k][5];
                    t.vr2[k] = h[k][7] * h[k][5];
                    t.vt2[k] = 2.0 * h[k][8] * h[k][5];
                }
                for (int i = 0; i < nd; i++) {
                    t.field_count[i] = f[i][2];
                    t.field_s2[i] = f[i][3] * f[i][2];
                }
                return t;
            }
        };

        /// What the kick did
        struct VelocityKickResult {
            VelocityKickTable before, after; // Of the simulation
            size_t nhalo{0};
            double fraction_in_halos{0.0};
            double halo_scaling{1.0}, field_scaling{1.0}; // Factors on the dispersions^2 of the table
            std::vector<std::string> warnings;
        };

        namespace detail {
            struct KickParticle {
                double pos[3];
                double vel[3]; // Peculiar, km/s
                double mass;
                size_t fofid;
                long long int id;
                size_t index; // In the input
                double * get_pos() { return pos; }
                const double * get_pos() const { return pos; }
                double * get_vel() { return vel; }
                const double * get_vel() const { return vel; }
                double get_mass() const { return mass; }
                void set_fofid(size_t i) { fofid = i; }
                size_t get_fofid() const { return fofid; }
                constexpr int get_ndim() const { return 3; }
            };

            inline double kick_periodic(double dx) { return dx - std::floor(dx + 0.5); }

            inline uint64_t kick_hash(uint64_t x) { // splitmix64
                x += 0x9e3779b97f4a7c15ULL;
                x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
                x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
                return x ^ (x >> 31);
            }

            /// Random numbers that only depend on (seed, id), the same with all compilers
            class KickRandom {
              public:
                KickRandom(uint64_t seed, uint64_t id, uint64_t stream)
                    : state(kick_hash(kick_hash(kick_hash(seed) ^ id) ^ stream)) {}
                double uniform() { // (0, 1]
                    state += 0x9e3779b97f4a7c15ULL;
                    return (double(kick_hash(state) >> 11) + 1.0) / 9007199254740992.0;
                }
                double normal() {
                    const double u = uniform(), v = uniform();
                    return std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * M_PI * v);
                }

              private:
                uint64_t state;
            };

            inline std::string kick_halo_definition(const HaloSettings & fof) {
                std::ostringstream s;
                if (fof.relaxed) {
                    s << "relaxed_fof mode " << fof.relaxed_mode << " l1 " << fof.relaxed_l1 << " a1 " << fof.relaxed_a1
                      << " l6 " << fof.relaxed_l6 << " a2 " << fof.relaxed_a2 << " lmin "
                      << fof.relaxed_linking_length_min << " nmin " << fof.relaxed_nmin << " velocity_rejection "
                      << fof.relaxed_velocity_rejection << " bins";
                    for (int e : fof.relaxed_bin_edges)
                        s << " " << e;
                } else
                    s << "fof b " << fof.linking_length << " nmin " << fof.nmin_per_halo;
                return s.str();
            }

            /// The halos of a particle set and what the kick needs to know about them. All halos are known on all
            /// tasks; the members can be on several tasks. Sums over members are done per task and then added
            class KickHalos {
              public:
                std::vector<size_t> id;                  // FoF ID, sorted
                std::vector<double> n;                   // Number of particles
                std::vector<std::array<double, 3>> x0;   // A reference position in the halo
                std::vector<std::array<double, 3>> c;    // Centre (shrinking sphere) relative to x0
                std::vector<double> radius, sigma_e;     // R200m (box units), expected dispersion (km/s)
                std::vector<double> min_id;              // Smallest particle ID (seed)
                std::vector<size_t> local;               // Halos with members on this task ...
                std::vector<size_t> start, member;       // ... whose members are member[start[i]..start[i+1])
                std::vector<char> in_halo;               // Per particle

                size_t size() const { return id.size(); }

                /// Calls f(halo, members, nmembers, sums) for the local halos; sums (width values per halo, start at 0)
                /// are then added over the tasks
                template <class F>
                std::vector<double> sum(size_t width, F && f) const {
                    std::vector<double> s(width * size(), 0.0);
#ifdef USE_OMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
                    for (size_t i = 0; i < local.size(); i++)
                        f(local[i], &member[start[i]], start[i + 1] - start[i], &s[width * local[i]]);
                    FML::SumArrayOverTasks(s.data(), s.size());
                    return s;
                }

                void create(FML::PARTICLE::MPIParticles<KickParticle> & particles,
                            const HaloSettings & fof,
                            const AnalysisContext & context) {
                    struct Halo {
                        size_t id;
                        double pos[3];
                    };
                    std::vector<Halo> halos;
                    auto add = [&](const auto & groups) {
                        for (const auto & g : groups)
                            halos.push_back({size_t(g.id), {g.pos[0], g.pos[1], g.pos[2]}});
                    };
                    const double buffer = fof.buffer_length_mpch / context.boxsize;
                    if (fof.relaxed) {
                        add(FML::FOF::RelaxedFriendsOfFriends<KickParticle, 3>(particles.get_particles_ptr(),
                                                                               particles.get_npart(),
                                                                               fof.relaxed_parameters(),
                                                                               context.redshift(),
                                                                               context.background.E(context.scale_factor),
                                                                               context.mass_to_msunh,
                                                                               1.0, // The velocities are in km/s
                                                                               true,
                                                                               buffer,
                                                                               nullptr,
                                                                               nullptr,
                                                                               0.0,
                                                                               fof.nmesh_max));
                    } else {
                        std::vector<FML::FOF::FoFHalo<KickParticle, 3>> groups;
                        FML::FOF::FriendsOfFriends<KickParticle, 3>(particles.get_particles_ptr(),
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
                    const size_t nh = halos.size();
                    id.resize(nh);
                    x0.resize(nh);
                    for (size_t h = 0; h < nh; h++) {
                        id[h] = halos[h].id;
                        x0[h] = {halos[h].pos[0], halos[h].pos[1], halos[h].pos[2]};
                    }

                    // The members on this task, by halo
                    const auto * p = particles.get_particles_ptr();
                    const size_t np = particles.get_npart();
                    in_halo.assign(np, 0);
                    std::vector<size_t> halo_of(np, nh), count(nh + 1, 0);
                    long long int missing = 0;
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : missing)
#endif
                    for (size_t i = 0; i < np; i++) {
                        if (p[i].fofid == FML::FOF::no_FoF_ID)
                            continue;
                        const auto it = std::lower_bound(id.begin(), id.end(), p[i].fofid);
                        if (it == id.end() or *it != p[i].fofid) {
                            missing++;
                            continue;
                        }
                        halo_of[i] = size_t(it - id.begin());
                        in_halo[i] = 1;
                    }
                    FML::SumOverTasks(&missing);
                    if (missing > 0)
                        throw std::runtime_error(
                            "velocity_kick: particles in unknown halos (increase fof_buffer_length_mpch)");
                    for (size_t i = 0; i < np; i++)
                        if (in_halo[i])
                            count[halo_of[i]]++;
                    std::vector<size_t> offset(nh, 0);
                    size_t total = 0;
                    for (size_t h = 0; h < nh; h++) {
                        offset[h] = total;
                        if (count[h] > 0) {
                            local.push_back(h);
                            start.push_back(total);
                        }
                        total += count[h];
                    }
                    start.push_back(total);
                    member.resize(total);
                    for (size_t i = 0; i < np; i++)
                        if (in_halo[i])
                            member[offset[halo_of[i]]++] = i;

                    // Number of particles, mass and seed
                    const auto s = sum(2, [&](size_t, const size_t * m, size_t nm, double * out) {
                        for (size_t j = 0; j < nm; j++) {
                            out[0] += 1.0;
                            out[1] += p[m[j]].mass;
                        }
                    });
                    n.resize(nh);
                    radius.resize(nh);
                    sigma_e.resize(nh);
                    min_id.assign(nh, std::numeric_limits<double>::max());
                    for (size_t i = 0; i < local.size(); i++)
                        for (size_t j = start[i]; j < start[i + 1]; j++)
                            min_id[local[i]] = std::min(min_id[local[i]], double(p[member[j]].id));
                    FML::MinArrayOverTasks(min_id.data(), nh);
                    const double a = context.scale_factor, E = context.background.E(a);
                    const double rho_m = context.critical_density0_msunh_mpch3() * context.background.Omega_m0;
                    for (size_t h = 0; h < nh; h++) {
                        n[h] = s[2 * h];
                        const double mass = s[2 * h + 1] * context.mass_to_msunh;
                        radius[h] = std::cbrt(3.0 * mass / (4.0 * M_PI * 200.0 * rho_m)) / context.boxsize;
                        sigma_e[h] = expected_dispersion(mass, E);
                    }
                    find_centres(p);
                }

                /// Evrard et al. (2008): the 1D dispersion (km/s) of dark matter halos
                static double expected_dispersion(double mass_msunh, double E) {
                    return 1082.9 * std::pow(E * mass_msunh / 1e15, 0.3361);
                }

                /// Position relative to the centre (box units)
                std::array<double, 3> relative(size_t h, const double * pos) const {
                    std::array<double, 3> d;
                    for (int k = 0; k < 3; k++)
                        d[k] = kick_periodic(pos[k] - x0[h][k]) - c[h][k];
                    return d;
                }

              private:
                /// Shrinking spheres from the centre of mass: 20% smaller each time, until fewer than 5% of the members
                /// (or 10) are left
                void find_centres(const KickParticle * p) {
                    const size_t nh = size();
                    c.assign(nh, {0.0, 0.0, 0.0});
                    auto mean = sum(3, [&](size_t h, const size_t * m, size_t nm, double * out) {
                        for (size_t j = 0; j < nm; j++)
                            for (int k = 0; k < 3; k++)
                                out[k] += kick_periodic(p[m[j]].pos[k] - x0[h][k]);
                    });
                    for (size_t h = 0; h < nh; h++)
                        for (int k = 0; k < 3; k++)
                            c[h][k] = mean[3 * h + k] / n[h];
                    std::vector<double> r2max(nh, 0.0);
#ifdef USE_OMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
                    for (size_t i = 0; i < local.size(); i++)
                        for (size_t j = start[i]; j < start[i + 1]; j++) {
                            const auto d = relative(local[i], p[member[j]].pos);
                            r2max[local[i]] =
                                std::max(r2max[local[i]], d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                        }
                    FML::MaxArrayOverTasks(r2max.data(), nh);
                    std::vector<char> active(nh, 1);
                    for (int iteration = 0; iteration < 30; iteration++) {
                        for (auto & r2 : r2max)
                            r2 *= 0.64;
                        const auto s = sum(4, [&](size_t h, const size_t * m, size_t nm, double * out) {
                            if (not active[h])
                                return;
                            for (size_t j = 0; j < nm; j++) {
                                const auto d = relative(h, p[m[j]].pos);
                                if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < r2max[h]) {
                                    out[0] += 1.0;
                                    for (int k = 0; k < 3; k++)
                                        out[1 + k] += d[k];
                                }
                            }
                        });
                        size_t nactive = 0;
                        for (size_t h = 0; h < nh; h++) {
                            if (active[h] and s[4 * h] < std::max(10.0, std::floor(n[h] / 20.0)))
                                active[h] = 0;
                            if (not active[h])
                                continue;
                            nactive++;
                            for (int k = 0; k < 3; k++)
                                c[h][k] += s[4 * h + 1 + k] / s[4 * h];
                        }
                        if (nactive == 0)
                            break;
                    }
                }
            };

            /// The dispersion profiles of the halos
            inline void stack_kick_halos(const KickParticle * p,
                                         const KickHalos & halos,
                                         double max_sigma_ratio,
                                         VelocityKickTable & t) {
                const size_t nh = halos.size();
                const auto s = halos.sum(4, [&](size_t, const size_t * m, size_t nm, double * out) {
                    for (size_t j = 0; j < nm; j++)
                        for (int k = 0; k < 3; k++) {
                            const double v = p[m[j]].vel[k];
                            out[k] += v;
                            out[3] += v * v;
                        }
                });
                std::vector<int> bin(nh, -1);
                for (size_t h = 0; h < nh; h++) {
                    double sigma2 = s[4 * h + 3] / halos.n[h];
                    for (int k = 0; k < 3; k++)
                        sigma2 -= std::pow(s[4 * h + k] / halos.n[h], 2);
                    const double limit = max_sigma_ratio * halos.sigma_e[h];
                    if (max_sigma_ratio > 0.0 and sigma2 / 3.0 > limit * limit)
                        continue;
                    bin[h] = t.n_bin(halos.n[h]);
                    if (bin[h] >= 0)
                        t.nhalo[bin[h]] += 1.0;
                }
                constexpr int nx = VelocityKickTable::nx;
                const size_t nb = t.count.size();
                std::vector<double> all(4 * nb, 0.0);
#ifdef USE_OMP
#pragma omp parallel
#endif
                {
                    std::vector<double> mine(4 * nb, 0.0);
#ifdef USE_OMP
#pragma omp for schedule(dynamic, 16)
#endif
                    for (size_t i = 0; i < halos.local.size(); i++) {
                        const size_t h = halos.local[i];
                        if (bin[h] < 0)
                            continue;
                        for (size_t j = halos.start[i]; j < halos.start[i + 1]; j++) {
                            const auto & q = p[halos.member[j]];
                            const auto d = halos.relative(h, q.pos);
                            const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                            const double x = r / halos.radius[h];
                            if (x >= VelocityKickTable::x_edge(nx))
                                continue;
                            double vr = 0.0, v2 = 0.0;
                            for (int k = 0; k < 3; k++) {
                                const double v = (q.vel[k] - s[4 * h + k] / halos.n[h]) / halos.sigma_e[h];
                                v2 += v * v;
                                vr += r > 0.0 ? v * d[k] / r : 0.0;
                            }
                            double * o = &mine[4 * (size_t(bin[h]) * nx + VelocityKickTable::x_bin(x))];
                            o[0] += 1.0;
                            o[1] += vr;
                            o[2] += vr * vr;
                            o[3] += v2 - vr * vr;
                        }
                    }
#ifdef USE_OMP
#pragma omp critical
#endif
                    for (size_t k = 0; k < all.size(); k++)
                        all[k] += mine[k];
                }
                FML::SumArrayOverTasks(all.data(), all.size());
                for (size_t k = 0; k < nb; k++) {
                    t.count[k] = all[4 * k];
                    t.vr[k] = all[4 * k + 1];
                    t.vr2[k] = all[4 * k + 2];
                    t.vt2[k] = all[4 * k + 3];
                }
            }

            /// 1 + delta and the mean velocity (momentum / mass, CIC) at the particles; 4 numbers each
            inline std::vector<float> kick_local_state(FML::PARTICLE::MPIParticles<KickParticle> & particles,
                                                       int nmesh) {
                using Grid = AnalysisGrid<3>;
                const std::string method = "CIC";
                const auto * p = particles.get_particles_ptr();
                const size_t np = particles.get_npart(), ntot = particles.get_npart_total();
                std::vector<WeightedPoint> points(np);
                auto set_weights = [&](auto && f) {
#ifdef USE_OMP
#pragma omp parallel for
#endif
                    for (size_t i = 0; i < np; i++) {
                        for (int k = 0; k < 3; k++)
                            points[i].pos[k] = p[i].pos[k];
                        points[i].weight = f(p[i]);
                    }
                };
                std::vector<float> state(4 * np, 0.0f);
                std::vector<FML::GRID::FloatType> values;
                set_weights([](const auto &) { return 1.0; });
                const auto nextra = FML::INTERPOLATION::get_extra_slices(method);
                auto number = FML::GRID::make_grid<Grid>(nmesh, nextra.first, nextra.second, FML::default_particle_domain);
                FML::INTERPOLATION::particles_to_grid(points.data(), np, ntot, number, method);
                number.communicate_boundaries();
                FML::INTERPOLATION::interpolate_grid_to_particle_positions(number, points.data(), np, values, method);
                for (size_t i = 0; i < np; i++)
                    state[4 * i] = float(1.0 + double(values[i]));
                for (int k = 0; k < 3; k++) {
                    set_weights([k](const auto & q) { return q.vel[k]; });
                    auto momentum = deposit_weights<Grid>(points, ntot, nmesh, method, number);
                    momentum.communicate_boundaries();
                    FML::INTERPOLATION::interpolate_grid_to_particle_positions(
                        momentum, points.data(), np, values, method);
                    for (size_t i = 0; i < np; i++) // The particle itself contributes, so the density is positive
                        state[4 * i + 1 + k] = float(double(values[i]) / std::max(double(state[4 * i]), 1e-10));
                }
                return state;
            }

            inline void stack_kick_field(const KickParticle * p,
                                         const KickHalos & halos,
                                         const std::vector<float> & state,
                                         VelocityKickTable & t) {
                std::array<double, 2 * VelocityKickTable::nd> s{};
                for (size_t i = 0; i < halos.in_halo.size(); i++) {
                    if (halos.in_halo[i])
                        continue;
                    const int b = VelocityKickTable::d_bin(state[4 * i]);
                    double v2 = 0.0;
                    for (int k = 0; k < 3; k++)
                        v2 += std::pow(p[i].vel[k] - state[4 * i + 1 + k], 2);
                    s[2 * b] += 1.0;
                    s[2 * b + 1] += v2 / 3.0;
                }
                FML::SumArrayOverTasks(s.data(), s.size());
                for (int b = 0; b < VelocityKickTable::nd; b++) {
                    t.field_count[b] = s[2 * b];
                    t.field_s2[b] = s[2 * b + 1];
                }
            }

            /// a H f sigma8(z) in km/s/(Mpc/h): the typical velocity gradient of linear theory; 0 without sigma8
            inline double kick_field_velocity(const AnalysisContext & context, double sigma8) {
                if (not(sigma8 > 0.0))
                    return 0.0;
                const double a = context.scale_factor, eps = 1e-3;
                const auto & bg = context.background;
                // One-sided at a = 1: a table of the background can end there
                const double hi = a * (1.0 + eps) > 1.0 ? a : a * (1.0 + eps), lo = a * (1.0 - eps);
                const double f = std::log(growth_ratio(bg, hi, lo)) / std::log(hi / lo);
                return a * 100.0 * bg.E(a) * f * sigma8 * growth_ratio(bg, a, 1.0);
            }

            /// Copy the particles (km/s), thinned: only every thin-th of the initial lattice in each direction
            template <class P, class ID>
            void copy_for_kick(const P * part,
                               size_t npart,
                               ID && id_of,
                               const AnalysisContext & context,
                               int thin,
                               double allocation_factor,
                               FML::PARTICLE::MPIParticles<KickParticle> & particles) {
                long long int first = std::numeric_limits<long long int>::max(), ntot = (long long int)npart, side = 0;
                if (thin > 1) {
                    for (size_t i = 0; i < npart; i++)
                        first = std::min(first, (long long int)id_of(i));
                    FML::MinOverTasks(&first);
                    FML::SumOverTasks(&ntot);
                    side = std::llround(std::cbrt(double(ntot)));
                    if (side * side * side != ntot or side % thin != 0)
                        throw std::runtime_error(
                            "velocity_kick_thin: the number of particles is not the cube of a multiple of it");
                }
                std::vector<KickParticle> local;
                local.reserve(npart);
                const double mass_factor = double(thin) * thin * thin;
                for (size_t i = 0; i < npart; i++) {
                    auto & source = const_cast<P &>(part[i]);
                    KickParticle q{};
                    q.id = (long long int)id_of(i);
                    if (thin > 1) {
                        const long long int l = q.id - first;
                        if (l >= ntot)
                            throw std::runtime_error("velocity_kick_thin: the IDs are not the points of the lattice");
                        if (l / (side * side) % thin != 0 or l / side % side % thin != 0 or l % side % thin != 0)
                            continue;
                    }
                    const auto * x = FML::PARTICLE::GetPos(source);
                    const auto * v = FML::PARTICLE::GetVel(source);
                    for (int k = 0; k < 3; k++) {
                        q.pos[k] = double(x[k]);
                        q.vel[k] = double(v[k]) * context.velocity_to_kms;
                    }
                    q.mass = double(FML::PARTICLE::GetMass(source)) * mass_factor;
                    q.fofid = FML::FOF::no_FoF_ID;
                    q.index = i;
                    local.push_back(q);
                }
                particles.create(
                    local, size_t(double(local.size()) * allocation_factor) + 16, FML::PARTICLE::Input::Local);
            }

            inline int kick_field_nmesh(const VelocityKickSettings & s, size_t ntot) {
                return s.field_nmesh > 0 ? s.field_nmesh : std::max(2, int(std::lround(std::cbrt(double(ntot)))));
            }

            /// The properties of the simulation in the table
            inline void describe_kick_table(VelocityKickTable & t,
                                            FML::PARTICLE::MPIParticles<KickParticle> & particles,
                                            const VelocityKickSettings & settings,
                                            const HaloSettings & fof,
                                            const AnalysisContext & context) {
                double mass = 0.0;
                for (const auto & p : particles)
                    mass += p.mass;
                FML::SumOverTasks(&mass);
                const double ntot = double(particles.get_npart_total());
                t.scale_factor = context.scale_factor;
                t.separation = context.boxsize / std::cbrt(ntot);
                t.particle_mass = mass / ntot * context.mass_to_msunh;
                t.Omega_m0 = context.background.Omega_m0;
                t.E = context.background.E(context.scale_factor);
                t.field_velocity = kick_field_velocity(context, settings.sigma8);
                t.halo_definition = kick_halo_definition(fof);
            }

            /// (V200m / sigma_E)^2 of halos with the particle mass and cosmology of the table, up to a constant
            inline double kick_v200_ratio(const VelocityKickTable & t) {
                const double m = 1000.0 * t.particle_mass; // The ratio hardly depends on the number of particles
                return std::pow(m, 2.0 / 3.0) * std::cbrt(t.Omega_m0) / t.scale_factor /
                       std::pow(KickHalos::expected_dispersion(m, t.E), 2);
            }
        } // namespace detail

        /// The dispersion profiles of a (converged) simulation: the table for apply_velocity_kick. id_of(i): the ID of
        /// particle i. Collective
        template <class P, class ID>
        VelocityKickTable measure_velocity_kick_table(const P * part,
                                                      size_t npart,
                                                      ID && id_of,
                                                      const VelocityKickSettings & settings,
                                                      const HaloSettings & fof,
                                                      const AnalysisContext & context,
                                                      double allocation_factor = 1.25) {
            settings.validate();
            context.validate();
            FML::PARTICLE::MPIParticles<detail::KickParticle> particles;
            detail::copy_for_kick(part, npart, id_of, context, settings.thin, allocation_factor, particles);
            VelocityKickTable t;
            t.init(settings.nparticle_edges);
            detail::describe_kick_table(t, particles, settings, fof, context);
            detail::KickHalos halos;
            halos.create(particles, fof, context);
            detail::stack_kick_halos(particles.get_particles_ptr(), halos, settings.max_sigma_ratio, t);
            const auto state =
                detail::kick_local_state(particles, detail::kick_field_nmesh(settings, particles.get_npart_total()));
            detail::stack_kick_field(particles.get_particles_ptr(), halos, state, t);
            return t;
        }

        /// Changes the velocities of the particles. id_of(i): a unique ID of particle i (for the random numbers, so that
        /// the result does not depend on the number of tasks). Collective
        template <class P, class ID>
        VelocityKickResult apply_velocity_kick(P * part,
                                               size_t npart,
                                               ID && id_of,
                                               const VelocityKickSettings & settings,
                                               const HaloSettings & fof,
                                               const AnalysisContext & context,
                                               double allocation_factor = 1.25) {
            settings.validate();
            context.validate();
            constexpr int nx = VelocityKickTable::nx, nd = VelocityKickTable::nd;
            const auto target = VelocityKickTable::read(settings.table_at(context.redshift()));
            FML::PARTICLE::MPIParticles<detail::KickParticle> particles;
            detail::copy_for_kick(part, npart, id_of, context, 1, allocation_factor, particles);

            VelocityKickResult r;
            r.before.init(target.n_edges);
            detail::describe_kick_table(r.before, particles, settings, fof, context);
            r.after = r.before;
            if (r.before.halo_definition != target.halo_definition)
                throw std::runtime_error("velocity_kick: the halos of the table are defined differently.\n  table: " +
                                         target.halo_definition + "\n  here:  " + r.before.halo_definition);
            auto differs = [](double a, double b, double tolerance) { return std::abs(a / b - 1.0) > tolerance; };
            if (differs(r.before.separation, target.separation, 0.05))
                r.warnings.push_back("the table is for a mean particle separation of " + std::to_string(target.separation) +
                                     " Mpc/h, not " + std::to_string(r.before.separation) +
                                     ": the dispersions depend on the resolution");
            if (differs(r.before.scale_factor, target.scale_factor, 0.02))
                r.warnings.push_back("the table is for a = " + std::to_string(target.scale_factor) + ", not " +
                                     std::to_string(r.before.scale_factor));
            r.halo_scaling = detail::kick_v200_ratio(r.before) / detail::kick_v200_ratio(target);
            if (target.field_velocity > 0.0 and r.before.field_velocity > 0.0)
                r.field_scaling = std::pow(r.before.field_velocity / target.field_velocity, 2);
            else if (settings.field)
                r.warnings.push_back("the field part of the table is not scaled to this cosmology (velocity_kick_sigma8 is "
                                     "needed here and in the table)");

            // The table without gaps: empty x bins from the nearest, bins with few halos from the next smaller one
            const int nb = int(target.n_edges.size());
            std::vector<std::array<double, 2>> T(size_t(nb) * nx, {-1.0, -1.0});
            for (int b = 0; b < nb; b++) {
                auto * row = &T[size_t(b) * nx];
                if (target.nhalo[b] >= settings.min_halos) {
                    std::array<std::array<double, 2>, nx> raw;
                    for (int ix = 0; ix < nx; ix++)
                        raw[ix] = target.dispersion2(b, ix);
                    for (int ix = 0; ix < nx; ix++)
                        for (int d = 0; d < nx and row[ix][0] < 0.0; d++)
                            for (int j : {ix - d, ix + d})
                                if (j >= 0 and j < nx and raw[j][0] >= 0.0 and row[ix][0] < 0.0)
                                    row[ix] = raw[j];
                }
                if (row[0][0] < 0.0 and b > 0)
                    std::copy(row - nx, row, row);
            }
            std::array<double, nd> Tf;
            Tf.fill(-1.0);
            auto field_good = [&](int j) { return j >= 0 and j < nd and target.field_count[j] >= 100.0; };
            for (int i = 0; i < nd; i++)
                for (int d = 0; d < nd and Tf[i] < 0.0; d++)
                    for (int j : {i - d, i + d})
                        if (Tf[i] < 0.0 and field_good(j))
                            Tf[i] = target.field_s2[j] / target.field_count[j] * r.field_scaling;
            if (settings.field and Tf[0] < 0.0)
                throw std::runtime_error("velocity_kick_table has no particles outside halos (velocity_kick_field = false)");

            auto * p = particles.get_particles_ptr();
            const size_t np = particles.get_npart();
            detail::KickHalos halos;
            halos.create(particles, fof, context);
            r.nhalo = halos.size();
            double inside = 0.0;
            for (double n : halos.n)
                inside += n;
            r.fraction_in_halos = inside / double(particles.get_npart_total());
            detail::stack_kick_halos(p, halos, settings.max_sigma_ratio, r.before);
            const auto state =
                detail::kick_local_state(particles, detail::kick_field_nmesh(settings, particles.get_npart_total()));
            detail::stack_kick_field(p, halos, state, r.before);

            // Unit random velocities of the halo particles: 3 numbers per member, in the order of halos.member. A sum of
            // plane waves with random phases that only depend on the halo, so all tasks have the same field
            std::vector<float> g(3 * halos.member.size(), 0.0f);
            const auto * first = halos.member.data();
            const uint64_t seed = uint64_t(settings.seed);
            constexpr int nwave = 64;
            const auto moments = halos.sum(6, [&](size_t h, const size_t * m, size_t nm, double * out) {
                float * gh = &g[3 * size_t(m - first)];
                if (settings.correlation_length > 0.0) {
                    const double inv = 1.0 / (settings.correlation_length * halos.radius[h]);
                    detail::KickRandom random(seed, uint64_t(halos.min_id[h]), 1);
                    std::vector<std::array<double, 3>> x(nm);
                    for (size_t j = 0; j < nm; j++)
                        x[j] = halos.relative(h, p[m[j]].pos);
                    std::vector<double> sum(nm);
                    for (int k = 0; k < 3; k++) {
                        std::fill(sum.begin(), sum.end(), 0.0);
                        for (int w = 0; w < nwave; w++) {
                            const double kx = random.normal() * inv, ky = random.normal() * inv,
                                         kz = random.normal() * inv, phase = 2.0 * M_PI * random.uniform();
                            for (size_t j = 0; j < nm; j++)
                                sum[j] += std::cos(kx * x[j][0] + ky * x[j][1] + kz * x[j][2] + phase);
                        }
                        for (size_t j = 0; j < nm; j++)
                            gh[3 * j + k] = float(sum[j]);
                    }
                } else {
                    for (size_t j = 0; j < nm; j++) {
                        detail::KickRandom random(seed, uint64_t(p[m[j]].id), 2);
                        for (int k = 0; k < 3; k++)
                            gh[3 * j + k] = float(random.normal());
                    }
                }
                for (size_t j = 0; j < nm; j++)
                    for (int k = 0; k < 3; k++) {
                        out[k] += gh[3 * j + k];
                        out[3 + k] += double(gh[3 * j + k]) * gh[3 * j + k];
                    }
            });

            // Zero mean and unit variance over the members, times the missing dispersion
            const auto kick_mean = halos.sum(3, [&](size_t h, const size_t * m, size_t nm, double * out) {
                float * gh = &g[3 * size_t(m - first)];
                const int b = r.before.n_bin(halos.n[h]);
                double mean[3], norm[3];
                for (int k = 0; k < 3; k++) {
                    mean[k] = moments[6 * h + k] / halos.n[h];
                    const double var = moments[6 * h + 3 + k] / halos.n[h] - mean[k] * mean[k];
                    norm[k] = var > 1e-12 ? 1.0 / std::sqrt(var) : 0.0;
                }
                for (size_t j = 0; j < nm; j++) {
                    const auto d = halos.relative(h, p[m[j]].pos);
                    const double radius = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    double amplitude[2] = {0.0, 0.0}, gr = 0.0, u[3], rhat[3];
                    if (b >= 0) {
                        const int ix = VelocityKickTable::x_bin(radius / halos.radius[h]);
                        const auto S = r.before.dispersion2(b, ix);
                        const auto & want = T[size_t(b) * nx + ix];
                        for (int l = 0; l < 2; l++)
                            if (want[l] >= 0.0)
                                amplitude[l] = halos.sigma_e[h] *
                                               std::sqrt(std::max(want[l] * r.halo_scaling - std::max(S[l], 0.0), 0.0));
                    }
                    for (int k = 0; k < 3; k++) {
                        u[k] = (gh[3 * j + k] - mean[k]) * norm[k];
                        rhat[k] = radius > 0.0 ? d[k] / radius : 0.0;
                        gr += u[k] * rhat[k];
                    }
                    for (int k = 0; k < 3; k++) {
                        gh[3 * j + k] = float(amplitude[0] * gr * rhat[k] + amplitude[1] * (u[k] - gr * rhat[k]));
                        out[k] += gh[3 * j + k];
                    }
                }
            });
#ifdef USE_OMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
            for (size_t i = 0; i < halos.local.size(); i++) {
                const size_t h = halos.local[i];
                for (size_t j = halos.start[i]; j < halos.start[i + 1]; j++)
                    for (int k = 0; k < 3; k++)
                        p[halos.member[j]].vel[k] += g[3 * j + k] - kick_mean[3 * h + k] / halos.n[h];
            }

            if (settings.field) {
#ifdef USE_OMP
#pragma omp parallel for
#endif
                for (size_t i = 0; i < np; i++) {
                    if (halos.in_halo[i])
                        continue;
                    const int b = VelocityKickTable::d_bin(state[4 * i]);
                    const double S = r.before.field_count[b] > 0.0 ? r.before.field_s2[b] / r.before.field_count[b] : 0.0;
                    const double amplitude = std::sqrt(std::max(Tf[b] - S, 0.0));
                    detail::KickRandom random(seed, uint64_t(p[i].id), 3);
                    for (int k = 0; k < 3; k++)
                        p[i].vel[k] += amplitude * random.normal();
                }
            }
            detail::stack_kick_halos(p, halos, settings.max_sigma_ratio, r.after);
            detail::stack_kick_field(p, halos, state, r.after); // About the mean velocity before the kick

            // Back to the particles (the halo finder reorders the copy, but does not move particles between tasks)
#ifdef USE_OMP
#pragma omp parallel for
#endif
            for (size_t i = 0; i < np; i++) {
                auto * v = FML::PARTICLE::GetVel(part[p[i].index]);
                for (int k = 0; k < 3; k++)
                    v[k] = std::decay_t<decltype(v[0])>(p[i].vel[k] / context.velocity_to_kms);
            }
            return r;
        }
    } // namespace ANALYSIS
} // namespace FML
#endif
