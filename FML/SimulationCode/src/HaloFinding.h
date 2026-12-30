#ifndef HALOFINDING_HEADER
#define HALOFINDING_HEADER

#include <FML/FriendsOfFriends/FoF.h>
#include <FML/FriendsOfFriends/RelaxedFoF.h>
#include <FML/FriendsOfFriends/SphericalOverdensity.h>
#include <FML/GadgetUtils/GadgetUtilsHDF5.h>
#include <FML/Global/Global.h>
#include <FML/Global/MPICounts.h>
#include <FML/HaloModel/MassFunctionFits.h>
#include <FML/MPIParticles/MPIParticles.h>
#include <FML/NBody/NBody.h>
#include <FML/Spline/Spline.h>
#include <FML/Units/Units.h>

#include "OutputUtils.h"
#include "Species.h"

#include <array>
#include <climits>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

//=============================================================================
// Friends-of-friends halos at the outputs (fof = true): a halo catalogue (text or HDF5) and the mass function
// with the Tinker et al. 2008 (Delta = 200 mean) and Watson et al. 2013 (FoF) fits for comparison.
//
// Optionally (fof_so_definitions, e.g. {"200m", "200c", "vir"}) the spherical overdensity masses around the FoF halos:
// shrinking sphere center, then the radius where the mean enclosed density of all the CDM+baryon particles is Delta
// times the reference density (m: the mean CDM+baryon density, c: the critical density, vir: Bryan & Norman 1998),
// with a mass function per definition and the Tinker et al. 2008 fit for the same Delta.
//
// The halos are made of the CDM+baryon particles (the neutrino particles, if any, are not included). With CDM and
// baryons as separate particles both are linked together (particles with masses Omega_i / OmegaCB) and the linking
// length is in units of the mean separation of the particles of one species. Masses are in Msun/h from OmegaCB.
//
// With fof_relaxed = true the halos are found with relaxed FoF (FriendsOfFriends/RelaxedFoF.h; Dai et al. 2019 as
// FastPM's RFOF) instead; the catalogue then also has the pass and bin that found each halo, its linking length
// and its velocity dispersion over that of the scaling relation.
//=============================================================================

template <int NDIM, class T>
class NBodySimulation;

namespace SIMCODE {

    /// Equal-mass CDM+baryon particle mass in Msun/h (boxsize in comoving Mpc/h).
    inline double halo_particle_mass_msunh(double omega_cb, double boxsize, double H0_hmpc, size_t npart_total) {
        return 3.0 * omega_cb * FML::UTILS::SI::MplMpl_over_H0_msunh * std::pow(boxsize * H0_hmpc, 3) / double(npart_total);
    }

    /// A halo as written to the catalogue (code units: positions in [0,1), velocities in code units, mass in units
    /// of the mass of a CDM+baryon particle of one species)
    template <int NDIM>
    struct HaloRecord {
        long long int id;
        long long int np;
        double mass;
        std::array<double, NDIM> pos, vel, vel_rms;
        // Spherical overdensity (if fof_so_definitions is not empty): center, velocity (inside the radius of the first
        // definition), and mass, radius, number of particles for each definition
        std::array<double, NDIM> so_pos{}, so_vel{}, so_vel_rms{};
        std::vector<double> so_mass, so_radius;
        std::vector<long long int> so_npart;
        bool so_truncated{false}; // The sphere reached the search radius (the buffer)
        bool so_overlap{false};   // The SO center is inside the radius (first definition) of a more massive halo
        // Relaxed FoF (fof_relaxed): the pass and bin (0: the shrinking passes of paper mode) that found the halo,
        // its linking length (units of the mean separation) and sigma_v / V_std(M, z)
        int rfof_pass{-1}, rfof_bin{-1};
        double rfof_linking_length{0.0}, rfof_vdisp_ratio{0.0};
    };

    /// What relaxed FoF needs besides the settings: the redshift and E(z) = H(z)/H0, the units of the halo masses
    /// (Msun/h per unit of get_mass) and velocities (peculiar km/s per code unit), the mean separation (box units)
    /// the linking lengths are in units of and the factor the particle numbers (nmin, bin edges) are scaled by (the
    /// number of particles per particle of one species with particle_baryons)
    struct RelaxedFoFContext {
        double redshift{0.0};
        double E_of_z{1.0};
        double mass_unit_msunh{1.0};
        double velocity_unit_kms{1.0};
        double mean_particle_separation{0.0};
        double number_scale{1.0};
    };

    /// The relaxed FoF parameters from the settings (particle numbers times number_scale)
    inline FML::FOF::RelaxedFoFParameters relaxed_fof_parameters(const FoFSettings & s, double number_scale = 1.0) {
        FML::FOF::RelaxedFoFParameters p;
        p.mode = s.relaxed_mode == "paper" ? FML::FOF::RelaxedFoFParameters::Mode::paper
                                           : FML::FOF::RelaxedFoFParameters::Mode::fastpm;
        p.l1 = s.relaxed_l1;
        p.l6 = s.relaxed_l6;
        p.a1 = s.relaxed_a1;
        p.a2 = s.relaxed_a2;
        p.linking_length_min = s.relaxed_linking_length_min;
        p.bin_edges.clear();
        for (int e : s.relaxed_bin_edges)
            p.bin_edges.push_back(size_t(std::lround(e * number_scale)));
        p.nmin = int(std::lround(s.relaxed_nmin * number_scale));
        p.velocity_rejection = s.relaxed_velocity_rejection;
        p.b1 = s.relaxed_b1;
        p.b2 = s.relaxed_b2;
        p.r0_min = s.relaxed_r0_min;
        return p;
    }

    /// The particle used to link CDM and baryons together: position, velocity and mass
    template <int NDIM>
    struct FoFParticle {
        double pos[NDIM];
        double vel[NDIM];
        double mass;
        double * get_pos() { return pos; }
        double * get_vel() { return vel; }
        double get_mass() const { return mass; }
        constexpr int get_ndim() const { return NDIM; }
    };

    /// Run the FoF finder and return the halos found on this task
    template <int NDIM, class P>
    std::vector<HaloRecord<NDIM>> find_fof_halos(P * part,
                                                 size_t npart,
                                                 const FoFSettings & settings,
                                                 double boxsize,
                                                 double linking_length,
                                                 int nmin_per_halo,
                                                 const std::vector<double> & so_thresholds = {},
                                                 double total_mass = 0.0,
                                                 const RelaxedFoFContext * relaxed = nullptr) {
        std::vector<HaloRecord<NDIM>> halos;
        auto add = [&](const auto & g) {
            HaloRecord<NDIM> h;
            h.id = (long long int)g.id;
            h.np = (long long int)g.np;
            h.mass = g.mass;
            for (int idim = 0; idim < NDIM; idim++) {
                h.pos[idim] = g.pos[idim];
                h.vel[idim] = g.vel[idim];
                h.vel_rms[idim] = g.vel_rms[idim];
            }
            halos.push_back(h);
        };
        if (settings.relaxed and relaxed) {
            // NB: does not reorder the particles (standard FoF sorts them)
            const auto params = relaxed_fof_parameters(settings, relaxed->number_scale);
            const auto groups = FML::FOF::RelaxedFriendsOfFriends<P, NDIM>(part,
                                                                           npart,
                                                                           params,
                                                                           relaxed->redshift,
                                                                           relaxed->E_of_z,
                                                                           relaxed->mass_unit_msunh,
                                                                           relaxed->velocity_unit_kms,
                                                                           true,
                                                                           settings.buffer_length_mpch / boxsize,
                                                                           nullptr,
                                                                           nullptr,
                                                                           relaxed->mean_particle_separation,
                                                                           settings.nmesh_max);
            halos.reserve(groups.size());
            for (auto & g : groups) {
                add(g);
                halos.back().rfof_pass = g.pass;
                halos.back().rfof_bin = g.bin;
                halos.back().rfof_linking_length = g.linking_length;
                halos.back().rfof_vdisp_ratio = g.vdisp_ratio;
            }
        } else {
            std::vector<FML::FOF::FoFHalo<P, NDIM>> groups;
            FML::FOF::FriendsOfFriends<P, NDIM>(part,
                                                npart,
                                                linking_length,
                                                nmin_per_halo,
                                                true,
                                                settings.buffer_length_mpch / boxsize,
                                                groups,
                                                settings.nmesh_max);
            halos.reserve(groups.size());
            for (auto & g : groups)
                add(g);
        }

        // Spherical overdensity around the FoF halos. The first shrinking sphere has 1.5 times the radius of a
        // sphere with the FoF mass and 200 times the mean density
        if (not so_thresholds.empty()) {
            std::vector<std::array<double, NDIM>> centers;
            std::vector<double> initial_radius;
            for (auto & h : halos) {
                centers.push_back(h.pos);
                initial_radius.push_back(1.5 * std::cbrt(3.0 * h.mass / (4.0 * M_PI * 200.0 * total_mass)));
            }
            auto so = FML::FOF::SphericalOverdensity<P, NDIM>(part,
                                                              npart,
                                                              total_mass,
                                                              centers,
                                                              initial_radius,
                                                              so_thresholds,
                                                              settings.buffer_length_mpch / boxsize,
                                                              20,
                                                              8 * 1024 * 1024,
                                                              settings.so_grow_radius_factor);
            for (size_t i = 0; i < halos.size(); i++) {
                auto & h = halos[i];
                h.so_pos = so[i].pos;
                h.so_vel = so[i].vel;
                h.so_vel_rms = so[i].vel_rms;
                h.so_mass = so[i].mass;
                h.so_radius = so[i].radius;
                h.so_npart = so[i].npart;
                h.so_truncated = so[i].truncated;
            }
        }
        return halos;
    }

    /// The overdensity of a SO definition in units of the mean CDM+baryon density at scale factor a: "<Delta>m"
    /// (or b: mean CDM+baryon density), "<Delta>c" (critical density) or "vir" (Bryan & Norman 1998)
    inline double so_overdensity(const std::string & definition, const Cosmology & cosmo, double a) {
        const double OmegaCB_a = cosmo.Omega_cb(a);
        const auto def = parse_so_definition(definition);
        if (def.virial) {
            const double x = cosmo.Omega_m(a) - 1.0;
            const double Delta_c = 18.0 * M_PI * M_PI + 82.0 * x - 39.0 * x * x;
            return Delta_c / OmegaCB_a;
        }
        return def.reference == 'c' ? def.Delta / OmegaCB_a : def.Delta;
    }

    /// Flag the halos whose SO center lies inside the radius (of the first definition) of a more massive halo (on
    /// any task; for equal SO masses the one with more FoF particles, then the lower ID, is the main halo: a small FoF
    /// halo's SO sphere can move to the center of its big neighbor). Positions and radii in box units
    template <int NDIM>
    void flag_overlapping_so_halos(std::vector<HaloRecord<NDIM>> & halos) {
        // All halos (center, radius, mass) on all tasks
        std::vector<double> local;
        for (auto & h : halos) {
            for (int idim = 0; idim < NDIM; idim++)
                local.push_back(h.so_pos[idim]);
            local.push_back(h.so_radius.empty() ? 0.0 : h.so_radius[0]);
            local.push_back(h.so_mass.empty() ? 0.0 : h.so_mass[0]);
            local.push_back(double(h.np));
            local.push_back(double(h.id));
        }
        const int stride = NDIM + 4;
        std::vector<double> all = local;
#ifdef USE_MPI
        all = FML::COMMUNICATION::gather_records_checked(local, true);
#endif
        const size_t nall = all.size() / stride;
        double rmax = 0.0;
        for (size_t j = 0; j < nall; j++)
            rmax = std::max(rmax, all[j * stride + NDIM]);
        if (nall == 0 or rmax <= 0.0)
            return;
        // Cells of size >= rmax
        const int ncell = std::max(1, std::min(256, int(1.0 / rmax)));
        auto cell_of = [&](const double * x, int idim) { return std::min(int(x[idim] * ncell), ncell - 1); };
        auto key_of = [&](const std::array<int, NDIM> & c) {
            long long int k = 0;
            for (int idim = 0; idim < NDIM; idim++)
                k = k * ncell + ((c[idim] % ncell) + ncell) % ncell;
            return k;
        };
        std::map<long long int, std::vector<size_t>> cells;
        for (size_t j = 0; j < nall; j++) {
            std::array<int, NDIM> c;
            for (int idim = 0; idim < NDIM; idim++)
                c[idim] = cell_of(&all[j * stride], idim);
            cells[key_of(c)].push_back(j);
        }
        for (auto & h : halos) {
            const double m = h.so_mass.empty() ? 0.0 : h.so_mass[0];
            std::array<int, NDIM> c0;
            for (int idim = 0; idim < NDIM; idim++)
                c0[idim] = cell_of(h.so_pos.data(), idim);
            const int nr = std::min(1, ncell / 2);
            std::array<int, NDIM> off;
            off.fill(-nr);
            bool done = false;
            std::map<long long int, bool> visited;
            while (not done and not h.so_overlap) {
                std::array<int, NDIM> c;
                for (int idim = 0; idim < NDIM; idim++)
                    c[idim] = c0[idim] + off[idim];
                const auto key = key_of(c);
                if (not visited[key]) {
                    visited[key] = true;
                    auto it = cells.find(key);
                    if (it != cells.end())
                        for (auto j : it->second) {
                            const double * o = &all[j * stride];
                            const double mo = o[NDIM + 1];
                            // More massive (ties: more FoF particles, then the lower ID)
                            const double np = double(h.np), npo = o[NDIM + 2];
                            if (not(mo > m or (mo == m and (npo > np or (npo == np and o[NDIM + 3] < double(h.id))))))
                                continue;
                            double r2 = 0.0;
                            for (int idim = 0; idim < NDIM; idim++) {
                                double d = h.so_pos[idim] - o[idim];
                                d -= std::round(d);
                                r2 += d * d;
                            }
                            if (r2 < o[NDIM] * o[NDIM])
                                h.so_overlap = true;
                        }
                }
                int idim = 0;
                while (idim < NDIM) {
                    if (++off[idim] <= nr)
                        break;
                    off[idim] = -nr;
                    idim++;
                }
                done = idim == NDIM;
            }
        }
    }

} // namespace SIMCODE

/// The FoF halos (and their SO masses) of the CDM+baryon particles in code units (masses in units of the mean
/// particle mass, positions in [0,1)). npart_total: the total number of CDM+baryon particles
template <int NDIM, class T>
std::vector<SIMCODE::HaloRecord<NDIM>> find_cb_halos(NBodySimulation<NDIM, T> & sim,
                                                    const std::vector<double> & so_thresholds,
                                                    long long int & npart_total,
                                                    double redshift) {
    using Halo = SIMCODE::HaloRecord<NDIM>;
    const auto & settings = sim.get_parameters().fof;
    const double boxsize = sim.get_parameters().simulation.boxsize;
    std::vector<Halo> halos;
    npart_total = 0;

    // Relaxed FoF: masses in units of the mean particle mass -> Msun/h, code velocities -> peculiar km/s, linking
    // lengths in units of the mean separation of one species (n_one_species particles)
    auto relaxed_context = [&](long long int n_one_species) {
        const auto cosmo = sim.get_cosmology();
        SIMCODE::RelaxedFoFContext c;
        c.redshift = redshift;
        c.E_of_z = cosmo->HoverH0_of_a(1.0 / (1.0 + redshift));
        c.mass_unit_msunh = SIMCODE::halo_particle_mass_msunh(cosmo->get_Omegab() + cosmo->get_OmegaCDM(),
                                                              boxsize,
                                                              sim.get_gravity_model()->H0_hmpc,
                                                              size_t(npart_total)) *
                            cosmo->cb_mass_factor(1.0 / (1.0 + redshift));
        c.velocity_unit_kms = 100.0 * boxsize * (1.0 + redshift);
        c.mean_particle_separation = 1.0 / std::pow(double(n_one_species), 1.0 / NDIM);
        c.number_scale = double(npart_total) / double(n_one_species);
        return c;
    };

    if (not sim.has_baryons()) {
        auto & part = sim.get_particles();
        npart_total = (long long int)part.get_npart_total();
        const auto context = relaxed_context(npart_total);
        halos = SIMCODE::find_fof_halos<NDIM, T>(part.get_particles_ptr(),
                                                 part.get_npart(),
                                                 settings,
                                                 boxsize,
                                                 settings.linking_length,
                                                 settings.nmin_per_halo,
                                                 so_thresholds,
                                                 double(npart_total),
                                                 &context);
    } else {
        // CDM and baryons linked together. The particle masses are Omega_i / OmegaCB in units of the mean mass of all
        // the particles (times 1 + eps with the mass-encoded relative mode). The linking length is in units of the mean
        // separation of one species and the minimum number of particles is that of one species (so the halos are the
        // same as with one species)
        using P = SIMCODE::FoFParticle<NDIM>;
        std::vector<P> fofpart;
        long long int n_one_species = 0;
        sim.for_each_cb_species([&](auto & particles, const SIMCODE::SpeciesInfo &) {
            npart_total += (long long int)particles.get_npart_total();
        });
        sim.for_each_cb_species([&](auto & particles, const SIMCODE::SpeciesInfo & info) {
            n_one_species = (long long int)particles.get_npart_total();
            const double mass =
                sim.cb_weight(info, 1.0 / (1.0 + redshift)) * double(npart_total) / double(particles.get_npart_total());
            for (auto & p : particles) {
                P q;
                const auto * pos = FML::PARTICLE::GetPos(p);
                const auto * vel = FML::PARTICLE::GetVel(p);
                for (int idim = 0; idim < NDIM; idim++) {
                    q.pos[idim] = pos[idim];
                    q.vel[idim] = vel[idim];
                }
                // Times the particle mass 1 + eps (particle_baryon_relative_mode = mass, mass_ini; 1 otherwise)
                q.mass = mass * FML::PARTICLE::GetMass(p);
                fofpart.push_back(q);
            }
        });
        const double linking_length = settings.linking_length * std::cbrt(double(npart_total) / double(n_one_species));
        const int nmin = int(std::lround(settings.nmin_per_halo * double(npart_total) / double(n_one_species)));
        const auto context = relaxed_context(n_one_species);
        halos = SIMCODE::find_fof_halos<NDIM, P>(fofpart.data(),
                                                 fofpart.size(),
                                                 settings,
                                                 boxsize,
                                                 linking_length,
                                                 nmin,
                                                 so_thresholds,
                                                 double(npart_total),
                                                 &context);
    }
    if (not so_thresholds.empty())
        SIMCODE::flag_overlapping_so_halos<NDIM>(halos);
    return halos;
}

/// Convert the halos to physical units: masses Msun/h (mass_norm: the mean particle mass), positions Mpc/h and
/// peculiar velocities km/s
template <int NDIM>
void halos_to_physical_units(std::vector<SIMCODE::HaloRecord<NDIM>> & halos,
                             double mass_norm,
                             double boxsize,
                             double redshift) {
    // Code masses are in units of the mean mass -> Msun/h (mass_norm), code positions are in [0,1) -> Mpc/h
    const double pos_norm = boxsize;
    // Code velocities are a^2 dx/dt / (H0 Box) -> peculiar km/s
    const double vel_norm = 100.0 * boxsize * (1.0 + redshift);
    for (auto & g : halos) {
        g.mass *= mass_norm;
        for (int idim = 0; idim < NDIM; idim++) {
            g.pos[idim] *= pos_norm;
            g.vel[idim] *= vel_norm;
            g.vel_rms[idim] *= vel_norm;
            g.so_pos[idim] *= pos_norm;
            g.so_vel[idim] *= vel_norm;
            g.so_vel_rms[idim] *= vel_norm;
        }
        for (auto & m : g.so_mass)
            m *= mass_norm;
        for (auto & r : g.so_radius)
            r *= pos_norm;
    }
}

/// The FoF mass function (with the Tinker (Delta = 200 mean) and Watson (FoF) fits) and the SO mass functions (with
/// the Tinker fit for the same Delta), written to snapshot_folder (task 0)
template <int NDIM, class T>
void write_mass_functions(NBodySimulation<NDIM, T> & sim,
                          const std::vector<SIMCODE::HaloRecord<NDIM>> & halos,
                          const std::vector<std::string> & so_definitions,
                          const std::vector<double> & so_thresholds,
                          double redshift,
                          const std::string & snapshot_folder) {
    using Halo = SIMCODE::HaloRecord<NDIM>;
    namespace HM = FML::COSMOLOGY::HALOMODEL; // The mass function fits
    const std::string redshiftstring = redshift_to_string(redshift);
    const auto & settings = sim.get_parameters().fof;
    const double H0_hmpc = sim.get_gravity_model()->H0_hmpc;
    const double boxsize = sim.get_parameters().simulation.boxsize;
    const auto cosmo = sim.get_cosmology();
    const double OmegaCB = cosmo->get_Omegab() + cosmo->get_OmegaCDM();
    const double MplMpl_over_H0Msunh = FML::UTILS::SI::MplMpl_over_H0_msunh;
    const int nbins = settings.massfunction_nbins;
    const double massmin = settings.massfunction_Mmin;
    const double massmax = settings.massfunction_Mmax;
    const double dlogM = std::log(massmax / massmin) / double(nbins);
    std::vector<double> logM(nbins, 0.0);
    for (int i = 0; i < nbins; i++)
        logM[i] = std::log(massmin) + dlogM * (i + 0.5);

    // n(>M) and dn/dlnM of a set of masses, both at the bin centers M = exp(logM[i]): dn/dlnM counts the halos in
    // [Mmin e^(i dlogM), Mmin e^((i+1) dlogM)) (floor: halos below Mmin are not in bin 0) and n(>M) all halos
    // (also those above Mmax) with mass >= the bin center
    auto mass_function = [&](const std::function<double(const Halo &)> & mass_of,
                             std::vector<double> & nofM,
                             std::vector<double> & dnofM) {
        nofM.assign(nbins, 0.0);
        dnofM.assign(nbins, 0.0);
        for (auto & g : halos) {
            const double x = std::log(mass_of(g) / massmin) / dlogM;
            const double index = std::floor(x);
            if (index >= 0.0 and index < double(nbins))
                dnofM[int(index)] += 1.0;
            // The last bin center <= mass
            const double icenter = std::floor(x - 0.5);
            if (icenter >= 0.0)
                nofM[int(std::min(icenter, double(nbins - 1)))] += 1.0;
        }
        FML::SumArrayOverTasks(dnofM.data(), nbins);
        FML::SumArrayOverTasks(nofM.data(), nbins);
        for (int i = nbins - 2; i >= 0; i--) {
            nofM[i] += nofM[i + 1];
        }
        for (int i = 0; i < nbins; i++) {
            nofM[i] /= std::pow(boxsize, NDIM);
            dnofM[i] /= std::pow(boxsize, NDIM) * dlogM;
        }
    };

    // sigma(M) and dln sigma / dln M of the linear CDM+baryon P(k) at this redshift (if we have it): the fits are
    // dn/dlnM = f(sigma) rho / M |dln sigma / dln M|
    std::vector<double> sigma_of_M(nbins, 0.0), dlnsigma_dlnM(nbins, 0.0);
    const auto & power_initial_spline = sim.get_power_initial_spline();
    const auto grav = sim.get_gravity_model();
    const bool have_fits = power_initial_spline and NDIM == 3;
    // rho_cb in Msun/h / (Mpc/h)^3
    const double rho = 3.0 * OmegaCB * MplMpl_over_H0Msunh * std::pow(H0_hmpc, 3);
    if (have_fits) {
        // sigma(R) of the linear P_cb(k, z) over the range of the P(k) table
        const auto krange = power_initial_spline.get_xrange();
        auto sigma_of_R = [&](double R) {
            auto pofk_over_volume = [&](double kBox) {
                return sim.linear_pofk_cb(kBox / boxsize, 1.0 / (1.0 + redshift)) / std::pow(boxsize, NDIM);
            };
            return FML::NBODY::compute_sigma_of_R(pofk_over_volume, R, boxsize, krange.first, krange.second);
        };
        auto R_of_M = [&](double M) { return std::cbrt(3.0 * M / (4.0 * M_PI * rho)); };
        if (FML::ThisTask == 0)
            std::cout << "# Mass function fits: sigma(R = 8 Mpc/h, z = " << redshift
                      << ") of the linear CDM+baryon P(k) = "
                      << sigma_of_R(8.0) << "\n";
        for (int i = 0; i < nbins; i++) {
            const double M = std::exp(logM[i]);
            const double eps = 0.01;
            sigma_of_M[i] = sigma_of_R(R_of_M(M));
            const double sp = sigma_of_R(R_of_M(M * std::exp(eps)));
            const double sm = sigma_of_R(R_of_M(M * std::exp(-eps)));
            dlnsigma_dlnM[i] = (std::log(sp) - std::log(sm)) / (2.0 * eps);
        }
    }
    auto fit = [&](int i, double f) { return f * rho / std::exp(logM[i]) * std::fabs(dlnsigma_dlnM[i]); };

    // The FoF mass function with the Tinker (Delta = 200 mean) and Watson (FoF) fits
    {
        std::vector<double> nofM, dnofM;
        mass_function([](const Halo & g) { return g.mass; }, nofM, dnofM);
        std::vector<double> dndlogM_tinker(nbins, 0.0), dndlogM_watson(nbins, 0.0);
        if (have_fits)
            for (int i = 0; i < nbins; i++) {
                dndlogM_tinker[i] = fit(i, HM::f_tinker2008_delta(sigma_of_M[i], redshift, 200.0));
                dndlogM_watson[i] = fit(i, HM::f_watson2013_fof(sigma_of_M[i]));
            }
        if (FML::ThisTask == 0) {
            std::string filename = snapshot_folder + "/massfunc_z" + redshiftstring + ".txt";
            std::ofstream fp(filename.c_str());
            if (not fp.is_open()) {
                std::cout << "Warning: Cannot write massfunction to file, failed to open [" << filename << "]\n";
            } else {
                fp << "#  M (Msun/h)         n(M) (h/Mpc)^3         dndlogM(M) (h/Mpc)^3   dndlogM Tinker08 "
                      "(Delta=200m)   dndlogM Watson13 (FoF)\n";
                for (int i = 0; i < nbins; i++) {
                    fp << std::setw(15) << std::exp(logM[i]) << " ";
                    fp << std::setw(15) << nofM[i] << " ";
                    fp << std::setw(15) << dnofM[i] << " ";
                    fp << std::setw(15) << dndlogM_tinker[i] << " ";
                    fp << std::setw(15) << dndlogM_watson[i] << " ";
                    fp << "\n";
                }
            }
        }
    }

    // The SO mass functions with the Tinker fit for the same Delta
    for (size_t id = 0; id < so_definitions.size(); id++) {
        std::vector<double> nofM, dnofM;
        // Halos whose SO center is inside a more massive halo (so_overlap) are not counted: their sphere is
        // (mostly) the other halo's
        mass_function([id](const Halo & g) { return g.so_overlap ? 0.0 : g.so_mass[id]; }, nofM, dnofM);
        std::vector<double> dndlogM_tinker(nbins, 0.0);
        if (have_fits)
            for (int i = 0; i < nbins; i++)
                dndlogM_tinker[i] = fit(i, HM::f_tinker2008_delta(sigma_of_M[i], redshift, so_thresholds[id]));
        if (FML::ThisTask == 0) {
            std::string filename =
                snapshot_folder + "/massfunc_so" + so_definitions[id] + "_z" + redshiftstring + ".txt";
            std::ofstream fp(filename.c_str());
            fp << "# Spherical overdensity " << so_definitions[id] << " (Delta = " << so_thresholds[id]
               << " times the mean CDM+baryon density) around the FoF halos, without the halos flagged as "
                  "overlapping. The Tinker fit is only given for 200 <= Delta <= 3200\n";
            fp << "#  M (Msun/h)         n(M) (h/Mpc)^3         dndlogM(M) (h/Mpc)^3   dndlogM Tinker08\n";
            for (int i = 0; i < nbins; i++) {
                fp << std::setw(15) << std::exp(logM[i]) << " ";
                fp << std::setw(15) << nofM[i] << " ";
                fp << std::setw(15) << dnofM[i] << " ";
                fp << std::setw(15) << dndlogM_tinker[i] << " ";
                fp << "\n";
            }
        }
    }
}

/// The halo catalogue as one HDF5 file (gathered on task 0; mass_norm: the mean particle mass in Msun/h)
#ifdef USE_HDF5
template <int NDIM>
void write_halo_catalogue_hdf5(const std::vector<SIMCODE::HaloRecord<NDIM>> & halos,
                               const SIMCODE::FoFSettings & settings,
                               const std::vector<double> & so_thresholds,
                               double mass_norm,
                               double boxsize,
                               double redshift,
                               const std::string & snapshot_folder) {
    const std::string redshiftstring = redshift_to_string(redshift);
    const auto & so_definitions = settings.so_definitions;
    const bool do_so = not so_thresholds.empty();
    const bool do_rfof = settings.relaxed;
    const int nso = int(so_definitions.size());
    // Gather all the halos on task 0 and write one file
    std::vector<double> local;
    for (auto & g : halos) {
        local.push_back(double(g.id));
        local.push_back(double(g.np));
        local.push_back(g.mass);
        for (int idim = 0; idim < NDIM; idim++)
            local.push_back(g.pos[idim]);
        for (int idim = 0; idim < NDIM; idim++)
            local.push_back(g.vel[idim]);
        for (int idim = 0; idim < NDIM; idim++)
            local.push_back(g.vel_rms[idim]);
        if (do_so) {
            for (int idim = 0; idim < NDIM; idim++)
                local.push_back(g.so_pos[idim]);
            for (int idim = 0; idim < NDIM; idim++)
                local.push_back(g.so_vel[idim]);
            for (int idim = 0; idim < NDIM; idim++)
                local.push_back(g.so_vel_rms[idim]);
            local.push_back(g.so_truncated ? 1.0 : 0.0);
            local.push_back(g.so_overlap ? 1.0 : 0.0);
            for (int id = 0; id < nso; id++) {
                local.push_back(g.so_mass[id]);
                local.push_back(g.so_radius[id]);
                local.push_back(double(g.so_npart[id]));
            }
        }
        if (do_rfof) {
            local.push_back(double(g.rfof_pass));
            local.push_back(double(g.rfof_bin));
            local.push_back(g.rfof_linking_length);
            local.push_back(g.rfof_vdisp_ratio);
        }
    }
    const int stride_so = 3 + 3 * NDIM + (do_so ? 3 * NDIM + 2 + 3 * nso : 0);
    const int stride = stride_so + (do_rfof ? 4 : 0);
    std::vector<double> all = FML::COMMUNICATION::gather_records_checked(local);
    if (FML::ThisTask == 0) {
        namespace H5 = FML::FILEUTILS::GADGET::HDF5;
        const size_t nhalos = all.size() / stride;
        // Column c of all halos (ncols consecutive values)
        auto column = [&](int c, int ncols) {
            std::vector<double> v(nhalos * ncols);
            for (size_t i = 0; i < nhalos; i++)
                for (int j = 0; j < ncols; j++)
                    v[i * ncols + j] = all[i * stride + c + j];
            return v;
        };
        auto to_ll = [](const std::vector<double> & v) {
            std::vector<long long int> r(v.size());
            for (size_t i = 0; i < v.size(); i++)
                r[i] = (long long int)v[i];
            return r;
        };
        const std::string filename = snapshot_folder + "/halos_z" + redshiftstring + ".hdf5";
        H5::Handle file(H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose, filename);
        H5::Handle header(H5Gcreate2(file, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "Header");
        const double attrs_d[] = {redshift, boxsize, settings.linking_length, mass_norm};
        const char * names_d[] = {"Redshift", "BoxSize", "LinkingLength", "MeanParticleMass"};
        for (int i = 0; i < 4; i++)
            H5::write_attribute(header, names_d[i], H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE, &attrs_d[i], 1);
        const long long int nh = (long long int)nhalos, nmin = settings.nmin_per_halo;
        H5::write_attribute(header, "NumHalos", H5T_NATIVE_LLONG, H5T_NATIVE_LLONG, &nh, 1);
        H5::write_attribute(header, "MinParticlesPerHalo", H5T_NATIVE_LLONG, H5T_NATIVE_LLONG, &nmin, 1);
        if (do_rfof) {
            // Relaxed FoF: the settings (LinkingLength and MinParticlesPerHalo above are those of standard FoF)
            const long long int rfof_nmin = settings.relaxed_nmin, paper = settings.relaxed_mode == "paper";
            H5::write_attribute(header, "RelaxedFoFMinParticlesPerHalo", H5T_NATIVE_LLONG, H5T_NATIVE_LLONG, &rfof_nmin, 1);
            H5::write_attribute(header, "RelaxedFoFPaperMode", H5T_NATIVE_LLONG, H5T_NATIVE_LLONG, &paper, 1);
            const double rd[] = {settings.relaxed_l1,
                                 settings.relaxed_a1,
                                 settings.relaxed_l6,
                                 settings.relaxed_a2,
                                 settings.relaxed_linking_length_min,
                                 settings.relaxed_b1,
                                 settings.relaxed_b2,
                                 settings.relaxed_r0_min};
            H5::write_attribute(header, "RelaxedFoF_l1_a1_l6_a2_lmin_b1_b2_r0min", H5T_NATIVE_DOUBLE,
                                H5T_NATIVE_DOUBLE, rd, 8);
            std::vector<long long int> edges(settings.relaxed_bin_edges.begin(), settings.relaxed_bin_edges.end());
            if (not edges.empty())
                H5::write_attribute(header, "RelaxedFoFBinEdges", H5T_NATIVE_LLONG, H5T_NATIVE_LLONG, edges.data(),
                                    edges.size());
        }
        auto write_d = [&](hid_t loc, const std::string & name, int c, int ncols) {
            auto v = column(c, ncols);
            H5::write_dataset(loc, name, H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE, v.data(), nhalos, ncols);
        };
        auto write_ll = [&](hid_t loc, const std::string & name, int c) {
            auto v = to_ll(column(c, 1));
            H5::write_dataset(loc, name, H5T_NATIVE_LLONG, H5T_NATIVE_LLONG, v.data(), nhalos, 1);
        };
        write_ll(file, "ID", 0);
        write_ll(file, "NumParticles", 1);
        write_d(file, "Mass", 2, 1);
        write_d(file, "Position", 3, NDIM);
        write_d(file, "Velocity", 3 + NDIM, NDIM);
        write_d(file, "VelocityDispersion", 3 + 2 * NDIM, NDIM);
        if (do_so) {
            const int c0 = 3 + 3 * NDIM;
            H5::Handle so(H5Gcreate2(file, "SO", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "SO");
            write_d(so, "Position", c0, NDIM);
            write_d(so, "Velocity", c0 + NDIM, NDIM);
            write_d(so, "VelocityDispersion", c0 + 2 * NDIM, NDIM);
            write_ll(so, "Truncated", c0 + 3 * NDIM);
            write_ll(so, "Overlap", c0 + 3 * NDIM + 1);
            for (int id = 0; id < nso; id++) {
                const int c = c0 + 3 * NDIM + 2 + 3 * id;
                H5::Handle g(H5Gcreate2(so, so_definitions[id].c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                             H5Gclose,
                             "SO/" + so_definitions[id]);
                H5::write_attribute(g, "Delta", H5T_NATIVE_DOUBLE, H5T_NATIVE_DOUBLE, &so_thresholds[id], 1);
                write_d(g, "Mass", c, 1);
                write_d(g, "Radius", c + 1, 1);
                write_ll(g, "NumParticles", c + 2);
            }
        }
        if (do_rfof) {
            H5::Handle rg(H5Gcreate2(file, "RelaxedFoF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "RelaxedFoF");
            write_ll(rg, "Pass", stride_so);
            write_ll(rg, "Bin", stride_so + 1);
            write_d(rg, "LinkingLength", stride_so + 2, 1);
            write_d(rg, "VelocityDispersionRatio", stride_so + 3, 1);
        }
        std::cout << "Wrote " << nhalos << " halos to " << filename << "\n";
    }
}
#endif

/// The halo catalogue as a text file (the tasks append to the same file in turn)
template <int NDIM>
void write_halo_catalogue_ascii(const std::vector<SIMCODE::HaloRecord<NDIM>> & halos,
                                const std::vector<std::string> & so_definitions,
                                double redshift,
                                const std::string & snapshot_folder,
                                bool relaxed = false) {
    const std::string redshiftstring = redshift_to_string(redshift);
    const bool do_so = not so_definitions.empty();
    const int nso = int(so_definitions.size());
    // Text catalogue: append to the same file task by task
    for (int i = 0; i < FML::NTasks; i++) {
        if (i == FML::ThisTask) {
            std::cout << "Found " << halos.size() << " halos on task " << FML::ThisTask << "\n";
            std::string filename = snapshot_folder + "/halos_z" + redshiftstring + ".txt";
            std::ofstream fp(filename.c_str(), (i == 0 ? std::ios_base::out : std::ios_base::app));
            if (not fp.is_open()) {
                std::cout << "Warning: Cannot write halos to file, failed to open [" << filename << "]\n";
            } else {
                if (i == 0) {
                    fp << "#            np     ";
                    fp << "mass (Msun/h)       ";
                    fp << "pos[] (Mpc/h)                                   ";
                    fp << "vel[] (peculiar km/s)                           ";
                    fp << "vel_rms[]  (peculiar km/s)                      ";
                    if (do_so) {
                        fp << "SO: pos[] (Mpc/h)  vel[] (km/s)  vel_rms[] (km/s)  truncated  overlap";
                        for (auto & def : so_definitions)
                            fp << "  M_" << def << " (Msun/h)  R_" << def << " (Mpc/h)  N_" << def;
                    }
                    if (relaxed)
                        fp << "  rfof: pass  bin  linking_length  sigma_v/V_std";
                    fp << "\n";
                }
                for (auto & g : halos) {
                    if (g.np > 0) {
                        fp << std::setw(15) << g.np << " ";
                        fp << std::setw(15) << g.mass << " ";
                        for (int idim = 0; idim < NDIM; idim++)
                            fp << std::setw(15) << g.pos[idim] << " ";
                        for (int idim = 0; idim < NDIM; idim++)
                            fp << std::setw(15) << g.vel[idim] << " ";
                        for (int idim = 0; idim < NDIM; idim++)
                            fp << std::setw(15) << g.vel_rms[idim] << " ";
                        if (do_so) {
                            for (int idim = 0; idim < NDIM; idim++)
                                fp << std::setw(15) << g.so_pos[idim] << " ";
                            for (int idim = 0; idim < NDIM; idim++)
                                fp << std::setw(15) << g.so_vel[idim] << " ";
                            for (int idim = 0; idim < NDIM; idim++)
                                fp << std::setw(15) << g.so_vel_rms[idim] << " ";
                            fp << std::setw(3) << int(g.so_truncated) << " " << std::setw(3) << int(g.so_overlap)
                               << " ";
                            for (int id = 0; id < nso; id++)
                                fp << std::setw(15) << g.so_mass[id] << " " << std::setw(15) << g.so_radius[id] << " "
                                   << std::setw(10) << g.so_npart[id] << " ";
                        }
                        if (relaxed)
                            fp << std::setw(4) << g.rfof_pass << " " << std::setw(3) << g.rfof_bin << " "
                               << std::setw(15) << g.rfof_linking_length << " " << std::setw(15) << g.rfof_vdisp_ratio
                               << " ";
                        fp << "\n";
                    }
                }
            }
            fp.close();
        }
#ifdef USE_MPI
        MPI_Barrier(FML::communicator);
#endif
    }
}

/// Locate FoF halos (and their spherical overdensity masses), write the halo catalogue and the mass functions
template <int NDIM, class T>
void compute_fof_halos(NBodySimulation<NDIM, T> & sim, double redshift, std::string snapshot_folder) {
    const auto & settings = sim.get_parameters().fof;
    const double H0_hmpc = sim.get_gravity_model()->H0_hmpc;
    const double boxsize = sim.get_parameters().simulation.boxsize;
    const auto cosmo = sim.get_cosmology();
    const double OmegaCB = cosmo->get_Omegab() + cosmo->get_OmegaCDM();
    const double a = 1.0 / (1.0 + redshift);

    // The spherical overdensities in units of the mean CDM+baryon density
    const auto & so_definitions = settings.so_definitions;
    std::vector<double> so_thresholds;
    for (auto & def : so_definitions)
        so_thresholds.push_back(SIMCODE::so_overdensity(def, *cosmo, a));
    if (not so_thresholds.empty() and FML::ThisTask == 0) {
        std::cout << "# Spherical overdensity masses around the FoF halos (Delta in units of the mean CDM+baryon "
                     "density):";
        for (size_t i = 0; i < so_definitions.size(); i++)
            std::cout << " " << so_definitions[i] << ": " << so_thresholds[i];
        std::cout << "\n";
    }

    // Halo finding with the CDM+baryon particles, in physical units
    long long int npart_total = 0;
    auto halos = find_cb_halos(sim, so_thresholds, npart_total, redshift);
    // (times the CDM+baryon mass at the output relative to today: a varying CDM mass, coupled quintessence)
    const double mass_norm = SIMCODE::halo_particle_mass_msunh(OmegaCB, boxsize, H0_hmpc, size_t(npart_total)) *
                             sim.get_cosmology()->cb_mass_factor(1.0 / (1.0 + redshift));
    halos_to_physical_units<NDIM>(halos, mass_norm, boxsize, redshift);

    write_mass_functions(sim, halos, so_definitions, so_thresholds, redshift, snapshot_folder);

#ifdef USE_HDF5
    if (settings.output_fileformat == "HDF5") {
        write_halo_catalogue_hdf5<NDIM>(halos, settings, so_thresholds, mass_norm, boxsize, redshift, snapshot_folder);
        return;
    }
#endif
    write_halo_catalogue_ascii<NDIM>(halos, so_definitions, redshift, snapshot_folder, settings.relaxed);
}

#endif
