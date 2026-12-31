#ifndef VELOCITYKICKOUTPUT_HEADER
#define VELOCITYKICKOUTPUT_HEADER

#include <FML/Analysis/PowerSpectrum.h>
#include <FML/Analysis/VelocityKick.h>

#include "PGDOutput.h"

//=============================================================================================================
// The velocity correction of PM halos (FML/Analysis/VelocityKick.h) at an output, on a copy of the particles after PGD
// (if pgd = true). Written: P(k) and P_ell(k) of the copy, its snapshot, and the dispersion profiles before and after.
// The simulation particles are not changed. Parameters: velocity_kick_* and the halo definition of fof_*
//=============================================================================================================

namespace SIMCODE {
    /// The halo definition of the simulation for the analyses of FML/Analysis
    inline FML::ANALYSIS::HaloSettings halo_definition(const FoFSettings & s) {
        FML::ANALYSIS::HaloSettings h;
        h.nmin_per_halo = s.nmin_per_halo;
        h.linking_length = s.linking_length;
        h.nmesh_max = s.nmesh_max;
        h.buffer_length_mpch = s.buffer_length_mpch;
        h.relaxed = s.relaxed;
        h.relaxed_mode = s.relaxed_mode;
        h.relaxed_l1 = s.relaxed_l1;
        h.relaxed_a1 = s.relaxed_a1;
        h.relaxed_l6 = s.relaxed_l6;
        h.relaxed_a2 = s.relaxed_a2;
        h.relaxed_linking_length_min = s.relaxed_linking_length_min;
        h.relaxed_bin_edges = s.relaxed_bin_edges;
        h.relaxed_nmin = s.relaxed_nmin;
        h.relaxed_velocity_rejection = s.relaxed_velocity_rejection;
        h.relaxed_b1 = s.relaxed_b1;
        h.relaxed_b2 = s.relaxed_b2;
        h.relaxed_r0_min = s.relaxed_r0_min;
        return h;
    }
} // namespace SIMCODE

template <int NDIM, class T>
void compute_velocity_kick_output(NBodySimulation<NDIM, T> & sim, double redshift, std::string snapshot_folder) {
    if constexpr (NDIM != 3) {
        throw std::runtime_error("velocity_kick needs three dimensions");
    } else {
        const auto & params = sim.get_parameters();
        const auto cosmo = sim.get_cosmology();
        const double boxsize = params.simulation.boxsize, a = 1.0 / (1.0 + redshift);
        auto part = copy_with_pgd(sim, redshift);

        FML::ANALYSIS::AnalysisContext context;
        context.boxsize = boxsize;
        context.scale_factor = a;
        context.background.Omega_m0 = cosmo->get_OmegaM();
        context.background.E_of_a = [cosmo](double x) { return cosmo->HoverH0_of_a(x); };
        context.velocity_to_kms = 100.0 * boxsize / a;
        context.mass_to_msunh = SIMCODE::halo_particle_mass_msunh(cosmo->get_Omegab() + cosmo->get_OmegaCDM(),
                                                                  boxsize,
                                                                  sim.get_gravity_model()->H0_hmpc,
                                                                  part.get_npart_total()) *
                                cosmo->cb_mass_factor(a);

        auto settings = params.velocity_kick.kick;
        if (settings.sigma8 == 0.0)
            settings.sigma8 = sim.get_sigma8_linear_today();
        const auto * p = part.get_particles_ptr();
        const auto r = FML::ANALYSIS::apply_velocity_kick(part.get_particles_ptr(),
                                                          part.get_npart(),
                                                          [p](size_t i) { return p[i].get_id(); },
                                                          settings,
                                                          SIMCODE::halo_definition(params.fof),
                                                          context);
        const std::string z = redshift_to_string(redshift);
        r.before.write(snapshot_folder + "/velocity_kick_before_z" + z + ".txt", "# Before the velocity kick\n");
        r.after.write(snapshot_folder + "/velocity_kick_after_z" + z + ".txt", "# After the velocity kick\n");
        if (FML::ThisTask == 0) {
            std::cout << "\n#=====================================================\n"
                      << "# Velocity kick (on a copy of the particles" << (params.pgd.enabled ? ", after PGD" : "") << ")\n"
                      << "# Halos                   : " << r.nhalo << " (" << 100.0 * r.fraction_in_halos
                      << "% of the particles)\n"
                      << "# Factors for the cosmology: halos " << r.halo_scaling << ", field " << r.field_scaling << "\n";
            for (const auto & w : r.warnings)
                std::cout << "# WARNING: " << w << "\n";
            std::cout << "#=====================================================\n";
        }

        if (params.pofk.enabled) {
            auto binning = SIMCODE::measure_snapshot_power_spectrum<NDIM>(
                part.get_particles_ptr(), part.get_npart(), part.get_npart_total(), params.pofk, boxsize);
            write_power_spectra(sim, redshift, snapshot_folder, binning, {}, "kick_");
        }
        if (params.pofk_multipole.enabled)
            compute_power_spectrum_multipoles(sim, part, redshift, snapshot_folder, "kick_");
        if (params.output.particles)
            SIMCODE::write_snapshot<NDIM>(params.output.fileformat,
                                          snapshot_folder + "/gadget_kick_z" + z,
                                          part.get_particles_ptr(),
                                          part.get_npart(),
                                          part.get_npart_total(),
                                          SIMCODE::snapshot_header(*cosmo, a, boxsize));
    }
}

#endif
