#ifndef PGDOUTPUT_HEADER
#define PGDOUTPUT_HEADER

#include <FML/MPIParticles/MPIParticles.h>
#include <FML/PGD/PotentialGradientDecent.h>
#include <FML/ParticleTypes/ReflectOnParticleMethods.h>

//=============================================================================================================
// Potential gradient descent (Dai, Feng & Seljak 2018, FML/PGD) at an output: the CDM(+baryon) particles are copied
// (position, velocity, ID: 7 numbers per particle), the copy is displaced and its P(k) (pofk_pgd_z<z>.txt, as
// pofk_z<z>.txt) and snapshot (gadget_pgd_z<z>) are written. The simulation particles are not changed, so the
// halos and the other outputs, and the time stepping after the output, use the particles without PGD.
// Parameters: pgd_* (SimulationParameters.h, PGDSettings); the calibration is in runs/pgd.
//=============================================================================================================

namespace SIMCODE {
    template <int NDIM>
    struct PGDParticle {
        double pos[NDIM];
        double vel[NDIM];
        long long int id;
        constexpr int get_ndim() const { return NDIM; }
        double * get_pos() { return pos; }
        const double * get_pos() const { return pos; }
        double * get_vel() { return vel; }
        const double * get_vel() const { return vel; }
        long long int get_id() const { return id; }
        void set_id(long long int i) { id = i; }
    };
} // namespace SIMCODE

/// A copy of the particles of the simulation, displaced with PGD if pgd = true. Collective
template <int NDIM, class T>
FML::PARTICLE::MPIParticles<SIMCODE::PGDParticle<NDIM>> copy_with_pgd(NBodySimulation<NDIM, T> & sim, double redshift) {
    using PGDParticle = SIMCODE::PGDParticle<NDIM>;
    const auto & params = sim.get_parameters();
    // Copy the particles (this task's; same domain as the simulation particles)
    auto & part = sim.get_particles();
    std::vector<PGDParticle> copy(part.get_npart());
    for (size_t i = 0; i < part.get_npart(); i++) {
        const auto * pos = FML::PARTICLE::GetPos(part[i]);
        for (int d = 0; d < NDIM; d++)
            copy[i].pos[d] = pos[d];
        if constexpr (FML::PARTICLE::has_get_vel<T>()) {
            const auto * vel = FML::PARTICLE::GetVel(part[i]);
            for (int d = 0; d < NDIM; d++)
                copy[i].vel[d] = vel[d];
        } else {
            for (int d = 0; d < NDIM; d++)
                copy[i].vel[d] = 0.0;
        }
        copy[i].id = static_cast<long long int>(FML::PARTICLE::GetID(part[i]));
    }
    FML::PARTICLE::MPIParticles<PGDParticle> pgd_part(part.get_domain());
    const size_t nallocate = size_t(1.25 * double(copy.size())) + 1000;
    pgd_part.create(copy, nallocate, FML::PARTICLE::Input::Local);
    copy.clear();
    copy.shrink_to_fit();

    if (not params.pgd.enabled)
        return pgd_part;

    const auto & settings = params.pgd;
    const double boxsize = params.simulation.boxsize;
    const double a = 1.0 / (1.0 + redshift);
    const double Delta = boxsize / params.particle.Npart_1D;
    const double alpha = settings.alpha_of_a(a, Delta);
    const double kl = settings.klowpass;
    const double ks = settings.khighpass > 0.0 ? settings.khighpass : 6.0 / Delta;
    const int nmesh = settings.nmesh > 0 ? settings.nmesh : 2 * params.particle.Npart_1D;
    const double norm = 1.5 * sim.get_cosmology()->get_OmegaM();

    if (FML::ThisTask == 0 and settings.alpha == 0.0 and (Delta < 0.9 or Delta > 2.1))
        std::cout << "WARNING: pgd_alpha = 0 (calibrated) is fitted for a mean particle separation of 1-2 Mpc/h, this run "
                     "has "
                  << Delta << " Mpc/h: the extrapolated alpha may be wrong (set pgd_alpha)\n";
    if (FML::ThisTask == 0) {
        std::cout << "\n";
        std::cout << "#=====================================================\n";
        std::cout << "# Potential gradient descent (on a copy of the particles)\n";
        std::cout << "# alpha(z = " << redshift << ")    : " << alpha << (settings.alpha == 0.0 ? " (calibrated)" : "")
                  << "\n";
        std::cout << "# k_l, k_s (h/Mpc)     : " << kl << " " << ks << "\n";
        std::cout << "# nmesh                : " << nmesh << " (" << settings.density_assignment_method << ")\n";
        std::cout << "#=====================================================\n";
    }

    // Displace (communicates the particles afterwards)
    FML::PGD::potential_gradient_decent_method<NDIM, PGDParticle, SimulationGrid>(
        pgd_part, kl * boxsize, ks * boxsize, alpha, norm, nmesh, settings.density_assignment_method);
    return pgd_part;
}

template <int NDIM, class T>
void compute_pgd_output(NBodySimulation<NDIM, T> & sim, double redshift, std::string snapshot_folder) {
    const auto & params = sim.get_parameters();
    const double boxsize = params.simulation.boxsize;
    const double a = 1.0 / (1.0 + redshift);
    auto pgd_part = copy_with_pgd(sim, redshift);

    // P(k) as pofk_z<z>.txt
    if (params.pofk.enabled) {
        auto binning = SIMCODE::measure_snapshot_power_spectrum<NDIM>(pgd_part.get_particles_ptr(),
                                                                      pgd_part.get_npart(),
                                                                      pgd_part.get_npart_total(),
                                                                      params.pofk,
                                                                      boxsize);
        write_power_spectra(sim, redshift, snapshot_folder, binning, {}, "pgd_");
    }

    // The snapshot as gadget_z<z> (the velocities are those of the particles: PGD only moves them)
    if (params.output.particles) {
        const std::string fileprefix = snapshot_folder + "/gadget_pgd_z" + redshift_to_string(redshift);
        const auto header = SIMCODE::snapshot_header(*sim.get_cosmology(), a, boxsize);
        SIMCODE::write_snapshot<NDIM>(params.output.fileformat,
                                      fileprefix,
                                      pgd_part.get_particles_ptr(),
                                      pgd_part.get_npart(),
                                      pgd_part.get_npart_total(),
                                      header);
    }
}

#endif
