#ifndef SIMULATIONSTEP_HEADER
#define SIMULATIONSTEP_HEADER

//=============================================================================
// Part of NBodySimulation (included at the end of Simulation.h): the time-stepping (run, the force settings of a
// step, the PM workspace, the kick and drift, the lightcone, the interlaced force) and the analysis at the outputs
//=============================================================================

//=============================================================================
// Running the simulation
//=============================================================================

template <int NDIM, class T>
void NBodySimulation<NDIM, T>::run() {
    timer.StartTiming("Timestepping");

    const auto & output_redshifts = params.output.redshifts;
    const double zini = params.ic.initial_redshift;

    // Only the spectra of the Zel'dovich field of the initial conditions (no time stepping)
    if (params.hybridbias.enabled and params.hybridbias.zeldovich_field_only) {
        for (double redshift : output_redshifts) {
            const std::string snapshot_folder =
                params.output.path("snapshot_" + params.simulation.name + "_z" + redshift_to_string(redshift));
            if (not FML::create_folder(snapshot_folder))
                throw std::runtime_error("Failed to create snapshot folder [" + snapshot_folder + "]");
            if (FML::ThisTask == 0)
                std::cout << "\n# Zel'dovich field only: hybrid bias spectra of the Zel'dovich field at z = "
                          << redshift << "\n";
            timer.StartTiming("Hybrid bias spectra");
            std::vector<double> pofk_linear;
            const auto zfield = compute_hybrid_bias_zeldovich_field(*this, redshift, snapshot_folder, &pofk_linear);
            // The Zel'dovich prediction (hybridbias_zeldovich; no one-loop here) in the same bins
            write_hybrid_bias_predictions(*this,
                                          redshift,
                                          snapshot_folder,
                                          zfield,
                                          hybrid_bias_options(*this),
                                          pofk_linear,
                                          false);
            if (params.hybridbias.rsd)
                compute_hybrid_bias_rsd(*this, redshift, snapshot_folder, false);
            timer.EndTiming("Hybrid bias spectra");
        }
        timer.EndTiming("Timestepping");
        timer.EndTiming("The whole simulation");
        if (FML::ThisTask == 0)
            timer.PrintAllTimings();
        return;
    }

    const auto stepper = time_stepping();
    // CDM and baryons with their own friction: their own coefficients at the scale factors of the steps
    std::map<SIMCODE::ParticleSpecies, FML::NBODY::TimeStepping> species_steppers;
    if (SIMCODE::species_have_own_time_stepping<NDIM>(params, *grav))
        species_steppers = SIMCODE::make_species_time_stepping<NDIM>(params, cosmo, grav);

    // If we only give the total number of steps then compute how many steps between outputs
    std::vector<int> nsteps = params.timestep.nsteps;
    if (nsteps.size() == 1) {
        nsteps = stepper.steps_between_outputs(zini, output_redshifts, nsteps[0]);
        // An output with no steps would write the particles of the previous output at another redshift
        for (size_t i = 0; i < nsteps.size(); i++)
            if (not(nsteps[i] > 0 or (i == 0 and output_redshifts[0] == zini)))
                throw std::runtime_error("Splitting timestep_nsteps over the outputs gives 0 steps before output z = " +
                                         std::to_string(output_redshifts[i]) +
                                         ": use more steps or give the number of steps for every output");
    }
    stepper.print_steps(zini, output_redshifts, nsteps);

    if (FML::ThisTask == 0) {
        std::cout << "\n";
        std::cout << "#=====================================================\n";
        std::cout << "# Starting main time-stepping loop\n";
        std::cout << "#=====================================================\n\n";
    }

    int istep_total = 0;
    for (size_t ioutput = 0; ioutput < output_redshifts.size(); ioutput++) {

        // The steps to take till the next output
        const double amin = (ioutput == 0) ? 1.0 / (1.0 + zini) : 1.0 / (1.0 + output_redshifts[ioutput - 1]);
        const double amax = 1.0 / (1.0 + output_redshifts[ioutput]);
        if (params.timestep.scaledependent_kick and not scaledependent_kick)
            scaledependent_kick = std::make_unique<SIMCODE::ScaleDependentKick<NDIM>>(cosmo, grav);
        const auto steps = stepper.steps(amin, amax, nsteps[ioutput]);
        if (scaledependent_kick)
            scaledependent_kick->start_interval(steps);
        std::map<SIMCODE::ParticleSpecies, std::vector<Step>> steps_of_species;
        for (auto & [species, species_stepper] : species_steppers)
            steps_of_species[species] = species_stepper.restep(steps);

        // The N-body gauge source is evaluated at the time of the kick: while it is large (radiation era) large steps
        // misrepresent it (100 steps linear in a from z = 1000: +8% to +24% in P(k, z = 0) at k < 0.04 h/Mpc;
        // logarithmic steps are fine)
        if (nbody_gauge and ioutput == 0 and FML::ThisTask == 0) {
            for (const auto & st : steps) {
                if (1.0 / st.apos - 1.0 > 50.0 and st.apos_new > st.apos and
                    std::log(st.apos_new / st.apos) > max_dloga_nbody_gauge) {
                    std::cout << "WARNING: force_nbody_gauge with a step from z = " << 1.0 / st.apos - 1.0
                              << " to z = " << 1.0 / st.apos_new - 1.0 << " (dlog(a) = " << std::log(st.apos_new / st.apos)
                              << " > " << max_dloga_nbody_gauge
                              << "): the source is not followed accurately at early times with large steps; use "
                                 "timestep_scalefactor_spacing = logarithmic or more steps\n";
                    break;
                }
            }
        }

        const int nsubsteps = int(steps.size()) - 1; // nsteps, or 3 nsteps with timestep_algorithm = Yoshida
        if (nsubsteps > 0) {
            for (int istep = 0; istep <= nsubsteps; istep++) {
                // The last step is just a sync step so don't count towards the total
                if (istep < nsubsteps)
                    istep_total++;

                if (FML::ThisTask == 0) {
                    std::cout << std::setprecision(5) << "\n";
                    std::cout << "#=====================================================\n";
                    std::cout << "# Step " << istep_total << " (" << istep << " / " << nsubsteps
                              << " till output " << ioutput << ")\n";
                    std::cout << "# Pos: " << steps[istep].apos << " -> " << steps[istep].apos_new
                              << "  Vel: " << steps[istep].avel << " -> " << steps[istep].avel_new << "\n";
                    std::cout << "#=====================================================\n";
                }

                // Reorder the particles in memory by position (faster density assignment and interpolation)
                const int sort_every = params.particle.sort_every_nsteps;
                if (sort_every > 0 and istep < nsubsteps and istep_total % sort_every == 0) {
                    timer.StartTiming("SortParticles");
                    const int nblocks = std::max(1, params.force.nmesh / 4);
                    for_each_species(
                        [&](auto & particles, const SIMCODE::SpeciesInfo &) { particles.sort_by_position(nblocks); });
                    timer.EndTiming("SortParticles");
                }

                species_steps.clear();
                for (auto & [species, species_step_list] : steps_of_species)
                    species_steps[species] = species_step_list[istep];
                // The linear sources (N-body gauge, linear neutrinos) need delta_cb(k,zini), stored from the first
                // force evaluation. If the first step has no kick at zini (BullFrog: its first force is in the
                // middle of the first step) store it from the particles now
                if (ioutput == 0 and istep == 0 and steps[istep].delta_time_kick == 0.0)
                    store_initial_density_field_from_particles(steps[istep].apos);
                step(steps[istep]);

                // Most plans are made by now (initial conditions and the first step): save them already so that
                // they are kept also if the run does not finish
                if (istep_total == 1 and istep == 0)
                    save_fftw_wisdom_if_new_plans();
            }
        }

        analyze_and_output(ioutput, output_redshifts[ioutput]);
        save_fftw_wisdom_if_new_plans();
    }
    timer.EndTiming("Timestepping");

    // Lightcone create kappa maps
    if (lightcone->lightcone_active()) {
        lightcone->create_weak_lensing_maps();
    }
    save_fftw_wisdom_if_new_plans();

    timer.EndTiming("The whole simulation");
    if (FML::ThisTask == 0) {
        timer.PrintAllTimings();
    }

#ifdef MEMORY_LOGGING
    // Simulation is over, output the memory usage (of what we log)
    FML::MemoryLog::get()->print();
#endif
}

/// Choose the force settings for a step where the force is evaluated at scale factor a: the early-time
/// settings (force_early_method) for z > force_early_until_redshift, otherwise the normal ones
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::set_force_settings_for_step(double a) {
    const auto & f = params.force;
    current_force = f;
    const bool early = f.early_method != "none" and 1.0 / a - 1.0 > f.early_until_redshift;
    if (early and f.early_method == "nufft") {
        current_force.density_method = "nufft";
        current_force.interpolation_method = "nufft";
        current_force.interlacing_order = 1;
        current_force.deconvolve_window = false;
    }
    if (early and f.early_method == "interlaced") {
        current_force.density_method = "assignment";
        current_force.interpolation_method = "assignment";
        current_force.interlacing_order = f.early_interlacing_order;
        current_force.density_assignment_method = f.early_density_assignment_method;
        current_force.deconvolve_window = true;
    }
    force_options.deconvolve = current_force.deconvolve_window;
    // The windows in the force: one from the density (assignment and sheet assign with the kernel; nufft and
    // sheet_nufft are exact) and one from the interpolation to the particles (assignment; nufft is exact)
    force_options.deconvolve_window_power =
        int(current_force.density_method == "assignment" or current_force.density_method == "sheet") +
        int(current_force.interpolation_method == "assignment");
    // The lattice-calibrated Green's function while the particles are close to the lattice
    force_options.lattice_greens = nullptr;
    if (f.lattice_greens) {
        if (1.0 / a - 1.0 > f.lattice_greens_until_redshift) {
            force_options.lattice_greens = lattice_greens_for_current_force();
        } else if (not lattice_greens_cache.empty()) {
            lattice_greens_cache.clear();
            if (FML::ThisTask == 0)
                std::cout << "End of the lattice-calibrated Green's function at z = " << 1.0 / a - 1.0 << "\n";
        }
    }
    early_force = early;
    if (not early)
        initial_density_field.end_of_early_force();
    if (early and FML::ThisTask == 0)
        std::cout << "Using the early-time force (" << f.early_method << ") at z = " << 1.0 / a - 1.0 << "\n";
}

/// The lattice-calibrated Green's function for the force settings of the step (current_force, force_options), made
/// the first time they are used. See FML/NBody/LatticeGreensFunction.h
template <int NDIM, class T>
auto NBodySimulation<NDIM, T>::lattice_greens_for_current_force() -> const FML::NBODY::LatticeGreensFunction * {
    if constexpr (NDIM != 3) {
        throw std::runtime_error("force_lattice_greens_function is only implemented in 3D");
    } else {
        const auto & f = current_force;
        const int deconvolve_power = force_options.deconvolve ? force_options.deconvolve_window_power : 0;
        const std::string key = f.density_assignment_method + "_" + std::to_string(f.interlacing_order) + "_" +
                                std::to_string(deconvolve_power) + "_" + std::to_string(force_options.laplace_kernel) +
                                "_" + std::to_string(force_options.gradient_kernel);
        auto & lg = lattice_greens_cache[key];
        if (lg)
            return lg.get();
        FML::NBODY::LatticeGreensFunction::Settings st;
        st.Npart_1D = params.particle.Npart_1D;
        st.Nmesh = f.nmesh;
        st.assignment_order = FML::INTERPOLATION::interpolation_order_from_name(f.density_assignment_method);
        st.lattice_offset.fill(lattice_offset_in_force_cells());
        st.shifts = FML::INTERPOLATION::generate_interlacing_shifts<3>(f.interlacing_order, 1.0);
        st.laplace_kernel = force_options.laplace_kernel;
        st.gradient_kernel = force_options.gradient_kernel;
        st.deconvolve_window_power = deconvolve_power;
        const int m = f.nmesh / params.particle.Npart_1D;
        st.taper_kmin = params.force.lattice_greens_taper_kmin > 0.0 ? params.force.lattice_greens_taper_kmin
                                                                     : (m == 1 ? 1.0 : 0.7);
        st.taper_kmax = 1.0;
        st.cap = params.force.lattice_greens_cap >= 1.0 ? params.force.lattice_greens_cap
                                                         : (m == 1 ? std::numeric_limits<double>::infinity() : 3.0);
        timer.StartTiming("LatticeGreensFunction");
        lg = std::make_unique<FML::NBODY::LatticeGreensFunction>(st);
        timer.EndTiming("LatticeGreensFunction");
        if (FML::ThisTask == 0)
            std::cout << "Lattice-calibrated Green's function: " << f.density_assignment_method
                      << ", force grid = " << m << " x particle grid, lattice offset "
                      << lattice_offset_in_force_cells() << " cell, " << st.shifts.size()
                      << " interlacing shift(s), deconvolution power " << deconvolve_power << ", taper from "
                      << st.taper_kmin << " k_Ny, cap " << st.cap << "\n";
        return lg.get();
    }
}

/// The density grid of the PM step (the grid of the previous step if it has the same size and extra slices,
/// otherwise a new one). Its content is left over from the previous step: the density assignment overwrites it
template <int NDIM, class T>
auto NBodySimulation<NDIM, T>::pm_density_workspace(int nmesh, int nleft, int nright) -> FFTWGrid<NDIM> & {
    auto & grid = pm_density_grid;
    if (grid.get_nmesh() != nmesh or grid.get_n_extra_slices_left() != nleft or
        grid.get_n_extra_slices_right() != nright) {
        grid = make_simulation_grid<NDIM>(nmesh, nleft, nright);
        grid.add_memory_label("NBodySimulation::pm_density_grid");
    }
    grid.set_grid_status_real(true);
    return grid;
}

/// A grid of the step kept between steps (allocated when the layout changes; the content is that of the last use)
template <int NDIM, class T>
auto NBodySimulation<NDIM, T>::pm_workspace(const std::string & slot, int nmesh, int nleft, int nright)
    -> FFTWGrid<NDIM> & {
    auto & grid = pm_extra_grids[slot];
    if (grid.get_nmesh() != nmesh or grid.get_n_extra_slices_left() != nleft or
        grid.get_n_extra_slices_right() != nright) {
        grid = make_simulation_grid<NDIM>(nmesh, nleft, nright);
        grid.add_memory_label("NBodySimulation::pm_workspace " + slot);
    }
    grid.set_grid_status_real(true);
    return grid;
}

/// Free the PM density and force grids and the other grids kept between steps (they are allocated again at the next
/// step)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::release_pm_workspace() {
    pm_density_grid.free();
    for (auto & grid : pm_force_grids)
        grid.free();
    pm_extra_grids.clear();
    if (grav)
        grav->release_workspace();
    if (lightcone)
        lightcone->release_potential_memory();
}

/// Changes of the density that sources the force: the screening of the Newtonian gauge (force_newtonian_gauge:
/// -1/k^2 -> -1/(k^2 + k_s^2), FML/Analysis/NewtonianGauge.h) and the empirical small-scale boost (ForceCorrection.h)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::apply_force_correction(FFTWGrid<NDIM> & density_fourier, double a) const {
    const auto & f = params.force;
    if (f.newtonian_gauge) {
        const double E = cosmo->HoverH0_of_a(a), Omega_m = cosmo->get_OmegaM() / (a * a * a * E * E);
        const double ks2 = FML::ANALYSIS::newtonian_gauge_screening(a, E, Omega_m, grav->get_f_1LPT(a)) *
                           std::pow(params.simulation.boxsize / FML::UTILS::SI::c_over_H0_mpch, 2);
        double k2;
        std::array<double, NDIM> k;
        for (auto && index : density_fourier.get_fourier_range()) {
            density_fourier.get_fourier_wavevector_and_norm2_by_index(index, k, k2);
            density_fourier.set_fourier_from_index(index,
                                                   density_fourier.get_fourier_from_index(index) *
                                                       FML::GRID::FloatType(k2 / (k2 + ks2)));
        }
    }
    if (not f.correction_filter)
        return;
    const double sigma8 = f.correction_sigma8 > 0.0 ? f.correction_sigma8 : sigma8_linear_today;
    FML::assert_mpi(sigma8 > 0.0, "force_correction_filter needs force_correction_sigma8 (no initial power spectrum)");
    const SIMCODE::ForceCorrection correction{
        f.correction_amplitude, f.correction_amplitude_power, f.correction_scale, f.correction_scale_power};
    correction.apply(density_fourier, sigma8 * grav->get_D_1LPT(a) / grav->get_D_1LPT(1.0));
}

/// One kick-drift step: density -> force -> kick -> COLA kick -> lightcone -> COLA drift -> drift
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::step(const Step & s) {
    const auto & sim = params.simulation;
    set_force_settings_for_step(s.apos);
    const auto & force = current_force;

    // Interacting dark energy: the CDM masses at the time of the force
    if (s.delta_time_kick != 0.0)
        update_ide_masses(s.apos);

    // Force interlacing: average the force over copies of the particles shifted relative to the grid
    auto nleftright = FML::INTERPOLATION::get_extra_slices(force.density_assignment_method);
    if (force_one_mesh) {
        // (for the finite differences of the potential)
        nleftright.first += force_one_mesh_stencil_order / 2;
        nleftright.second += force_one_mesh_stencil_order / 2;
    }
    if (force.interlacing_order > 1 and s.delta_time_kick != 0.0 and not sim.enforce_LPT_trajectories) {
        kick_with_interlaced_force(s);
        drift_and_lightcone(s);
        if (scaledependent_kick)
            scaledependent_kick->after_step();
        return;
    }

    // Compute total density field
    FFTWGrid<NDIM> & density_grid_fourier = pm_density_workspace(force.nmesh, nleftright.first, nleftright.second);
    if (s.delta_time_kick != 0.0) {
        timer.StartTiming("ComputeDensityField");
        compute_density_field_fourier(density_grid_fourier, s.apos);
        timer.EndTiming("ComputeDensityField");
        // The potential for the lightcone (from the same density field as the force)
        if (lightcone->needs_potential(s.apos, s.apos_new)) {
            timer.StartTiming("LightconePotential");
            lightcone->compute_potential(density_grid_fourier,
                                         s.apos,
                                         current_force.density_assignment_method,
                                         current_force.deconvolve_window);
            timer.EndTiming("LightconePotential");
        }
    }

    // Compute forces and kick particles (updates velocity)
    std::array<FFTWGrid<NDIM>, NDIM> & force_real = pm_force_grids;
    if (s.delta_time_kick != 0.0 and not sim.enforce_LPT_trajectories) {
        if (scaledependent_kick)
            scaledependent_kick->apply(density_grid_fourier, params.simulation.boxsize);
        apply_force_correction(density_grid_fourier, s.apos);
        timer.StartTiming("ComputeForce");
        if constexpr (NDIM == 3 and simulation_grid_is_slab<NDIM>)
            if (force_one_mesh)
                FML::NBODY::density_fourier_to_potential_real_in_place(
                    density_grid_fourier,
                    force.density_assignment_method,
                    1.5 * cosmo->get_OmegaM() * cosmo->clustering_mass_factor(s.apos) * s.apos,
                    force_options);
        if (not force_one_mesh)
            grav->compute_force(s.apos,
                                grav->H0_hmpc * sim.boxsize,
                                density_grid_fourier,
                                force.density_assignment_method,
                                force_real,
                                force_options);
        timer.EndTiming("ComputeForce");

        timer.StartTiming("Kick");
        if (force_one_mesh) {
            if constexpr (NDIM == 3 and simulation_grid_is_slab<NDIM>)
                for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo & info) {
                    const Step & si = step_of(s, info);
                    FML::NBODY::KickParticlesFromPotential(density_grid_fourier,
                                                           particles,
                                                           si.delta_time_kick,
                                                           force.density_assignment_method,
                                                           force_one_mesh_stencil_order,
                                                           si.velocity_scale);
                });
        } else if (force.interpolation_method == "nufft") {
            // Exact evaluation of the Fourier series of the force at the particle positions (the force grids are
            // transformed once and used for all the species)
            for (int idim = 0; idim < NDIM; idim++)
                force_real[idim].fftw_r2c();
            for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo & info) {
                const Step & si = step_of(s, info);
                SIMCODE::kick_particles_nufft<NDIM>(particles,
                                                    info,
                                                    force_real,
                                                    s.apos,
                                                    si.delta_time_kick,
                                                    si.velocity_scale,
                                                    force.nufft_epsilon,
                                                    sim.boxsize);
            });
        } else {
            for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo & info) {
                const Step & si = step_of(s, info);
                SIMCODE::kick_particles<NDIM>(particles,
                                              info,
                                              force_real,
                                              s.apos,
                                              si.delta_time_kick,
                                              si.velocity_scale,
                                              force.density_assignment_method,
                                              sim.boxsize);
            });
        }
        kick_species_extras(s, density_grid_fourier, force_real);
        timer.EndTiming("Kick");
    }
    drift_and_lightcone(s);
    if (scaledependent_kick)
        scaledependent_kick->after_step();
}

/// A force of the CDM on the CDM alone (GravityModel::has_cdm_fifth_force: coupled quintessence) with CDM and baryon
/// particles: the CDM feels, besides gravity (the PM kick), the fifth force sourced by the CDM, D^2 Phi_5 = g 1.5
/// OmegaCDM m(a) a delta_c (g = cdm_fifth_force_coupling, 2 beta^2; m(a) = cdm_mass_factor, the CDM mass relative to
/// today). A second kick of the CDM (velocity_scale 1, its kick factor) with the force of the CDM
/// density alone, computed in the density and force grids of the step (their contents are not needed any more)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::kick_cdm_fifth_force(const Step & s,
                                                    FFTWGrid<NDIM> & density,
                                                    std::array<FFTWGrid<NDIM>, NDIM> & force) {
    timer.StartTiming("CDMFifthForce");
    const auto & method = current_force.density_assignment_method;
    FML::INTERPOLATION::particles_to_grid(part.get_particles_ptr(), part.get_npart(), part.get_npart_total(), density, method);
    density.fftw_r2c();
    const double norm =
        grav->cdm_fifth_force_coupling(s.apos) * 1.5 * cosmo->get_OmegaCDM() * cosmo->cdm_mass_factor(s.apos) * s.apos;
    grav->compute_force_from_total_density(density, norm, method, force, force_options);
    for_each_cb_species([&](MPIParticles & particles, const SIMCODE::SpeciesInfo & info) {
        if (info.is(SIMCODE::ParticleSpecies::CDM))
            SIMCODE::kick_particles<NDIM>(particles,
                                          info,
                                          force,
                                          s.apos,
                                          step_of(s, info).delta_time_kick,
                                          1.0,
                                          method,
                                          params.simulation.boxsize);
    });
    timer.EndTiming("CDMFifthForce");
}

/// What every PM kick of the species is followed by (whichever way the force was computed and interpolated):
/// - COLA with a species whose friction differs from that of the frame (CDM+baryons): its COLA velocity v - v_LPT
///   gets (velocity_scale_species - velocity_scale_frame) v_LPT(avel), the part of the change of the LPT velocity
///   the frame's kick does not have
/// - coupled quintessence with CDM and baryon particles: the fifth force on the CDM (computed in the density and
///   force grids of the step; not with force interlacing or NUFFT, see ModelCompatibility.h)
/// - the delta-f weights of the neutrino particles (they depend on the momenta)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::kick_species_extras(const Step & s,
                                                   FFTWGrid<NDIM> & density,
                                                   std::array<FFTWGrid<NDIM>, NDIM> & force) {
    if (cola.enabled)
        for_each_cb_species([&](MPIParticles & particles, const SIMCODE::SpeciesInfo & info) {
            const double extra = step_of(s, info).velocity_scale - s.velocity_scale;
            if (extra != 0.0)
                cola.add_on_LPT_velocity(particles, s.avel, extra);
        });
    if (cdm_fifth_force_separate())
        kick_cdm_fifth_force(s, density, force);
    if (has_neutrino_particles())
        part_neutrinos.update_weights();
}

/// The rest of a step after the (PM) kick: COLA kick-drift, lightcone and drift
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::drift_and_lightcone(const Step & s) {
    const auto & sim = params.simulation;
    if (sim.enforce_LPT_trajectories and FML::ThisTask == 0) {
        std::cout << "Enforcing LPT trajectories so we do not compute forces and apply (non COLA) KICK/DRIFT "
                     "operators\n";
    }

    // For COLA we can do the kick and drift at the same time. The lightcone drifts the particles from apos with
    // their true velocity (which includes the LPT velocity), so then the COLA drift (the LPT displacement over
    // the step) is done after the lightcone
    const bool make_lightcone = lightcone->lightcone_active() and s.delta_time_drift != 0.0;
    if (cola.enabled) {
        timer.StartTiming("COLA");
        // The COLA kick subtracts the LPT force from the COLA velocities (which get the PM force). When enforcing the
        // LPT trajectories there is no PM kick, so there must be no COLA kick either: the COLA velocities stay zero
        // and the particles have the LPT velocity (with it the velocities were close to the initial LPT velocity)
        const double delta_time_kick_cola = sim.enforce_LPT_trajectories ? 0.0 : s.delta_time_kick;
        for_each_cb_species([&](MPIParticles & particles, const SIMCODE::SpeciesInfo &) {
            if (make_lightcone)
                cola.kick(particles, s.apos, s.apos_new, delta_time_kick_cola);
            else
                cola.kick_drift(particles, s.apos, s.apos_new, delta_time_kick_cola, s.delta_time_drift);
        });
        // Without the normal drift, which does this
        if (not make_lightcone and sim.enforce_LPT_trajectories)
            for_each_cb_species(
                [](MPIParticles & particles, const SIMCODE::SpeciesInfo &) { particles.communicate_particles(); });
        timer.EndTiming("COLA");
    }

    // Build the lightcone (with the true velocities of the particles)
    if (make_lightcone) {
        ScopedLPTVelocity<NDIM, T> true_velocities(cola, part, s.avel_new, &timer);
        timer.StartTiming("Lightcone");
        // The potential of this step (if not computed with the force, e.g. with force interlacing: from the
        // CDM+baryon density only)
        if (lightcone->needs_potential(s.apos, s.apos_new) and not lightcone->has_potential(s.apos)) {
            const auto nleftright = FML::INTERPOLATION::get_extra_slices(current_force.density_assignment_method);
            FFTWGrid<NDIM> & density =
                pm_workspace("lightcone density", current_force.nmesh, nleftright.first, nleftright.second);
            assign_cb_particles_to_grid(density, s.apos, current_force);
            timer.StartTiming("LightconePotential");
            lightcone->compute_potential(
                density, s.apos, current_force.density_assignment_method, current_force.deconvolve_window);
            timer.EndTiming("LightconePotential");
        }
        lightcone->create_lightcone(
            part, s.apos, s.apos_new, s.avel_new, s.delta_time_drift, current_force.density_assignment_method);
        timer.EndTiming("Lightcone");
        // Friends-of-friends halos on the lightcone (plc_halos)
        timer.StartTiming("LightconeHalos");
        lightcone->create_halo_lightcone(part, s.apos, s.apos_new, s.avel_new, s.delta_time_drift);
        timer.EndTiming("LightconeHalos");
    }
    if (cola.enabled and make_lightcone) {
        timer.StartTiming("COLA");
        for_each_cb_species(
            [&](MPIParticles & particles, const SIMCODE::SpeciesInfo &) { cola.drift(particles, s.apos, s.apos_new); });
        if (sim.enforce_LPT_trajectories)
            for_each_cb_species(
                [](MPIParticles & particles, const SIMCODE::SpeciesInfo &) { particles.communicate_particles(); });
        timer.EndTiming("COLA");
    }

    // Drift particles (updates positions)
    if (s.delta_time_drift != 0.0 and not sim.enforce_LPT_trajectories) {
        timer.StartTiming("Drift");
        for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo & info) {
            SIMCODE::drift_particles<NDIM>(
                particles, info, s.apos, s.apos_new, step_of(s, info).delta_time_drift, sim.boxsize);
        });
        timer.EndTiming("Drift");
    }

    // Show info about particles and memory use
    for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo &) { particles.info(); });
    FML::print_system_memory_use();
}

/// The kick with force interlacing: the force is computed for force_interlacing_order copies of the particles
/// shifted by a fraction of a cell relative to the grid (see FML::INTERPOLATION::generate_interlacing_shifts),
/// interpolated to the shifted particles and averaged. This cancels the leading aliasing terms of both the
/// density assignment and the force interpolation. All the species (CDM and baryons, neutrino particles) are
/// shifted together: the density field of each shift is that of all the matter
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::kick_with_interlaced_force(const Step & s) {
    const auto & sim = params.simulation;
    const auto & force = current_force;
    const auto nleftright = FML::INTERPOLATION::get_extra_slices(force.density_assignment_method);
    const auto shifts =
        FML::INTERPOLATION::generate_interlacing_shifts<NDIM>(force.interlacing_order, 1.0 / double(force.nmesh));
    // With one task the shifted particles can be wrapped in all directions. Otherwise not in x (they stay on
    // their task and the grid has one extra slice on the right for the ones that end up outside the domain). With
    // pencils not in y either
    const auto & domain = part.get_domain();
    const bool y_split = not domain.is_slab() and domain.pencil_py() > 1;
    const int wrap_type = FML::NTasks == 1 ? 1 : (y_split ? 3 : 2);

    // The force summed over the shifts and the unshifted positions of each species (in the order of
    // for_each_species; the positions are restored exactly after each shift, shifting back changes them in the last
    // digit. Stored as double, which holds the float or double positions exactly)
    std::vector<std::array<std::vector<FML::GRID::FloatType>, NDIM>> force_sum;
    std::vector<std::vector<double>> saved_pos;
    for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo &) {
        using P = std::remove_reference_t<decltype(*particles.get_particles_ptr())>;
        const auto saved =
            FML::PARTICLE::save_particle_positions<P, NDIM>(particles.get_particles_ptr(), particles.get_npart());
        saved_pos.emplace_back(saved.begin(), saved.end());
        force_sum.emplace_back();
        for (auto & f : force_sum.back())
            f.assign(particles.get_npart(), 0.0);
    });

    for (auto & shift : shifts) {
        for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo &) {
            using P = std::remove_reference_t<decltype(*particles.get_particles_ptr())>;
            FML::PARTICLE::shift_particles<P, NDIM>(
                particles.get_particles_ptr(), particles.get_npart(), shift, +1.0, wrap_type);
        });
        density_shift = shift;

        FFTWGrid<NDIM> & density_grid_fourier =
            pm_density_workspace(force.nmesh, nleftright.first, nleftright.second + 1);
        timer.StartTiming("ComputeDensityField");
        compute_density_field_fourier(density_grid_fourier, s.apos);
        if (scaledependent_kick)
            scaledependent_kick->apply(density_grid_fourier, params.simulation.boxsize);
        apply_force_correction(density_grid_fourier, s.apos);
        timer.EndTiming("ComputeDensityField");

        timer.StartTiming("ComputeForce");
        std::array<FFTWGrid<NDIM>, NDIM> & force_real = pm_force_grids;
        grav->compute_force(s.apos,
                            grav->H0_hmpc * sim.boxsize,
                            density_grid_fourier,
                            force.density_assignment_method,
                            force_real,
                            force_options);
        timer.EndTiming("ComputeForce");

        timer.StartTiming("Kick");
        for (int idim = 0; idim < NDIM; idim++)
            force_real[idim].communicate_boundaries();
        const double norm = 1.0 / double(shifts.size());
        size_t ispecies = 0;
        for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo &) {
            using P = std::remove_reference_t<decltype(*particles.get_particles_ptr())>;
            auto & fsum = force_sum[ispecies];
            auto add_force = [&](size_t i, const std::array<FML::GRID::FloatType, NDIM> & f) {
                for (int idim = 0; idim < NDIM; idim++)
                    fsum[idim][i] += f[idim] * norm;
                return 0.0;
            };
            FML::INTERPOLATION::interpolate_grid_vector_to_particle_positions_apply<NDIM, P>(
                force_real,
                particles.get_particles_ptr(),
                particles.get_npart(),
                force.density_assignment_method,
                add_force);
            FML::PARTICLE::restore_particle_positions<P, NDIM>(
                particles.get_particles_ptr(), particles.get_npart(), saved_pos[ispecies]);
            ispecies++;
        });
        timer.EndTiming("Kick");
    }
    density_shift = {};

    // Kick: v -> velocity_scale * v - F dt (each species with its own step)
    size_t ispecies = 0;
    for_each_species([&](auto & particles, const SIMCODE::SpeciesInfo & info) {
        const Step & si = step_of(s, info);
        SIMCODE::kick_particles_with_force<NDIM>(
            particles, info, force_sum[ispecies], s.apos, si.delta_time_kick, si.velocity_scale, sim.boxsize);
        ispecies++;
    });
    kick_species_extras(s, pm_density_workspace(force.nmesh, nleftright.first, nleftright.second + 1), pm_force_grids);
}

/// Do all the on the fly analysis that is turned on and write the output
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::analyze_and_output(int ioutput, double redshift) {

    // The analysis allocates its own grids
    release_pm_workspace();

    // Create snapshot folder
    const std::string snapshot_folder =
        params.output.path("snapshot_" + params.simulation.name + "_z" + redshift_to_string(redshift));
    if (not FML::create_folder(snapshot_folder)) {
        throw std::runtime_error("Failed to create snapshot folder [" + snapshot_folder + "]");
    }

    if (FML::ThisTask == 0) {
        std::cout << "\n";
        std::cout << "#=====================================================\n";
        std::cout << "# Analyze and output\n";
        std::cout << "#=====================================================\n";
        std::cout << "Doing output " << ioutput << " at redshift z = " << redshift << "\n";
    }

    // In the COLA frame the velocities are relative to LPT. While this object exists the
    // particles have their true velocities
    ScopedLPTVelocity<NDIM, T> true_velocities(cola, part, 1.0 / (1.0 + redshift), &timer);
    std::optional<ScopedLPTVelocity<NDIM, T>> true_velocities_baryons;
    if (has_baryons())
        true_velocities_baryons.emplace(cola, part_baryon, 1.0 / (1.0 + redshift), &timer);

    // Every step we (might) have computed Pcb(k) and possibly Ptotal(k). Output these to file
    // (only the steps since the last output: the files of earlier steps are already written)
    if (pofk_cb_every_step.size() > 0 or pofk_total_every_step.size() > 0) {
        output_pofk_for_every_step(*this);
        pofk_cb_every_step.clear();
        pofk_total_every_step.clear();
        pofk_species_every_step.clear();
    }

    struct Analysis {
        std::string name;
        bool enabled;
        std::function<void()> run;
    };
    const std::vector<Analysis> analyses{
        {"Baryonification",
         params.baryonification.enabled,
         [&]() {
             if constexpr (NDIM == 3)
                 SIMCODE::output_baryonified_snapshot(
                     SIMCODE::copy_baryonification_particles(part.get_particles_ptr(), part.get_npart()),
                     params,
                     cosmo,
                     redshift,
                     snapshot_folder);
         }},
        {"Power-spectrum",
         params.pofk.enabled,
         [&]() { compute_power_spectrum(*this, redshift, snapshot_folder); }},
        {"Power-spectrum multipoles",
         params.pofk_multipole.enabled,
         [&]() { compute_power_spectrum_multipoles(*this, redshift, snapshot_folder); }},
        {"FOF", params.fof.enabled, [&]() { compute_fof_halos(*this, redshift, snapshot_folder); }},
        // after the halos, which use the particles without PGD (PGD works on a copy)
        {"PGD", params.pgd.enabled, [&]() { compute_pgd_output(*this, redshift, snapshot_folder); }},
        {"Velocity kick", params.velocity_kick.enabled, [&]() { compute_velocity_kick_output(*this, redshift, snapshot_folder); }},
        {"Bispectrum", params.bispectrum.enabled, [&]() { compute_bispectrum(*this, redshift, snapshot_folder); }},
        {"Images", params.images.enabled, [&]() { output_images(*this, redshift, snapshot_folder); }},
        {"Hybrid bias spectra",
         params.hybridbias.enabled,
         [&]() { compute_hybrid_bias_spectra(*this, redshift, snapshot_folder); }},
        {"Output particles",
         params.output.particles,
         [&]() { output_particles(*this, redshift, snapshot_folder); }},
    };
    for (auto & analysis : analyses) {
        if (not analysis.enabled)
            continue;
        timer.StartTiming(analysis.name);
        analysis.run();
        timer.EndTiming(analysis.name);
    }
}

#endif
