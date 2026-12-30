#ifndef SIMULATIONDENSITY_HEADER
#define SIMULATIONDENSITY_HEADER

//=============================================================================
// Part of NBodySimulation (included at the end of Simulation.h): the density field the force is computed from.
//
//   delta_m(k) = delta_cb(k)                                  (CDM+baryon particles)
//              + one of (the parameter validation does not allow combinations):
//                  the linear N-body gauge source             (force_nbody_gauge)
//                  the neutrino particles                     (particle_neutrinos)
//                  linear massive neutrinos                   (force_linear_massive_neutrinos)
//                  the SuperEasy neutrino response            (force_supereasy_massive_neutrinos)
//
// The P(k) of the particles (and of each species and the total) is binned up at every step on the way.
//=============================================================================

/// Assign the particles to a grid, Fourier transform it and add the other contributions to delta_m (see above).
/// Also bins up P(k) at every step (if pofk_every_step)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::compute_density_field_fourier(FFTWGrid<NDIM> & density_grid_fourier, double a) {
    const auto & force = current_force;
    const bool subtract_shotnoise = params.pofk.subtract_shotnoise;

    if (FML::ThisTask == 0) {
        std::cout << (has_baryons() ? "Adding the CDM and baryon particles to the densityfield\n" :
                                      "Adding particles (baryons+CDM) to the densityfield\n");
    }
    timer.StartTiming("DensityAssignment+FFT");
    assign_cb_particles_to_grid(density_grid_fourier, a, current_force);
    timer.EndTiming("DensityAssignment+FFT");

    // P(k) of the CDM+baryon particles. With force interlacing the particles might be shifted relative to the grid:
    // then we have the linear fields below in the shifted frame and do not bin up P(k) again
    const bool every_step = params.pofk.every_step and not particles_shifted();
    const bool deconvolve = not(force.density_method == "nufft" or force.density_method == "sheet_nufft");
    if (every_step) {
        timer.StartTiming("PofkEveryStep");
        bin_up_power_spectrum_every_step(density_grid_fourier,
                                         deconvolve,
                                         subtract_shotnoise ? cb_shotnoise(a) : 0.0,
                                         a,
                                         pofk_cb_every_step);
        timer.EndTiming("PofkEveryStep");
    }

    // The other contributions to delta_m
    bool has_total = true;
    // The shot noise of the total. Without neutrino particles it is that of the CDM+baryon particles times the square of
    // the factor delta_cb is multiplied with: 1 - f_nu, or the k-dependent one of the SuperEasy response
    double total_shotnoise_value = subtract_shotnoise ? cb_shotnoise(a) : 0.0;
    const double one_minus_fnu = 1.0 - cosmo->get_fMNu();
    std::function<double(double)> cb_factor = [=](double) { return one_minus_fnu; };
    if (nbody_gauge) {
        add_nbody_gauge_source(density_grid_fourier, a);
    } else if (has_neutrino_particles()) {
        add_neutrino_particles(density_grid_fourier, a);
        if (subtract_shotnoise)
            total_shotnoise_value = total_shotnoise(a);
        cb_factor = {};
    } else if (force.linear_massive_neutrinos and cosmo->get_fMNu() > 0.0 and transfers) {
        add_linear_neutrinos(density_grid_fourier, a);
    } else if (force.supereasy_massive_neutrinos and grav->supereasy_response()) {
        add_supereasy_neutrinos(density_grid_fourier, a);
        cb_factor = [&, fnu_source = cosmo->get_fMNu() * neutrino_energy_factor(a)](double k) {
            return one_minus_fnu + fnu_source * grav->supereasy_response()->nu_over_cb(k, a);
        };
    } else {
        has_total = false;
    }

    // P(k) of the total. NB: with linear neutrinos / the N-body gauge source the density field is W delta_cb +
    // delta_extra so the deconvolution of the window W is not fully correct for the last part at large k. One way
    // to improve this is to bin up <(W delta_cb)^2>, <delta_extra^2> and the cross term and deconvolve them separately
    if (has_total and every_step)
        bin_up_power_spectrum_every_step(density_grid_fourier,
                                         deconvolve,
                                         total_shotnoise_value,
                                         a,
                                         pofk_total_every_step,
                                         cb_factor);

    initial_density_field.end_of_density_computation();
}

/// The CDM+baryon density delta_cb(k): particles to grid and Fourier transform (or NUFFT / sheet interpolation).
/// With CDM and baryons as separate particles delta_cb = w_c delta_c + w_b delta_b (and P(k) of each species)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::assign_cb_particles_to_grid(FFTWGrid<NDIM> & density_grid_fourier,
                                                           double a,
                                                           const SIMCODE::ForceSettings & force,
                                                           bool bin_pofk) {
    if (force.density_method == "sheet" or force.density_method == "sheet_nufft") {
        if constexpr (FML::PARTICLE::has_get_q<T>()) {
            FML::INTERPOLATION::particles_to_fourier_grid_sheet<NDIM>(
                part.get_particles_ptr(),
                part.get_npart(),
                params.particle.Npart_1D,
                force.sheet_refinement,
                density_grid_fourier,
                force.density_method == "sheet" ? force.density_assignment_method : std::string("NUFFT"),
                force.nufft_epsilon);
        } else {
            FML::assert_mpi(false, "force_density_method = sheet needs particles with a Lagrangian position q");
        }
        return;
    }

    // Each CDM+baryon species to a grid. The first one goes into density_grid_fourier and the others are added
    // with their weights. With force_density_method = nufft: the exact Fourier modes (no window function, no
    // aliasing) for |m_i| < Nmesh/2
    const bool nufft = force.density_method == "nufft";
    int ncb = 0;
    for (auto & info : species)
        ncb += info.in_cb() ? 1 : 0;
    const bool bin_species = ncb > 1 and params.pofk.every_step and bin_pofk and not particles_shifted();
    int icb = 0;
    double weight_first = 1.0;
    for_each_cb_species([&](MPIParticles & particles, const SIMCODE::SpeciesInfo & info) {
        auto assign = [&](FFTWGrid<NDIM> & grid) {
            if (nufft) {
                FML::NUFFT::particles_to_fourier_grid_nufft<NDIM>(particles.get_particles_ptr(),
                                                                  particles.get_npart(),
                                                                  particles.get_npart_total(),
                                                                  grid,
                                                                  force.nufft_epsilon);
            } else {
                FML::INTERPOLATION::particles_to_grid(particles.get_particles_ptr(),
                                                      particles.get_npart(),
                                                      particles.get_npart_total(),
                                                      grid,
                                                      force.density_assignment_method);
                grid.fftw_r2c();
            }
            if (bin_species)
                bin_up_power_spectrum_every_step(grid,
                                                 not nufft,
                                                 params.pofk.subtract_shotnoise ? species_shotnoise(info) : 0.0,
                                                 a,
                                                 pofk_species_every_step[info.species]);
        };
        if (icb == 0) {
            assign(density_grid_fourier);
            weight_first = cb_weight(info, a);
        } else {
            FFTWGrid<NDIM> & grid = pm_workspace("species density",
                                                 density_grid_fourier.get_nmesh(),
                                                 density_grid_fourier.get_n_extra_slices_left(),
                                                 density_grid_fourier.get_n_extra_slices_right());
            assign(grid);
            FML::GRID::linear_combination_fourier<NDIM>(density_grid_fourier,
                                                        grid,
                                                        icb == 1 ? weight_first : 1.0,
                                                        cb_weight(info, a));
        }
        icb++;
    });
}

/// N-body gauge: add the linear source from radiation, neutrinos and GR
/// delta_extra(k,a) = delta_cb(k,aini) T_extra(k,a) / T_cb(k,aini)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::add_nbody_gauge_source(FFTWGrid<NDIM> & density_grid_fourier, double a) {
    if (FML::ThisTask == 0)
        std::cout << "Adding the N-body gauge linear source (radiation, neutrinos, GR) to the densityfield\n";
    const double boxsize = params.simulation.boxsize;
    const double aini = 1.0 / (1.0 + params.ic.initial_redshift);
    const Spline ratio = nbody_gauge->ratio_spline(a, aini, *transfers);
    const double kmin = nbody_gauge->get_kmin_hmpc();
    const double kmax = nbody_gauge->get_kmax_hmpc();

    // The force is normalized to OmegaM = OmegaCB + OmegaMNu so the source is (1-fMNu)(delta_cb + delta_extra)
    const double fMNu = cosmo->get_fMNu();
    // The first time (at zini): store delta_cb(k,zini) (as for the linear neutrinos)
    if (not initial_density_field.stored(early_force))
        store_initial_density_field(density_grid_fourier, a);
    const auto & delta_ini_grid = initial_density_in_particle_frame();
    FML::GRID::for_each_fourier_mode<NDIM>(density_grid_fourier, [&](size_t fourier_index, double kmag) {
        const double r = kmag > 0.0 ? ratio(SIMCODE::clamped_logk(kmag / boxsize, kmin, kmax)) : 0.0;
        auto delta_ini = delta_ini_grid.get_fourier_from_index(fourier_index);
        auto deltaCB = density_grid_fourier.get_fourier_from_index(fourier_index);
        auto delta = (deltaCB + delta_ini * FML::GRID::FloatType(r)) * FML::GRID::FloatType(1.0 - fMNu);
        density_grid_fourier.set_fourier_from_index(fourier_index, delta);
    });
}

/// Neutrino particles: delta_m = (1 - f_nu) delta_cb + f_nu delta_nu (and P_nu(k))
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::add_neutrino_particles(FFTWGrid<NDIM> & density_grid_fourier, double a) {
    if (FML::ThisTask == 0)
        std::cout << "Adding the neutrino particles to the densityfield\n";
    FFTWGrid<NDIM> & density_nu = pm_workspace("neutrino density",
                                               density_grid_fourier.get_nmesh(),
                                               density_grid_fourier.get_n_extra_slices_left(),
                                               density_grid_fourier.get_n_extra_slices_right());
    {
        // With force_neutrino_energy_density the field is the energy-density contrast (weights w E / (m <E/m>))
        typename SIMCODE::NeutrinoParticles<NDIM>::ScopedEnergyWeights energy_weights(
            part_neutrinos,
            a,
            params.force.neutrino_energy_density);
        const bool nufft = current_force.density_method == "nufft";
        if (nufft)
            part_neutrinos.density_fourier_nufft(density_nu, current_force.nufft_epsilon);
        else
            part_neutrinos.density_fourier(density_nu, current_force.density_assignment_method);
        if (params.pofk.every_step and not particles_shifted())
            bin_up_power_spectrum_every_step(density_nu,
                                             not nufft,
                                             params.pofk.subtract_shotnoise ? part_neutrinos.shotnoise() : 0.0,
                                             a,
                                             pofk_species_every_step[SIMCODE::ParticleSpecies::MassiveNeutrino]);
    }
    // The source of the Poisson equation (normalized to the non-relativistic matter density Omega_M a^-3):
    // (1 - f_nu) delta_cb + f_nu <E/m>(a) delta_nu
    const double fMNu = cosmo->get_fMNu();
    FML::GRID::linear_combination_fourier<NDIM>(density_grid_fourier,
                                                density_nu,
                                                1.0 - fMNu,
                                                fMNu * neutrino_energy_factor(a));
}

/// SuperEasy massive neutrinos (Chen, Upadhye & Wong 2021, arXiv:2011.12504, eq. 3.20): delta_m = (1 - f_nu) delta_cb +
/// f_nu delta_nu with delta_nu = delta_cb nu_over_cb(k, a) of the response (Neutrinos.h), the same as in the growth
/// factors. No transfer functions and no stored initial field. With force_neutrino_energy_density the neutrino term
/// is f_nu <E/m>(a) delta_nu, as for the linear neutrinos
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::add_supereasy_neutrinos(FFTWGrid<NDIM> & density_grid_fourier, double a) {
    if (FML::ThisTask == 0)
        std::cout << "Adding on the massive neutrinos to the densityfield using the SuperEasy linear response\n";
    const auto & response = *grav->supereasy_response();
    const double fMNu = cosmo->get_fMNu();
    const double fMNu_source = fMNu * neutrino_energy_factor(a);
    const double koverkBox = 1.0 / params.simulation.boxsize;
    FML::GRID::transform_fourier_modes<NDIM>(density_grid_fourier, [&](double kmag, auto delta_cb) {
        return delta_cb * FML::GRID::FloatType((1.0 - fMNu) + fMNu_source * response.nu_over_cb(kmag * koverkBox, a));
    });
}

/// Linear massive neutrinos: delta_m = (1 - f_nu) delta_cb + f_nu delta_cb(k,zini) T_nu(k,z) / T_cb(k,zini)
/// (needs the transfer functions with massive neutrinos: camb or class). The first time we store delta_cb(k,zini)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::add_linear_neutrinos(FFTWGrid<NDIM> & density_grid_fourier, double a) {
    const double ic_initial_redshift = params.ic.initial_redshift;
    if (not initial_density_field.stored(early_force))
        store_initial_density_field(density_grid_fourier, a);

    if (FML::ThisTask == 0) {
        std::cout << "Adding on the massive neutrinos to the densityfield using linear theory\n";
    }

    // delta_cb(zini,k) -> delta_nu(z,k) using the transfer functions
    const double aini = 1.0 / (1.0 + ic_initial_redshift);
    const double koverkBox = 1.0 / params.simulation.boxsize;
    // (below k_min of the tables, including the k = 0 mode, the ratio at k_min). The ratio is splined in log k once per
    // call up to the largest k of the grid (evaluating the transfer functions for every mode cost ~200 ns per mode)
    const double kmin = transfers->range().kmin_hmpc;
    const double kmax_grid = std::sqrt(double(NDIM)) * M_PI * density_grid_fourier.get_nmesh() * koverkBox;
    const double kmax =
        std::max(std::min(1.001 * kmax_grid, std::max(kmax_grid, transfers->range().kmax_hmpc)), 1.01 * kmin);
    // Forward initial conditions (the transfer functions at zini): delta_nu = delta_cb(zini) T_nu(z) / T_cb(zini).
    // Back-scaled ones (ic_input_redshift != ic_initial_redshift): delta_cb(zini) is the input scaled with the code's
    // growth D(k, a), not the Boltzmann delta_cb(zini), so we use the linear CDM+baryons of the code times the
    // Boltzmann ratio at the same time, delta_nu = delta_cb(zini) D(k,z)/D(k,zini) T_nu(z)/T_cb(z), as in the growth
    // equations the back-scaling uses (else from z = 1000 P_cb(z = 0) was off by -10% at k = 1e-3 h/Mpc)
    const bool back_scaled = std::fabs(params.ic.input_redshift - ic_initial_redshift) > 1e-6;
    const Spline ratio = SIMCODE::spline_of_logk(
        kmin,
        kmax,
        [&](double logk) {
            const double k = std::exp(logk);
            const double T_nu = transfers->density_over_k_mpc2(SIMCODE::TransferSpecies::MassiveNeutrino, k, a);
            if (not back_scaled)
                return T_nu / transfers->density_over_k_mpc2(SIMCODE::TransferSpecies::CDMBaryon, k, aini);
            const double koverH0 = k / grav->H0_hmpc;
            return T_nu / transfers->density_over_k_mpc2(SIMCODE::TransferSpecies::CDMBaryon, k, a) *
                   grav->get_D_1LPT(a, koverH0) / grav->get_D_1LPT(aini, koverH0);
        },
        "T_nu(k,z) / T_cb(k,zini)");
    auto norm = [&](double kBox) { return ratio(SIMCODE::clamped_logk(kBox * koverkBox, kmin, kmax)); };

    // The total matter density-field deltaM = (OmegaCB deltaCB + OmegaMNu deltaMNu)/OmegaM. With
    // force_neutrino_energy_density the neutrino term is f_nu <E/m>(a) delta_nu (delta_nu from the transfer functions
    // is the energy-density contrast)
    const double fMNu = cosmo->get_fMNu();
    // Before the tables (a start where the neutrinos are relativistic, GravityModel::compute_growth_factors) they do
    // not cluster, as in the growth factors
    const double fMNu_source = a < transfers->range().amin ? 0.0 : fMNu * neutrino_energy_factor(a);
    const auto & delta_ini_grid = initial_density_in_particle_frame();
    FML::GRID::for_each_fourier_mode<NDIM>(density_grid_fourier, [&](size_t fourier_index, double kmag) {
        auto delta_ini = delta_ini_grid.get_fourier_from_index(fourier_index);
        auto deltaCB = density_grid_fourier.get_fourier_from_index(fourier_index);
        auto deltaM =
            deltaCB * FML::GRID::FloatType(1.0 - fMNu) + delta_ini * FML::GRID::FloatType(norm(kmag) * fMNu_source);
        density_grid_fourier.set_fourier_from_index(fourier_index, deltaM);
    });
}

/// Store delta_cb(k,zini) from the density field of the first force evaluation (at zini). The linear sources are
/// delta_cb(k,zini) times a transfer function ratio and are added to the density field of each step, so
/// delta_cb(k,zini) must have the same window (and aliasing) as that field. With the early-time force
/// (force_early_method: NUFFT, no window, or interlaced with another assignment) the first field is kept for the early
/// steps only, and the field for the later steps is computed again from the particles with the late-time settings (it
/// used to be the early-time one for all steps)
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::store_initial_density_field(const FFTWGrid<NDIM> & density_grid_fourier, double a) {
    FML::assert_mpi(std::fabs(1.0 / a - 1.0 - params.ic.initial_redshift) < 1e-3,
                    "The initial density field must be stored at the initial redshift");
    // It is the field of the unshifted particles (with force interlacing the first shift is 0; the other shifts get
    // it shifted in initial_density_in_particle_frame)
    FML::assert_mpi(not particles_shifted(),
                    "The initial density field must be stored from the particles without the interlacing shift");
    // With the early-time force the late-time field is computed from the particles with the late-time settings
    // Linear massive neutrinos: the growth equations (back-scaling, time stepping) use the energy density of the
    // neutrinos; with their mass density in the force the two differ while the neutrinos are relativistic (from
    // z = 1000 with 0.1 eV: -12% in P_cb(k = 1e-3 h/Mpc, z = 0) back-scaled, -0.1% with force_neutrino_energy_density)
    if (not initial_density_field.stored(false) and not nbody_gauge and params.force.linear_massive_neutrinos and
        cosmo->get_fMNu() > 0.0 and not params.force.neutrino_energy_density) {
        const double EoverM = cosmo->get_neutrino_mean_energy_factor(a);
        if (FML::ThisTask == 0 and EoverM > 1.01)
            std::cout << "WARNING: the massive neutrinos have <E/m> = " << EoverM
                      << " at the initial redshift: use force_neutrino_energy_density = true (the growth factors "
                         "use their energy density)\n";
    }
    const auto nleftright = FML::INTERPOLATION::get_extra_slices(params.force.density_assignment_method);
    initial_density_field.store(
        density_grid_fourier, early_force, params.force.nmesh, nleftright.first, nleftright.second, [&](auto & grid) {
            assign_cb_particles_to_grid(grid, a, params.force, false);
        });
}

/// Store delta_cb(k,zini) from the particles before the first step, for the linear sources (N-body gauge source,
/// linear massive neutrinos), when the first force evaluation is not at zini (BullFrog). Nothing if not needed
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::store_initial_density_field_from_particles(double a) {
    const bool linear_neutrinos = not nbody_gauge and not has_neutrino_particles() and
                                  params.force.linear_massive_neutrinos and cosmo->get_fMNu() > 0.0 and transfers;
    if (not(nbody_gauge or linear_neutrinos))
        return;
    set_force_settings_for_step(a);
    if (initial_density_field.stored(early_force))
        return;
    const auto nleftright = FML::INTERPOLATION::get_extra_slices(current_force.density_assignment_method);
    FFTWGrid<NDIM> & grid = pm_density_workspace(current_force.nmesh, nleftright.first, nleftright.second);
    assign_cb_particles_to_grid(grid, a, current_force);
    store_initial_density_field(grid, a);
}

/// Bin up P(k) of a density field (deconvolving the window of the force density assignment), subtract the shot noise
/// (if pofk_subtract_shotnoise; shotnoise in units of the box volume) and add it to the list. If the field is the
/// particle density times a factor (of k in h/Mpc) give it as field_factor: the shot noise is multiplied with its square
template <int NDIM, class T>
void NBodySimulation<NDIM, T>::bin_up_power_spectrum_every_step(
    const FFTWGrid<NDIM> & grid,
    bool deconvolve,
    double shotnoise,
    double a,
    std::vector<std::pair<double, PowerSpectrumBinning>> & list,
    std::function<double(double)> field_factor) {
    PowerSpectrumBinning pofk(grid.get_nmesh() / 2);
    pofk.subtract_shotnoise = params.pofk.subtract_shotnoise;
    if (deconvolve)
        FML::CORRELATIONFUNCTIONS::bin_up_deconvolved_power_spectrum(grid,
                                                                     pofk,
                                                                     current_force.density_assignment_method);
    else
        FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum(grid, pofk);
    if (params.pofk.subtract_shotnoise and shotnoise != 0.0)
        for (int i = 0; i < pofk.n; i++) {
            const double factor = field_factor ? field_factor(pofk.kbin[i] / params.simulation.boxsize) : 1.0;
            pofk.pofk[i] -= shotnoise * factor * factor;
        }
    pofk.scale(params.simulation.boxsize);
    list.push_back({1.0 / a - 1.0, pofk});
}

#endif
