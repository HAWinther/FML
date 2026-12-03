#include <FML/Cosmology/Spectra/PowerSpectrum.h>
#include <FML/HaloModel/HMcode2020.h>
#include <FML/HaloModel/HaloModelReaction.h>
#include <FML/PerturbationTheory/MGOneLoop.h>
#include <FML/SphericalCollapse/ScreenedSphericalCollapse.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>

//=====================================================================================================================
// nonlinear = react: P_NL = R(k, z) P_NL,pseudo(k, z), the halo-model reaction of ReACT (Cataneo et al. 2019; Bose et
// al. 2020, 2021) computed natively (HaloModel/HaloModelReaction.h with the screened spherical collapse of
// SphericalCollapse/ScreenedSphericalCollapse.h and the modified-gravity one-loop P of PerturbationTheory/MGOneLoop.h
// for k*), times HMcode-2020 of the matched pseudo cosmology (LCDM background, GR, massless clustering matter with the
// target's total OmegaM, the target's total linear P at each z).
//
// f(R): the third-order screening source gamma3 is the correct one (Koyama, Taruya & Hiramatsu 2009 eq. 3.6; Bose &
// Koyama 2016 eqs. 2.14, 2.34). ACTio-ReACTio (a36dda02) uses 1/3 of it; react_compat_gamma3 = true reproduces that
// (R changes by up to ~3e-3 for |fR0| = 1e-5). Validation against ReACT: tests/test_halomodel_reaction.cpp,
// PerturbationTheory/tests/test_mg_oneloop.cpp; solver: EinsteinBoltzmannSolver/tests/test_react_physics.cpp.
//=====================================================================================================================

namespace FML::COSMOLOGY {
    using namespace Constants;

    void PowerSpectrum::solve_react() {
        namespace PT = FML::PERTURBATION;
        namespace SC = SPHERICALCOLLAPSE;
        using HALOMODEL::HaloModelReaction;
        const auto & p = cosmo.get_params();
        if (p.OmegaK != 0 || p.alpha_s != 0 || comps.size() != 1 ||
            std::any_of(p.iso_f.begin(), p.iso_f.end(), [](double f) { return f != 0; }))
            throw std::invalid_argument("ReACT solver integration requires a flat, adiabatic cosmology without running");
        if (options.react_n_z < 4 || options.react_n_k < 32 || options.react_mass_loop < 10 ||
            options.react_mass_loop > 1000 || !(options.react_z_max > 0 && options.react_z_max <= 10))
            throw std::invalid_argument("ReACT: require n_z >= 4, n_k >= 32, 10 <= mass_loop <= 1000, 0 < z_max <= 10");
        const bool coupled_cdm = cosmo.model_name() == "coupled_quintessence" || cosmo.model_name() == "fading_dark_sector";
        if (cosmo.perturbation_model()->name() != cosmo.model_name() &&
            !(coupled_cdm && cosmo.perturbation_model()->name() == "coupled_quintessence"))
            throw std::invalid_argument("ReACT requires the standard perturbation model matching its cosmological parameters");

        const double Ob = cosmo.rhoB(0), Onu = cosmo.rhoNcdm(0);
        const double Ocb = cosmo.rhoCDM(0) + Ob, Om = Ocb + Onu;
        HaloModelReaction::Cosmology hc;
        hc.OmegaM = Om;
        hc.OmegaNu = Onu;
        HaloModelReaction::FifthForceOfRadius fifth_force;
        PT::MGKernelModel kernels; // the real one-loop kernels (modified gravity only)
        bool mg = false;
        const auto & model = cosmo.model_name();
        if (model == "fr") {
            if (p.model_param("fR_n") != 1)
                throw std::invalid_argument("ReACT supports Hu-Sawicki f(R) with fR_n=1 only");
            const double fR0 = std::abs(p.model_param("fR0"));
            if (fR0 > 0) {
                mg = true;
                fifth_force = [fR0, Om](double R) { return SC::fifth_force_hu_sawicki(fR0, 1.0, Om, R); };
                kernels = PT::mg_hu_sawicki(fR0, Om, Ocb, options.react_compat_gamma3);
            }
        } else if (model == "dgp") {
            if (p.model_param("dgp_branch") != -1 || p.model_param("dgp_lcdm_background") != 1)
                throw std::invalid_argument("ReACT nDGP requires dgp_branch=-1 and dgp_lcdm_background=1");
            const double rc = p.model_param("Omega_rc");
            if (rc > 0) {
                mg = true;
                // The model's functions capture the model itself (this): it must outlive the fifth force
                auto lcdm = std::make_shared<SC::SphericalCollapseModel>();
                lcdm->OmegaM = Om;
                lcdm->set_model_lcdm();
                const auto F = SC::fifth_force_ndgp(rc, *lcdm);
                fifth_force = [F, lcdm](double) { return F; };
                kernels = PT::mg_ndgp(rc, Om, Ocb);
            }
        } else if (model == "w0wa") {
            // The target background of the real halos (flat, the same OmegaM as the LCDM background of the pseudo)
            const double w0 = p.model_param("w0"), wa = p.model_param("wa");
            auto de = [=](double x) { return (1 - Om) * std::exp(-3 * (1 + w0 + wa) * x - 3 * wa * (1 - std::exp(x))); };
            hc.Eofx = [=](double x) { return std::sqrt(Om * std::exp(-3 * x) + de(x)); };
            hc.logEprimeofx = [=](double x) {
                const double m = Om * std::exp(-3 * x);
                return 0.5 * (-3 * m + de(x) * (-3 * (1 + w0 + wa) + 3 * wa * std::exp(x))) / (m + de(x));
            };
        } else if (coupled_cdm) {
            // Coupled quintessence / the Fading Dark Sector: the CDM particles have the mass m ~ exp(-beta phi) and
            // feel the unscreened fifth force G (1 + 2 beta^2) from the CDM (the field is light: m_phi ~ H). The CDM
            // and baryons as one fluid (momentum weighted, as SimulationCode's GravityModel_CoupledQuintessence):
            // G_eff/G = 1 + 2 beta^2 f_c^2 and the friction f_c (-beta dphi/dx) = f_c (3 + dln rho_c/dx), f_c =
            // rho_c / rho_cb, with the clustering density Omega_cb(x) of the target (rho_c ~ a^-3 e^{-beta phi}). The
            // background without radiation (the massive neutrinos as matter), as the LCDM background of the halos.
            // beta = 0: the field is uncoupled quintessence (only the expansion differs; mg = false)
            const double beta = model == "fading_dark_sector" ? p.model_param("fds_cprime") : p.model_param("cq_beta");
            const double Onu0 = Onu;
            const auto & bg = cosmo;
            auto E2 = [&bg, Onu0](double x) {
                return bg.rhoCDM(x) + bg.rhoB(x) + Onu0 * std::exp(-3 * x) + bg.rhoDE(x);
            };
            auto dE2 = [&bg, Onu0](double x) {
                return bg.drhoCDMdx(x) + bg.drhoBdx(x) - 3 * Onu0 * std::exp(-3 * x) + bg.drhoDEdx(x);
            };
            // Tabulated on a grid in x (the collapses start at a = 1e-5)
            const auto xs = Utils::linspace(std::log(1e-6), 0.0, 3000);
            std::vector<double> lE, dlE, Ocbx, mux, frx;
            for (double x : xs) {
                const double e2 = E2(x), rc = bg.rhoCDM(x), rb = bg.rhoB(x), fc = rc / (rc + rb);
                lE.push_back(0.5 * std::log(e2));
                dlE.push_back(0.5 * dE2(x) / e2);
                Ocbx.push_back((rc + rb) / e2);
                mux.push_back(1.0 + 2.0 * beta * beta * fc * fc);
                frx.push_back(fc * (3.0 + bg.drhoCDMdx(x) / rc));
            }
            const Spline1D lE_s(xs, lE, "ln E"), dlE_s(xs, dlE, "dlnE/dx"), Ocb_s(xs, Ocbx, "Omega_cb"),
                mu_s(xs, mux, "mu"), fr_s(xs, frx, "friction");
            const double x0 = xs.front();
            auto at = [x0](const Spline1D & s, double x) { return s(std::max(x, x0)); };
            // Before the grid: matter domination, E ~ a^{-3/2}
            hc.Eofx = [=](double x) { return std::exp(at(lE_s, x) - 1.5 * std::min(x - x0, 0.0)); };
            hc.logEprimeofx = [=](double x) { return at(dlE_s, x); };
            hc.OmegaCBofx = [=](double x) { return at(Ocb_s, x); };
            hc.muofx = [=](double x) { return at(mu_s, x); };
            hc.frictionofx = [=](double x) { return at(fr_s, x); };
            // sigma(M) of the real halos from the target P_cb and delta_c extrapolated with the growth of this model
            // (scale independent; it matches the solver's P_cb growth to ~1e-3 for z < 20), so no LCDM reference run.
            // The concentrations scale with g = D_LCDM/D_model (normalised early): the halos of a model with more
            // late growth formed later (lower c, as in coupled-DE N-body simulations)
            hc.target_linear = true;
            // the fifth force is unscreened: delta_c and Delta_vir do not depend on the mass (one collapse per z)
            hc.fifth_force_mass_independent = true;
            if (beta != 0) {
                mg = true;
                const auto F = SC::fifth_force_unscreened(hc.muofx);
                fifth_force = [F](double) { return F; };
                kernels = PT::mg_lcdm(Om, Ocb);
                kernels.E = [=](double a) { return hc.Eofx(std::log(a)); };
                kernels.dlogE_dloga = [=](double a) { return hc.logEprimeofx(std::log(a)); };
                kernels.Omega_source_of_a = [=](double a) { return hc.OmegaCBofx(std::log(a)); };
                kernels.mu = [=](double a, double) { return hc.muofx(std::log(a)); };
                kernels.friction = [=](double a) { return hc.frictionofx(std::log(a)); };
            }
        } else if (model != "lcdm") {
            throw std::invalid_argument(
                "ReACT solver integration supports lcdm, fr, LCDM-background nDGP, w0wa, coupled_quintessence and "
                "fading_dark_sector");
        }

        // A massless LCDM target is its own pseudo cosmology: R = 1, and the pseudo baseline is the target's own
        // HMcode-2020, built exactly as for nonlinear = hmcode2020 (P_m and P_cb are equal here only up to round-off,
        // which HMcode's iterations amplify to ~1e-9 at high z)
        if (model == "lcdm" && Onu == 0) {
            hmcode = std::make_unique<HALOMODEL::HMcode2020>(
                cosmo, [this](double x, double k) { return get_matter_power_spectrum_extrapolated(x, k); },
                [this](double x, double k) { return get_matter_power_spectrum_cb_extrapolated(x, k); });
            react.reset();
            return;
        }

        // The pseudo cosmology has GR/LCDM expansion and massless clustering matter of density Omega_m,total. At each
        // z it matches the TARGET total linear P(k). HMcode-2020 gives its nonlinear spectrum.
        auto pseudo_params = p;
        pseudo_params.model = "lcdm";
        pseudo_params.model_params.clear();
        pseudo_params.OmegaCDM += Onu;
        pseudo_params.m_nu = 0;
        pseudo_params.m_nu_list.clear();
        BackgroundCosmology pseudo_bg(pseudo_params);
        auto target = [this](double x, double k) { return get_matter_power_spectrum_extrapolated(x, k); };
        hmcode = std::make_unique<HALOMODEL::HMcode2020>(pseudo_bg, target, target);

        // Linear spectra in h/Mpc and (Mpc/h)^3; the LCDM cold spectrum with the target's primordial parameters and
        // neutrinos (for sigma(M) of the real halos) from a separate linear LCDM run
        const double length = Mpc / p.h, volume = length * length * length;
        std::unique_ptr<BackgroundCosmology> ref_bg;
        std::unique_ptr<RecombinationHistory> ref_rec;
        std::unique_ptr<Perturbations> ref_pert;
        std::unique_ptr<PowerSpectrum> ref_ps;
        const PowerSpectrum * lcdm_ps = this;
        if (model != "lcdm" && !coupled_cdm) {
            auto ref_params = p;
            ref_params.model = "lcdm";
            ref_params.model_params.clear();
            ref_bg = std::make_unique<BackgroundCosmology>(ref_params);
            ref_bg->solve(cosmo.get_x_start(), cosmo.get_x_end());
            ref_rec = std::make_unique<RecombinationHistory>(*ref_bg, rec.get_options());
            ref_rec->solve();
            ref_pert = std::make_unique<Perturbations>(*ref_bg, *ref_rec, pert.get_options());
            ref_pert->solve();
            ref_ps = std::make_unique<PowerSpectrum>(*ref_bg, *ref_rec, *ref_pert); // linear only
            lcdm_ps = ref_ps.get();
        }
        auto spectra_at = [&](double x) {
            HaloModelReaction::LinearSpectra S;
            S.P = [this, x, length, volume](double kh) {
                return get_matter_power_spectrum_extrapolated(x, kh / length) / volume;
            };
            S.Pcb = [this, x, length, volume](double kh) {
                return get_matter_power_spectrum_cb_extrapolated(x, kh / length) / volume;
            };
            S.Pcb_lcdm = [lcdm_ps, x, length, volume](double kh) {
                return lcdm_ps->get_matter_power_spectrum_cb_extrapolated(x, kh / length) / volume;
            };
            return S;
        };

        // Redshifts uniform in ln a (increasing z for the table), k in h/Mpc
        std::vector<double> z;
        for (double x : Utils::linspace(0, -std::log1p(options.react_z_max), options.react_n_z))
            z.push_back(std::expm1(-x));
        z.back() = options.react_z_max;
        const auto k = Utils::logspace(1e-5, 100.0, options.react_n_k);

        // The one-loop P(k0) of the real (P_cb, the model's kernels) and pseudo (P, GR kernels of the LCDM
        // background) cosmologies at all redshifts for k* (modified gravity only)
        HALOMODEL::HaloModelReactionOptions ho;
        ho.n_mass = options.react_mass_loop;
        std::vector<double> a(z.size()), loop_real, loop_pseudo;
        for (size_t i = 0; i < z.size(); i++)
            a[i] = 1.0 / (1.0 + z[z.size() - 1 - i]); // increasing a
        if (mg) {
            std::vector<HaloModelReaction::LinearSpectra> S;
            for (double aa : a)
                S.push_back(spectra_at(std::log(aa)));
            loop_real = PT::mg_one_loop(kernels, ho.k0, a, [&](double q, size_t i) { return S[i].Pcb(q); });
            loop_pseudo =
                PT::mg_one_loop(PT::mg_lcdm(Om, Ocb), ho.k0, a, [&](double q, size_t i) { return S[i].P(q); });
        }

        std::vector<std::vector<double>> R(z.size(), std::vector<double>(k.size()));
        // The redshifts are independent: one per thread (the mass loop inside HaloModelReaction then runs serially)
        std::exception_ptr exception = nullptr;
#ifdef USE_OMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int i = 0; i < int(a.size()); i++) {
            try {
                HaloModelReaction hm(hc, a[i], spectra_at(std::log(a[i])), fifth_force, ho);
                if (mg)
                    hm.set_one_loop(loop_real[i], loop_pseudo[i]);
                auto & row = R[z.size() - 1 - i];
                for (size_t j = 0; j < k.size(); j++)
                    row[j] = hm.reaction(k[j]);
            } catch (...) {
#ifdef USE_OMP
#pragma omp critical
#endif
                if (!exception)
                    exception = std::current_exception();
            }
        }
        if (exception)
            std::rethrow_exception(exception);
        react = std::make_unique<HALOMODEL::ReactionTable>(z, k, R);
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::cerr << "ReACT: for z > " << options.react_z_max
                      << ", using the matched HMcode-2020 pseudo baseline with reaction R=1 (react_z_max)\n";
    }
} // namespace FML::COSMOLOGY
