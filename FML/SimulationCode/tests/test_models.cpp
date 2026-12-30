//==========================================================================
// Tests of normalizations in the gravity models and the initial conditions
//
//  1. m(a),beta(a) model: phi(a)/Mpl = 9 OmegaM Int_0^a beta / (a^3 (m/H0)^2) dlog(a). For beta = beta0 a^n and
//     m = m0 H0 a^m this is 9 OmegaM beta0 / m0^2 a^p / p with p = n - 3 - 2m. The integral used to start at
//     a = 0.001 (missing amin^p of it: 3% for p = 0.5, 25% for p = 0.2)
//  2. Non-gaussian IC: the large-scale potential is Phi = (3/5) g zeta with g(z = 0) = D(1)/D_EdS(1) (reference
//     values from scipy). The code used 1.5 OmegaM instead of (3/5) g, right only for OmegaM ~ 0.32
//  3. Neutrino background: the Fermi-Dirac integrals for rho_nu and p_nu (reference values from scipy) also for
//     y = m/T > 1000, where the splines used to be held constant, and the sound speed with the mass of one neutrino
//  4. Tabulated H(z) (LCDM): dlogH/dloga and w_DE at the end of the table (a = 1)
//  5. JBD beyond the end of its splines (a > 10): H(a) consistent with dlogH/dloga
//  6. The growth factors reach a = 10 (the end of the spline range; they used to stop at a = 9.886). Test 1 also
//     checks phi(a = 5) of the m(a),beta(a) model (the phi spline used to end at a = 1)
//  7. SuperEasy massive neutrinos (Chen, Upadhye & Wong 2021, arXiv:2011.12504): the response against eq. 3.19
//     (one species), the matrix solution of appendix A (unequal masses), k_FS ~ 1.5 sqrt(a OmegaM0) m (eq. 3.10) and
//     the limits; the growth factors with it need no transfer functions and are suppressed on small scales by about
//     (a / aini)^(-3 f_nu / 5) relative to large scales
//  8. The scale-dependent kick (timestep_scaledependent_kick): linear modes followed through the steps of FastPM,
//     BullFrog and PowerFrog between two outputs have the growth D(k, a) and the velocity of the growing mode
//
// Build and run: make test_models && ./test_models (in this folder)
//==========================================================================
#include "../src/Cosmology.h"
#include "../src/ForceCorrection.h"
#include "../src/GravityModel_GR.h"
#include "../src/GravityModel_mbeta.h"
#include "../src/ScaleDependentKick.h"
#include "../src/TimeStepping.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <FML/tests/TestHelpers.h>

using FML::TESTS::quietly;

using FML::TESTS::check_local;

namespace {
    using ParameterMap = FML::UTILS::ParameterMap;
    constexpr int NDIM = 3;


    ParameterMap cosmology_parameters(double OmegaCDM, double OmegaK = 0.0) {
        ParameterMap p;
        p["cosmology_OmegaMNu"] = 0.0;
        p["cosmology_neutrino_masses_eV"] = std::vector<double>{}; // (the parameter table is not loaded here)
        p["cosmology_Omegab"] = 0.05;
        p["cosmology_OmegaCDM"] = OmegaCDM;
        p["cosmology_OmegaK"] = OmegaK;
        p["cosmology_h"] = 0.7;
        p["cosmology_As"] = 2.1e-9;
        p["cosmology_ns"] = 0.96;
        p["cosmology_kpivot_mpc"] = 0.05;
        p["cosmology_Neffective"] = 3.046;
        p["cosmology_TCMB_kelvin"] = 2.7255;
        p["ic_initial_redshift"] = 19.0;
        p["ic_type_of_input"] = std::string("powerspectrum");
        return p;
    }

} // namespace

int main() {
    // 1. phi(a) of the m(a),beta(a) power-law models
    for (auto pars :
         std::vector<std::vector<double>>{{0.5, 3.4, 1.0, 0.0}, {1.0, 3.5, 2.0, 0.0}, {0.3, 4.0, 1.0, 0.25}}) {
        auto param = cosmology_parameters(0.25);
        param["force_use_finite_difference_force"] = false;
        param["force_finite_difference_stencil_order"] = 4;
        param["force_supereasy_massive_neutrinos"] = false;
        param["gravity_model_screening"] = true;
        param["gravity_model_screening_enforce_largescale_linear"] = false;
        param["gravity_model_screening_linear_scale_hmpc"] = 0.1;
        param["gravity_model_screening_efficiency"] = 1.0;
        param["gravity_model_mbeta_params"] = pars;
        auto cosmo = std::make_shared<Cosmology>("LCDM");
        auto grav = std::make_shared<GravityModelmbeta<NDIM>>(cosmo);
        quietly([&]() {
            cosmo->read_parameters(param);
            cosmo->init();
            grav->read_parameters(param);
            grav->init();
        });
        const double p = pars[1] - 3.0 - 2.0 * pars[3];
        const double OmegaM = cosmo->get_OmegaM();
        for (double a : {0.1, 1.0, 5.0}) {
            const double expected = 9.0 * OmegaM * pars[0] / (pars[2] * pars[2]) * std::pow(a, p) / p;
            const double err = grav->phi_over_mpl_of_a(a) / expected - 1.0;
            check_local(std::fabs(err) < 2e-3,
                        "mbeta n = " + std::to_string(pars[1]) + ", m = " + std::to_string(pars[3]) +
                            ": phi(a = " + std::to_string(a) + ") / analytic - 1 = " + std::to_string(err));
        }
    }

    // 2. Growth suppression of the potential today (reference: scipy quad of the Heath integral)
    const std::vector<std::array<double, 3>> refs{{0.25, 0.0, 0.7462473310137687},
                                                  {0.35, 0.0, 0.8069723805655855},
                                                  {1.0, 0.0, 0.9999999999999998},
                                                  {0.30, 0.05, 0.7417801785360228}};
    for (auto & r : refs) {
        // OmegaM = OmegaCDM + Omegab (0.05)
        auto param = cosmology_parameters(r[0] - 0.05, r[1]);
        auto cosmo = std::make_shared<Cosmology>("LCDM");
        quietly([&]() {
            cosmo->read_parameters(param);
            cosmo->init();
        });
        const double g = cosmo->get_potential_growth_suppression_today();
        const double OmegaM = cosmo->get_OmegaM();
        check_local(
            std::fabs(g / r[2] - 1.0) < 1e-6,
            "g(z = 0) for OmegaM = " + std::to_string(OmegaM) + ", OmegaK = " + std::to_string(r[1]) + ": " +
                std::to_string(g) + " (scipy " + std::to_string(r[2]) +
                "); the old factor 1.5 OmegaM gave fNL_eff / fNL = " + std::to_string(1.5 * OmegaM / (0.6 * g)));
    }

    // 3. Neutrino Boltzmann integrals F(y) = int x^2 sqrt(x^2 + y^2) / (e^x + 1) dx and
    //    G(y) = int x^4 / (3 sqrt(x^2 + y^2)) / (e^x + 1) dx over F(0) (reference: scipy quad), now those of the
    //    background module (FermiDiracIntegrals I_rho, I_p), and the massive neutrinos of the background
    {
        auto param = cosmology_parameters(0.25);
        param["cosmology_OmegaMNu"] = 0.6 / 93.14 / (0.7 * 0.7); // Mnu = 0.6 eV
        auto cosmo = std::make_shared<Cosmology>("LCDM");
        quietly([&]() {
            cosmo->read_parameters(param);
            cosmo->init();
        });
        const std::vector<std::array<double, 3>> nu_refs{{1.0, 1.0639626203517059, 0.3153347125924614},
                                                         {10.0, 3.3658091566873827, 0.12135914816042563},
                                                         {100.0, 31.752700846855834, 0.01366565960247472},
                                                         {999.0, 317.0066003881602, 0.0013700023905826686},
                                                         {1001.0, 317.64124001676225, 0.001367265206827081},
                                                         {1e4, 3173.218877658416, 0.00013686531818528702},
                                                         {1e5, 31732.186744134033, 1.3686533893784033e-05},
                                                         {1e6, 317321.8672380953, 1.3686533914536596e-06}};
        const double F0 = 7.0 / 120.0 * std::pow(M_PI, 4);
        for (auto & r : nu_refs) {
            const auto & fd = FML::COSMOLOGY::BACKGROUND::FermiDiracIntegrals::get();
            const double errF = fd.I_rho(r[0]) / F0 / r[1] - 1.0;
            const double errG = fd.I_p(r[0]) / F0 / r[2] - 1.0;
            check_local(std::fabs(errF) < 1e-5 and std::fabs(errG) < 1e-4,
                        "neutrino F(y), G(y) at y = " + std::to_string(r[0]) +
                            ": F / scipy - 1 = " + std::to_string(errF) + ", G / scipy - 1 = " + std::to_string(errG));
        }
        // Non-relativistic today and later: rho_nu ~ a^-3 (dlog(rho_nu)/dloga = -3 + O(1/y^2)), w_nu ~ 1/y
        for (double a : {1.0, 10.0}) {
            const double y = cosmo->get_Mnu_eV() / cosmo->get_N_nu() / cosmo->get_neutrino_temperature_eV(a);
            const auto nu = FML::COSMOLOGY::BACKGROUND::Component::MassiveNeutrinos;
            const auto & bg = cosmo->background();
            const double dlogrho = bg.drhodx(nu, std::log(a)) / bg.rho(nu, std::log(a));
            const double w = bg.w(nu, std::log(a));
            // <p/rho> -> <x^2>/(3 y^2) = I4 / (3 I2 y^2) with I4 / I2 = 15 zeta(5) / zeta(3)
            const double w_expected = 15.0 * 1.03692775514336 / 1.20205690315959 / (3.0 * y * y);
            check_local(std::fabs(dlogrho + 3.0) < 1e-5 and std::fabs(w / w_expected - 1.0) < 1e-3,
                        "Mnu = 0.6 eV at a = " + std::to_string(a) + " (y = " + std::to_string(y) +
                            "): dlog(rho_nu)/dloga = " + std::to_string(dlogrho) +
                            ", w_nu / expected - 1 = " + std::to_string(w / w_expected - 1.0));
        }
        // The sound speed uses the mass of one neutrino (Mnu / N_nu), not the sum
        const double cs = cosmo->get_neutrino_sound_speed_cs_over_c(1.0);
        const double cs_expected = std::sqrt(25.0 * 1.03692775514336 / 1.20205690315959 / 3.0) *
                                   cosmo->get_neutrino_temperature_eV(1.0) / (cosmo->get_Mnu_eV() / 3.0);
        check_local(std::fabs(cs / cs_expected - 1.0) < 1e-10,
                    "neutrino sound speed today: " + std::to_string(cs) + " (expected " + std::to_string(cs_expected) +
                        ")");
    }

    // 4. Tabulated H(z) of an LCDM background: dlogH/dloga at the end of the table (a = 1). The natural end condition
    //    of the spline gave dlogH/dloga 6e-3 off (w_DE(z = 0) = -0.994) for this table with dlog(a) = 0.023
    {
        auto param = cosmology_parameters(0.25);
        auto lcdm = std::make_shared<Cosmology>("LCDM");
        quietly([&]() {
            lcdm->read_parameters(param);
            lcdm->init();
        });
        const std::string filename = "test_models_tabulated_lcdm.txt";
        {
            std::ofstream fp(filename);
            fp << std::setprecision(17);
            const int n = 400;
            for (int i = 0; i < n; i++) {
                const double z = std::exp(std::log(1e4 + 1.0) * i / double(n - 1)) - 1.0;
                fp << z << " " << lcdm->HoverH0_of_a(1.0 / (1.0 + z)) << "\n";
            }
        }
        param["cosmology_tabulated_filename"] = filename;
        param["cosmology_tabulated_format"] = std::string("H");
        auto tab = std::make_shared<Cosmology>("Tabulated");
        quietly([&]() {
            tab->read_parameters(param);
            tab->init();
        });
        std::remove(filename.c_str());
        for (double a : {1.0, 0.98, 0.5}) {
            const double err = tab->dlogHdloga_of_a(a) - lcdm->dlogHdloga_of_a(a);
            check_local(std::fabs(err) < 1e-5 and std::fabs(tab->background().w(FML::COSMOLOGY::BACKGROUND::Component::DarkEnergy, std::log(a)) + 1.0) < 1e-5,
                        "Tabulated LCDM at a = " + std::to_string(a) + ": dlogH/dloga - LCDM = " + std::to_string(err) +
                            ", w_DE + 1 = " + std::to_string(tab->background().w(FML::COSMOLOGY::BACKGROUND::Component::DarkEnergy, std::log(a)) + 1.0));
        }
    }

    // 5. JBD beyond the end of the splines (a > 10): H(a) must be consistent with dlogH/dloga (H was held constant
    //    while dlogH/dloga was the slope at the end)
    {
        auto param = cosmology_parameters(0.25);
        param["cosmology_JBD_wBD"] = 100.0;
        param["cosmology_JBD_GeffG_today"] = 1.0;
        param["cosmology_JBD_density_parameter_definition"] = std::string("hi-class");
        auto jbd = std::make_shared<Cosmology>("JBD");
        quietly([&]() {
            jbd->read_parameters(param);
            jbd->init();
        });
        for (double a : {9.9, 20.0}) {
            const double fd = std::log(jbd->HoverH0_of_a(a * 1.01) / jbd->HoverH0_of_a(a / 1.01)) / std::log(1.0201);
            const double err = jbd->dlogHdloga_of_a(a) - fd;
            check_local(std::fabs(err) < 1e-6,
                        "JBD at a = " + std::to_string(a) +
                            ": dlogH/dloga = " + std::to_string(jbd->dlogHdloga_of_a(a)) +
                            ", finite difference of H = " + std::to_string(fd));
        }
    }

    // 6. The growth factors are splined up to a = 10 (the grid used to stop at a = 9.886, so D(a) was constant
    //    beyond): D(10) / D(9.9) = exp(int f dloga)
    {
        auto param = cosmology_parameters(0.25);
        param["force_use_finite_difference_force"] = false;
        param["force_finite_difference_stencil_order"] = 4;
        param["force_supereasy_massive_neutrinos"] = false;
        auto cosmo = std::make_shared<Cosmology>("LCDM");
        auto grav = std::make_shared<GravityModelGR<NDIM>>(cosmo);
        quietly([&]() {
            cosmo->read_parameters(param);
            cosmo->init();
            grav->read_parameters(param);
            grav->init();
        });
        const double dlogD = std::log(grav->get_D_1LPT(10.0) / grav->get_D_1LPT(9.9));
        const double expected = grav->get_f_1LPT(9.95) * std::log(10.0 / 9.9);
        check_local(std::fabs(dlogD / expected - 1.0) < 1e-3,
                    "GR growth: log(D(10)/D(9.9)) = " + std::to_string(dlogD) +
                        " (f dloga = " + std::to_string(expected) + ")");
    }

    // 7. SuperEasy massive neutrinos
    {
        using SIMCODE::NEUTRINOS::SuperEasyResponse;
        const double OmegaM = 0.31, Tnu0 = 1.676e-4, fnu = 0.02, a = 0.5;
        // One species: eq. 3.19, delta_m / delta_cb = (k + kfs)^2 (1 - f) / ((k + kfs)^2 - kfs^2 f)
        const SuperEasyResponse one({0.3}, OmegaM, Tnu0, fnu);
        const double kfs = one.kfs(0, a);
        const double kfs_paper = 1.5 * std::sqrt(a * OmegaM) * 0.3;
        check_local(std::fabs(kfs / kfs_paper - 1.0) < 0.02,
                    "SuperEasy: k_FS = " + std::to_string(kfs) + " h/Mpc (eq. 3.10: ~" + std::to_string(kfs_paper) +
                        ")");
        double maxerr = 0.0;
        for (double k : {1e-4, 0.01, 0.1, 1.0, 10.0}) {
            const double kk = (k + kfs) * (k + kfs);
            maxerr =
                std::max(maxerr, std::fabs(one.total_over_cb(k, a) / (kk * (1 - fnu) / (kk - kfs * kfs * fnu)) - 1));
        }
        check_local(maxerr < 1e-14,
                    "SuperEasy: one species against eq. 3.19 (max rel. error " + std::to_string(maxerr) + ")");
        // Limits: clustering (delta_m = delta_nu = delta_cb) and free streaming (delta_m = (1 - f) delta_cb, delta_nu =
        // (kfs / k)^2 delta_m)
        const double kbig = 1e4 * kfs;
        check_local(std::fabs(one.total_over_cb(0.0, a) - 1.0) < 1e-14 and
                        std::fabs(one.nu_over_cb(0.0, a) - 1.0) < 1e-12 and
                        std::fabs(one.total_over_cb(kbig, a) / (1.0 - fnu) - 1.0) < 1e-5 and
                        std::fabs(one.nu_over_cb(kbig, a) / (kfs * kfs / (kbig * kbig) * (1.0 - fnu)) - 1.0) < 1e-3,
                    "SuperEasy: the clustering (k = 0) and free-streaming (k >> k_FS) limits");
        // Three equal masses are one species of that mass
        const SuperEasyResponse three({0.1, 0.1, 0.1}, OmegaM, Tnu0, fnu), single({0.1}, OmegaM, Tnu0, fnu);
        maxerr = 0.0;
        for (double k : {1e-3, 0.03, 0.3, 3.0})
            maxerr = std::max(maxerr, std::fabs(three.total_over_cb(k, a) / single.total_over_cb(k, a) - 1.0));
        check_local(maxerr < 1e-14, "SuperEasy: three equal masses = one species of that mass");
        // Unequal masses: appendix A, delta_nu = [1 - M]^-1 xi f_cb delta_cb with K_i = kfs_i^2 / ((k + kfs_i)^2 -
        // kfs_i^2 f_i), M_ij = K_i f_j (i != j), solved here by Gaussian elimination
        const std::vector<double> masses{0.05, 0.1, 0.25};
        const SuperEasyResponse unequal(masses, OmegaM, Tnu0, fnu);
        maxerr = 0.0;
        for (double k : {1e-3, 0.02, 0.2, 2.0}) {
            std::array<double, 3> f{}, K{};
            std::array<std::array<double, 4>, 3> A{};
            for (int i = 0; i < 3; i++) {
                const double kf = unequal.kfs(i, a);
                f[i] = fnu * masses[i] / 0.4;
                K[i] = kf * kf / ((k + kf) * (k + kf) - kf * kf * f[i]);
            }
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++)
                    A[i][j] = (i == j) ? 1.0 : -K[i] * f[j];
                A[i][3] = K[i] * (1.0 - fnu);
            }
            for (int c = 0; c < 3; c++)
                for (int r = c + 1; r < 3; r++) {
                    const double m = A[r][c] / A[c][c];
                    for (int j = c; j < 4; j++)
                        A[r][j] -= m * A[c][j];
                }
            std::array<double, 3> dnu{};
            for (int i = 2; i >= 0; i--) {
                double sum = A[i][3];
                for (int j = i + 1; j < 3; j++)
                    sum -= A[i][j] * dnu[j];
                dnu[i] = sum / A[i][i];
            }
            const double dm = (1.0 - fnu) + f[0] * dnu[0] + f[1] * dnu[1] + f[2] * dnu[2];
            maxerr = std::max(maxerr, std::fabs(unequal.total_over_cb(k, a) / dm - 1.0));
        }
        check_local(maxerr < 1e-12,
                    "SuperEasy: unequal masses against the matrix solution of appendix A (max rel. "
                    "error " +
                        std::to_string(maxerr) + ")");

        // The growth factors with the SuperEasy response: no transfer functions (ic_type_of_input = powerspectrum).
        // On large scales the neutrinos cluster (D as without free streaming), well inside k_FS they do not and the
        // growth is suppressed by about (a / aini)^(-3 f_nu / 5) (matter domination; Lambda changes it a little)
        auto param = cosmology_parameters(0.25);
        param["cosmology_OmegaMNu"] = 0.3 / 93.14 / (0.7 * 0.7); // Mnu = 0.3 eV
        param["force_use_finite_difference_force"] = false;
        param["force_finite_difference_stencil_order"] = 4;
        param["force_supereasy_massive_neutrinos"] = true;
        auto cosmo = std::make_shared<Cosmology>("LCDM");
        auto grav = std::make_shared<GravityModelGR<NDIM>>(cosmo);
        bool ok = true;
        try {
            quietly([&]() {
                cosmo->read_parameters(param);
                cosmo->init();
                grav->read_parameters(param);
                grav->init();
            });
        } catch (const std::exception & e) {
            ok = false;
            std::cout << e.what() << "\n";
        }
        check_local(ok and grav->supereasy_response() != nullptr and grav->is_growth_scaledependent(),
                    "SuperEasy: growth factors without transfer functions");
        if (ok) {
            const double H0 = grav->H0_hmpc, aini = 1.0 / 20.0, f = cosmo->get_fMNu();
            const double suppression = grav->get_D_1LPT(1.0, 10.0 / H0) / grav->get_D_1LPT(1.0, 1e-4 / H0);
            const double expected = std::pow(1.0 / aini, -0.6 * f);
            check_local(suppression < 1.0 and std::fabs(suppression / expected - 1.0) < 0.01,
                        "SuperEasy: D(k = 10) / D(k = 1e-4) at z = 0 = " + std::to_string(suppression) +
                            " (~(a/aini)^(-3 f_nu/5) = " + std::to_string(expected) + ")");
            const double Dnu = grav->get_Dmnu_1LPT(1.0, 10.0 / H0) / grav->get_D_1LPT(1.0, 10.0 / H0);
            check_local(Dnu > 0.0 and Dnu < 0.01,
                        "SuperEasy: the neutrino growth is suppressed well inside k_FS (D_nu/D_cb "
                        "= " +
                            std::to_string(Dnu) + " at k = 10 h/Mpc)");

            // The scale-dependent kick: 3 steps to z = 1 and 2 to z = 0 (x = q + X Psi, v = V Psi, the force of the mode
            // is that of the growth equation times X / D)
            for (auto [method, name] : {std::pair{SIMCODE::TimestepMethod::FastPM, "FastPM"},
                                        std::pair{SIMCODE::TimestepMethod::BullFrog, "BullFrog"},
                                        std::pair{SIMCODE::TimestepMethod::PowerFrog, "PowerFrog"}}) {
                SIMCODE::TimestepSettings settings{};
                settings.method = method;
                settings.spacing = SIMCODE::ScaleFactorSpacing::Linear;
                SIMCODE::TimeStepping<NDIM> stepper(settings, cosmo, grav);
                double error[2] = {0.0, 0.0}, error_plain = 0.0;
                SIMCODE::ScaleDependentKick<NDIM> kick(cosmo, grav);
                const auto & logk = kick.logk_grid();
                std::vector<double> X[2], V[2];
                for (int with = 0; with < 2; with++)
                    for (double lk : logk) {
                        X[with].push_back(kick.D(aini, std::exp(lk)));
                        V[with].push_back(kick.Gp(aini, std::exp(lk)));
                    }
                for (auto [a0, a1, n] : {std::tuple{aini, 0.5, 3}, std::tuple{0.5, 1.0, 2}}) {
                    const auto steps = stepper.steps(a0, a1, n);
                    quietly([&]() { kick.start_interval(steps); });
                    for (size_t ik = 0; ik < logk.size(); ik++) {
                        const double k = std::exp(logk[ik]);
                        for (int with = 0; with < 2; with++) {
                            double &x = X[with][ik], &v = V[with][ik];
                            for (size_t i = 0; i < steps.size(); i++) {
                                const auto & s = steps[i];
                                const double R = with ? kick.get_factors()[i][ik] : 1.0;
                                v = s.velocity_scale * v +
                                    s.delta_time_kick * R * kick.Gf(s.apos, k) * x / kick.D(s.apos, k);
                                x += s.delta_time_drift * v;
                            }
                        }
                        error[0] = std::max(error[0], std::fabs(X[1][ik] / kick.D(a1, k) - 1.0));
                        error[1] = std::max(error[1], std::fabs(V[1][ik] / kick.Gp(a1, k) - 1.0));
                        error_plain = std::max(error_plain, std::fabs(X[0][ik] / kick.D(a1, k) - 1.0));
                    }
                }
                std::ostringstream text;
                text << "Scale-dependent kick, " << name << ": linear modes at the outputs within " << error[0]
                     << " (displacement) and " << error[1] << " (velocity), " << error_plain << " without it";
                check_local(error[0] < 1e-10 and error[1] < 1e-10 and error_plain > 1e-4, text.str());
            }
        }
    }

    // The empirical boost of the force: limits, scaling with sigma8(a), and the factor applied to a grid
    {
        const SIMCODE::ForceCorrection correction{1.2, 2.0, 0.2, 1.5};
        const double s = 0.5 / 0.8, A = 1.2 * s * s, us = 0.2 * std::pow(s, 1.5);
        check_local(std::fabs(correction.factor(us, 0.5) - (1.0 + 0.5 * A)) < 1e-12 and
                        std::fabs(correction.factor(1e-3, 0.8) - 1.0) < 1e-8 and
                        std::fabs(correction.factor(1e3, 0.8) - 2.2) < 1e-8,
                    "Force correction filter: 1 on large scales, 1 + A on small scales, 1 + A/2 at u_s");
        const int nmesh = 16;
        FML::GRID::FFTWGrid<NDIM> grid(nmesh);
        grid.fill_fourier_grid({1.0, 0.0});
        quietly([&]() { correction.apply(grid, 0.5); });
        double error = 0.0;
        for (auto && index : grid.get_fourier_range()) {
            double kmag;
            std::array<double, NDIM> kvec;
            grid.get_fourier_wavevector_and_norm_by_index(index, kvec, kmag);
            const double u = kmag / (std::sqrt(3.0) * M_PI * nmesh);
            error = std::max(error, std::fabs(grid.get_fourier_from_index(index).real() / correction.factor(u, 0.5) - 1.0));
        }
        check_local(error < 1e-5, "Force correction filter: applied to every mode of a grid");
    }

    return FML::TESTS::summary("model");
}
