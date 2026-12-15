// =====================================================================================================================
// Tests of horndeski_lagrangian (Background/BackgroundModel_HorndeskiLagrangian.h: K, G3, G4 as expressions, the
// background solved in C++ on the standard species; Perturbations/PerturbationModel_HorndeskiLagrangian.h). Run from
// the folder above: ./tests/test_horndeski_lagrangian
//   * The equations: H from the Friedmann constraint and Hdot from the pressure and field equations agree along the
//     solution (dlnE/dlna against the derivative of ln E: a check of the hand-derived field equation)
//   * Against horndeski_frontend.py (its equations derived with sympy; the tables of SimulationCode/input/horndeski):
//     Brans-Dicke (omega = 50, Lambda shot), K-mouflage (G4 = phi/2, a nonlinear K; lam shot) and the cubic Galileon
//     (G3 = X/(3 xi); xi shot), started as the tables: the shot parameter, E(a), M*^2, alpha_K, alpha_B, alpha_M and
//     Rx
//   * The perturbations of the cubic Galileon: horndeski_lagrangian = horndeski_table (C_ell^TT, Phi)
//   * Quintessence (K = X - V0 exp(-phi), V0 shot, started at rest): the quintessence model (H, Phi)
//   * Massive neutrinos (sum m_nu = 0.06 eV): the background is solved with them (E(0) = 1, the equations agree) and
//     the perturbations run
//   * The delta phi perturbations (hl_dphi_perturbations = 1): = the alpha parameterization for family D's benchmark
//     and Brans-Dicke, = the quintessence model for F = 1, and regular where the field turns round (D_V02_F06)
//   * hl_a_back: the same initial conditions integrated back (H unchanged after a_ini, the equations agree); the
//     default 1e-9; 0 or >= a_ini starts the table at a_ini, as do starts from rest and on the attractor (which continues
//     the alphas as a); alphas needed before the table are an error naming hl_a_back; with the stability check from
//     before a_ini a benchmark unstable there is rejected
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundCosmology.h>
#include <FML/Cosmology/Common.h>
#include <FML/Cosmology/EinsteinBoltzmannSolver/EinsteinBoltzmannSolver.h>
#include <FML/Cosmology/EinsteinBoltzmannSolver/ParameterFile.h>
#include <FML/Cosmology/Perturbations/PerturbationModel_HorndeskiLagrangian.h>
#include <FML/Spline/Spline.h>
#include <FML/tests/TestHelpers.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace FML::COSMOLOGY;
using namespace Constants;
using FML::TESTS::check;
using FML::TESTS::check_close;
using FML::TESTS::check_rel;

namespace {
    const std::string DIR = "../../SimulationCode/input/horndeski/";

    CosmologyParameters base() { // the cosmology of the frontend's tables
        CosmologyParameters p;
        p.h = 0.671;
        p.OmegaB = 0.049;
        p.OmegaCDM = 0.3175 - 0.049;
        p.Neff = 3.046;
        p.TCMB = 2.7255;
        return p;
    }
    CosmologyParameters lagrangian(CosmologyParameters p,
                                   const std::string & K,
                                   const std::string & G3,
                                   const std::string & G4,
                                   const std::string & shoot,
                                   std::map<std::string, double> m) {
        p.model = "horndeski_lagrangian";
        p.model_functions = {{"lagrangian_K", K}, {"lagrangian_G3", G3}, {"lagrangian_G4", G4}, {"lagrangian_shoot", shoot}};
        for (int i = 0; i < 10; i++)
            p.model_params["hl_p" + std::to_string(i)] = 0.0;
        for (const auto & [k, v] : m)
            p.model_params[k] = v;
        return p;
    }
    const BACKGROUND::LagrangianDarkEnergySpecies & species(const BackgroundCosmology & b) {
        for (const auto & s : b.background().species())
            if (auto d = dynamic_cast<const BACKGROUND::LagrangianDarkEnergySpecies *>(s.get()))
                return *d;
        throw std::runtime_error("not horndeski_lagrangian");
    }
    using Spline = FML::INTERPOLATION::SPLINE::GSLSpline;

    /// dlnE/dlna (column 2, from the equations) against the derivative of the spline of ln E (from the constraint)
    double equations_agree(const BACKGROUND::HorndeskiTable & t) {
        std::vector<double> x, lnE;
        for (size_t i = 0; i < t.a().size(); i++) {
            x.push_back(std::log(t.a()[i]));
            lnE.push_back(std::log(t.E()[i]));
        }
        Spline s(x, lnE, "ln E");
        double e = 0.0;
        for (size_t i = 5; i + 5 < x.size(); i += 7)
            e = std::max(e, std::fabs(s.deriv_x(x[i]) - t.col[2][i]) / std::max(1.0, std::fabs(t.col[2][i])));
        return e;
    }

    /// The solution against a frontend table at a in [a_lo, 1]: the largest difference of E (relative), M*^2 - 1,
    /// alpha_K, alpha_B, alpha_M (relative to max(|alpha|, 1e-3 max |alpha|)) and Rx (relative to a^2 rho_m)
    void compare(const BACKGROUND::HorndeskiTable & mine,
                 const BACKGROUND::HorndeskiTable & ref,
                 const std::string & what,
                 double f = 1.0) {
        std::vector<double> x;
        for (double a : mine.a())
            x.push_back(std::log(a));
        auto spl = [&](int c) { return Spline(x, mine.col[c], "col"); };
        Spline E = spl(1), dM2 = spl(11), aK = spl(12), aB = spl(13), aM = spl(14), Rx = spl(17);
        double maxK = 0, maxB = 0, maxM = 0;
        for (size_t i = 0; i < ref.a().size(); i++)
            if (ref.a()[i] <= 1.0) {
                maxK = std::max(maxK, std::fabs(ref.col[12][i]));
                maxB = std::max(maxB, std::fabs(ref.col[13][i]));
                maxM = std::max(maxM, std::fabs(ref.col[14][i]));
            }
        double eE = 0, eM2 = 0, eK = 0, eB = 0, eMm = 0, eR = 0;
        for (size_t i = 0; i < ref.a().size(); i++) {
            const double a = ref.a()[i];
            if (a < 1e-5 or a > 1.0)
                continue;
            const double xx = std::log(a);
            eE = std::max(eE, std::fabs(E(xx) / ref.col[1][i] - 1.0));
            eM2 = std::max(eM2, std::fabs(dM2(xx) - ref.col[11][i]));
            eK = std::max(eK, std::fabs(aK(xx) - ref.col[12][i]) / std::max(std::fabs(ref.col[12][i]), 1e-3 * maxK + 1e-300));
            eB = std::max(eB, std::fabs(aB(xx) - ref.col[13][i]) / std::max(std::fabs(ref.col[13][i]), 1e-3 * maxB + 1e-300));
            eMm = std::max(eMm, std::fabs(aM(xx) - ref.col[14][i]) / std::max(std::fabs(ref.col[14][i]), 1e-3 * maxM + 1e-300));
            const double rho_m = 3.0 * 0.3175 / a; // a^2 rho_m (H0 units)
            eR = std::max(eR, std::fabs(Rx(xx) - ref.col[17][i]) / rho_m);
        }
        check_close(eE, 0.0, 2e-6 * f, what + ": E(a) = frontend");
        check_close(eM2, 0.0, 2e-6 * f, what + ": M*^2 = frontend");
        if (maxK > 0)
            check_close(eK, 0.0, 2e-5 * f, what + ": alpha_K = frontend");
        if (maxB > 0)
            check_close(eB, 0.0, 2e-5 * f, what + ": alpha_B = frontend");
        if (maxM > 0)
            check_close(eMm, 0.0, 2e-5 * f, what + ": alpha_M = frontend");
        check_close(eR, 0.0, 2e-6 * f, what + ": Rx = frontend");
    }
} // namespace

int main() {
    // --- against the frontend --------------------------------------------------------------------------------------
    struct Case {
        std::string name, file, K, G3, G4, shoot;
        std::map<std::string, double> pars;
        double shot_reference;
    };
    const auto bd = BACKGROUND::read_horndeski_table(DIR + "brans_dicke_gravity.txt");
    const auto km = BACKGROUND::read_horndeski_table(DIR + "kmouflage_gravity.txt");
    const auto cg = BACKGROUND::read_horndeski_table(DIR + "cubic_galileon_gravity.txt");
    const std::vector<std::pair<Case, const BACKGROUND::HorndeskiTable *>> cases = {
        {{"Brans-Dicke (omega = 50)", "brans_dicke", "p0*X/phi - p1", "0", "phi/2", "p1",
          {{"hl_p0", 50.0}, {"hl_p1", 2.1}, {"hl_a_ini", bd.a()[0]}, {"hl_phi_ini", bd.col[8][0]},
           {"hl_dphidlna_ini", bd.col[9][0]}},
          3.0 * bd.header.at("Omega_Lambda")},
         &bd},
        {{"K-mouflage", "kmouflage",
          "p2^2*phi^2*(-1 + X/(4*p0^2*p2^2*phi^3) + p1*(X/(4*p0^2*p2^2*phi^3))^2) - 3*X/(2*phi)", "0", "phi/2", "p2",
          {{"hl_p0", 0.2}, {"hl_p1", 1.0}, {"hl_p2", 1.43}, {"hl_a_ini", km.a()[0]}, {"hl_phi_ini", km.col[8][0]},
           {"hl_dphidlna_ini", km.col[9][0]}},
          km.header.at("lam")},
         &km},
        {{"cubic Galileon", "cubic_galileon", "-X", "X/(3*p0)", "1/2", "p0",
          {{"hl_p0", 2.0}, {"hl_a_ini", cg.a()[0]}, {"hl_phi_ini", cg.col[8][0]}, {"hl_dphidlna_ini", cg.col[9][0]}},
          cg.header.at("xi")},
         &cg}};
    for (const auto & [c, ref] : cases) {
        std::cout << c.name << " against horndeski_frontend.py\n";
        BackgroundCosmology b(lagrangian(base(), c.K, c.G3, c.G4, c.shoot, c.pars));
        b.solve();
        const auto & t = species(b).table();
        check_close(b.E2_of_x(0.0), 1.0, 1e-9, c.name + ": E(0) = 1");
        check_close(equations_agree(t), 0.0, 1e-6, c.name + ": dlnE/dlna (equations) = d ln E/dlna (constraint)");
        // the shot parameter from the description of the species ("...; pN = value (E(0) = 1)")
        const std::string info = species(b).info();
        const auto i0 = info.find(c.shoot + " = ") + c.shoot.size() + 3;
        const double shot = std::stod(info.substr(i0));
        // the frontend evolves H and its Brans-Dicke table violates the Friedmann constraint by up to 4e-5 (the others
        // by < 1e-6): there the tolerances are 25 times larger
        const double f = c.file == "brans_dicke" ? 25.0 : 1.0;
        check_rel(shot, c.shot_reference, 5e-6 * f, c.name + ": the shot parameter = frontend");
        compare(t, *ref, c.name, f);
    }

    // --- perturbations: horndeski_lagrangian = horndeski_table (cubic Galileon) -----------------------------------------
    {
        std::cout << "Cubic Galileon: perturbations of horndeski_lagrangian = horndeski_table\n";
        RunSettings s;
        s.cosmo = base();
        s.pert.n_k = 60;
        s.write_background = s.write_recombination = s.write_matter_power = false;
        s.perturbation_k_output = {};
        s.transfer_ells = {};
        s.cosmo.model = "horndeski_table";
        s.cosmo.model_file = DIR + "cubic_galileon_gravity.txt";
        s.cosmo.model_params = {{"hd_stability_check", 1.0}};
        EinsteinBoltzmannSolver t(s);
        t.solve();
        const auto & c = cases[2].first;
        RunSettings s2 = s;
        s2.cosmo = lagrangian(base(), c.K, c.G3, c.G4, c.shoot, c.pars);
        s2.cosmo.model_params["hd_stability_check"] = 1.0;
        EinsteinBoltzmannSolver l(s2);
        l.solve();
        double e = 0.0;
        for (int ell = 2; ell <= 2000; ell += 7)
            e = std::max(e, std::fabs(l.power_spectrum().get_Cell_TT(ell) / t.power_spectrum().get_Cell_TT(ell) - 1.0));
        check_close(e, 0.0, 2e-5, "C_ell^TT (2 <= ell <= 2000)");
    }

    // --- quintessence -----------------------------------------------------------------------------------------------
    {
        std::cout << "Quintessence: K = X - V0 exp(-phi) = the quintessence model\n";
        CosmologyParameters q;
        q.model = "quintessence";
        q.model_params = {{"quint_lambda", 1.0}};
        BackgroundCosmology bq(q);
        bq.solve();
        CosmologyParameters pl = lagrangian(CosmologyParameters(), "X - p0*exp(-phi)", "0", "1/2", "p0",
                                            {{"hl_p0", 2.0}, {"hl_a_ini", 1e-9}});
        BackgroundCosmology bl(pl);
        bl.solve();
        double e = 0.0;
        for (double x = -12.0; x <= 0.0; x += 0.25)
            e = std::max(e, std::fabs(bl.Hp_of_x(x) / bq.Hp_of_x(x) - 1.0));
        check_close(e, 0.0, 1e-6, "H(x) = quintessence (lambda = 1)");
    }

    // --- massive neutrinos ------------------------------------------------------------------------------------------
    {
        std::cout << "Brans-Dicke with massive neutrinos (sum m_nu = 0.06 eV)\n";
        auto p = lagrangian(base(), "p0*X/phi - p1", "0", "phi/2", "p1",
                            {{"hl_p0", 50.0}, {"hl_p1", 2.1}, {"hl_a_ini", 1e-9}, {"hl_phi_ini", 1.0}});
        p.m_nu = 0.06;
        p.deg_ncdm = 1;
        p.OmegaCDM -= 0.0014;
        BackgroundCosmology b(p);
        b.solve();
        check_close(b.E2_of_x(0.0), 1.0, 1e-9, "E(0) = 1 with massive neutrinos");
        check_close(equations_agree(species(b).table()), 0.0, 1e-6, "the equations agree with massive neutrinos");
        RunSettings s;
        s.cosmo = p;
        s.cosmo.model_params["hd_stability_check"] = 1.0;
        s.pert.n_k = 40;
        s.write_background = s.write_recombination = s.write_matter_power = false;
        s.perturbation_k_output = {};
        s.transfer_ells = {};
        EinsteinBoltzmannSolver r(s);
        r.solve();
        const double c = r.power_spectrum().get_Cell_TT(220);
        check(std::isfinite(c) and c > 0.0, "C_ell^TT with massive neutrinos");
    }

    // --- F(phi) R from rest at a = 1e-6 (the scan's family D, its benchmark D_18_17) ---------------------------------
    // At rest the alpha perturbations are singular (v = -delta phi/phi'); hl_attractor_ini starts the field on the
    // radiation-era solution phi' ~ a at phi_ini - dphi/dlna, which joins the solution from rest
    {
        std::cout << "F(phi) R + X - V from rest at a = 1e-6 (massive neutrinos)\n";
        auto scan = [&](double attractor) {
            CosmologyParameters c;
            c.h = 0.6732183621450063;
            c.OmegaB = 0.049065479108578648;
            c.OmegaCDM = 0.26428207240882512;
            c.Neff = 3.044;
            c.m_nu = 0.06;
            c.deg_ncdm = 1;
            return lagrangian(c, "X - p3*(p0*phi + p1 + pow(phi, 2))", "0", "((p2 + exp(phi))/(p2 + 1))/2", "p3",
                              {{"hl_p0", -0.70802641726278759}, {"hl_p1", -0.062584401514763105},
                               {"hl_p2", 21.029029505102223}, {"hl_p3", 1.0}, {"hl_a_ini", 1e-6},
                               {"hl_attractor_ini", attractor}});
        };
        // from rest: the table starts at a_ini (not continued back), so no stability check from a = 3e-7 here
        auto rest = scan(0.0);
        rest.model_params["hd_stability_check"] = 0.0;
        BackgroundCosmology br(rest), ba(scan(1.0));
        br.solve();
        ba.solve();
        const auto & ta = species(ba).table();
        check_close(ta.col[8][0] + ta.col[9][0], 0.0, 1e-15, "attractor start: phi_ini - dphi/dlna");
        check(ta.col[9][0] > 0.0, "attractor start: the field moves (F_phi R > 0)");
        check_rel(ta.a().front(), 1e-6, 1e-12, "attractor start: the table from hl_a_ini (not continued back)");
        check(ta.header.at("attractor_start") == 1.0, "attractor start: the alphas continue as a before the table");
        check_rel(species(br).table().a().front(), 1e-6, 1e-12, "start from rest: the table from hl_a_ini");
        double e = 0.0;
        for (double x = -12.0; x <= 0.0; x += 0.05)
            e = std::max(e, std::fabs(ba.Hp_of_x(x) / br.Hp_of_x(x) - 1.0));
        // (without the shift phi_ini - dphi/dlna: 4e-4)
        check_close(e, 0.0, 2e-5, "attractor start = start from rest (H, a >= 6e-6)");
        check_close(equations_agree(ta), 0.0, 3e-6, "the equations agree (attractor start)");
        RunSettings s;
        s.cosmo = scan(1.0);
        s.cosmo.model_params["hd_stability_check"] = 1.0;
        s.pert.n_k = 40;
        s.write_background = s.write_recombination = s.write_matter_power = false;
        s.perturbation_k_output = {};
        s.transfer_ells = {};
        EinsteinBoltzmannSolver r(s);
        r.solve();
        const double c = r.power_spectrum().get_Cell_TT(220);
        check(std::isfinite(c) and c > 0.0, "C_ell^TT, F(phi) R from rest (stable, c_s^2 = 1)");
    }

    // --- delta phi perturbations (hl_dphi_perturbations = 1, G3 = 0) ---------------------------------------------------
    // The same theories with the perturbations written for delta phi (PerturbedFieldEquation_ScalarTensor.h): equal to
    // the alpha parameterization where the field does not turn round, and regular where it does (phi' = 0)
    {
        std::cout << "delta phi perturbations (F(phi) R/2 + K)\n";
        auto settings = [&](const CosmologyParameters & c, double dphi) {
            RunSettings s;
            s.cosmo = c;
            s.cosmo.model_params["hd_stability_check"] = 0.0;
            s.cosmo.model_params["hl_dphi_perturbations"] = dphi;
            s.pert.n_k = 60;
            s.write_background = s.write_recombination = s.write_matter_power = false;
            s.perturbation_k_output = {};
            s.transfer_ells = {};
            return s;
        };
        // largest relative difference of D_ell^TT, D_ell^EE (2 <= ell <= 2000) and of Phi, Psi (a = 0.01 ... 1,
        // k = 1e-4 ... 0.3/Mpc, relative to max |Phi|)
        auto compare_runs = [&](const EinsteinBoltzmannSolver & A, const EinsteinBoltzmannSolver & B, const std::string & what,
                                double tol_cl, double tol_phi) {
            double eT = 0.0, eE = 0.0;
            int lT = 0;
            for (int ell = 2; ell <= 2000; ell += 7) {
                const double dT = std::fabs(A.power_spectrum().get_Dell_TT(ell) / B.power_spectrum().get_Dell_TT(ell) - 1.0);
                if (dT > eT) {
                    eT = dT;
                    lT = ell;
                }
                eE = std::max(eE, std::fabs(A.power_spectrum().get_Dell_EE(ell) / B.power_spectrum().get_Dell_EE(ell) - 1.0));
            }
            std::cout << "  " << what << ": largest TT difference at ell = " << lT << "\n";
            double eP = 0.0;
            for (double kk : {3e-4, 1e-3, 1e-2, 0.05, 0.2}) {
                const double k = kk / Mpc;
                double m = 0.0;
                for (double x = -4.6; x <= 0.0; x += 0.1)
                    m = std::max(m, std::fabs(B.perturbations().get_Phi(x, k)));
                for (double x = -4.6; x <= 0.0; x += 0.1) {
                    eP = std::max(eP, std::fabs(A.perturbations().get_Phi(x, k) - B.perturbations().get_Phi(x, k)) / m);
                    eP = std::max(eP, std::fabs(A.perturbations().get_Psi(x, k) - B.perturbations().get_Psi(x, k)) / m);
                }
            }
            check_close(eT, 0.0, tol_cl, what + ": D_ell^TT");
            check_close(eE, 0.0, tol_cl, what + ": D_ell^EE");
            check_close(eP, 0.0, tol_phi, what + ": Phi, Psi");
        };
        CosmologyParameters scan;
        scan.h = 0.6732183621450063;
        scan.OmegaB = 0.049065479108578648;
        scan.OmegaCDM = 0.26428207240882512;
        scan.Neff = 3.044;
        scan.m_nu = 0.06;
        scan.deg_ncdm = 1;
        {
            const auto c = lagrangian(scan, "X - p3*(p0*phi + p1 + pow(phi, 2))", "0", "((p2 + exp(phi))/(p2 + 1))/2", "p3",
                                      {{"hl_p0", -0.70802641726278759}, {"hl_p1", -0.062584401514763105},
                                       {"hl_p2", 21.029029505102223}, {"hl_p3", 1.0}, {"hl_a_ini", 1e-6},
                                       {"hl_attractor_ini", 1.0}});
            EinsteinBoltzmannSolver al(settings(c, 0.0)), dp(settings(c, 1.0));
            al.solve();
            dp.solve();
            compare_runs(dp, al, "family D benchmark D_18_17, delta phi = alpha", 2e-5, 2e-5);
        }
        {
            auto c = lagrangian(base(), "p0*X/phi - p1", "0", "phi/2", "p1",
                                {{"hl_p0", 50.0}, {"hl_p1", 2.1}, {"hl_a_ini", 1e-9}, {"hl_phi_ini", 1.0}});
            EinsteinBoltzmannSolver al(settings(c, 0.0)), dp(settings(c, 1.0));
            al.solve();
            dp.solve();
            // (largest at ell = 2, 2.5e-5: this field starts at rest, where the alpha variable v = -delta phi/phi' is singular)
            compare_runs(dp, al, "Brans-Dicke (omega = 50), delta phi = alpha", 5e-5, 2e-5);
        }
        {
            CosmologyParameters q;
            q.model = "quintessence";
            q.model_params = {{"quint_lambda", 1.0}};
            RunSettings sq = settings(q, 0.0);
            sq.cosmo.model_params = {{"quint_lambda", 1.0}};
            EinsteinBoltzmannSolver qs(sq);
            qs.solve();
            const auto c = lagrangian(CosmologyParameters(), "X - p0*exp(-phi)", "0", "1/2", "p0",
                                      {{"hl_p0", 2.0}, {"hl_a_ini", 1e-9}});
            EinsteinBoltzmannSolver dp(settings(c, 1.0));
            dp.solve();
            compare_runs(dp, qs, "quintessence (F = 1), delta phi = the quintessence model", 1e-4, 1e-4);
        }
        {
            // The scan's D_V02_F06 (F = 1 + Q0 phi, V ~ exp(phi)): phi' changes sign at ln a = -1.09, where the alpha
            // perturbations fail
            CosmologyParameters c0 = scan;
            const double h = 0.6744400121;
            c0.h = h;
            c0.OmegaB = 0.02222134392 / (h * h);
            c0.OmegaCDM = 0.1200136624 / (h * h);
            const auto c = lagrangian(c0, "X - p1*(exp(phi))", "0", "(p0*phi + 1)/2", "p1",
                                      {{"hl_p0", 0.05683778106}, {"hl_p1", 1.6281460925874471}, {"hl_a_ini", 1e-6},
                                       {"hl_attractor_ini", 1.0}});
            BackgroundCosmology b(c);
            b.solve();
            const auto & t = species(b).table();
            int turns = 0;
            for (size_t i = 1; i < t.a().size() and t.a()[i] <= 1.0; i++)
                turns += (t.col[9][i] > 0.0) != (t.col[9][i - 1] > 0.0);
            check(turns == 1, "D_V02_F06: the field turns round once before today");
            bool alpha_failed = false;
            try {
                EinsteinBoltzmannSolver al(settings(c, 0.0));
                al.solve();
                const double v = al.power_spectrum().get_Dell_TT(220);
                alpha_failed = not std::isfinite(v);
            } catch (const std::exception & e) {
                alpha_failed = true;
            }
            std::cout << "  alpha parameterization " << (alpha_failed ? "fails" : "runs") << " for D_V02_F06\n";
            EinsteinBoltzmannSolver dp(settings(c, 1.0));
            dp.solve();
            double ok = 1.0;
            for (int ell = 2; ell <= 2500; ell += 3) {
                const double d = dp.power_spectrum().get_Dell_TT(ell), e = dp.power_spectrum().get_Dell_EE(ell);
                if (not(std::isfinite(d) and d > 0.0 and std::isfinite(e) and e > 0.0))
                    ok = 0.0;
            }
            check(ok == 1.0, "D_V02_F06: delta phi perturbations run through the turning point (finite C_ell)");
            const double d220 = dp.power_spectrum().get_Dell_TT(220);
            check(d220 > 5000.0 and d220 < 6500.0, "D_V02_F06: D_220^TT near the acoustic peak's height");
        }
    }

    // --- kinetic gravity braiding that breaks down just after today (the scan's family C, benchmark P3) --------------
    {
        std::cout << "K(phi, X) + G3 with the density initial condition, breaking down at a ~ 1.008\n";
        CosmologyParameters c;
        c.h = 0.6747762016301958;
        c.OmegaB = 0.048863747623315447;
        c.OmegaCDM = 0.26258831913604935;
        c.Neff = 3.044;
        c.m_nu = 0.06;
        c.deg_ncdm = 1;
        auto p = lagrangian(c, "pow(10, p2)*pow(X, 2)*pow(phi, p4) - pow(X, 1.0/4.0)*exp(p3/sqrt(phi))*sinh(p1) - p5",
                            "X*p0", "1/2", "p5",
                            {{"hl_p0", -1.0}, {"hl_p1", 4.7885079879088126}, {"hl_p2", 0.73525946063193615},
                             {"hl_p3", -0.3102300066690995}, {"hl_p4", 0.6049702234351001}, {"hl_p5", 2.1},
                             {"hl_a_ini", 1e-4}, {"hl_phi_ini", 2.409875938459741},
                             {"hl_rho_frac_ini", 0.99319568037906092}, {"hl_phidot_sign", -1.0},
                             {"hl_stability_a_min", 1.2840254166877414e-4}});
        BackgroundCosmology b(p);
        b.solve();
        const auto & t = species(b).table();
        check_close(b.E2_of_x(0.0), 1.0, 1e-9, "E(0) = 1 (Lambda shot)");
        check(t.a().back() > 1.0 and t.a().back() < 1.01, "the solution ends shortly after today (a = " +
                                                               std::to_string(t.a().back()) + ")");
        // the scan's solver (kgbnu): phidot(a = 1e-4) = -0.005408770 (H0 = 1); its radiation + neutrino table gives H
        // at a = 1e-4 to ~1e-5, which enters through the braiding term 6 H phidot X G3_X
        {
            // at a_ini (the table starts at hl_a_back = 1e-9 by default, so the start is checked without it)
            auto p0 = p;
            p0.model_params["hl_a_back"] = 0.0;
            BackgroundCosmology b0(p0);
            b0.solve();
            const auto & t0 = species(b0).table();
            check_rel(t0.col[9][0] * t0.E()[0], -0.005408770426871293, 1e-5, "initial phidot (density condition)");
        }
        check_close(equations_agree(t), 0.0, 1e-5, "the equations agree");
        RunSettings s;
        s.cosmo = p;
        s.cosmo.model_params["hd_stability_check"] = 1.0;
        s.pert.n_k = 40;
        s.write_background = s.write_recombination = s.write_matter_power = false;
        s.perturbation_k_output = {};
        s.transfer_ells = {};
        EinsteinBoltzmannSolver r(s);
        r.solve();
        const double cl = r.power_spectrum().get_Cell_TT(220);
        check(std::isfinite(cl) and cl > 0.0, "C_ell^TT (stability checked from a = 1.28e-4, as the scan)");
    }
    // --- hl_a_back: the same initial conditions at a = 1e-4, the solution started at a = 1e-6 (integrated back) --------
    {
        std::cout << "hl_a_back: initial conditions at 1e-4, solution from 1e-6\n";
        CosmologyParameters c;
        c.h = 0.6747762016301958;
        c.OmegaB = 0.048863747623315447;
        c.OmegaCDM = 0.26258831913604935;
        c.Neff = 3.044;
        c.m_nu = 0.06;
        c.deg_ncdm = 1;
        std::map<std::string, double> q = {
            {"hl_p0", -1.0}, {"hl_p1", 4.7885079879088126}, {"hl_p2", 0.73525946063193615},
            {"hl_p3", -0.3102300066690995}, {"hl_p4", 0.6049702234351001}, {"hl_p5", 2.1},
            {"hl_a_ini", 1e-4}, {"hl_phi_ini", 2.409875938459741},
            {"hl_rho_frac_ini", 0.99319568037906092}, {"hl_phidot_sign", -1.0}, {"hd_stability_check", 0.0}};
        const std::string K = "pow(10, p2)*pow(X, 2)*pow(phi, p4) - pow(X, 1.0/4.0)*exp(p3/sqrt(phi))*sinh(p1) - p5";
        auto q0 = q;
        q0["hl_a_back"] = 0.0; // no backward start
        BackgroundCosmology b0(lagrangian(c, K, "X*p0", "1/2", "p5", q0));
        b0.solve();
        check_rel(species(b0).table().a().front(), 1e-4, 1e-12, "hl_a_back = 0: the table starts at hl_a_ini");
        auto qb = q;
        qb["hl_a_back"] = 1e-6;
        BackgroundCosmology b1(lagrangian(c, K, "X*p0", "1/2", "p5", qb));
        b1.solve();
        const auto & t1 = species(b1).table();
        check_rel(t1.a().front(), 1e-6, 1e-12, "the table starts at hl_a_back");
        double dmax = 0.0;
        for (double x = std::log(1e-4); x <= 0.0; x += 0.25)
            dmax = std::max(dmax, std::abs(std::sqrt(b1.E2_of_x(x) / b0.E2_of_x(x)) - 1.0));
        check_close(dmax, 0.0, 1e-7, "H(a >= 1e-4) as without the backward start (the same state at a_ini)");
        check_close(equations_agree(t1), 0.0, 1e-5, "the equations agree from 1e-6");
        auto qx = q;
        qx["hl_a_back"] = 2e-4;
        BackgroundCosmology bx(lagrangian(c, K, "X*p0", "1/2", "p5", qx));
        bx.solve();
        check_rel(species(bx).table().a().front(), 1e-4, 1e-12, "hl_a_back >= hl_a_ini: the table starts at hl_a_ini");
        BackgroundCosmology bd(lagrangian(c, K, "X*p0", "1/2", "p5", q));
        bd.solve();
        check_rel(species(bd).table().a().front(), 1e-9, 1e-12, "default: the table starts at hl_a_back = 1e-9");
        // the perturbations need the alphas from pert_x_start = -18: with the table from 1e-4 that is an error naming
        // hl_a_back (they were extrapolated, which gave a wrong CMB for some theories)
        {
            RunSettings s;
            s.cosmo = lagrangian(c, K, "X*p0", "1/2", "p5", q0);
            s.cosmo.model_params["hd_stability_check"] = 0.0;
            s.pert.n_k = 20;
            s.write_background = s.write_recombination = s.write_matter_power = false;
            s.perturbation_k_output = {};
            s.transfer_ells = {};
            std::string what;
            try {
                EinsteinBoltzmannSolver r(s);
                r.solve();
            } catch (const std::exception & e) {
                what = e.what();
            }
            check(what.find("before the table's first point") != std::string::npos and
                      what.find("hl_a_back") != std::string::npos,
                  "alphas before the table: an error naming hl_a_back (" + what.substr(0, 120) + ")");
        }
        // with the stability check from 1e-6 e^0.25 this benchmark is rejected: before a = 1e-4 the K ~ X^(1/4) term
        // dominates the braiding and c_s^2 < 0 (the in-fit condition of the scan's family C)
        auto qs = qb;
        qs["hd_stability_check"] = 1.0;
        qs["hl_stability_a_min"] = 1.2840254166877414e-6;
        bool unstable = false;
        try {
            BackgroundCosmology bs(lagrangian(c, K, "X*p0", "1/2", "p5", qs));
            bs.solve();
            RunSettings s;
            s.cosmo = lagrangian(c, K, "X*p0", "1/2", "p5", qs);
            s.pert.n_k = 20;
            s.write_background = s.write_recombination = s.write_matter_power = false;
            s.perturbation_k_output = {};
            s.transfer_ells = {};
            EinsteinBoltzmannSolver r(s);
            r.solve();
        } catch (const std::exception & e) {
            unstable = std::string(e.what()).find("gradient instability") != std::string::npos;
        }
        check(unstable, "stability checked from 1.28e-6: rejected (gradient instability before 1e-4)");
    }
    return FML::TESTS::summary("EBS horndeski_lagrangian");
}
