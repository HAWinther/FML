// =====================================================================================================================
// Tests of coupled_quintessence_general (FML/Cosmology/Background/BackgroundModel_CoupledQuintessenceGeneral.h: a general
// potential u(phi) and CDM mass function A(phi) given as expressions; the perturbations of
// SpeciesPerturbation_CoupledQuintessenceGeneral.h, with the beta_phi terms). Run from the folder above:
//   ./tests/test_coupled_general
//   * The exponential potential and coupling, normalized today and started at a = e^-25, are coupled_quintessence
//     (background and perturbations; the separate class of the exponential case)
//   * A non-exponential potential and a field-dependent coupling (beta_phi != 0), normalized early (Omega_cdm before
//     the coupling acts, V0 for E(0) = 1, the field at rest at a = 1e-6): E(0) = 1, rho_c a^3 = Omega_cdm A(phi)/A(0),
//     rho' and rho'' of both species against finite differences, the exchange cancels, the field against an
//     independent cosmic-time integration, and the Einstein constraints (Poisson and momentum, not evolved), which
//     hold if the exchange cancels; and far outside the horizon the adiabatic mode is a time shift of the background
//     for every species, which needs the beta_phi terms
//   * With massive neutrinos (the scan's sum m_nu = 0.06 eV): E(0) = 1 and the constraints
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundCosmology.h>
#include <FML/Cosmology/Common.h>
#include <FML/Cosmology/Perturbations/PerturbationModel_CoupledQuintessenceGeneral.h>
#include <FML/Cosmology/Perturbations/Perturbations.h>
#include <FML/Cosmology/Recombination/RecombinationHistory.h>
#include <FML/tests/TestHelpers.h>

#include <cmath>
#include <iostream>
#include <string>

using namespace FML::COSMOLOGY;
using CoupledField = FML::COSMOLOGY::BACKGROUND::GeneralCoupledFieldSpecies;
using namespace Constants;
using FML::TESTS::check;
using FML::TESTS::check_close;
using FML::TESTS::check_rel;

namespace {
    struct Run {
        BackgroundCosmology cosmo;
        RecombinationHistory rec;
        Perturbations pert;
        Run(const CosmologyParameters & p, const PerturbationOptions & o)
            : cosmo(p), rec((cosmo.solve(), cosmo)), pert(cosmo, rec, o) {
            rec.solve();
            pert.solve();
        }
    };

    CosmologyParameters general(const std::string & V,
                                const std::string & A,
                                std::map<std::string, double> pars,
                                double a_ini,
                                bool today) {
        CosmologyParameters p;
        p.model = "coupled_quintessence_general";
        for (int i = 0; i < 10; i++)
            p.model_params["cqg_p" + std::to_string(i)] = 0.0;
        for (const auto & [k, v] : pars)
            p.model_params[k] = v;
        p.model_params["cqg_a_ini"] = a_ini;
        p.model_params["cqg_phi_ini"] = 0.0;
        p.model_params["cqg_today"] = today ? 1.0 : 0.0;
        p.model_functions["cq_V"] = V;
        p.model_functions["cq_A"] = A;
        return p;
    }

    const CoupledField & field_of(const BackgroundCosmology & b) {
        for (const auto & s : b.background().species())
            if (auto f = dynamic_cast<const CoupledField *>(s.get()))
                return *f;
        throw std::runtime_error("no coupled field");
    }

    // The Einstein constraints (as test_quintessence): largest relative violation of the Poisson and momentum
    // constraints with all species, the coupled field included
    void constraints(const Run & r, double kmax, double & eP, double & eM) {
        const auto & cs = r.cosmo;
        const auto & pt = r.pert;
        const auto & cf = field_of(cs);
        eP = eM = 0.0;
        for (double k : pt.get_k_array()) {
            if (k * Mpc > kmax)
                continue;
            for (double x : {-1.0, -0.5, 0.0}) {
                const double H0a2 = std::pow(cs.get_H0() * std::exp(x), 2), Hp = cs.Hp_of_x(x), ckH = c * k / Hp;
                double drho = 0.0, flux = 0.0;
                drho += H0a2 * cs.rhoCDM(x) * pt.get_delta_cdm(x, k) + H0a2 * cs.rhoB(x) * pt.get_delta_b(x, k) +
                        H0a2 * 4.0 * cs.rhoGamma(x) * pt.get_Theta(0, x, k) +
                        H0a2 * 4.0 * cs.rhoNu(x) * pt.get_Nu(0, x, k);
                flux += H0a2 * (-cs.rhoCDM(x) * pt.get_v_cdm(x, k) - cs.rhoB(x) * pt.get_v_b(x, k) +
                                4.0 * cs.rhoGamma(x) * pt.get_Theta(1, x, k) + 4.0 * cs.rhoNu(x) * pt.get_Nu(1, x, k));
                if (cs.rhoNcdm(x) > 0.0) { // massive neutrinos (one species)
                    drho += H0a2 * cs.rhoNcdm(x) * pt.get("delta_ncdm", x, k);
                    flux += -H0a2 * (cs.rhoNcdm(x) + cs.pNcdm(x)) * pt.get("v_ncdm", x, k);
                }
                drho += H0a2 * cf.rho(x) * pt.get("delta_de", x, k);
                flux += ckH * Hp * Hp * cf.sector().dphidx(x) * pt.get("delta_phi", x, k) / 3.0;
                const double D = drho + 3.0 * flux / ckH;
                eP = std::max(eP, std::fabs(c * c * k * k * pt.get_Phi(x, k) / (1.5 * D) - 1.0));
                const double lhs = pt.get_dPhidx(x, k) - pt.get_Psi(x, k), rhs = -1.5 * flux / (ckH * Hp * Hp);
                eM = std::max(eM, std::fabs(lhs / rhs - 1.0));
            }
        }
    }
} // namespace

int main() {
    PerturbationOptions o;
    o.n_k = 6;
    o.k_min = 0.0005 / Mpc;
    o.k_max = 0.2 / Mpc;

    std::cout << "Exponential V and A, normalized today: coupled_quintessence\n";
    {
        CosmologyParameters pe;
        pe.model = "coupled_quintessence";
        pe.model_params = {{"cq_lambda", 0.5}, {"cq_beta", 0.1}};
        const auto pg = general("exp(-p0*phi)", "exp(-p1*phi)", {{"cqg_p0", 0.5}, {"cqg_p1", 0.1}}, std::exp(-25.0), true);
        Run e(pe, o), g(pg, o);
        double eb = 0.0, ep = 0.0;
        for (double x = -15.0; x <= 1.0; x += 0.25)
            eb = std::max(eb, std::fabs(g.cosmo.Hp_of_x(x) / e.cosmo.Hp_of_x(x) - 1.0));
        for (double k : e.pert.get_k_array())
            for (double x : {-7.0, -2.0, 0.0}) {
                ep = std::max(ep, std::fabs(g.pert.get_Phi(x, k) / e.pert.get_Phi(x, k) - 1.0));
                ep = std::max(ep, std::fabs(g.pert.get_delta_cdm(x, k) / e.pert.get_delta_cdm(x, k) - 1.0));
            }
        check_close(eb, 0.0, 1e-10, "Hp(x) = coupled_quintessence");
        check_close(ep, 0.0, 1e-8, "Phi, delta_cdm = coupled_quintessence");
    }

    // V ~ phi^2 + phi + p2 and a field-dependent coupling A = exp(p0 phi + p1 phi^2) (beta = -p0 - 2 p1 phi)
    const std::string V = "pow(phi, 2) + phi + p2", A = "exp(p0*phi + p1*pow(phi, 2))";
    const std::map<std::string, double> P = {{"cqg_p0", 0.08}, {"cqg_p1", -0.6}, {"cqg_p2", 1.0}};
    for (bool nu : {false, true}) {
        std::cout << "V ~ phi^2 + phi + 1, A = exp(0.08 phi - 0.6 phi^2), early normalization"
                  << (nu ? ", massive neutrinos (sum m_nu = 0.06 eV)" : "") << "\n";
        auto pg = general(V, A, P, 1e-6, false);
        if (nu) {
            pg.m_nu = 0.06;
            pg.deg_ncdm = 1;
        }
        BackgroundCosmology b(pg);
        b.solve();
        const auto & cf = field_of(b);
        const auto & d = cf.sector();
        const double Oc = pg.OmegaCDM;
        check_close(b.E2_of_x(0.0), 1.0, 1e-9, "E(0) = 1 (V0 shot)");
        check(std::fabs(d.phi(0.0)) > 0.05, "the field moves (phi(0) = " + std::to_string(d.phi(0.0)) + ")");
        check(std::fabs(d.dbeta_of(d.phi(0.0))) > 0.5, "the coupling depends on phi (beta_phi != 0)");
        if (nu) {
            Run r(pg, o);
            double eP, eM;
            constraints(r, 0.05, eP, eM);
            check_close(eP, 0.0, 1e-6, "Poisson constraint (massive neutrinos)");
            check_close(eM, 0.0, 2e-6, "momentum constraint (massive neutrinos)");
            continue;
        }
        double ea = 0.0;
        for (double x : {-10.0, -5.0, -2.0, 0.0}) {
            const double f = d.phi(x), Af = std::exp(0.08 * f - 0.6 * f * f);
            ea = std::max(ea, std::fabs(b.rhoCDM(x) * std::exp(3.0 * x) / (Oc * Af) - 1.0));
        }
        check_close(ea, 0.0, 1e-12, "rho_c a^3 = Omega_cdm A(phi)/A(0)");
        double e1 = 0.0, e2 = 0.0, eex = 0.0;
        for (double x : {-8.0, -3.0, -1.0, 0.0, 0.5}) {
            const double h = 1e-4;
            for (const BACKGROUND::Species * sp :
                 {static_cast<const BACKGROUND::Species *>(&cf), b.background().species()[1].get()}) {
                e1 = std::max(e1, std::fabs((sp->rho(x + h) - sp->rho(x - h)) / (2 * h) - sp->drhodx(x)) / sp->rho(x));
                e2 = std::max(e2,
                              std::fabs((sp->drhodx(x + h) - sp->drhodx(x - h)) / (2 * h) - sp->d2rhodx2(x)) /
                                  sp->rho(x));
            }
            eex = std::max(eex,
                           std::fabs(b.drhoCDMdx(x) + cf.drhodx(x) + 3.0 * b.rhoCDM(x) + 3.0 * (cf.rho(x) + cf.p(x))) /
                               b.rhoCDM(x));
        }
        check_close(std::max(e1, e2), 0.0, 1e-6, "rho', rho'' vs finite differences (CDM and field)");
        check_close(eex, 0.0, 1e-10, "the exchange cancels: rho_c' + rho_phi' = -3 (rho_c + rho_phi + p_phi)");

        // Independent integration in cosmic time (units 1/H0) from a = e^-10 with the code's field:
        //   H^2 = rho_o + rho_c + phi'^2/6 + V0 u,  phi'' = -3 H phi' - 3 V0 u_phi - 3 (A_phi/A) rho_c
        auto rho_o = [&](double a) {
            const double x = std::log(a);
            return b.rho_species(x) - b.rhoCDM(x) - cf.rho(x);
        };
        const double V0 = d.V0;
        auto rc = [&](double a, double f) { return Oc * std::pow(a, -3.0) * std::exp(0.08 * f - 0.6 * f * f); };
        auto H = [&](double a, double f, double df) {
            return std::sqrt(rho_o(a) + rc(a, f) + df * df / 6.0 + V0 * (f * f + f + 1.0));
        };
        double a = std::exp(-10.0), f = d.phi(-10.0), df = d.dphidx(-10.0) * std::sqrt(d.E2(-10.0));
        auto der = [&](double a, double f, double df, double & da, double & dff, double & ddf) {
            const double Hh = H(a, f, df);
            da = a * Hh;
            dff = df;
            ddf = -3.0 * Hh * df - 3.0 * V0 * (2.0 * f + 1.0) - 3.0 * (0.08 - 1.2 * f) * rc(a, f);
        };
        while (a < 1.0) {
            const double hh = std::min(1e-3 / H(a, f, df), 0.999 * (1.0 - a) / (a * H(a, f, df)) + 1e-12);
            double a1, f1, g1, a2, f2, g2, a3, f3, g3, a4, f4, g4;
            der(a, f, df, a1, f1, g1);
            der(a + 0.5 * hh * a1, f + 0.5 * hh * f1, df + 0.5 * hh * g1, a2, f2, g2);
            der(a + 0.5 * hh * a2, f + 0.5 * hh * f2, df + 0.5 * hh * g2, a3, f3, g3);
            der(a + hh * a3, f + hh * f3, df + hh * g3, a4, f4, g4);
            a += hh / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4);
            f += hh / 6.0 * (f1 + 2 * f2 + 2 * f3 + f4);
            df += hh / 6.0 * (g1 + 2 * g2 + 2 * g3 + g4);
            if (std::fabs(a - 1.0) < 1e-10)
                break;
        }
        const double x1 = std::log(a);
        check_close(f, d.phi(x1), 2e-6, "phi(today) = independent cosmic-time integration");
        check_close(H(a, f, df), std::sqrt(b.E2_of_x(x1)), 2e-6, "E(today) = independent integration");

        Run r(pg, o);
        double eP, eM;
        constraints(r, 0.05, eP, eM);
        check_close(eP, 0.0, 1e-6, "Poisson constraint with coupled CDM and field (beta_phi != 0)");
        check_close(eM, 0.0, 2e-6, "momentum constraint with coupled CDM and field (beta_phi != 0)");

        // Far outside the horizon the adiabatic mode is a common time shift of the background: delta rho_i / rho_i'
        // is the same for every species, delta_c/(rho_c'/rho_c) = delta_b/(-3) = dphi/phi_x. This holds only if the
        // perturbation equations are the linearization of the background ones, beta_phi terms included (the
        // constraints above do not see them: they move energy between the CDM and the field and cancel in the total)
        PerturbationOptions os;
        os.n_k = 2;
        os.k_min = 1e-6 / Mpc;
        os.k_max = 2e-6 / Mpc;
        auto time_shift = [&](double a_ini) {
            auto ps = general(V, A, P, a_ini, false);
            Run rs(ps, os);
            const auto & ds = field_of(rs.cosmo).sector();
            const double k = rs.pert.get_k_array()[0];
            double e = 0.0;
            for (double x : {-2.0, -1.0, 0.0}) {
                const double eps_c = rs.pert.get_delta_cdm(x, k) / (rs.cosmo.drhoCDMdx(x) / rs.cosmo.rhoCDM(x));
                const double eps_b = rs.pert.get_delta_b(x, k) / (-3.0);
                const double eps_phi = rs.pert.get("delta_phi", x, k) / ds.dphidx(x);
                e = std::max({e, std::fabs(eps_c / eps_b - 1.0), std::fabs(eps_phi / eps_b - 1.0)});
            }
            return e;
        };
        // the field evolving from a = e^-25 (before the perturbations start)
        const double eshift = time_shift(std::exp(-25.0));
        check_close(eshift, 0.0, 1e-3, "super-horizon: delta_c/(rho_c'/rho_c) = delta_b/(-3) = dphi/phi_x (a time shift)");
        // at rest at a = 1e-6 (the scan): evolved from e^-25 on the solution that joins the one from rest (cqg_held =
        // 0, the default), adiabatic; held at rest until 1e-6 (cqg_held = 1) the relation holds only to ~2%
        const double eshift6 = time_shift(1e-6);
        std::cout << "  time shift relation: start at a = e^-25 " << eshift << ", at rest at a = 1e-6 " << eshift6 << "\n";
        check_close(eshift6, 0.0, 1e-3, "super-horizon time shift, the field at rest at a = 1e-6 (cqg_held = 0)");
    }
    return FML::TESTS::summary("EBS coupled_quintessence_general");
}
