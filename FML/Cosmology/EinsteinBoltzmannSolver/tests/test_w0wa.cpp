// =============================================================================
// Tests of the dark-energy perturbations of model w0wa (FML/Cosmology/Perturbations/PerturbationModel_w0wa.h,
// PerturbedFieldEquation_PPFDarkEnergy.h, SpeciesPerturbation_FluidDarkEnergy.h). Run with `make test`.
//
//   * w0 = -1, wa = 0 is LCDM, whatever w0wa_perturbations
//   * P(k)/P_LCDM(k) today on very large scales against CAMB 2 (PPF and fluid), also for w(a) crossing -1 and cs2 = 0.1
//   * The fluid: constant w is dark_scattering with ds_xi = 0; it refuses w(a) that reaches -1
//   * The Einstein constraints (Poisson, momentum) with the density and momentum of the dark energy (delta_de, q_de or
//     v_de), with curvature and massive neutrinos
//   * The N-body gauge source of InternalTransferProvider.h: integrating the linear growth with it gives the solver's
//     N-body gauge delta_cb. The error (1e-4 - 4e-4; LCDM 1e-6) is that of the smoothing width of the x-derivatives in
//     the source: with a width of 0.025 instead of 0.1 it is 1e-5 - 5e-5
//   * Small scales: PPF, fluid and smooth dark energy agree
//   * Bad parameters are errors
// =============================================================================

#include <FML/Cosmology/Background/BackgroundCosmology.h>
#include <FML/Cosmology/Common.h>
#include <FML/Cosmology/Perturbations/Perturbations.h>
#include <FML/Cosmology/Recombination/RecombinationHistory.h>
#include <FML/InitialConditions/InternalTransferProvider.h>
#include <FML/tests/TestHelpers.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

using namespace FML::COSMOLOGY;
using namespace Constants;
using FML::TESTS::check;
using FML::TESTS::check_close;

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
        /// The density contrast of CDM + baryons in the frame of the CDM (the synchronous gauge, as P(k) of CAMB)
        double delta_m(double k) const {
            const double fb = cosmo.rhoB(0.0) / (cosmo.rhoB(0.0) + cosmo.rhoCDM(0.0));
            return (1.0 - fb) * pert.get_delta_cdm(0.0, k) + fb * pert.get_delta_b(0.0, k) -
                   3.0 * cosmo.Hp_of_x(0.0) / (c * k) * pert.get_v_cdm(0.0, k);
        }
    };
    CosmologyParameters model(const std::string & name, const std::map<std::string, double> & values) {
        CosmologyParameters p;
        p.model = name;
        p.model_params = {values.begin(), values.end()};
        return p;
    }
    CosmologyParameters w0wa(double w0, double wa, double perturbations, double cs2 = 1.0) {
        return model("w0wa", {{"w0", w0}, {"wa", wa}, {"w0wa_perturbations", perturbations}, {"w0wa_cs2", cs2}});
    }
    bool throws(const CosmologyParameters & p, const PerturbationOptions & o) {
        try {
            Run r(p, o);
        } catch (const std::exception &) {
            return true;
        }
        return false;
    }
    /// The largest relative errors of the Poisson and the momentum constraint at x = -2, -1, 0
    void constraints(const Run & r, double & eP, double & eM) {
        const auto & cs = r.cosmo;
        const auto & pt = r.pert;
        eP = eM = 0.0;
        for (double k : pt.get_k_array())
            for (double x : {-2.0, -1.0, 0.0}) {
                const double H0a2 = std::pow(cs.get_H0() * std::exp(x), 2), Hp = cs.Hp_of_x(x), ckH = c * k / Hp;
                const double rd = cs.rhoDE(x), one_plus_w = 1.0 + cs.get_params().model_param("w0") +
                                                             cs.get_params().model_param("wa") * (1.0 - std::exp(x));
                double drho = cs.rhoCDM(x) * pt.get_delta_cdm(x, k) + cs.rhoB(x) * pt.get_delta_b(x, k) +
                              4.0 * cs.rhoGamma(x) * pt.get_Theta(0, x, k) + 4.0 * cs.rhoNu(x) * pt.get_Nu(0, x, k) +
                              rd * pt.get("delta_de", x, k);
                double flux = -cs.rhoCDM(x) * pt.get_v_cdm(x, k) - cs.rhoB(x) * pt.get_v_b(x, k) +
                              4.0 * cs.rhoGamma(x) * pt.get_Theta(1, x, k) + 4.0 * cs.rhoNu(x) * pt.get_Nu(1, x, k) +
                              rd * (pt.has("q_de") ? pt.get("q_de", x, k) : -one_plus_w * pt.get("v_de", x, k));
                if (pt.has_massive_nu()) {
                    drho += cs.rhoNcdm(x) * pt.get_delta_ncdm(x, k);
                    flux -= (cs.rhoNcdm(x) + cs.pNcdm(x)) * pt.get("v_ncdm", x, k);
                }
                drho *= H0a2;
                flux *= H0a2;
                const double curvature = 1.0 + 3.0 * cs.OmegaK_of_x(x) / (ckH * ckH);
                eP = std::max(eP,
                              std::fabs(c * c * k * k * curvature * pt.get_Phi(x, k) /
                                            (1.5 * (drho + 3.0 * flux / ckH)) - 1.0));
                eM = std::max(
                    eM, std::fabs((pt.get_dPhidx(x, k) - pt.get_Psi(x, k)) / (-1.5 * flux / (ckH * Hp * Hp)) - 1.0));
            }
    }

    /// The linear growth of delta_cb in the N-body gauge from x = -3 to 0 with the source of the provider, relative to
    /// that of the solver: (delta'' + (1 + dlnHp/dx) delta' = 1.5 Omega_cb(a) (delta + delta_extra))
    double nbody_gauge_growth_error(const CosmologyParameters & p, double k_hmpc) {
        using namespace FML::INITIALCONDITIONS;
        RunSettings settings;
        settings.cosmo = p;
        settings.pert.n_k = 12;
        settings.pert.k_min = 1e-4 / Mpc;
        settings.pert.k_max = 1e-2 / Mpc;
        const InternalTransferProvider provider(settings, Gauge::NBody);
        BackgroundCosmology bg(p);
        auto delta = [&](double x) { return provider.density_transfer(Species::CDMBaryon, k_hmpc, std::exp(x)); };
        const double x0 = -3.0, e = 0.02;
        double y = delta(x0), yp = (8.0 * (delta(x0 + e) - delta(x0 - e)) - delta(x0 + 2 * e) + delta(x0 - 2 * e)) / (12 * e);
        auto acc = [&](double x, double d, double dp) {
            const double Hp = bg.Hp_of_x(x);
            const double Omega_cb = std::pow(bg.get_H0() * std::exp(x) / Hp, 2) * (bg.rhoCDM(x) + bg.rhoB(x));
            return -(1.0 + bg.dHpdx_of_x(x) / Hp) * dp +
                   1.5 * Omega_cb * (d + provider.nbody_gauge_source(k_hmpc, std::exp(x)));
        };
        const int n = 600;
        const double h = -x0 / n;
        for (int i = 0; i < n; i++) {
            const double x = x0 + i * h;
            const double a1 = acc(x, y, yp), v2 = yp + h / 2 * a1, a2 = acc(x + h / 2, y + h / 2 * yp, v2),
                         v3 = yp + h / 2 * a2, a3 = acc(x + h / 2, y + h / 2 * v2, v3), v4 = yp + h * a3,
                         a4 = acc(x + h, y + h * v3, v4);
            y += h / 6 * (yp + 2 * v2 + 2 * v3 + v4);
            yp += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4);
        }
        return y / delta(0.0) - 1.0;
    }
} // namespace

int main() {
    PerturbationOptions o;
    o.n_k = 3;
    o.k_min = 2e-4 / Mpc;
    o.k_max = 1e-2 / Mpc;
    const Run lcdm(CosmologyParameters(), o);
    const auto ks = lcdm.pert.get_k_array();
    auto ratios = [&](const Run & r) {
        std::vector<double> res;
        for (double k : ks)
            res.push_back(std::pow(r.delta_m(k) / lcdm.delta_m(k), 2));
        return res;
    };
    auto max_diff = [&](const std::vector<double> & a, const std::vector<double> & b) {
        double d = 0.0;
        for (size_t i = 0; i < a.size(); i++)
            d = std::max(d, std::fabs(a[i] / b[i] - 1.0));
        return d;
    };

    std::cout << "w0 = -1, wa = 0\n";
    for (double kind : {0.0, 1.0, 2.0})
        check_close(max_diff(ratios(Run(w0wa(-1.0, 0.0, kind), o)), {1.0, 1.0, 1.0}), 0.0, 1e-7,
                    "w0wa_perturbations = " + std::to_string(int(kind)) + ": LCDM");

    std::cout << "P(k) / P_LCDM(k) today at k = 2e-4, 1.4e-3, 1e-2 /Mpc against CAMB 2\n";
    struct Case {
        double w0, wa, kind, cs2;
        std::vector<double> camb;
    };
    // (cosmology: the default CosmologyParameters; CAMB with AccuracyBoost = 3, dark_energy_model = ppf or fluid)
    const std::vector<Case> cases{{-0.9, 0.1, 1.0, 1.0, {0.950477, 0.933145, 0.926173}},
                                  {-0.9, 0.1, 2.0, 1.0, {0.967568, 0.933474, 0.926198}},
                                  {-0.75, -0.9, 1.0, 1.0, {0.994792, 1.002532, 1.003825}},
                                  {-1.1, 0.0, 1.0, 1.0, {1.032364, 1.041829, 1.045687}},
                                  {-0.9, 0.1, 2.0, 0.1, {0.942434, 0.936506, 0.926424}}};
    for (const auto & q : cases) {
        const auto r = ratios(Run(w0wa(q.w0, q.wa, q.kind, q.cs2), o));
        std::cout << "  w0 = " << q.w0 << ", wa = " << q.wa << (q.kind == 1.0 ? ", PPF" : ", fluid") << ", cs2 = " << q.cs2
                  << ": " << r[0] << " " << r[1] << " " << r[2] << "\n";
        check_close(max_diff(r, q.camb), 0.0, 1e-4, "P/P_LCDM of CAMB");
    }

    std::cout << "The fluid\n";
    {
        const auto a = ratios(Run(w0wa(-0.9, 0.0, 2.0), o));
        const auto b = ratios(Run(model("dark_scattering", {{"ds_w", -0.9}, {"ds_xi", 0.0}}), o));
        check_close(max_diff(a, b), 0.0, 1e-6, "constant w: dark_scattering with ds_xi = 0");
        check(throws(w0wa(-0.75, -0.9, 2.0), o), "w(a) crossing -1 is an error");
        check(throws(w0wa(-1.0, 0.1, 2.0), o), "w = -1 today is an error");
    }

    std::cout << "Einstein constraints with the dark energy\n";
    for (double OmegaK : {0.0, 0.02, -0.02})
        for (double kind : {1.0, 2.0}) {
            // (PPF: w crosses -1)
            auto p = kind == 1.0 ? w0wa(-1.1, 0.3, kind) : w0wa(-0.8, 0.1, kind);
            p.OmegaK = OmegaK;
            p.m_nu = OmegaK == 0.0 ? 0.0 : 0.2;
            PerturbationOptions oc;
            oc.n_k = 6;
            oc.k_min = 1e-3 / Mpc;
            oc.k_max = 0.2 / Mpc;
            double eP, eM;
            constraints(Run(p, oc), eP, eM);
            const std::string name = std::string(kind == 1.0 ? "PPF" : "fluid") + ", Omega_K = " +
                                     FML::TESTS::num(OmegaK, 2) + (OmegaK == 0.0 ? "" : ", m_nu = 0.2 eV");
            check_close(eP, 0.0, 1e-5, name + ": Poisson");
            check_close(eM, 0.0, 1e-5, name + ": momentum");
        }

    {
        // Closed with wa < 0: the universe recollapses in the future (its conformal time was nan at all x)
        auto p = w0wa(-0.75, -0.9, 1.0);
        p.OmegaK = -0.02;
        PerturbationOptions oc;
        oc.n_k = 6;
        oc.k_min = 1e-3 / Mpc;
        oc.k_max = 0.2 / Mpc;
        double eP, eM;
        constraints(Run(p, oc), eP, eM);
        check_close(eP, 0.0, 1e-5, "PPF, Omega_K = -0.02, wa = -0.9 (recollapses): Poisson");
        check_close(eM, 0.0, 1e-5, "PPF, Omega_K = -0.02, wa = -0.9 (recollapses): momentum");
    }

    std::cout << "N-body gauge source: the linear growth of delta_cb, z = 19 to 0, k = 3e-4 h/Mpc\n";
    {
        const double lcdm_error = nbody_gauge_growth_error(CosmologyParameters(), 3e-4);
        const double none = nbody_gauge_growth_error(w0wa(-0.8, 0.0, 0.0), 3e-4);
        std::cout << "  LCDM " << lcdm_error << ", smooth w0 = -0.8 " << none << "\n";
        check_close(nbody_gauge_growth_error(w0wa(-0.8, 0.0, 1.0), 3e-4), 0.0, 6e-4, "PPF, w0 = -0.8");
        check_close(nbody_gauge_growth_error(w0wa(-0.8, 0.0, 2.0), 3e-4), 0.0, 6e-4, "fluid, w0 = -0.8");
        check_close(nbody_gauge_growth_error(w0wa(-0.75, -0.9, 1.0), 3e-4), 0.0, 6e-4, "PPF, w crossing -1");
    }

    std::cout << "Small scales\n";
    {
        PerturbationOptions os = o;
        os.k_min = 0.05 / Mpc;
        os.k_max = 1.0 / Mpc;
        const Run ppf(w0wa(-0.8, 0.1, 1.0), os), fluid(w0wa(-0.8, 0.1, 2.0), os), none(w0wa(-0.8, 0.1, 0.0), os);
        double d1 = 0.0, d2 = 0.0;
        for (double k : ppf.pert.get_k_array()) {
            d1 = std::max(d1, std::fabs(ppf.delta_m(k) / none.delta_m(k) - 1.0));
            d2 = std::max(d2, std::fabs(fluid.delta_m(k) / none.delta_m(k) - 1.0));
        }
        check_close(d1, 0.0, 1e-5, "PPF = smooth for k >= 0.05/Mpc");
        check_close(d2, 0.0, 1e-5, "fluid = smooth for k >= 0.05/Mpc");
    }

    std::cout << "Parameters\n";
    check(throws(w0wa(-0.9, 0.0, 3.0), o), "w0wa_perturbations = 3 is an error");
    check(throws(w0wa(-0.9, 0.0, 1.0, 0.0), o), "w0wa_cs2 = 0 is an error");

    return FML::TESTS::summary("EBS w0wa dark-energy perturbations");
}
