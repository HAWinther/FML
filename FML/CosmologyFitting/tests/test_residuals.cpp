// =============================================================================
// Tests of the whitened residuals of the Gaussian likelihoods (Likelihood::residuals, for the Gauss-Newton
// minimizer). Run with `make test` in CosmologyFitting (from that folder, where external/ is found).
//
//   * -2 ln L = |r|^2 exactly for DESI DR2 BAO, the Planck distance priors, desi_cmb and the BBN prior, and |r|^2 + a constant
//     (the same at two cosmologies) for DES-Dovekie with the offset marginalized
//   * desi_cmb: its model vector (theta_star()/100, omega_b, omega_cb at z_*), Planck LCDM within it
//   * plik_lite (TTTEEE + low ell, and TT) and CamSpec PR4 TTTEEE (if downloaded): |r|^2 = chi^2 for test spectra and
//     two calibrations
//   * the likelihoods that are not Gaussian in a model vector (Planck low-ell TT, EE) return false
// =============================================================================

#include <FML/tests/TestHelpers.h>
#include <FML/Cosmology/EinsteinBoltzmannSolver/ParameterFile.h>
#include <FML/CosmologyFitting/Likelihoods.h>
#include <FML/CosmologyFitting/PlanckLikelihoods.h>
#include <FML/CosmologyFitting/Theory.h>

#include <cmath>
#include <filesystem>
#include <iostream>

using namespace FML::COSMOLOGY;
using namespace FML::COSMOLOGY::FITTING;
using FML::TESTS::check;
using FML::TESTS::check_close;

namespace {
    double sumsq(const std::vector<double> & r) {
        double s = 0.0;
        for (double v : r)
            s += v * v;
        return s;
    }
    // smooth test spectra D_ell [muK^2]
    std::vector<double> spectrum(double amp, double shift, int lmax) {
        std::vector<double> D(size_t(lmax) + 1, 0.0);
        for (int l = 2; l <= lmax; l++)
            D[size_t(l)] = amp * (1.0 + 0.3 * std::cos((l + shift) / 45.0)) * std::exp(-l / 1500.0);
        return D;
    }
} // namespace

int main() {
    const RunSettings s1 = ParameterFile::read("", {"preset=planck2018", "m_nu=0.06"});
    const RunSettings s2 = ParameterFile::read("", {"preset=planck2018", "m_nu=0.06", "h=0.70", "OmegaCDM=0.24"});
    const Theory t1(s1), t2(s2);

    // background likelihoods
    {
        BAOLikelihood bao("desi_dr2", "external/bao/desi_dr2_mean.txt", "external/bao/desi_dr2_cov.txt");
        PlanckDistancePriors dp;
        DESICompressedCMB dc;
        BBNPrior bbn;
        for (const Likelihood * L : std::vector<const Likelihood *>{&bao, &dp, &dc, &bbn})
            for (const Theory * t : {&t1, &t2}) {
                std::vector<double> r = {7.0}; // appended after what is there
                check(L->residuals(*t, r), L->name() + ": has residuals");
                check(int(r.size()) == L->n_data() + 1 && r[0] == 7.0, L->name() + ": appends n_data residuals");
                r.erase(r.begin());
                check_close(sumsq(r), -2.0 * L->loglike(*t), 1e-9 * std::max(1.0, sumsq(r)), L->name() + ": |r|^2 = chi^2");
            }
    }
    // desi_cmb: the model vector, and a Planck-like LCDM within ~2 sigma of the compressed CMB
    {
        DESICompressedCMB dc;
        const auto m = dc.model(t1);
        check_close(m[0], 0.01 * t1.theta_star(), 1e-15, "desi_cmb: theta_* = theta_star()/100");
        check_close(m[2], t1.omega_cb(), 1e-6 * m[2], "desi_cmb: omega_bc at z_* = (Omega_b + Omega_cdm) h^2 (uncoupled)");
        check(-2.0 * dc.loglike(t1) < 9.0, "desi_cmb: planck2018 LCDM has chi^2 = " + std::to_string(-2.0 * dc.loglike(t1)) +
                                               " < 9 (3 numbers)");
        check(-2.0 * dc.loglike(t2) > 100.0, "desi_cmb: h = 0.70, Omega_cdm = 0.24 is excluded (chi^2 = " +
                                                 std::to_string(-2.0 * dc.loglike(t2)) + ")");
    }
    if (std::filesystem::exists("external/sn/DES-Dovekie/DES-Dovekie_HD.csv")) {
        auto sn = SNIaLikelihood::desdovekie();
        double c[2];
        int k = 0;
        for (const Theory * t : {&t1, &t2}) {
            std::vector<double> r;
            check(sn->residuals(*t, r) && int(r.size()) == sn->n_data(), "desdovekie: residuals");
            c[k++] = -2.0 * sn->loglike(*t) - sumsq(r);
        }
        check_close(c[0], c[1], 1e-7 * 1700.0, "desdovekie: -2 ln L - |r|^2 is a constant");
    } else
        std::cout << "  (DES-Dovekie data not downloaded: skipped)\n";

    // plik_lite through a Theory with the CMB (precision = fast), at two calibrations
    const auto Dtt = spectrum(5000.0, 0.0, 2600), Dte = spectrum(80.0, 20.0, 2600), Dee = spectrum(30.0, 40.0, 2600);
    {
        Theory tc(ParameterFile::read("", {"preset=planck2018", "m_nu=0.06", "precision=fast"}));
        for (bool tt_only : {false, true}) {
            PlanckLiteLikelihood L("external/planck2018_lite", tt_only, !tt_only);
            for (double A : {1.0, 1.003}) {
                tc.set_nuisance("A_planck", A);
                std::vector<double> r;
                check(L.residuals(tc, r) && int(r.size()) == L.n_data(), L.name() + ": residuals");
                check_close(sumsq(r), -2.0 * L.loglike(tc), 1e-9 * sumsq(r), L.name() + ": |r|^2 = chi^2");
            }
        }
        GaussianData g; // the algebra on a small problem: L^-1 (mean - model)
        g.set({1.0, 2.0, 3.0}, {{0.04, 0.01, 0.0}, {0.01, 0.09, -0.02}, {0.0, -0.02, 0.16}});
        std::vector<double> r;
        g.residuals({1.1, 1.7, 3.3}, r);
        check_close(sumsq(r), g.chi2({1.1, 1.7, 3.3}), 1e-12, "GaussianData: |r|^2 = chi^2");
    }
    if (std::filesystem::exists("external/planck_npipe_camspec")) {
        CamSpecNPIPELikelihood L("external/planck_npipe_camspec", {"143x143", "217x217", "143x217", "TE", "EE"},
                                 "planck_camspec_npipe_TTTEEE");
        for (double A : {1.0, 1.002}) {
            CamSpecNPIPELikelihood::Nuisance p;
            p.A_planck = A;
            p.amp_217 = 15.0;
            p.calEE = 1.01;
            std::vector<double> r;
            L.residuals(Dtt, Dte, Dee, p, r);
            check(int(r.size()) == L.n_data(), "CamSpec: n_data residuals");
            check_close(sumsq(r), L.chi2(Dtt, Dte, Dee, p), 1e-9 * sumsq(r), "CamSpec: |r|^2 = chi^2");
        }
        PlanckLowlEELikelihood ee("external/planck2018_lowE");
        std::vector<double> r;
        check(!ee.residuals(t1, r) && r.empty(), "planck_lowl_EE: no residuals (not Gaussian)");
    } else
        std::cout << "  (CamSpec data not downloaded: skipped)\n";

    return FML::TESTS::summary("CosmologyFitting residuals");
}
