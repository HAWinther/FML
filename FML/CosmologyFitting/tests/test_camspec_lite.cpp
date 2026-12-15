// planck_camspec_lite_* (CamSpec-NPIPE-lite) against numpy on the same data (python/convert_camspec_npipe_lite.py):
// chi^2 = d^T C^-1 d for d = 1% of the data times sin(ell/37), all spectra and subsets; zero for the data themselves;
// calibrations; residuals = chi^2; the likelihood by name. Run from CosmologyFitting: ./tests/test_camspec_lite
// (skipped without external/planck_npipe_camspec_lite/).

#include <FML/CosmologyFitting/Likelihoods.h>
#include <FML/CosmologyFitting/PlanckLikelihoods.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace FML::COSMOLOGY::FITTING;

static int failures = 0, checks = 0;
static void check_close(double a, double b, double rtol, const std::string & what) {
    checks++;
    const bool ok = std::abs(a - b) <= rtol * std::max(std::abs(b), 1e-12) || (b == 0.0 && std::abs(a) < 1e-9);
    if (!ok)
        failures++;
    std::cout << (ok ? "  ok   " : "  FAIL ") << what << ": " << a << " (expected " << b << ")\n";
}

int main() {
    const std::string dir = "external/planck_npipe_camspec_lite";
    if (!std::filesystem::exists(dir + "/camspec_npipe_lite_cov.bin")) {
        std::cout << "test_camspec_lite: no data in " << dir << " (python3 python/convert_camspec_npipe_lite.py): skipped\n";
        return 0;
    }
    // the data as spectra indexed by ell
    std::vector<double> tt(2501, 0.0), te(2501, 0.0), ee(2501, 0.0);
    {
        std::ifstream f(dir + "/camspec_npipe_lite_spectra.txt");
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#')
                continue;
            std::istringstream is(line);
            std::string s;
            int l;
            double v;
            is >> s >> l >> v;
            (s == "TT" ? tt : s == "TE" ? te : ee)[size_t(l)] = v;
        }
    }
    auto wiggle = [](std::vector<double> D, double cal) {
        for (size_t l = 0; l < D.size(); l++)
            D[l] *= cal * (1.0 + 0.01 * std::sin(double(l) / 37.0));
        return D;
    };
    // numpy: d^T C^-1 d with C the float32 covariance of the file, d = 0.01 data sin(ell/37)
    const double ref_all = 51.0386406395476, ref_tt = 46.20387985307859, ref_ttte = 46.48232668368364,
                 ref_ee = 4.915204649661995;
    CamSpecNPIPELiteLikelihood all(dir, {"TT", "TE", "EE"}, "planck_camspec_lite_TTTEEE");
    check_close(all.n_data(), 6413, 0, "number of multipoles");
    check_close(all.chi2(tt, te, ee, 1.0, 1.0, 1.0), 0.0, 0, "chi^2 of the data themselves");
    check_close(all.chi2(wiggle(tt, 1.0), wiggle(te, 1.0), wiggle(ee, 1.0), 1.0, 1.0, 1.0), ref_all, 1e-7, "TTTEEE vs numpy");
    const double A = 1.003, cTE = 0.99, cEE = 1.02;
    check_close(all.chi2(wiggle(tt, A * A), wiggle(te, A * A * cTE), wiggle(ee, A * A * cEE), A, cTE, cEE), ref_all, 1e-7,
                "TTTEEE with calibrations (model scaled by them)");
    std::vector<double> r;
    all.residuals(wiggle(tt, 1.0), wiggle(te, 1.0), wiggle(ee, 1.0), 1.0, 1.0, 1.0, r);
    double s = 0.0;
    for (double v : r)
        s += v * v;
    check_close(s, ref_all, 1e-12 * 1e7, "sum of squared residuals = chi^2");
    CamSpecNPIPELiteLikelihood TT(dir, {"TT"}, "x"), TTTE(dir, {"TT", "TE"}, "x"), EE(dir, {"EE"}, "x");
    check_close(TT.chi2(wiggle(tt, 1.0), te, ee, 1.0, 1.0, 1.0), ref_tt, 1e-7, "TT only vs numpy");
    check_close(TTTE.chi2(wiggle(tt, 1.0), wiggle(te, 1.0), ee, 1.0, 1.0, 1.0), ref_ttte, 1e-7, "TTTE vs numpy");
    check_close(EE.chi2(tt, te, wiggle(ee, 1.0), 1.0, 1.0, 1.0), ref_ee, 1e-7, "EE only vs numpy");
    checks++;
    const auto names = all.nuisance_parameters();
    const bool nn = names.size() == 3 && names[0] == "A_planck" && names[1] == "calTE" && names[2] == "calEE" &&
                    TT.nuisance_parameters().size() == 1;
    if (!nn)
        failures++;
    std::cout << (nn ? "  ok   " : "  FAIL ") << "nuisance parameters\n";
    checks++;
    bool byname = false;
    try {
        auto p = Likelihoods::create("planck_camspec_lite_TTTE", {});
        byname = p && p->n_data() == 4442 && p->cmb_ell_max() == 2500;
    } catch (const std::exception & e) {
        std::cout << "  " << e.what() << "\n";
    }
    if (!byname)
        failures++;
    std::cout << (byname ? "  ok   " : "  FAIL ") << "planck_camspec_lite_TTTE by name (4442 multipoles)\n";
    std::cout << (failures ? "FAILED: " : "All CamSpec-lite tests passed (") << (failures ? std::to_string(failures) + " of " : "")
              << checks << " checks" << (failures ? "\n" : ")\n");
    return failures ? 1 : 0;
}
