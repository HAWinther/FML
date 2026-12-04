// =============================================================================
// Tests of chain I/O (Chains.h) and importance reweighting (Importance.h). Run with `make run` in this folder.
//
//   * Reading GetDist chains (a Sampler run), skip and thin with multiplicities, weighted statistics,
//     write/read round trip
//   * Reweighting Sampler chains of a 2D Gaussian with an extra Gaussian likelihood (exact posterior known), the
//     same with the full new posterior, a narrower prior (truncated Gaussian), the identity, new and replaced
//     derived parameters, error cases
// =============================================================================

#include <FML/tests/TestHelpers.h>
#include <FML/MCMC/Chains.h>
#include <FML/MCMC/Importance.h>
#include <FML/MCMC/Parallel.h>
#include <FML/MCMC/Sampler.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace FML::MCMC;
using FML::TESTS::check;
using FML::TESTS::check_close;
using FML::TESTS::check_rel;

namespace {
    SampledParameter P(const std::string & n, double start, double lo, double hi, double prop) {
        SampledParameter p;
        p.name = n;
        p.start = start;
        p.min = lo;
        p.max = hi;
        p.proposal = prop;
        return p;
    }
    // files are written by process 0 only (as Sampler does); the others wait
    void on_root(const std::function<void()> & f) {
        if (Parallel::rank() == 0)
            f();
        Parallel::barrier();
    }
    bool throws(const std::function<void()> & f) {
        try {
            f();
        } catch (const std::exception &) {
            return true;
        }
        return false;
    }
} // namespace

int main() {
    std::cout << std::unitbuf;
    const std::string dir = "test_output_importance";
    on_root([&] { std::filesystem::create_directories(dir); });

    // A run to reweight: x ~ N(0, 1), y ~ N(1, 2), and a derived parameter
    LikelihoodFunction like0 = [](const std::vector<double> & x) {
        LikelihoodResult r;
        r.loglike = -0.5 * (x[0] * x[0] + std::pow((x[1] - 1.0) / 2.0, 2));
        r.derived = {x[0] + x[1]};
        return r;
    };
    {
        SamplerOptions o;
        o.chains = 4;
        o.burn_in = 2000;
        o.min_samples = 40000;
        o.max_steps = 42000;
        o.check_every = 40000;
        o.Rminus1_stop = 1.0;
        o.verbose = false;
        o.output_root = dir + "/run";
        o.checkpoint = false;
        Sampler mc({P("x", 0, -10, 10, 1), P("y", 1, -20, 20, 2)}, {"s"}, {"x+y"}, like0, o);
        mc.run();
    }
    const auto chains = read_chains(dir + "/run");
    check(chains.n_chains() == 4 && chains.column("s") == 2 && chains.columns[2].derived, "Sampler output read");

    std::cout << "Reading GetDist chains\n";
    {
        const auto & ch = chains;
        check(ch.n_chains() == 4, "four chain files");
        check(ch.columns.size() == 3 && ch.columns[0].name == "x" && !ch.columns[0].derived &&
                  ch.columns[2].name == "s" && ch.columns[2].derived && ch.columns[2].label == "x+y",
              "columns, derived flag and labels from .paramnames");
        check(ch.columns[0].min == -10 && ch.columns[0].max == 10 && std::isnan(ch.columns[2].min),
              "bounds from .ranges");
        // direct sums over the files
        double W = 0.0, S = 0.0;
        long rows = 0;
        for (int i = 1; i <= 4; i++) {
            std::ifstream f(dir + "/run_" + std::to_string(i) + ".txt");
            double w, m, x, y, t;
            while (f >> w >> m >> x >> y >> t) {
                W += w;
                S += w * x;
                rows++;
            }
        }
        check(long(ch.n_rows()) == rows, "all rows read");
        check_close(ch.total_weight(), W, 1e-9, "total weight");
        check_close(W, 160000.0, 1e-9, "weights are the multiplicities of the 4 x 40000 steps");
        check_close(ch.mean()[0], S / W, 1e-12, "weighted mean");
        check_close(ch.mean()[2], ch.mean()[0] + ch.mean()[1], 1e-9, "derived column");
    }

    std::cout << "Skip, thin and statistics\n";
    {
        WeightedChains ch;
        ch.columns = {{"a", "a", false}, {"b", "b_{\\rm label}", true}};
        ch.columns[0].min = -1;
        ch.columns[0].max = 5;
        ch.add_chain();
        const double w[] = {3, 1, 2, 4};
        for (int k = 0; k < 4; k++) {
            ch.weight[0].push_back(w[k]);
            ch.minuslogpost[0].push_back(0.5 * k);
            ch.values[0].push_back({double(k + 1), 10.0 * (k + 1) + 0.125});
        }
        on_root([&] { write_chains(dir + "/small", ch); });
        const auto r = read_chains(dir + "/small");
        check(r.columns.size() == 2 && r.columns[1].derived && r.columns[1].label == "b_{\\rm label}" &&
                  r.columns[0].min == -1 && r.columns[0].max == 5,
              "write/read round trip: columns and ranges");
        check(r.values == ch.values && r.weight == ch.weight && r.minuslogpost == ch.minuslogpost,
              "write/read round trip: values (12 significant digits)");
        ChainReadOptions o;
        o.thin = 2; // steps 0..9 kept: 0, 2 (row 1), 4 (row 3), 6, 8 (row 4)
        const auto t = read_chains(dir + "/small", o);
        check(t.weight[0] == std::vector<double>({2, 1, 2}) && t.values[0][1][0] == 3,
              "thin 2 with multiplicities 3 1 2 4 -> weights 2 1 2");
        o.thin = 1;
        o.skip = 0.4; // 40% of the weight 10: rows 1 and 2 (weight 4)
        check(read_chains(dir + "/small", o).values[0].front()[0] == 3, "skip = 0.4: fraction of the weight");
        o.skip = 0.25; // 2.5 < 3: nothing
        check(read_chains(dir + "/small", o).n_rows() == 4, "skip = 0.25: the first row is heavier, kept");
        o.skip = 3;
        check(read_chains(dir + "/small", o).n_rows() == 1, "skip = 3: rows");
        ch.weight[0][1] = 1.5;
        on_root([&] { write_chains(dir + "/frac", ch); });
        o.skip = 0;
        o.thin = 2;
        check(throws([&] { read_chains(dir + "/frac", o); }), "thin needs integer weights");
        check(throws([&] { read_chains(dir + "/none"); }), "missing chains throw");
        // weighted statistics: values 1,2,3,4 with weights 3,1,2,4 (total 10)
        const double mean = (3 * 1 + 1 * 2 + 2 * 3 + 4 * 4) / 10.0;
        check_close(r.mean()[0], mean, 1e-14, "weighted mean");
        double var = 0.0;
        for (int k = 0; k < 4; k++)
            var += w[k] * std::pow(k + 1 - mean, 2) / 10.0;
        check_close(r.stddev()[0], std::sqrt(var), 1e-14, "weighted standard deviation");
        check_close(r.kish_ess(), 100.0 / 30.0, 1e-14, "Kish ESS = (sum w)^2 / sum w^2");
        // median: cumulative midpoints 0.15, 0.35, 0.5, 0.8 -> q = 0.5 at value 3
        check_close(r.quantile(0, 0.5), 3.0, 1e-14, "weighted median");
        check_close(r.quantile(0, 0.25), 1.5, 1e-14, "weighted quantile, interpolated");
    }

    std::cout << "Extra Gaussian likelihood on x\n";
    ImportanceOptions quiet;
    quiet.verbose = false;
    // x: N(0,1) * N(1,1) = N(1/2, 1/2); y unchanged
    LikelihoodFunction extra = [](const std::vector<double> & x) {
        LikelihoodResult r;
        r.loglike = -0.5 * (x[0] - 1.0) * (x[0] - 1.0);
        r.derived = {x[0] * x[0]};
        return r;
    };
    const auto add = importance_add(chains, {"x"}, extra, {"x2"}, {"x^2"}, quiet);
    {
        const auto & c = add.chains;
        const auto m = c.mean(), s = c.stddev();
        if (Parallel::rank() == 0)
            std::cout << importance_report(add);
        check(c.columns.size() == 4 && c.columns[3].name == "x2" && c.columns[3].derived, "new derived column x2");
        check_close(m[0], 0.5, 0.03, "mean of x = 1/2");
        check_rel(s[0], std::sqrt(0.5), 0.03, "sigma of x = 1/sqrt(2)");
        check_close(m[1], 1.0, 0.06, "y unchanged: mean");
        check_rel(s[1], 2.0, 0.03, "y unchanged: sigma");
        check_close(m[3], 0.75, 0.03, "<x^2> = 1/2 + 1/4 (new derived)");
        check_close(m[2], m[0] + m[1], 1e-9, "old derived column kept");
        check(add.rejected == 0 && add.evaluated == chains.n_rows(), "every row evaluated, none rejected");
        check_close(c.total_weight(), chains.total_weight(), 1e-9 * chains.total_weight(), "total weight kept");
        // expected ESS ratio for a Gaussian weight: 1 / E[w^2]/E[w]^2 = sqrt(3)/2 ... times the old ESS
        check(add.ess_after > 0.7 * add.ess_before && add.ess_after < add.ess_before, "Kish ESS drops moderately");
        check_close(add.delta_std, std::sqrt(1.5), 0.05, "std of the log-weight change: sqrt(3/2)");
        // the -ln P column: old - delta
        const auto & r0 = chains.values[0][0];
        check_close(c.minuslogpost[0][0],
                    chains.minuslogpost[0][0] + 0.5 * std::pow(r0[0] - 1.0, 2),
                    1e-10,
                    "-ln P updated");
    }

    std::cout << "Same with the full new posterior\n";
    {
        LikelihoodFunction like1 = [&](const std::vector<double> & x) {
            auto r = like0(x);
            r.loglike -= 0.5 * (x[0] - 1.0) * (x[0] - 1.0);
            return r;
        };
        Posterior post({P("x", 0, -10, 10, 1), P("y", 1, -20, 20, 2)}, {"s"}, {"x+y"}, like1);
        const auto full = importance_reweight(chains, post, quiet);
        double e = 0.0;
        for (std::size_t c = 0; c < chains.n_chains(); c++)
            for (std::size_t k = 0; k < chains.values[c].size(); k++)
                e = std::max(e, std::fabs(full.chains.weight[c][k] / add.chains.weight[c][k] - 1.0));
        check(e < 1e-8, "weights equal to importance_add (max relative difference " + std::to_string(e) + ")");
        check(full.chains.columns.size() == 3 && full.chains.columns[2].name == "s",
              "derived s recomputed in place, no extra column");
        check_close(full.chains.minuslogpost[1][5], add.chains.minuslogpost[1][5], 1e-8, "same -ln P");
    }

    std::cout << "Narrower prior: x >= 0\n";
    {
        Posterior post({P("x", 0.5, 0, 10, 1), P("y", 1, -20, 20, 2)}, {"s"}, {"x+y"}, like0);
        const auto cut = importance_reweight(chains, post, quiet);
        const auto m = cut.chains.mean(), s = cut.chains.stddev();
        double xmin = 1e300;
        for (const auto & ch : cut.chains.values)
            for (const auto & r : ch)
                xmin = std::min(xmin, r[0]);
        const double mu = std::sqrt(2.0 / M_PI); // half-normal mean
        check(xmin >= 0.0 && cut.rejected > 0.4 * cut.evaluated && cut.rejected < 0.6 * cut.evaluated,
              "rows with x < 0 dropped (" + std::to_string(cut.rejected) + " of " + std::to_string(cut.evaluated) +
                  ")");
        check_close(m[0], mu, 0.03, "half-normal mean sqrt(2/pi)");
        check_rel(s[0], std::sqrt(1.0 - 2.0 / M_PI), 0.04, "half-normal sigma");
        check(cut.chains.columns[0].min == 0 && cut.chains.columns[0].max == 10, "new prior range in the columns");
    }

    std::cout << "Identity, derived columns, MPI-independent options\n";
    {
        Posterior same({P("x", 0, -10, 10, 1), P("y", 1, -20, 20, 2)}, {"s"}, {"x+y"}, like0);
        ImportanceOptions o = quiet;
        o.threads = 3;
        const auto id = importance_reweight(chains, same, o);
        double e = 0.0;
        for (std::size_t c = 0; c < chains.n_chains(); c++)
            for (std::size_t k = 0; k < chains.values[c].size(); k++)
                e = std::max(e, std::fabs(id.chains.weight[c][k] / chains.weight[c][k] - 1.0));
        check(e < 1e-9, "same posterior: weights unchanged (" + std::to_string(e) + ")");
        check_close(id.delta_std, 0.0, 1e-9, "same posterior: no log-weight spread");
        check_rel(id.ess_after, id.ess_before, 1e-9, "same posterior: same ESS");

        ImportanceOptions nod = quiet;
        nod.keep_old_derived = false;
        const auto d = importance_add(chains, {"x"}, extra, {"x2"}, {"x^2"}, nod);
        check(d.chains.columns.size() == 3 && d.chains.column("s") == WeightedChains::npos,
              "keep_old_derived = false drops s");
        // replacing a sampled column by a derived one of the same name: values replaced, now derived
        LikelihoodFunction rep = [](const std::vector<double> & x) {
            LikelihoodResult r;
            r.loglike = 0.0;
            r.derived = {-x[0]};
            return r;
        };
        const auto rp = importance_add(chains, {"x"}, rep, {"s"}, {"-x"}, quiet);
        check(rp.chains.columns.size() == 3 && rp.chains.columns[2].label == "-x" &&
                  rp.chains.values[2][7][2] == -chains.values[2][7][0],
              "derived column of the same name replaced in place");
    }

    std::cout << "Errors\n";
    {
        check(throws([&] { importance_add(chains, {"z"}, extra, {"x2"}, {"x^2"}, quiet); }), "unknown input column");
        check(throws([&] { importance_add(chains, {"x"}, extra, {}, {}, quiet); }),
              "wrong number of derived parameters");
        LikelihoodFunction never = [](const std::vector<double> &) {
            LikelihoodResult r;
            return r; // -inf
        };
        check(throws([&] { importance_add(chains, {"x"}, never, {}, {}, quiet); }), "zero everywhere");
        LikelihoodFunction sometimes = [](const std::vector<double> & x) {
            if (x[0] > 1.0)
                throw std::runtime_error("likelihood failed");
            LikelihoodResult r;
            r.loglike = 0.0;
            return r;
        };
        const auto s = importance_add(chains, {"x"}, sometimes, {}, {}, quiet);
        check(s.rejected > 0 && s.chains.n_rows() + s.rejected == chains.n_rows(), "an exception gives zero weight");
    }

    std::cout << "Writing the result\n";
    {
        on_root([&] {
            write_chains(dir + "/rw", add.chains);
            write_chain_summary(dir + "/rw", add.chains, {"reweighted"});
        });
        const auto back = read_chains(dir + "/rw");
        check(back.n_rows() == add.chains.n_rows() && back.columns.size() == 4, "reweighted chains read back");
        check_rel(back.mean()[0], add.chains.mean()[0], 1e-9, "same mean after writing");
        std::vector<std::string> missing;
        const auto C = read_covmat(dir + "/rw.covmat", {P("x", 0, -1, 1, 1), P("y", 0, -1, 1, 1)}, missing);
        check(missing.empty() && std::fabs(C[0][0] / 0.5 - 1.0) < 0.05, ".covmat of the sampled columns");
        check(std::filesystem::exists(dir + "/rw.summary.txt"), "summary written");
    }

    on_root([&] { std::filesystem::remove_all(dir); });
    return FML::TESTS::summary("MCMC importance");
}
