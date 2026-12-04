#include <FML/MCMC/Posterior.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace FML::MCMC {

    Posterior::Posterior(std::vector<SampledParameter> params,
                         std::vector<std::string> derived_names,
                         std::vector<std::string> derived_labels,
                         LikelihoodFunction like_in)
        : par(std::move(params)), dnames(std::move(derived_names)), dlabels(std::move(derived_labels)),
          like(std::move(like_in)) {
        if (par.empty())
            throw std::invalid_argument("Posterior: no sampled parameters");
        for (const auto & p : par) {
            if (!(p.min < p.max) || p.start < p.min || p.start > p.max || !(p.proposal > 0.0))
                throw std::invalid_argument("Posterior: parameter " + p.name +
                                            " needs min < start < max and proposal > 0");
            if (p.gaussian_prior && !(p.prior_sigma > 0.0))
                throw std::invalid_argument("Posterior: Gaussian prior on " + p.name + " needs sigma > 0");
            all_names.push_back(p.name);
        }
        if (dlabels.size() != dnames.size())
            dlabels = dnames;
        for (const auto & d : dnames)
            all_names.push_back(d);
        // speed blocks: from speed_block, else fast; non-decreasing, renumbered without gaps
        bstart.assign(1, 0);
        int prev = -1;
        for (size_t i = 0; i < par.size(); i++) {
            const int b = par[i].speed_block >= 0 ? par[i].speed_block : (par[i].fast ? 1 : 0);
            if (b < prev)
                throw std::invalid_argument(par[i].speed_block >= 0 ?
                                                "Posterior: parameters must be ordered by speed_block (slowest first)" :
                                                "Posterior: fast parameters must come after the slow ones");
            if (b > prev && i > 0)
                bstart.push_back(i);
            prev = b;
        }
        bstart.push_back(par.size());
        nslow = bstart[1];
    }

    size_t Posterior::block_of(size_t i) const {
        size_t b = 0;
        while (b + 1 < n_blocks() && i >= bstart[b + 1])
            b++;
        return b;
    }

    std::vector<double> measure_block_speeds(const Posterior & post, const std::vector<double> & x, int n) {
        std::vector<double> t(post.n_blocks(), 0.0);
        post.evaluate(x); // fill the caches of the likelihood at x
        for (size_t b = 0; b < post.n_blocks(); b++) {
            const auto start = std::chrono::steady_clock::now();
            for (int k = 0; k < n; k++) {
                std::vector<double> y = x;
                for (size_t i = post.block_begin(b); i < post.block_end(b); i++) {
                    const auto & p = post.params()[i];
                    const double step = 1e-3 * p.proposal * (k + 1) * (k % 2 ? -1.0 : 1.0);
                    y[i] = std::clamp(x[i] + step, p.min, p.max);
                }
                post.evaluate(y);
                post.evaluate(x); // back to x, so the next block starts from cached slower parts
            }
            // the evaluations at x reuse everything; count only the changed ones (half of the time is a lower bound)
            t[b] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / n;
        }
        return t;
    }

    double Posterior::log_prior(const std::vector<double> & x) const {
        double lp = 0.0;
        for (size_t i = 0; i < par.size(); i++) {
            if (!(x[i] >= par[i].min && x[i] <= par[i].max))
                return -std::numeric_limits<double>::infinity();
            if (par[i].gaussian_prior) {
                const double d = (x[i] - par[i].prior_mean) / par[i].prior_sigma;
                lp -= 0.5 * d * d;
            }
        }
        return lp;
    }

    Posterior::Point Posterior::evaluate(const std::vector<double> & x) const {
        Point p;
        const double lpr = log_prior(x);
        if (!std::isfinite(lpr))
            return p;
        LikelihoodResult r;
        try {
            r = like(x);
        } catch (const std::exception &) {
            return p;
        }
        if (!std::isfinite(r.loglike))
            return p;
        p.loglike = r.loglike;
        p.logpost = lpr + r.loglike;
        p.derived = std::move(r.derived);
        return p;
    }

    std::vector<double> Posterior::start() const {
        std::vector<double> x;
        for (const auto & p : par)
            x.push_back(p.start);
        return x;
    }

    std::vector<std::vector<double>> Posterior::diagonal_covariance() const {
        const size_t d = par.size();
        std::vector<std::vector<double>> C(d, std::vector<double>(d, 0.0));
        for (size_t i = 0; i < d; i++)
            C[i][i] = par[i].proposal * par[i].proposal;
        return C;
    }

    void Posterior::write_paramnames(const std::string & root) const {
        {
            std::ofstream f(root + ".paramnames");
            if (!f)
                throw std::runtime_error("cannot write " + root + ".paramnames");
            for (const auto & p : par)
                f << p.name << "\t" << (p.label.empty() ? p.name : p.label) << "\n";
            for (size_t i = 0; i < dnames.size(); i++)
                f << dnames[i] << "*\t" << dlabels[i] << "\n";
        }
        {
            std::ofstream f(root + ".ranges");
            f << std::setprecision(10);
            for (const auto & p : par)
                f << p.name << " " << p.min << " " << p.max << "\n";
            for (const auto & n : dnames)
                f << n << " N N\n";
        }
    }

    bool cholesky(const std::vector<std::vector<double>> & A, std::vector<std::vector<double>> & L) {
        const size_t n = A.size();
        L.assign(n, std::vector<double>(n, 0.0));
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j <= i; j++) {
                double s = A[i][j];
                for (size_t k = 0; k < j; k++)
                    s -= L[i][k] * L[j][k];
                if (i == j) {
                    if (!(s > 0.0))
                        return false;
                    L[i][i] = std::sqrt(s);
                } else {
                    L[i][j] = s / L[j][j];
                }
            }
        return true;
    }

    bool spd_inverse(const std::vector<std::vector<double>> & A, std::vector<std::vector<double>> & inv) {
        std::vector<std::vector<double>> L;
        if (!cholesky(A, L))
            return false;
        const size_t n = A.size();
        inv.assign(n, std::vector<double>(n, 0.0));
        for (size_t c = 0; c < n; c++) { // solve L L^T x = e_c
            std::vector<double> y(n), x(n);
            for (size_t i = 0; i < n; i++) {
                double s = (i == c) ? 1.0 : 0.0;
                for (size_t k = 0; k < i; k++)
                    s -= L[i][k] * y[k];
                y[i] = s / L[i][i];
            }
            for (size_t i = n; i-- > 0;) {
                double s = y[i];
                for (size_t k = i + 1; k < n; k++)
                    s -= L[k][i] * x[k];
                x[i] = s / L[i][i];
            }
            for (size_t i = 0; i < n; i++)
                inv[i][c] = x[i];
        }
        return true;
    }

    std::vector<std::vector<double>> read_covmat(const std::string & file,
                                                 const std::vector<SampledParameter> & par,
                                                 std::vector<std::string> & missing) {
        CovmatMatch m;
        auto C = read_covmat(file, par, m);
        missing.insert(missing.end(), m.missing.begin(), m.missing.end());
        return C;
    }

    std::vector<std::vector<double>> read_covmat(const std::string & file,
                                                 const std::vector<SampledParameter> & par,
                                                 CovmatMatch & match,
                                                 const std::vector<std::pair<std::string, std::string>> & aliases) {
        std::ifstream in(file);
        if (!in)
            throw std::runtime_error("cannot open covmat " + file);
        std::string line;
        std::getline(in, line);
        if (line.empty() || line[0] != '#')
            throw std::runtime_error(file + ": first line must be '# name1 name2 ...'");
        std::istringstream hs(line.substr(1));
        std::vector<std::string> names;
        for (std::string n; hs >> n;) {
            if (n.size() > 1 && n.back() == '*')
                n.pop_back(); // GetDist marks derived parameters with *
            if (std::find(names.begin(), names.end(), n) != names.end())
                throw std::runtime_error(file + ": parameter " + n + " appears twice");
            names.push_back(n);
        }
        std::vector<std::vector<double>> M;
        while (std::getline(in, line)) {
            std::istringstream is(line);
            std::vector<double> r;
            for (std::string t; is >> t;) {
                size_t pos = 0;
                double v = 0.0;
                try {
                    v = std::stod(t, &pos);
                } catch (const std::exception &) {
                    pos = 0;
                }
                if (pos != t.size())
                    throw std::runtime_error(file + ": not a number: '" + t + "'");
                r.push_back(v);
            }
            if (!r.empty())
                M.push_back(r);
        }
        if (M.size() != names.size())
            throw std::runtime_error(file + ": " + std::to_string(M.size()) + " rows for " +
                                     std::to_string(names.size()) + " names");
        for (const auto & r : M)
            if (r.size() != names.size())
                throw std::runtime_error(file + ": matrix not square");
        const size_t nf = names.size();
        for (size_t a = 0; a < nf; a++)
            for (size_t b = 0; b < nf; b++) {
                if (!std::isfinite(M[a][b]))
                    throw std::runtime_error(file + ": non-finite entry for " + names[a] + ", " + names[b]);
                const double scale = std::sqrt(std::fabs(M[a][a] * M[b][b]));
                if (std::fabs(M[a][b] - M[b][a]) > 1e-6 * scale + 1e-300)
                    throw std::runtime_error(file + ": not symmetric (" + names[a] + ", " + names[b] + ")");
            }
        const size_t d = par.size();
        std::vector<int> idx(d, -1);
        std::vector<bool> used(nf, false);
        for (size_t i = 0; i < d; i++) {
            for (size_t k = 0; k < nf; k++)
                if (names[k] == par[i].name)
                    idx[i] = int(k);
            if (idx[i] < 0)
                for (const auto & [other, ours] : aliases)
                    if (ours == par[i].name)
                        for (size_t k = 0; k < nf; k++)
                            if (names[k] == other && idx[i] < 0) {
                                idx[i] = int(k);
                                match.aliased.push_back({other, ours});
                            }
            if (idx[i] < 0)
                match.missing.push_back(par[i].name);
            else {
                if (used[size_t(idx[i])])
                    throw std::runtime_error(file + ": " + names[size_t(idx[i])] +
                                             " matches more than one sampled parameter");
                used[size_t(idx[i])] = true;
                match.matched.push_back(par[i].name);
            }
        }
        for (size_t k = 0; k < nf; k++)
            if (!used[k])
                match.ignored.push_back(names[k]);
        std::vector<std::vector<double>> C(d, std::vector<double>(d, 0.0));
        for (size_t i = 0; i < d; i++)
            for (size_t j = 0; j < d; j++) {
                if (idx[i] >= 0 && idx[j] >= 0)
                    C[i][j] = 0.5 * (M[size_t(idx[i])][size_t(idx[j])] + M[size_t(idx[j])][size_t(idx[i])]);
                else if (i == j)
                    C[i][i] = par[i].proposal * par[i].proposal;
            }
        std::vector<std::vector<double>> L;
        if (!cholesky(C, L)) {
            // find the first parameter whose leading block is singular
            std::string bad;
            for (size_t k = 1; k <= d && bad.empty(); k++) {
                std::vector<std::vector<double>> S(k, std::vector<double>(k));
                for (size_t a = 0; a < k; a++)
                    for (size_t b = 0; b < k; b++)
                        S[a][b] = C[a][b];
                if (!cholesky(S, L))
                    bad = par[k - 1].name;
            }
            throw std::runtime_error(file + ": the covariance of the sampled parameters is not positive definite (at " +
                                     bad + "); a parameter may be fixed in the run of the covmat or duplicated");
        }
        return C;
    }

    void write_covmat(const std::string & file,
                      const std::vector<SampledParameter> & par,
                      const std::vector<std::vector<double>> & C) {
        std::ofstream f(file);
        if (!f)
            throw std::runtime_error("cannot write " + file);
        f << "#";
        for (const auto & p : par)
            f << " " << p.name;
        f << "\n" << std::setprecision(10);
        for (const auto & r : C) {
            for (size_t j = 0; j < r.size(); j++)
                f << (j ? " " : "") << r[j];
            f << "\n";
        }
    }

} // namespace FML::MCMC
