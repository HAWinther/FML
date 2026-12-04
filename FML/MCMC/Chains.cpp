#include <FML/MCMC/Chains.h>
#include <FML/MCMC/Posterior.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace FML::MCMC {

    namespace {
        std::string trim(const std::string & s) {
            const auto a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos)
                return "";
            const auto b = s.find_last_not_of(" \t\r\n");
            return s.substr(a, b - a + 1);
        }

        bool file_exists(const std::string & f) {
            std::ifstream in(f);
            return bool(in);
        }

        double parse_bound(const std::string & s) {
            if (s == "N" || s == "n" || s == "None")
                return std::numeric_limits<double>::quiet_NaN();
            return std::stod(s);
        }
    } // namespace

    std::size_t WeightedChains::n_rows() const {
        std::size_t n = 0;
        for (const auto & c : values)
            n += c.size();
        return n;
    }

    std::size_t WeightedChains::column(const std::string & name) const {
        for (std::size_t i = 0; i < columns.size(); i++)
            if (columns[i].name == name)
                return i;
        return npos;
    }

    void WeightedChains::check() const {
        if (weight.size() != values.size() || minuslogpost.size() != values.size())
            throw std::runtime_error("WeightedChains: inconsistent number of chains");
        for (std::size_t c = 0; c < values.size(); c++) {
            if (weight[c].size() != values[c].size() || minuslogpost[c].size() != values[c].size())
                throw std::runtime_error("WeightedChains: inconsistent number of rows in chain " + std::to_string(c));
            for (const auto & r : values[c])
                if (r.size() != columns.size())
                    throw std::runtime_error("WeightedChains: a row of chain " + std::to_string(c) + " has " +
                                             std::to_string(r.size()) + " values for " +
                                             std::to_string(columns.size()) + " columns");
        }
    }

    double WeightedChains::total_weight() const {
        double W = 0.0;
        for (const auto & c : weight)
            for (double w : c)
                W += w;
        return W;
    }

    double WeightedChains::kish_ess() const {
        double s = 0.0, s2 = 0.0;
        for (const auto & c : weight)
            for (double w : c) {
                s += w;
                s2 += w * w;
            }
        return s2 > 0.0 ? s * s / s2 : 0.0;
    }

    std::vector<double> WeightedChains::mean() const {
        std::vector<double> m(columns.size(), 0.0);
        const double W = total_weight();
        if (!(W > 0.0))
            return m;
        for (std::size_t c = 0; c < values.size(); c++)
            for (std::size_t k = 0; k < values[c].size(); k++)
                for (std::size_t i = 0; i < columns.size(); i++)
                    m[i] += weight[c][k] * values[c][k][i] / W;
        return m;
    }

    std::vector<double> WeightedChains::stddev() const {
        std::vector<std::size_t> all(columns.size());
        for (std::size_t i = 0; i < all.size(); i++)
            all[i] = i;
        std::vector<double> s(columns.size(), 0.0);
        const auto m = mean();
        const double W = total_weight();
        if (!(W > 0.0))
            return s;
        for (std::size_t c = 0; c < values.size(); c++)
            for (std::size_t k = 0; k < values[c].size(); k++)
                for (std::size_t i = 0; i < columns.size(); i++) {
                    const double d = values[c][k][i] - m[i];
                    s[i] += weight[c][k] * d * d / W;
                }
        for (auto & x : s)
            x = std::sqrt(x);
        return s;
    }

    std::vector<std::vector<double>> WeightedChains::covariance(const std::vector<std::size_t> & cols) const {
        const std::size_t n = cols.size();
        std::vector<std::vector<double>> C(n, std::vector<double>(n, 0.0));
        const auto m = mean();
        const double W = total_weight();
        if (!(W > 0.0))
            return C;
        for (std::size_t c = 0; c < values.size(); c++)
            for (std::size_t k = 0; k < values[c].size(); k++)
                for (std::size_t i = 0; i < n; i++) {
                    const double di = values[c][k][cols[i]] - m[cols[i]];
                    for (std::size_t j = 0; j <= i; j++)
                        C[i][j] += weight[c][k] * di * (values[c][k][cols[j]] - m[cols[j]]) / W;
                }
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t j = 0; j < i; j++)
                C[j][i] = C[i][j];
        return C;
    }

    // Weighted empirical quantile: row k (sorted by value) sits at cumulative weight C_{k-1} + w_k / 2, linear between
    double WeightedChains::quantile(std::size_t col, double q) const {
        std::vector<std::pair<double, double>> vw; // value, weight
        for (std::size_t c = 0; c < values.size(); c++)
            for (std::size_t k = 0; k < values[c].size(); k++)
                if (weight[c][k] > 0.0)
                    vw.push_back({values[c][k][col], weight[c][k]});
        if (vw.empty())
            return std::numeric_limits<double>::quiet_NaN();
        std::sort(vw.begin(), vw.end());
        double W = 0.0;
        for (const auto & p : vw)
            W += p.second;
        double cum = 0.0, prev_pos = 0.0, prev_val = vw.front().first;
        for (std::size_t k = 0; k < vw.size(); k++) {
            const double pos = (cum + 0.5 * vw[k].second) / W;
            if (q <= pos) {
                if (k == 0)
                    return vw[0].first;
                const double t = (q - prev_pos) / (pos - prev_pos);
                return prev_val + t * (vw[k].first - prev_val);
            }
            cum += vw[k].second;
            prev_pos = pos;
            prev_val = vw[k].first;
        }
        return vw.back().first;
    }

    WeightedChains read_chains(const std::string & root, const ChainReadOptions & options) {
        if (options.thin < 1)
            throw std::invalid_argument("read_chains: thin must be >= 1");
        if (options.skip < 0.0)
            throw std::invalid_argument("read_chains: skip must be >= 0");
        WeightedChains ch;
        // Columns
        {
            std::ifstream f(root + ".paramnames");
            if (!f)
                throw std::runtime_error("read_chains: cannot read " + root + ".paramnames");
            std::string line;
            while (std::getline(f, line)) {
                line = trim(line);
                if (line.empty() || line[0] == '#')
                    continue;
                const auto e = line.find_first_of(" \t");
                ChainColumn col;
                col.name = line.substr(0, e);
                col.label = e == std::string::npos ? col.name : trim(line.substr(e));
                if (!col.name.empty() && col.name.back() == '*') {
                    col.derived = true;
                    col.name.pop_back();
                }
                if (ch.column(col.name) != WeightedChains::npos)
                    throw std::runtime_error("read_chains: " + root + ".paramnames lists " + col.name + " twice");
                ch.columns.push_back(col);
            }
            if (ch.columns.empty())
                throw std::runtime_error("read_chains: no parameters in " + root + ".paramnames");
        }
        {
            std::ifstream f(root + ".ranges"); // optional
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream is(line);
                std::string name, lo, hi;
                if (!(is >> name >> lo >> hi))
                    continue;
                const auto i = ch.column(name);
                if (i == WeightedChains::npos)
                    continue;
                ch.columns[i].min = parse_bound(lo);
                ch.columns[i].max = parse_bound(hi);
            }
        }
        // Chain files
        std::vector<std::string> files;
        for (int i = 1;; i++) {
            const std::string f = root + "_" + std::to_string(i) + ".txt";
            if (!file_exists(f))
                break;
            files.push_back(f);
        }
        if (files.empty() && file_exists(root + ".txt"))
            files.push_back(root + ".txt");
        if (files.empty())
            throw std::runtime_error("read_chains: no chain files " + root + "_1.txt, ... or " + root + ".txt");
        const std::size_t nc = ch.columns.size();
        for (const auto & file : files) {
            std::ifstream f(file);
            std::vector<double> w, mlp;
            std::vector<std::vector<double>> rows;
            std::string line;
            long lineno = 0;
            while (std::getline(f, line)) {
                lineno++;
                const auto t = trim(line);
                if (t.empty() || t[0] == '#')
                    continue;
                std::istringstream is(t);
                std::vector<double> r;
                double v;
                while (is >> v)
                    r.push_back(v);
                if (!is.eof() || r.size() != nc + 2)
                    throw std::runtime_error("read_chains: " + file + " line " + std::to_string(lineno) + " has " +
                                             std::to_string(r.size()) + " numbers, expected " + std::to_string(nc + 2) +
                                             " (weight, -ln P and the columns of " + root + ".paramnames)");
                if (!(r[0] >= 0.0) || !std::isfinite(r[0]))
                    throw std::runtime_error("read_chains: " + file + " line " + std::to_string(lineno) +
                                             ": invalid weight");
                w.push_back(r[0]);
                mlp.push_back(r[1]);
                rows.emplace_back(r.begin() + 2, r.end());
            }
            // skip the start (ignore_rows)
            std::size_t first = 0;
            if (options.skip >= 1.0) {
                first = std::min<std::size_t>(rows.size(), std::size_t(options.skip));
            } else if (options.skip > 0.0) {
                double W = 0.0;
                for (double x : w)
                    W += x;
                double cum = 0.0;
                while (first < rows.size() && cum + w[first] <= options.skip * W) {
                    cum += w[first];
                    first++;
                }
            }
            ch.add_chain();
            long step = 0; // steps (multiplicities) since the start, for thinning
            for (std::size_t k = first; k < rows.size(); k++) {
                double wk = w[k];
                if (options.thin > 1) {
                    const double rw = std::round(wk);
                    if (std::fabs(wk - rw) > 1e-9 * std::max(1.0, wk))
                        throw std::runtime_error("read_chains: thin > 1 needs integer weights (" + file + ")");
                    const long n = long(rw);
                    // multiples of thin in [step, step + n)
                    const long kept =
                        (step + n + options.thin - 1) / options.thin - (step + options.thin - 1) / options.thin;
                    step += n;
                    wk = double(kept);
                    if (kept == 0)
                        continue;
                }
                ch.weight.back().push_back(wk);
                ch.minuslogpost.back().push_back(mlp[k]);
                ch.values.back().push_back(std::move(rows[k]));
            }
        }
        return ch;
    }

    void write_chains(const std::string & root, const WeightedChains & chains) {
        chains.check();
        for (std::size_t c = 0; c < chains.n_chains(); c++) {
            const std::string file = root + "_" + std::to_string(c + 1) + ".txt", tmp = file + ".tmp";
            {
                std::ofstream f(tmp);
                if (!f)
                    throw std::runtime_error("write_chains: cannot write " + tmp);
                f << std::setprecision(12);
                for (std::size_t k = 0; k < chains.values[c].size(); k++) {
                    f << chains.weight[c][k] << " " << chains.minuslogpost[c][k];
                    for (double v : chains.values[c][k])
                        f << " " << v;
                    f << "\n";
                }
            }
            std::rename(tmp.c_str(), file.c_str());
        }
        {
            std::ofstream f(root + ".paramnames");
            if (!f)
                throw std::runtime_error("write_chains: cannot write " + root + ".paramnames");
            for (const auto & col : chains.columns)
                f << col.name << (col.derived ? "*" : "") << "\t" << (col.label.empty() ? col.name : col.label) << "\n";
        }
        {
            std::ofstream f(root + ".ranges");
            f << std::setprecision(10);
            for (const auto & col : chains.columns) {
                if (std::isnan(col.min) && std::isnan(col.max))
                    continue;
                f << col.name << " ";
                if (std::isnan(col.min))
                    f << "N ";
                else
                    f << col.min << " ";
                if (std::isnan(col.max))
                    f << "N\n";
                else
                    f << col.max << "\n";
            }
        }
    }

    void write_chain_summary(const std::string & root,
                             const WeightedChains & chains,
                             const std::vector<std::string> & header) {
        const auto m = chains.mean(), s = chains.stddev();
        {
            std::ofstream f(root + ".summary.txt");
            if (!f)
                throw std::runtime_error("write_chain_summary: cannot write " + root + ".summary.txt");
            for (const auto & h : header)
                f << "# " << h << "\n";
            f << "# " << chains.n_chains() << " chains, " << chains.n_rows() << " rows, total weight "
              << chains.total_weight() << ", effective samples (Kish) " << chains.kish_ess() << "\n";
            f << "# name  mean  std  lower68  upper68\n";
            for (std::size_t i = 0; i < chains.columns.size(); i++)
                f << std::setprecision(8) << chains.columns[i].name << " " << m[i] << " " << s[i] << " "
                  << chains.quantile(i, 0.15865) << " " << chains.quantile(i, 0.84135) << "\n";
        }
        std::vector<std::size_t> cols;
        std::vector<SampledParameter> par;
        for (std::size_t i = 0; i < chains.columns.size(); i++)
            if (!chains.columns[i].derived) {
                cols.push_back(i);
                SampledParameter p;
                p.name = chains.columns[i].name;
                par.push_back(p);
            }
        if (!cols.empty())
            write_covmat(root + ".covmat", par, chains.covariance(cols));
    }

} // namespace FML::MCMC
