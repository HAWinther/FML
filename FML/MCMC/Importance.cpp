#include <FML/MCMC/Importance.h>
#include <FML/MCMC/Parallel.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace FML::MCMC {

    namespace {
        // Result of one row: valid (new posterior > 0), change of ln weight, new -ln P, derived values
        struct RowResult {
            bool valid = false;
            double dlogw = 0.0, mlp = 0.0;
            std::vector<double> derived;
        };
        using RowFunction = std::function<RowResult(const std::vector<double> & row, double old_mlp)>;

        ImportanceResult reweight(const WeightedChains & in,
                                  const RowFunction & eval,
                                  const std::vector<std::string> & dnames,
                                  const std::vector<std::string> & dlabels,
                                  const ImportanceOptions & opt,
                                  const std::function<void(std::vector<ChainColumn> &)> & adjust_columns) {
            in.check();
            const std::size_t nd = dnames.size();
            if (dlabels.size() != nd)
                throw std::invalid_argument("importance: derived names and labels differ in number");
            // flat list of the rows with weight > 0
            std::vector<std::pair<std::size_t, std::size_t>> rows; // (chain, row)
            for (std::size_t c = 0; c < in.n_chains(); c++)
                for (std::size_t k = 0; k < in.values[c].size(); k++)
                    if (in.weight[c][k] > 0.0)
                        rows.push_back({c, k});
            const std::size_t N = rows.size();
            const int rank = Parallel::rank(), nproc = Parallel::size();
            std::vector<std::size_t> mine;
            for (std::size_t j = std::size_t(rank); j < N; j += std::size_t(nproc))
                mine.push_back(j);
            std::vector<RowResult> local(mine.size());
            int nt = 1;
#ifdef _OPENMP
            nt = opt.threads > 0 ? std::min(opt.threads, omp_get_max_threads()) : omp_get_max_threads();
#endif
            const bool talk = opt.verbose && rank == 0;
            long done = 0, bad_derived = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (long i = 0; i < long(mine.size()); i++) {
                const auto [c, k] = rows[mine[std::size_t(i)]];
                RowResult r;
                try {
                    r = eval(in.values[c][k], in.minuslogpost[c][k]);
                } catch (const std::exception &) {
                    r = RowResult();
                }
                if (r.valid && !(std::isfinite(r.dlogw) && std::isfinite(r.mlp)))
                    r.valid = false;
                if (r.valid && r.derived.size() != nd) {
#pragma omp atomic
                    bad_derived++;
                    r.valid = false;
                }
                local[std::size_t(i)] = std::move(r);
                long n;
#pragma omp atomic capture
                n = ++done;
                if (talk && opt.progress_every > 0 && n % opt.progress_every == 0) {
#pragma omp critical(importance_progress)
                    std::cout << "  importance: " << n << " / " << mine.size() << " rows on process 0\n" << std::flush;
                }
            }
            std::vector<double> err(1, double(bad_derived));
            Parallel::allreduce_sum(err);
            if (err[0] > 0.0)
                throw std::runtime_error("importance: the new posterior returned a wrong number of derived "
                                         "parameters (expected " +
                                         std::to_string(nd) + ")");
            // gather [index, valid, dlogw, mlp, derived...] of every row on every process
            const std::size_t stride = 4 + nd;
            std::vector<double> pack;
            pack.reserve(mine.size() * stride);
            for (std::size_t i = 0; i < mine.size(); i++) {
                const auto & r = local[i];
                pack.push_back(double(mine[i]));
                pack.push_back(r.valid ? 1.0 : 0.0);
                pack.push_back(r.valid ? r.dlogw : 0.0);
                pack.push_back(r.valid ? r.mlp : 0.0);
                for (std::size_t d = 0; d < nd; d++)
                    pack.push_back(r.valid ? r.derived[d] : 0.0);
            }
            const auto all = Parallel::allgather(pack);
            if (all.size() != N * stride)
                throw std::runtime_error("importance: inconsistent gathered results");
            std::vector<const double *> res(N, nullptr);
            for (std::size_t p = 0; p < all.size(); p += stride)
                res[std::size_t(all[p])] = &all[p];

            ImportanceResult out;
            out.ess_before = in.kish_ess();
            out.evaluated = N;
            // log-weight changes: statistics over the old posterior, and the largest for the exponent
            double W0 = 0.0, Wv = 0.0, sd = 0.0, sd2 = 0.0, dmax = -std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < N; j++) {
                const auto [c, k] = rows[j];
                const double w = in.weight[c][k];
                W0 += w;
                if (res[j][1] == 0.0) {
                    out.rejected++;
                    continue;
                }
                const double dl = res[j][2];
                Wv += w;
                sd += w * dl;
                sd2 += w * dl * dl;
                dmax = std::max(dmax, dl);
            }
            if (out.rejected == N)
                throw std::runtime_error("importance: the new posterior is zero at every sample");
            out.delta_mean = sd / Wv;
            out.delta_std = std::sqrt(std::max(0.0, sd2 / Wv - out.delta_mean * out.delta_mean));
            double W1 = 0.0;
            for (std::size_t j = 0; j < N; j++)
                if (res[j][1] != 0.0)
                    W1 += in.weight[rows[j].first][rows[j].second] * std::exp(res[j][2] - dmax);
            const double norm = W0 / W1;

            // columns: input (optionally without the derived ones not recomputed), new derived replace or append
            std::vector<ChainColumn> cols = in.columns;
            std::vector<std::size_t> src; // input column of each output column (npos: new derived)
            for (std::size_t i = 0; i < in.columns.size(); i++)
                src.push_back(i);
            std::vector<std::size_t> dpos(nd); // output column of each new derived
            for (std::size_t d = 0; d < nd; d++) {
                auto it = std::find_if(cols.begin(), cols.end(), [&](const ChainColumn & col) {
                    return col.name == dnames[d];
                });
                if (it == cols.end()) {
                    ChainColumn col;
                    col.name = dnames[d];
                    col.label = dlabels[d].empty() ? dnames[d] : dlabels[d];
                    col.derived = true;
                    cols.push_back(col);
                    src.push_back(WeightedChains::npos);
                    dpos[d] = cols.size() - 1;
                } else {
                    dpos[d] = std::size_t(it - cols.begin());
                    it->derived = true;
                    if (!dlabels[d].empty())
                        it->label = dlabels[d];
                    it->min = it->max = std::numeric_limits<double>::quiet_NaN();
                    src[dpos[d]] = WeightedChains::npos;
                }
            }
            adjust_columns(cols);
            std::vector<bool> keep(cols.size(), true);
            if (!opt.keep_old_derived)
                for (std::size_t i = 0; i < cols.size(); i++)
                    if (cols[i].derived && src[i] != WeightedChains::npos)
                        keep[i] = false;
            for (std::size_t i = 0; i < cols.size(); i++)
                if (keep[i])
                    out.chains.columns.push_back(cols[i]);

            std::vector<std::size_t> index_of(in.n_chains() + 1, 0); // first flat index of each chain
            for (std::size_t j = 0, c = 0; c < in.n_chains(); c++) {
                while (j < N && rows[j].first < c)
                    j++;
                index_of[c] = j;
            }
            double wmax = 0.0;
            for (std::size_t c = 0; c < in.n_chains(); c++) {
                out.chains.add_chain();
                for (std::size_t j = index_of[c]; j < N && rows[j].first == c; j++) {
                    const double * r = res[j];
                    if (r[1] == 0.0)
                        continue;
                    const std::size_t k = rows[j].second;
                    const double w = in.weight[c][k] * std::exp(r[2] - dmax) * norm;
                    std::vector<double> full(cols.size());
                    for (std::size_t i = 0; i < cols.size(); i++)
                        if (src[i] != WeightedChains::npos)
                            full[i] = in.values[c][k][src[i]];
                    for (std::size_t d = 0; d < nd; d++)
                        full[dpos[d]] = r[4 + d];
                    std::vector<double> row;
                    row.reserve(out.chains.columns.size());
                    for (std::size_t i = 0; i < cols.size(); i++)
                        if (keep[i])
                            row.push_back(full[i]);
                    out.chains.weight.back().push_back(w);
                    out.chains.minuslogpost.back().push_back(r[3]);
                    out.chains.values.back().push_back(std::move(row));
                    wmax = std::max(wmax, w);
                }
            }
            out.ess_after = out.chains.kish_ess();
            out.weight_fraction_max = wmax / out.chains.total_weight();
            if (talk)
                std::cout << importance_report(out) << std::flush;
            return out;
        }

        std::vector<std::size_t> input_columns(const WeightedChains & in, const std::vector<std::string> & names) {
            std::vector<std::size_t> idx;
            for (const auto & n : names) {
                const auto i = in.column(n);
                if (i == WeightedChains::npos)
                    throw std::invalid_argument("importance: the chains have no column " + n);
                idx.push_back(i);
            }
            return idx;
        }
    } // namespace

    ImportanceResult
    importance_reweight(const WeightedChains & chains, const Posterior & post, const ImportanceOptions & options) {
        std::vector<std::string> names;
        for (const auto & p : post.params())
            names.push_back(p.name);
        const auto idx = input_columns(chains, names);
        RowFunction eval = [&](const std::vector<double> & row, double old_mlp) {
            std::vector<double> x(idx.size());
            for (std::size_t i = 0; i < idx.size(); i++)
                x[i] = row[idx[i]];
            auto p = post.evaluate(x);
            RowResult r;
            if (!p.valid())
                return r;
            r.valid = true;
            r.dlogw = p.logpost + old_mlp;
            r.mlp = -p.logpost;
            r.derived = std::move(p.derived);
            return r;
        };
        // the new posterior's sampled parameters: not derived, its prior ranges
        auto adjust = [&](std::vector<ChainColumn> & cols) {
            for (const auto & p : post.params())
                for (auto & col : cols)
                    if (col.name == p.name) {
                        col.derived = false;
                        col.min = p.min;
                        col.max = p.max;
                        if (!p.label.empty())
                            col.label = p.label;
                    }
        };
        return reweight(chains, eval, post.derived_names(), post.derived_labels(), options, adjust);
    }

    ImportanceResult importance_add(const WeightedChains & chains,
                                    const std::vector<std::string> & inputs,
                                    const LikelihoodFunction & delta,
                                    const std::vector<std::string> & derived_names,
                                    const std::vector<std::string> & derived_labels,
                                    const ImportanceOptions & options) {
        const auto idx = input_columns(chains, inputs);
        std::vector<std::string> labels = derived_labels;
        if (labels.empty())
            labels.assign(derived_names.size(), "");
        RowFunction eval = [&](const std::vector<double> & row, double old_mlp) {
            std::vector<double> x(idx.size());
            for (std::size_t i = 0; i < idx.size(); i++)
                x[i] = row[idx[i]];
            auto t = delta(x);
            RowResult r;
            if (!std::isfinite(t.loglike))
                return r;
            r.valid = true;
            r.dlogw = t.loglike;
            r.mlp = old_mlp - t.loglike;
            r.derived = std::move(t.derived);
            return r;
        };
        return reweight(chains, eval, derived_names, labels, options, [](std::vector<ChainColumn> &) {});
    }

    std::string importance_report(const ImportanceResult & r) {
        std::ostringstream s;
        s << "  importance reweighting: " << r.evaluated << " rows, " << r.rejected << " with zero new posterior\n";
        s << "  effective samples (Kish): " << r.ess_before << " -> " << r.ess_after << "\n";
        s << "  log-weight change: mean " << r.delta_mean << ", std " << r.delta_std << "; largest weight "
          << r.weight_fraction_max << " of the total\n";
        if (r.ess_after < 0.1 * r.ess_before || r.ess_after < 100.0)
            s << "  WARNING: few effective samples are left (< 10% or < 100); sample the new posterior instead\n";
        return s.str();
    }

} // namespace FML::MCMC
