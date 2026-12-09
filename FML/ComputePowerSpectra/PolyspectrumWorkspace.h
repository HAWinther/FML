#ifndef FML_POLYSPECTRUM_WORKSPACE_H
#define FML_POLYSPECTRUM_WORKSPACE_H
#include <FML/ComputePowerSpectra/PolyspectrumBinning.h>
#include <FML/FFTWGrid/FFTWGrid.h>
#include <FML/Global/MPICounts.h>
#include <algorithm>
#include <array>
#include <climits>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace FML::CORRELATIONFUNCTIONS::detail {
    template <int N, int ORDER, class GridType = FML::GRID::FFTWGrid<N>>
    class ShellCache {
        using Grid = GridType;
        struct Entry {
            int bin{-1};
            size_t age{0};
            Grid grid;
        };
        std::vector<Entry> entries;
        std::function<Grid(int)> build;
        PolyspectrumStatistics & stats;
        size_t & builds;
        size_t clock{0};

      public:
        ShellCache(int nbins,
                   int mesh,
                   const std::vector<std::array<int, ORDER>> & configs,
                   const PolyspectrumOptions & options,
                   PolyspectrumStatistics & statistics,
                   size_t & shell_builds,
                   std::function<Grid(int)> builder,
                   size_t bytes_per_shell = 0)
            : build(std::move(builder)), stats(statistics), builds(shell_builds) {
            // (the bytes of a shell grid: FFTWGrid knows them from the mesh, other grids pass them)
            size_t bytes = bytes_per_shell;
            if constexpr (std::is_same_v<Grid, FML::GRID::FFTWGrid<N>>)
                if (bytes == 0)
                    bytes = Grid::storage_bytes(mesh);
            FML::MaxOverTasks(&bytes);
            stats.shell_grid_bytes = bytes;
            size_t capacity =
                options.max_cached_shells ? std::min(size_t(nbins), options.max_cached_shells) : size_t(nbins);
            if (options.shell_memory_budget_bytes)
                capacity = std::min(capacity, options.shell_memory_budget_bytes / bytes);
            // Every rank must use the same eviction schedule and FFT collectives.
            FML::MinOverTasks(&capacity);
            size_t needed = 0;
            for (auto cfg : configs)
                needed = std::max(needed, size_t(std::unique(cfg.begin(), cfg.end()) - cfg.begin()));
            if (capacity < needed)
                throw std::invalid_argument(
                    "[polyspectrum] Shell cache budget cannot hold one requested configuration");
            entries.resize(capacity);
            stats.memory.cache_metadata_bytes =
                std::max(stats.memory.cache_metadata_bytes, sizeof(*this) + entries.capacity() * sizeof(Entry));
        }
        /// The number of shells that can be resident at once
        size_t capacity() const { return entries.size(); }
        /// The shells of the bins (distinct, at most capacity() of them) all resident at once
        std::vector<const Grid *> get_bins(const std::vector<int> & bins) {
            std::vector<const Grid *> result(bins.size(), nullptr);
            for (size_t d = 0; d < bins.size(); d++) {
                auto found = std::find_if(entries.begin(), entries.end(), [&](const Entry & e) { return e.bin == bins[d]; });
                if (found == entries.end()) {
                    auto victim = entries.end();
                    for (auto it = entries.begin(); it != entries.end(); ++it) {
                        if (it->bin >= 0 && std::find(bins.begin(), bins.end(), it->bin) != bins.end())
                            continue;
                        if (victim == entries.end() || it->bin < 0 || it->age < victim->age)
                            victim = it;
                        if (it->bin < 0)
                            break;
                    }
                    if (victim == entries.end())
                        throw std::logic_error("[polyspectrum] No evictable shell");
                    victim->grid.free();
                    victim->bin = -1;
                    victim->grid = build(bins[d]);
                    victim->bin = bins[d];
                    ++builds;
                    stats.shell_grid_bytes = std::max(stats.shell_grid_bytes, victim->grid.allocated_storage_bytes());
                    found = victim;
                    size_t resident =
                        std::count_if(entries.begin(), entries.end(), [](const Entry & e) { return e.bin >= 0; });
                    stats.peak_cached_shells = std::max(stats.peak_cached_shells, resident);
                    size_t resident_bytes = 0;
                    for (const auto & entry : entries)
                        resident_bytes += entry.grid.allocated_storage_bytes();
                    stats.memory.shell_bytes = std::max(stats.memory.shell_bytes, resident_bytes);
                }
                found->age = ++clock;
                result[d] = &found->grid;
            }
            // (pointers into entries: no shell of bins was evicted above)
            for (size_t d = 0; d < bins.size(); d++) {
                auto found = std::find_if(entries.begin(), entries.end(), [&](const Entry & e) { return e.bin == bins[d]; });
                result[d] = &found->grid;
            }
            return result;
        }
        void track_reduction_storage(size_t bytes) {
            stats.memory.reduction_bytes = std::max(stats.memory.reduction_bytes, bytes);
        }
        std::array<const Grid *, ORDER> get(const std::array<int, ORDER> & cfg) {
            std::array<const Grid *, ORDER> result{};
            for (int d = 0; d < ORDER; d++) {
                auto found =
                    std::find_if(entries.begin(), entries.end(), [&](const Entry & e) { return e.bin == cfg[d]; });
                if (found == entries.end()) {
                    auto victim = entries.end();
                    for (auto it = entries.begin(); it != entries.end(); ++it) {
                        if (it->bin >= 0 && std::find(cfg.begin(), cfg.end(), it->bin) != cfg.end())
                            continue;
                        if (victim == entries.end() || it->bin < 0 || it->age < victim->age)
                            victim = it;
                        if (it->bin < 0)
                            break;
                    }
                    if (victim == entries.end())
                        throw std::logic_error("[polyspectrum] No evictable shell");
                    victim->grid.free();
                    victim->bin = -1;
                    victim->grid = build(cfg[d]);
                    victim->bin = cfg[d];
                    ++builds;
                    stats.shell_grid_bytes = std::max(stats.shell_grid_bytes, victim->grid.allocated_storage_bytes());
                    found = victim;
                    size_t resident =
                        std::count_if(entries.begin(), entries.end(), [](const Entry & e) { return e.bin >= 0; });
                    stats.peak_cached_shells = std::max(stats.peak_cached_shells, resident);
                    size_t resident_bytes = 0;
                    for (const auto & entry : entries)
                        resident_bytes += entry.grid.allocated_storage_bytes();
                    stats.memory.shell_bytes = std::max(stats.memory.shell_bytes, resident_bytes);
                }
                found->age = ++clock;
                result[d] = &found->grid;
            }
            return result;
        }
    };
    template <int N, int ORDER, class Store, class GridType>
    void integrate_configurations(ShellCache<N, ORDER, GridType> & cache,
                                  const std::vector<std::array<int, ORDER>> & configs,
                                  size_t batch_size,
                                  size_t & reductions,
                                  Store store) {
        const size_t batch = std::max(size_t(1), std::min(size_t(INT_MAX), batch_size ? batch_size : configs.size()));
        for (size_t start = 0; start < configs.size(); start += batch) {
            std::vector<double> sums(std::min(batch, configs.size() - start), 0.0);
            cache.track_reduction_storage(sums.capacity() * sizeof(double));
            // The bins of the batch
            std::vector<int> bins;
            for (size_t i = 0; i < sums.size(); i++)
                for (auto bin : configs[start + i])
                    if (std::find(bins.begin(), bins.end(), bin) == bins.end())
                        bins.push_back(bin);
            if (bins.size() <= cache.capacity()) {
                // All the shells of the batch fit in the cache: one sweep over the rows of the grid, every row of
                // every shell copied to a buffer once and all the configurations summed from the buffers (instead of
                // one sweep over the whole grids per configuration, which is limited by the memory bandwidth)
                const auto fields = cache.get_bins(bins);
                std::vector<std::array<int, ORDER>> slots(sums.size());
                for (size_t i = 0; i < sums.size(); i++)
                    for (int d = 0; d < ORDER; d++)
                        slots[i][d] = int(std::find(bins.begin(), bins.end(), configs[start + i][d]) - bins.begin());
                const size_t nb = bins.size(), ns = sums.size(), L = size_t(fields[0]->get_nmesh());
                const auto nrows = FML::IndexIntType(fields[0]->get_local_nrows());
#ifdef USE_OMP
#pragma omp parallel
#endif
                {
                    std::vector<double> local(ns, 0.0), buffer(nb * L);
#ifdef USE_OMP
#pragma omp for schedule(static)
#endif
                    for (FML::IndexIntType row = 0; row < nrows; row++) {
                        size_t len = 0;
                        for (size_t b = 0; b < nb; b++) {
                            size_t j = 0;
                            double * dst = buffer.data() + b * L;
                            for (auto index : fields[b]->get_real_range_of_rows(row, row + 1))
                                dst[j++] = fields[b]->get_real_from_index(index);
                            len = j;
                        }
                        for (size_t i = 0; i < ns; i++) {
                            double sum = 0.0;
                            if constexpr (ORDER == 3) {
                                const double * f1 = buffer.data() + slots[i][0] * L;
                                const double * f2 = buffer.data() + slots[i][1] * L;
                                const double * f3 = buffer.data() + slots[i][2] * L;
#ifdef USE_OMP
#pragma omp simd reduction(+ : sum)
#endif
                                for (size_t j = 0; j < len; j++)
                                    sum += f1[j] * f2[j] * f3[j];
                            } else {
                                for (size_t j = 0; j < len; j++) {
                                    double product = 1.0;
                                    for (int d = 0; d < ORDER; d++)
                                        product *= buffer[slots[i][d] * L + j];
                                    sum += product;
                                }
                            }
                            local[i] += sum;
                        }
                    }
#ifdef USE_OMP
#pragma omp critical
#endif
                    for (size_t i = 0; i < ns; i++)
                        sums[i] += local[i];
                }
                FML::SumArrayOverTasks(sums.data(), sums.size());
                ++reductions;
                for (size_t i = 0; i < sums.size(); i++)
                    store(configs[start + i], sums[i]);
                continue;
            }
            for (size_t i = 0; i < sums.size(); i++) {
                auto fields = cache.get(configs[start + i]);
                double sum = 0.0;
                if constexpr (std::is_same_v<GridType, FML::GRID::FFTWGrid<N>>) {
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : sum)
#endif
                    for (int slice = 0; slice < fields[0]->get_local_nx(); slice++)
                        for (auto index : fields[0]->get_real_range(slice, slice + 1)) {
                            double product = 1.0;
                            for (auto field : fields)
                                product *= field->get_real_from_index(index);
                            sum += product;
                        }
                } else {
#ifdef USE_OMP
#pragma omp parallel for reduction(+ : sum)
#endif
                    for (FML::IndexIntType row = 0; row < FML::IndexIntType(fields[0]->get_local_nrows()); row++)
                        for (auto index : fields[0]->get_real_range_of_rows(row, row + 1)) {
                            double product = 1.0;
                            for (auto field : fields)
                                product *= field->get_real_from_index(index);
                            sum += product;
                        }
                }
                sums[i] = sum;
            }
            FML::SumArrayOverTasks(sums.data(), sums.size());
            ++reductions;
            for (size_t i = 0; i < sums.size(); i++)
                store(configs[start + i], sums[i]);
        }
    }
    template <int N, int ORDER, bool COMPACT>
    void finish_memory_report(PolyspectrumBinning<N, ORDER, COMPACT> & bins) {
        auto & m = bins.statistics.memory;
        m.result_bytes = bins.result_storage_bytes();
        m.bin_metadata_bytes = bins.metadata_storage_bytes();
        m.fft_workspace_allowance_bytes = bins.options.fft_workspace_allowance_bytes.value_or(0);
        std::array<size_t *, 11> fields{&m.input_bytes,
                                        &m.result_bytes,
                                        &m.bin_metadata_bytes,
                                        &m.configuration_bytes,
                                        &m.cache_metadata_bytes,
                                        &m.shell_bytes,
                                        &m.padding_source_bytes,
                                        &m.remapping_bytes,
                                        &m.metadata_work_bytes,
                                        &m.reduction_bytes,
                                        &m.fft_workspace_allowance_bytes};
        std::array<FML::COMMUNICATION::Count, 11> values{};
        for (size_t i = 0; i < fields.size(); ++i)
            values[i] = *fields[i];
        FML::MaxArrayOverTasks(values.data(), values.size());
        int supplied = bins.options.fft_workspace_allowance_bytes.has_value();
        FML::MinOverTasks(&supplied);
        FML::COMMUNICATION::Count total = 0;
        bool valid = true;
        for (size_t i = 0; i + 1 < fields.size(); ++i)
            valid &= FML::COMMUNICATION::add_count(total, values[i], std::numeric_limits<size_t>::max());
        m.accounted_peak_bytes = size_t(total);
        m.estimated_peak_bytes.reset();
        if (supplied) {
            valid &= FML::COMMUNICATION::add_count(total, values.back(), std::numeric_limits<size_t>::max());
            if (valid)
                m.estimated_peak_bytes = size_t(total);
        }
        FML::COMMUNICATION::require_count(valid, "[polyspectrum] Memory estimate exceeds size_t");
        for (size_t i = 0; i < fields.size(); ++i)
            *fields[i] = size_t(values[i]);
    }

    template <int N, int ORDER, bool COMPACT>
    void store_permutations(PolyspectrumBinning<N, ORDER, COMPACT> & bins,
                            std::vector<double> & output,
                            std::array<int, ORDER> cfg,
                            double value) {
        if constexpr (COMPACT) {
            output[bins.get_index_from_coord(cfg)] = value;
            return;
        }
        do {
            output[bins.get_index_from_coord(cfg)] = value;
        } while (std::next_permutation(cfg.begin(), cfg.end()));
    }
} // namespace FML::CORRELATIONFUNCTIONS::detail
#endif
