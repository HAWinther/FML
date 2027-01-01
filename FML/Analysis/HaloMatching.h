#ifndef FML_ANALYSIS_HALOMATCHING_H
#define FML_ANALYSIS_HALOMATCHING_H

#include <FML/Analysis/HaloStatistics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

//=============================================================================
// Halos against those of a reference simulation with the same initial phases:
//   - counts N(> M) of both;
//   - pairs of halos that are each other's nearest neighbour within max_distance: ratio of the masses, distance and
//     velocity difference, and ratio of the velocity dispersions, in bins of the reference mass. The positions are those of the FoF halos or of the SO centers,
//     according to the mass definition; the velocities those of the SO halos if there are any;
//   - abundance matching: the mass of the reference at the same number of more massive halos, i.e. the calibration
//     M -> M_ref(n(> M)).
// Halos are few: they are collected on the root task, which does all the work.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// Keys halomatch_<name>
        struct HaloMatchingSettings {
            static constexpr const char * prefix = "halomatch_";
            std::string reference_catalogue;
            std::string mass_definition;
            std::string reference_mass_definition;
            double max_distance;
            int npart_min;
            bool remove_offset;
            std::vector<double> log10mass_edges;

            HaloMatchingSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("reference_catalogue",
                  reference_catalogue,
                  std::string(""),
                  "The halos of the reference: a file halos_z<z>.txt of this program or SimulationCode");
                f("mass_definition",
                  mass_definition,
                  std::string("fof"),
                  "fof or so (the first SO definition of each catalogue, without overlapping halos)");
                f("reference_mass_definition",
                  reference_mass_definition,
                  std::string(""),
                  "The same for the reference catalogue (empty: as mass_definition)");
                f("max_distance", max_distance, 1.0, "The largest distance of a pair (Mpc/h)");
                f("npart_min", npart_min, 20, "Halos with at least this many FoF particles (of their own simulation)");
                f("remove_offset",
                  remove_offset,
                  true,
                  "Subtract the median separation of the pairs and match again: codes put the particle lattice at "
                  "different positions in the cell, which moves the whole simulation (up to half a lattice spacing)");
                f("log10mass_edges",
                  log10mass_edges,
                  std::vector<double>{11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0},
                  "Edges of the bins in log10 of the reference mass (Msun/h)");
            }

            void validate() const {
                if (reference_catalogue.empty())
                    throw std::runtime_error("halomatch = true needs halomatch_reference_catalogue");
                if (mass_definition != "fof" and mass_definition != "so")
                    throw std::runtime_error("halomatch_mass_definition must be fof or so");
                if (not reference_mass_definition.empty() and reference_mass_definition != "fof" and
                    reference_mass_definition != "so")
                    throw std::runtime_error("halomatch_reference_mass_definition must be fof, so or empty");
                if (not(max_distance > 0.0) or npart_min < 1)
                    throw std::runtime_error("halomatch_max_distance and halomatch_npart_min must be positive");
                if (log10mass_edges.size() < 2 or
                    not std::is_sorted(log10mass_edges.begin(), log10mass_edges.end(), std::less_equal<double>()))
                    throw std::runtime_error("halomatch_log10mass_edges must be at least two increasing numbers");
            }
        };

        struct HaloMatching {
            struct Bin {
                double log10mass_lo{0.0}, log10mass_hi{0.0};
                long long int count{0}, count_ref{0};           // Halos in the bin (each by its own mass)
                long long int count_above{0}, count_above_ref{0}; // ...and above its lower edge
                long long int pairs{0};                         // Pairs, by the mass of the reference halo
                double median_mass_ratio{0.0}; // Median of M / M_ref
                double scatter{0.0};           // Half the 16-84% range of ln(M / M_ref)
                double rms_distance{0.0};      // Mpc/h
                double rms_velocity{0.0};      // rms |v - v_ref| (km/s)
                double velocity_bias{0.0};     // <v . v_ref> / <v_ref^2>
                double median_sigma_ratio{0.0}; // Median of the ratio of the velocity dispersions
                double sigma_scatter{0.0};      // Half the 16-84% range of its logarithm
                double fraction_heavy{0.0};     // Fraction of the pairs with M > 1.3 M_ref (e.g. bridged FoF halos)
                double fraction_light{0.0};     // Fraction of the pairs with M < M_ref / 1.3
            };
            std::vector<Bin> bins;
            std::vector<double> mass, mass_ref; // Sorted, heaviest first (for the abundance matching)
            double volume{0.0};                 // (Mpc/h)^3
            std::array<double, 3> offset{};     // Subtracted from the positions of the simulation (Mpc/h)
        };

        namespace detail {
            /// For each point of a the nearest one of b within r (box units, periodic); -1 if there is none
            inline std::vector<long long int>
            nearest_within(const std::vector<HaloPoint> & a, const std::vector<HaloPoint> & b, double r) {
                const int n = std::clamp(int(1.0 / r), 1, 256);
                auto cell = [&](double x) { return std::min(int(x * n), n - 1); };
                std::vector<std::vector<long long int>> cells(size_t(n) * n * n);
                auto index = [&](int i, int j, int k) { return (size_t(i) * n + j) * n + k; };
                for (size_t i = 0; i < b.size(); i++)
                    cells[index(cell(b[i].center[0]), cell(b[i].center[1]), cell(b[i].center[2]))].push_back(i);
                // The neighbour cells of c without duplicates (fewer than 3 cells per side)
                auto around = [&](int c) {
                    std::vector<int> v{(c + n - 1) % n, c, (c + 1) % n};
                    std::sort(v.begin(), v.end());
                    v.erase(std::unique(v.begin(), v.end()), v.end());
                    return v;
                };
                std::vector<long long int> result(a.size(), -1);
#ifdef USE_OMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
                for (size_t i = 0; i < a.size(); i++) {
                    double best = r * r;
                    for (int x : around(cell(a[i].center[0])))
                        for (int y : around(cell(a[i].center[1])))
                            for (int z : around(cell(a[i].center[2])))
                                for (auto j : cells[index(x, y, z)]) {
                                    double r2 = 0.0;
                                    for (int c = 0; c < 3; c++) {
                                        double d = std::fabs(a[i].center[c] - b[j].center[c]);
                                        d = std::min(d, 1.0 - d);
                                        r2 += d * d;
                                    }
                                    if (r2 <= best) {
                                        best = r2;
                                        result[i] = j;
                                    }
                                }
                }
                return result;
            }
        } // namespace detail

        /// Collective; the result is on the root task
        inline HaloMatching match_halos(const HaloPoints & points,
                                        const HaloPoints & reference,
                                        const HaloMatchingSettings & settings,
                                        const AnalysisContext & context) {
            settings.validate();
            const bool so = settings.mass_definition == "so";
            const bool so_ref =
                settings.reference_mass_definition.empty() ? so : settings.reference_mass_definition == "so";
            if ((so and not points.has_so) or (so_ref and not reference.has_so))
                throw std::runtime_error("halomatch_mass_definition = so: a catalogue has no SO masses");
            auto mass_of = [](const HaloPoint & h, bool so_mass) { return so_mass ? h.mass_so : h.mass_fof; };
            auto collect = [&](const HaloPoints & p, bool so) {
                auto mass = [&](const HaloPoint & h) { return mass_of(h, so); };
                std::vector<HaloPoint> v;
                for (const auto & h : p.halos)
                    if (h.np >= settings.npart_min and mass(h) > 0.0 and not(so and h.overlap))
                        v.push_back(h);
                v = FML::COMMUNICATION::gather_records_checked(v, false);
                if (not so)
                    for (auto & h : v)
                        std::copy(h.pos, h.pos + 3, h.center);
                // An order that does not depend on the number of tasks
                std::sort(v.begin(), v.end(), [&](const HaloPoint & a, const HaloPoint & b) {
                    return std::make_tuple(-mass(a), a.center[0], a.center[1]) <
                           std::make_tuple(-mass(b), b.center[0], b.center[1]);
                });
                return v;
            };
            auto a = collect(points, so);
            const auto b = collect(reference, so_ref);
            HaloMatching out;
            out.volume = std::pow(context.boxsize, 3);
            if (FML::ThisTask != 0)
                return out;
            for (const auto & h : a)
                out.mass.push_back(mass_of(h, so));
            for (const auto & h : b)
                out.mass_ref.push_back(mass_of(h, so_ref));
            const double r = settings.max_distance / context.boxsize;
            auto to_b = detail::nearest_within(a, b, r), to_a = detail::nearest_within(b, a, r);
            // The first pairs are cut at max_distance, so the median converges to the offset in a few rounds
            for (int round = 0; settings.remove_offset and round < 10; round++) {
                std::array<std::vector<double>, 3> d;
                for (size_t j = 0; j < b.size(); j++)
                    if (to_a[j] >= 0 and to_b[size_t(to_a[j])] == (long long int)j)
                        for (size_t c = 0; c < 3; c++) {
                            const double x = a[size_t(to_a[j])].center[c] - b[j].center[c];
                            d[c].push_back(x - std::floor(x + 0.5));
                        }
                if (d[0].empty())
                    break;
                double largest = 0.0;
                for (size_t c = 0; c < 3; c++) {
                    const auto mid = d[c].begin() + (long int)(d[c].size() / 2);
                    std::nth_element(d[c].begin(), mid, d[c].end());
                    for (auto & h : a)
                        h.center[c] = detail::wrap_unit(h.center[c] - *mid);
                    out.offset[c] += *mid * context.boxsize;
                    largest = std::max(largest, std::fabs(*mid));
                }
                to_b = detail::nearest_within(a, b, r);
                to_a = detail::nearest_within(b, a, r);
                if (largest < 1e-3 * r)
                    break;
            }
            for (size_t ibin = 0; ibin + 1 < settings.log10mass_edges.size(); ibin++) {
                HaloMatching::Bin bin;
                bin.log10mass_lo = settings.log10mass_edges[ibin];
                bin.log10mass_hi = settings.log10mass_edges[ibin + 1];
                const double lo = std::pow(10.0, bin.log10mass_lo), hi = std::pow(10.0, bin.log10mass_hi);
                for (double m : out.mass) {
                    bin.count += m >= lo and m < hi;
                    bin.count_above += m >= lo;
                }
                std::vector<double> ratio, sigma_ratio;
                double r2 = 0.0, dv2 = 0.0, vv = 0.0, v2 = 0.0;
                for (size_t j = 0; j < b.size(); j++) {
                    const double m = out.mass_ref[j];
                    bin.count_ref += m >= lo and m < hi;
                    bin.count_above_ref += m >= lo;
                    const auto i = to_a[j];
                    if (m < lo or m >= hi or i < 0 or to_b[i] != (long long int)j)
                        continue;
                    ratio.push_back(std::log(out.mass[i] / m));
                    if (a[i].sigma > 0.0 and b[j].sigma > 0.0)
                        sigma_ratio.push_back(std::log(a[i].sigma / b[j].sigma));
                    for (int c = 0; c < 3; c++) {
                        double d = std::fabs(a[i].center[c] - b[j].center[c]);
                        d = std::min(d, 1.0 - d) * context.boxsize;
                        r2 += d * d;
                        dv2 += std::pow(a[i].vel[c] - b[j].vel[c], 2);
                        vv += a[i].vel[c] * b[j].vel[c];
                        v2 += b[j].vel[c] * b[j].vel[c];
                    }
                }
                bin.pairs = (long long int)ratio.size();
                if (bin.pairs > 0) {
                    // Median of the ratio and half the 16-84% range of its logarithm
                    auto summary = [](std::vector<double> & v) {
                        std::sort(v.begin(), v.end());
                        auto quantile = [&](double q) {
                            const double x = q * double(v.size() - 1);
                            const size_t i = size_t(x);
                            return i + 1 < v.size() ? v[i] + (x - double(i)) * (v[i + 1] - v[i]) : v[i];
                        };
                        return std::make_pair(std::exp(quantile(0.5)), 0.5 * (quantile(0.84) - quantile(0.16)));
                    };
                    if (not ratio.empty()) {
                        bin.fraction_heavy =
                            double(std::count_if(ratio.begin(), ratio.end(), [](double x) { return x > std::log(1.3); })) /
                            double(ratio.size());
                        bin.fraction_light =
                            double(std::count_if(ratio.begin(), ratio.end(), [](double x) { return x < -std::log(1.3); })) /
                            double(ratio.size());
                    }
                    std::tie(bin.median_mass_ratio, bin.scatter) = summary(ratio);
                    if (not sigma_ratio.empty())
                        std::tie(bin.median_sigma_ratio, bin.sigma_scatter) = summary(sigma_ratio);
                    bin.rms_distance = std::sqrt(r2 / double(bin.pairs));
                    bin.rms_velocity = std::sqrt(dv2 / double(bin.pairs));
                    bin.velocity_bias = v2 > 0.0 ? vv / v2 : 0.0;
                }
                out.bins.push_back(bin);
            }
            return out;
        }

        inline void
        write_halo_matching(const std::string & filename, const HaloMatching & r, const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header;
                fp << "# Halos = " << r.mass.size() << ", reference = " << r.mass_ref.size() << "\n";
                fp << "# Offset (subtracted, Mpc/h) = " << r.offset[0] << " " << r.offset[1] << " " << r.offset[2] << "\n";
                fp << "#  log10M_lo  log10M_hi (reference mass, Msun/h)   N(bin)   N_ref(bin)   N(>lo)   N_ref(>lo)   "
                      "pairs   median M/M_ref   scatter of ln(M/M_ref)   rms distance (Mpc/h)   rms |v - v_ref| (km/s)   "
                      "<v.v_ref>/<v_ref^2>   median sigma/sigma_ref   scatter of ln(sigma/sigma_ref)   fraction M > 1.3 M_ref   fraction M < M_ref / 1.3\n";
                for (const auto & b : r.bins) {
                    for (double x : {b.log10mass_lo, b.log10mass_hi, double(b.count), double(b.count_ref),
                                     double(b.count_above), double(b.count_above_ref), double(b.pairs),
                                     b.median_mass_ratio, b.scatter, b.rms_distance, b.rms_velocity, b.velocity_bias,
                                     b.median_sigma_ratio, b.sigma_scatter, b.fraction_heavy, b.fraction_light})
                        fp << std::setw(15) << x << " ";
                    fp << "\n";
                }
            });
        }

        /// n(> M) from the most massive halo down in 20 steps per decade, M and M_ref with that number of halos
        inline void
        write_abundance_matching(const std::string & filename, const HaloMatching & r, const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "# N   n(>M) (h/Mpc)^3   M (Msun/h)   M_ref (Msun/h)   M_ref / M\n";
                const size_t nmax = std::min(r.mass.size(), r.mass_ref.size());
                size_t last = 0;
                for (int i = 0;; i++) {
                    const size_t n = size_t(std::llround(std::pow(10.0, i / 20.0)));
                    if (n > nmax)
                        break;
                    if (n == last)
                        continue;
                    last = n;
                    const double m = r.mass[n - 1], m_ref = r.mass_ref[n - 1];
                    for (double x : {double(n), double(n) / r.volume, m, m_ref, m_ref / m})
                        fp << std::setw(15) << x << " ";
                    fp << "\n";
                }
            });
        }
    } // namespace ANALYSIS
} // namespace FML
#endif
