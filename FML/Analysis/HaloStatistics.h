#ifndef FML_ANALYSIS_HALOSTATISTICS_H
#define FML_ANALYSIS_HALOSTATISTICS_H

#include <FML/Analysis/Comparison.h>
#include <FML/Analysis/Halos.h>
#include <FML/Global/MPICounts.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

//=============================================================================
// Statistics of halos and of the particles around them:
//   - the halo power spectrum and the halo-matter cross spectrum of samples of halos, selected by their number of
//     particles or by number density (the most massive ones);
//   - stacked radial profiles in mass bins: density, mean radial velocity, radial and tangential velocity dispersion.
// The halos are those of find_halos or of a catalogue written earlier (halos_z<z>.txt), e.g. to measure the profile of
// the neutrinos around the halos of the cold matter. Every task has all the selected halos of a profile measurement.
//=============================================================================

namespace FML {
    namespace ANALYSIS {

        /// What the statistics need of a halo. The first SO definition gives the center, radius and velocity
        struct HaloPoint {
            double pos[3];     // Center of mass of the FoF halo, box units
            double center[3];  // SO center (FoF without SO), box units
            double vel[3];     // SO velocity (FoF without SO), km/s
            double sigma;      // Velocity dispersion of one component, km/s: of the particles in the SO sphere (FoF without SO)
            double mass_fof;   // Msun/h
            double mass_so;    // Msun/h (0 without SO); of the definition in HaloMassChoice
            double radius;     // Box units: SO, or (without SO) that of 200 times the mean density for the FoF mass
            long long int np;  // Particles of the FoF halo
            long long int overlap;
        };

        /// The halos on this task
        struct HaloPoints {
            std::vector<HaloPoint> halos;
            bool has_so{false};
        };

        namespace detail {
            /// Radius (box units) of a sphere with 200 times the mean density. mass_box: mean density x box volume
            inline double radius_200m(double mass, double mass_box) {
                return std::cbrt(3.0 * mass / (4.0 * M_PI * 200.0 * mass_box));
            }
            inline double wrap_unit(double x) {
                x -= std::floor(x);
                return x < 1.0 ? x : 0.0;
            }
            /// The spheres (box units, periodic) that may contain a point: for each cell of a coarse grid those that touch it
            class SphereIndex {
              private:
                int nc{1};
                std::vector<size_t> start;
                std::vector<int> list;

              public:
                struct Range {
                    const int *first, *last;
                    const int * begin() const { return first; }
                    const int * end() const { return last; }
                };

                /// center(i): pointer to the position; radius(i)
                template <class Center, class Radius>
                SphereIndex(size_t n, Center && center, Radius && radius) {
                    double reach = 0.0;
                    for (size_t i = 0; i < n; i++)
                        reach = std::max(reach, double(radius(i)));
                    nc = std::clamp(reach > 0.0 ? int(4.0 / reach) : 1, 1, 128);
                    const double w = 1.0 / nc;
                    auto for_cells = [&](size_t ih, auto && f) {
                        const double r = radius(ih);
                        const auto * x = center(ih);
                        std::array<std::vector<std::pair<int, double>>, 3> axis; // cell and distance^2 to it
                        for (int c = 0; c < 3; c++)
                            for (int i = 0; i < nc; i++) {
                                double d = std::abs((i + 0.5) * w - x[c]);
                                d = std::max(0.0, std::min(d, 1.0 - d) - 0.5 * w);
                                if (d <= r)
                                    axis[size_t(c)].push_back({i, d * d});
                            }
                        for (auto & [i, dx] : axis[0])
                            for (auto & [j, dy] : axis[1])
                                for (auto & [k, dz] : axis[2])
                                    if (dx + dy + dz <= r * r * (1.0 + 1e-12))
                                        f((size_t(i) * nc + j) * nc + k);
                    };
                    start.assign(size_t(nc) * nc * nc + 1, 0);
                    for (size_t ih = 0; ih < n; ih++)
                        for_cells(ih, [&](size_t cell) { start[cell + 1]++; });
                    for (size_t i = 1; i < start.size(); i++)
                        start[i] += start[i - 1];
                    list.resize(start.back());
                    auto next = start;
                    for (size_t ih = 0; ih < n; ih++)
                        for_cells(ih, [&](size_t cell) { list[next[cell]++] = int(ih); });
                }

                /// The spheres to check for a position in [0, 1)
                template <class T>
                Range near(const T * x) const {
                    size_t cell = 0;
                    for (int c = 0; c < 3; c++)
                        cell = cell * size_t(nc) + size_t(std::clamp(int(double(x[c]) * nc), 0, nc - 1));
                    return {list.data() + start[cell], list.data() + start[cell + 1]};
                }
            };
            /// Mean matter density x volume (Msun/h)
            inline double mean_matter_mass(const AnalysisContext & context) {
                return context.background.Omega_m0 * 2.77536627e11 * std::pow(context.boxsize, 3);
            }
        } // namespace detail

        /// Which SO mass the statistics use (mass_so): that of a definition (empty: the first one), times the ratio
        /// interpolated in a table of so_mass_ratio_table (empty: none; constant outside its range). E.g. "100m" and the
        /// table of a converged run: an estimate of M_200m from the mass in a larger, better resolved sphere. The
        /// centers, radii, velocities and overlap flags are always those of the first definition
        struct HaloMassChoice {
            std::string definition;
            std::vector<std::array<double, 2>> table; // log10 of the mass of the definition (Msun/h), ln(ratio)

            double mass(double m) const {
                if (table.empty() or not(m > 0.0))
                    return m;
                const double x = std::log10(m);
                size_t i = 0;
                while (i < table.size() and table[i][0] <= x)
                    i++;
                double y = i == 0 ? table.front()[1] : table.back()[1];
                if (i > 0 and i < table.size())
                    y = table[i - 1][1] +
                        (x - table[i - 1][0]) / (table[i][0] - table[i - 1][0]) * (table[i][1] - table[i - 1][1]);
                return m * std::exp(y);
            }
        };

        /// The choice for the keys halo_so_definition and halo_mass_ratio_table (a file so_mass_ratio_<def>_z<z>.txt).
        /// Collective
        inline HaloMassChoice read_halo_mass_choice(const std::string & definition, const std::string & filename) {
            HaloMassChoice choice;
            choice.definition = definition;
            std::string error;
            if (not filename.empty()) {
                std::ifstream in(filename);
                std::string line;
                while (std::getline(in, line)) {
                    if (line.empty() or line[0] == '#')
                        continue;
                    std::istringstream words(line);
                    std::array<double, 2> row;
                    if (not(words >> row[0] >> row[1]) or
                        (not choice.table.empty() and not(row[0] > choice.table.back()[0]))) {
                        choice.table.clear();
                        break;
                    }
                    choice.table.push_back(row);
                }
                if (choice.table.empty())
                    error = "Cannot read the table of mass ratios " + filename + " (log10 mass increasing, ln ratio)";
            }
            throw_if_any_task_failed(error, "Reading the mass ratios");
            return choice;
        }

        /// The halos of find_halos (physical units)
        inline HaloPoints halo_points(const HaloCatalogue<3> & catalogue,
                                      const AnalysisContext & context,
                                      const HaloMassChoice & choice = {}) {
            HaloPoints out;
            out.has_so = not catalogue.so_definitions.empty();
            size_t idef = 0;
            if (not choice.definition.empty()) {
                const auto & d = catalogue.so_definitions;
                idef = size_t(std::find(d.begin(), d.end(), choice.definition) - d.begin());
                if (idef == d.size())
                    throw std::runtime_error("The halos have no SO definition [" + choice.definition + "]");
            }
            const double mass_box = catalogue.particle_mass_msunh * double(catalogue.npart_total);
            for (const auto & h : catalogue.halos) {
                HaloPoint p{};
                for (size_t c = 0; c < 3; c++) {
                    p.pos[c] = detail::wrap_unit(h.pos[c] / context.boxsize);
                    p.center[c] = out.has_so ? detail::wrap_unit(h.so_pos[c] / context.boxsize) : p.pos[c];
                    p.vel[c] = out.has_so ? h.so_vel[c] : h.vel[c];
                    const double s = out.has_so ? h.so_vel_rms[c] : h.vel_rms[c];
                    p.sigma += s * s / 3.0;
                }
                p.sigma = std::sqrt(p.sigma);
                p.mass_fof = h.mass;
                p.mass_so = out.has_so ? choice.mass(h.so_mass[idef]) : 0.0;
                p.radius = out.has_so ? h.so_radius[0] / context.boxsize : detail::radius_200m(h.mass, mass_box);
                p.np = h.np;
                p.overlap = h.so_overlap;
                out.halos.push_back(p);
            }
            return out;
        }

        /// The halos of an ascii catalogue of write_halo_catalogue_ascii, shared out over the tasks. Collective.
        /// Without SO masses the radius is that of 200 times the mean matter density of the cosmology
        inline HaloPoints read_halo_points(const std::string & filename,
                                           const AnalysisContext & context,
                                           const HaloMassChoice & choice = {}) {
            HaloPoints out;
            std::string error;
            int has_so = 0;
            std::ifstream in(filename);
            if (not in)
                error = "Cannot open the halo catalogue " + filename;
            std::string line;
            long long int row = 0;
            size_t ncol = 0;
            // The column of the mass: the header has M_<def> (Msun/h) for each definition, three columns apart
            size_t column = choice.definition.empty() ? 22 : 0;
            while (error.empty() and std::getline(in, line)) {
                if (not line.empty() and line[0] == '#' and column == 0) {
                    const auto here = line.find("  M_" + choice.definition + " (Msun/h)");
                    if (here != std::string::npos) {
                        column = 22;
                        for (auto i = line.find("  M_"); i < here; i = line.find("  M_", i + 1))
                            column += 3;
                    }
                }
                if (line.empty() or line[0] == '#')
                    continue;
                std::istringstream words(line);
                std::vector<double> v;
                for (double x; words >> x;)
                    v.push_back(x);
                if (ncol == 0) {
                    ncol = v.size();
                    // np, mass, pos, vel, vel_rms (11); with SO: pos, vel, vel_rms, truncated, overlap, (M, R, N) ...
                    has_so = ncol >= 25;
                }
                if (v.size() != ncol or ncol < 11) {
                    error = "Unexpected number of columns in the halo catalogue " + filename;
                    break;
                }
                if (row++ % FML::NTasks != FML::ThisTask)
                    continue;
                HaloPoint p{};
                for (size_t c = 0; c < 3; c++) {
                    p.pos[c] = detail::wrap_unit(v[2 + c] / context.boxsize);
                    p.center[c] = has_so ? detail::wrap_unit(v[11 + c] / context.boxsize) : p.pos[c];
                    p.vel[c] = has_so ? v[14 + c] : v[5 + c];
                    const double s = has_so ? v[17 + c] : v[8 + c];
                    p.sigma += s * s / 3.0;
                }
                p.sigma = std::sqrt(p.sigma);
                p.np = (long long int)v[0];
                p.mass_fof = v[1];
                if (has_so and (column == 0 or column >= v.size())) {
                    error = "The halo catalogue " + filename + " has no SO definition [" + choice.definition + "]";
                    break;
                }
                p.mass_so = has_so ? choice.mass(v[column]) : 0.0;
                p.radius = has_so ? v[23] / context.boxsize :
                                    detail::radius_200m(v[1], detail::mean_matter_mass(context));
                p.overlap = has_so ? (long long int)v[21] : 0;
                out.halos.push_back(p);
            }
            throw_if_any_task_failed(error, "Reading the halo catalogue");
            FML::MaxOverTasks(&has_so);
            out.has_so = has_so;
            return out;
        }

        //=============================================================================
        // Halo power spectra
        //=============================================================================

        /// Keys halopofk_<name>
        struct HaloPowerSpectrumSettings {
            static constexpr const char * prefix = "halopofk_";
            int nmesh;
            bool interlacing;
            std::string density_assignment_method;
            int nbins;
            bool log_binning;
            std::vector<int> npart_min;
            std::vector<double> number_density;
            std::string mass_definition;

            HaloPowerSpectrumSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("nmesh", nmesh, 256, "Grid size");
                f("interlacing", interlacing, true, "Use interlaced grids to reduce aliasing");
                f("density_assignment_method",
                  density_assignment_method,
                  std::string("PCS"),
                  "Density assignment method (NGP, CIC, TSC, PCS, PQS)");
                f("nbins", nbins, 0, "Number of k-bins (0: nmesh/2 linear bins of width 2pi/Box from 2pi/Box)");
                f("log_binning", log_binning, false, "Logarithmic bins (nbins > 0) from 2pi/Box to the Nyquist k");
                f("npart_min", npart_min, std::vector<int>{}, "Samples: FoF halos with at least this many particles");
                f("number_density",
                  number_density,
                  std::vector<double>{},
                  "Samples: the most massive halos with this number density in (h/Mpc)^3 (halos with the same mass as "
                  "the last one are all included)");
                f("mass_definition",
                  mass_definition,
                  std::string("fof"),
                  "The mass for number_density: fof or so (the first of fof_so_definitions, without overlapping halos, at "
                  "the SO centers)");
            }

            void validate() const {
                detail::validate_spectrum_settings(prefix, nmesh, nbins, density_assignment_method);
                if (npart_min.empty() and number_density.empty())
                    throw std::runtime_error("halopofk = true needs halopofk_npart_min or halopofk_number_density");
                for (int n : npart_min)
                    if (n < 1)
                        throw std::runtime_error("halopofk_npart_min must be positive");
                for (double n : number_density)
                    if (not(n > 0.0))
                        throw std::runtime_error("halopofk_number_density must be positive");
                if (mass_definition != "fof" and mass_definition != "so")
                    throw std::runtime_error("halopofk_mass_definition must be fof or so");
            }
        };

        struct HaloPowerSpectrumSample {
            std::string selection;
            long long int nhalos{0};
            double shotnoise{0.0}; // V / nhalos, (Mpc/h)^3
            FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> pofk{1}, pofk_cross{1}; // Shot noise not subtracted
        };

        struct HaloPowerSpectra {
            FML::CORRELATIONFUNCTIONS::PowerSpectrumBinning<3> pofk_matter{1};
            double shotnoise_matter{0.0};
            std::vector<HaloPowerSpectrumSample> samples;
        };

        /// The spectra of the samples and their cross spectra with the particles. Collective
        template <class P>
        HaloPowerSpectra measure_halo_power_spectra(P * part,
                                                    size_t npart,
                                                    const HaloPoints & points,
                                                    const HaloPowerSpectrumSettings & settings,
                                                    const AnalysisContext & context) {
            settings.validate();
            const bool so = settings.mass_definition == "so";
            if (so and not points.has_so)
                throw std::runtime_error("halopofk_mass_definition = so: the halos have no SO masses");
            const double volume = std::pow(context.boxsize, 3);
            const std::array<double, 3> no_offset{};
            HaloPowerSpectra out;

            struct Selection {
                std::string text;
                std::vector<detail::ComparisonParticle> halos;
                long long int count{0};
            };
            std::vector<Selection> selections;
            // At the position of the FoF halo, or (samples by SO mass) at the SO center
            auto select = [&](const std::string & text, bool at_center, auto && keep) {
                Selection s;
                s.text = text;
                for (const auto & h : points.halos)
                    if (keep(h)) {
                        const auto & x = at_center ? h.center : h.pos;
                        s.halos.push_back({{x[0], x[1], x[2]}, 1.0});
                    }
                s.count = (long long int)s.halos.size();
                FML::SumOverTasks(&s.count);
                selections.push_back(std::move(s));
            };
            for (int n : settings.npart_min)
                select("np >= " + std::to_string(n), false, [&](const HaloPoint & h) { return h.np >= n; });
            if (not settings.number_density.empty()) {
                std::vector<double> mass;
                for (const auto & h : points.halos)
                    if (not so or not h.overlap)
                        mass.push_back(so ? h.mass_so : h.mass_fof);
                mass = FML::COMMUNICATION::gather_records_checked(mass, true);
                std::sort(mass.begin(), mass.end(), std::greater<double>());
                for (double n : settings.number_density) {
                    const auto want = std::llround(n * volume);
                    if (want < 1 or want > (long long int)mass.size())
                        throw std::runtime_error("halopofk_number_density = " + std::to_string(n) + " needs " +
                                                 std::to_string(want) + " halos, the catalogue has " +
                                                 std::to_string(mass.size()));
                    const double Mmin = mass[size_t(want - 1)];
                    std::ostringstream text;
                    text << settings.mass_definition << " mass >= " << Mmin << " Msun/h (n = " << n << ")";
                    select(text.str(), so, [&](const HaloPoint & h) {
                        return so ? not h.overlap and h.mass_so >= Mmin : h.mass_fof >= Mmin;
                    });
                }
            }

            const auto matter = detail::shifted_density_fourier(part, npart, no_offset, settings, out.shotnoise_matter);
            out.shotnoise_matter *= volume;
            const auto binning = detail::make_binning<3>(settings.nmesh, settings.nbins, settings.log_binning);
            out.pofk_matter = binning;
            FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(matter, out.pofk_matter);
            out.pofk_matter.scale(context.boxsize);
            for (auto & s : selections) {
                HaloPowerSpectrumSample r;
                r.selection = s.text;
                r.nhalos = s.count;
                r.pofk = r.pofk_cross = binning;
                if (s.count > 0) {
                    const auto delta =
                        detail::shifted_density_fourier(s.halos.data(), s.halos.size(), no_offset, settings, r.shotnoise);
                    r.shotnoise = volume / double(s.count);
                    FML::CORRELATIONFUNCTIONS::bin_up_power_spectrum<3>(delta, r.pofk);
                    FML::CORRELATIONFUNCTIONS::bin_up_cross_power_spectrum<3>(delta, matter, r.pofk_cross);
                    r.pofk.scale(context.boxsize);
                    r.pofk_cross.scale(context.boxsize);
                }
                out.samples.push_back(std::move(r));
            }
            return out;
        }

        /// k (h/Mpc), modes, P_mm (shot noise not subtracted), and for each sample P_hh (1/n subtracted) and P_hm
        inline void write_halo_power_spectra(const std::string & filename,
                                             const HaloPowerSpectra & r,
                                             const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header << "# Matter shot noise (not subtracted) (Mpc/h)^3 = " << r.shotnoise_matter << "\n";
                for (size_t i = 0; i < r.samples.size(); i++)
                    fp << "# Sample " << i << ": " << r.samples[i].selection << ", halos = " << r.samples[i].nhalos
                       << ", shot noise (subtracted from P_hh) (Mpc/h)^3 = " << r.samples[i].shotnoise << "\n";
                fp << "#  k (h/Mpc)   modes   P_mm (Mpc/h)^3   then for each sample: P_hh   P_hm (Mpc/h)^3\n";
                for (int i = 0; i < r.pofk_matter.n; i++) {
                    auto col = [&](double v) { fp << std::setw(18) << v << " "; };
                    col(r.pofk_matter.kbin[i]);
                    col(r.pofk_matter.count[i]);
                    col(r.pofk_matter.pofk[i]);
                    for (const auto & s : r.samples) {
                        col(s.nhalos > 0 ? s.pofk.pofk[i] - s.shotnoise : 0.0);
                        col(s.pofk_cross.pofk[i]);
                    }
                    fp << "\n";
                }
            });
        }

        //=============================================================================
        // Halo profiles
        //=============================================================================

        /// Keys haloprofile_<name>
        struct HaloProfileSettings {
            static constexpr const char * prefix = "haloprofile_";
            std::vector<double> log10mass_edges;
            std::string mass_definition;
            std::string radius_unit;
            double rmin, rmax;
            int nbins;

            HaloProfileSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("log10mass_edges",
                  log10mass_edges,
                  std::vector<double>{12.0, 13.0, 14.0, 15.0},
                  "Edges of the mass bins, log10 of the mass in Msun/h");
                f("mass_definition",
                  mass_definition,
                  std::string("fof"),
                  "The mass for the bins: fof or so (the first of fof_so_definitions)");
                f("radius_unit",
                  radius_unit,
                  std::string("r200m"),
                  "r200m: radii in units of the radius of the halo (first SO definition; without SO that of 200 times "
                  "the mean density for the FoF mass), or mpch");
                f("rmin", rmin, 0.05, "Inner edge of the first radial bin");
                f("rmax", rmax, 4.0, "Outer edge of the last radial bin");
                f("nbins", nbins, 20, "Number of logarithmic radial bins");
            }

            void validate() const {
                if (log10mass_edges.size() < 2 or not std::is_sorted(log10mass_edges.begin(), log10mass_edges.end()))
                    throw std::runtime_error("haloprofile_log10mass_edges must be two or more increasing numbers");
                if (mass_definition != "fof" and mass_definition != "so")
                    throw std::runtime_error("haloprofile_mass_definition must be fof or so");
                if (radius_unit != "r200m" and radius_unit != "mpch")
                    throw std::runtime_error("haloprofile_radius_unit must be r200m or mpch");
                if (not(rmin > 0.0) or not(rmax > rmin) or nbins < 1)
                    throw std::runtime_error("haloprofile: need 0 < rmin < rmax and nbins > 0");
            }
        };

        struct HaloProfile {
            double log10mass_min{0.0}, log10mass_max{0.0};
            long long int nhalos{0};
            double mean_mass{0.0};   // Msun/h
            double mean_radius{0.0}; // Mpc/h
            // Per radial bin
            std::vector<double> density;       // In units of the mean density of the particles, mean over the halos
            std::vector<double> density_error; // Error of this mean from the scatter between the halos
            std::vector<double> v_radial, sigma_radial, sigma_tangential; // km/s relative to the halo; one component
            std::vector<double> npart;
        };

        struct HaloProfiles {
            std::string radius_unit;
            std::vector<double> edges;
            std::vector<HaloProfile> bins;
        };

        /// Stacked profiles of the particles around the halos (halos with the overlap flag are left out). Collective
        template <class P>
        HaloProfiles measure_halo_profiles(P * part,
                                           size_t npart,
                                           const HaloPoints & points,
                                           const HaloProfileSettings & settings,
                                           const AnalysisContext & context) {
            settings.validate();
            const bool so = settings.mass_definition == "so", scaled = settings.radius_unit == "r200m";
            if (so and not points.has_so)
                throw std::runtime_error("haloprofile_mass_definition = so: the halos have no SO masses");
            const size_t nr = size_t(settings.nbins), nm = settings.log10mass_edges.size() - 1;
            HaloProfiles out;
            out.radius_unit = settings.radius_unit;
            const double dlog = std::log(settings.rmax / settings.rmin) / double(nr);
            for (size_t i = 0; i <= nr; i++)
                out.edges.push_back(settings.rmin * std::exp(dlog * double(i)));

            struct Target {
                double x[3], vel[3], unit, mass;
                long long int bin;
            };
            std::vector<Target> halos;
            for (const auto & h : points.halos) {
                const double m = so ? h.mass_so : h.mass_fof;
                if (h.overlap or not(m > 0.0) or not(h.radius > 0.0))
                    continue;
                const auto & e = settings.log10mass_edges;
                const auto bin = std::upper_bound(e.begin(), e.end(), std::log10(m)) - e.begin() - 1;
                if (bin < 0 or bin >= (long long int)nm)
                    continue;
                Target t;
                for (int c = 0; c < 3; c++) {
                    t.x[c] = h.center[c];
                    t.vel[c] = h.vel[c];
                }
                t.unit = scaled ? h.radius : 1.0 / context.boxsize;
                t.mass = m;
                t.bin = bin;
                halos.push_back(t);
            }
            halos = FML::COMMUNICATION::gather_records_checked(halos, true);

            out.bins.resize(nm);
            double reach = 0.0;
            for (const auto & h : halos) {
                auto & b = out.bins[size_t(h.bin)];
                b.nhalos++;
                b.mean_mass += h.mass;
                b.mean_radius += h.unit * context.boxsize;
                reach = std::max(reach, h.unit * settings.rmax);
            }
            if (reach >= 0.5)
                throw std::runtime_error("haloprofile_rmax reaches more than half the box");

            const detail::SphereIndex spheres(
                halos.size(),
                [&](size_t i) { return halos[i].x; },
                [&](size_t i) { return halos[i].unit * settings.rmax; });

            constexpr size_t nsum = 5; // mass, m v_r, m v_r^2, m v_t^2, particles
            std::vector<double> stack(nm * nr * nsum, 0.0), mass_shell(halos.size() * nr, 0.0);
            double total_mass = 0.0;
            const double logrmin = std::log(settings.rmin);
#ifdef USE_OMP
#pragma omp parallel
#endif
            {
                std::vector<double> mine(stack.size(), 0.0);
                double mymass = 0.0;
#ifdef USE_OMP
#pragma omp for schedule(dynamic, 4096)
#endif
                for (size_t ip = 0; ip < npart; ip++) {
                    const auto * x = FML::PARTICLE::GetPos(part[ip]);
                    const auto * v = FML::PARTICLE::GetVel(part[ip]);
                    const double m = FML::PARTICLE::GetMass(part[ip]);
                    mymass += m;
                    for (const int ih : spheres.near(x)) {
                        const auto & h = halos[size_t(ih)];
                        double d[3], r2 = 0.0;
                        for (int c = 0; c < 3; c++) {
                            d[c] = double(x[c]) - h.x[c];
                            d[c] -= std::floor(d[c] + 0.5);
                            r2 += d[c] * d[c];
                        }
                        const double r = std::sqrt(r2), s = r / h.unit;
                        if (not(s >= settings.rmin) or s >= settings.rmax)
                            continue;
                        const size_t ir = std::min(nr - 1, size_t(std::max(0.0, (std::log(s) - logrmin) / dlog)));
                        double vr = 0.0, v2 = 0.0;
                        for (int c = 0; c < 3; c++) {
                            const double u = double(v[c]) * context.velocity_to_kms - h.vel[c];
                            vr += u * d[c] / r;
                            v2 += u * u;
                        }
                        double * q = &mine[(size_t(h.bin) * nr + ir) * nsum];
                        q[0] += m;
                        q[1] += m * vr;
                        q[2] += m * vr * vr;
                        q[3] += m * std::max(0.0, v2 - vr * vr);
                        q[4] += 1.0;
#ifdef USE_OMP
#pragma omp atomic
#endif
                        mass_shell[size_t(ih) * nr + ir] += m;
                    }
                }
#ifdef USE_OMP
#pragma omp critical
#endif
                {
                    total_mass += mymass;
                    for (size_t i = 0; i < stack.size(); i++)
                        stack[i] += mine[i];
                }
            }
            FML::SumOverTasks(&total_mass);
            FML::SumArrayOverTasks(stack.data(), int(stack.size()));
            // (in parts: the number of halos x radial bins may be large)
            for (size_t i = 0; i < mass_shell.size(); i += size_t(1) << 24)
                FML::SumArrayOverTasks(mass_shell.data() + i, int(std::min(mass_shell.size() - i, size_t(1) << 24)));

            std::vector<double> sum(nm * nr, 0.0), sum2(nm * nr, 0.0);
            for (size_t ih = 0; ih < halos.size(); ih++)
                for (size_t ir = 0; ir < nr; ir++) {
                    const double volume = 4.0 * M_PI / 3.0 * std::pow(halos[ih].unit, 3) *
                                          (std::pow(out.edges[ir + 1], 3) - std::pow(out.edges[ir], 3));
                    const double density = mass_shell[ih * nr + ir] / (volume * total_mass);
                    sum[size_t(halos[ih].bin) * nr + ir] += density;
                    sum2[size_t(halos[ih].bin) * nr + ir] += density * density;
                }
            for (size_t im = 0; im < nm; im++) {
                auto & b = out.bins[im];
                b.log10mass_min = settings.log10mass_edges[im];
                b.log10mass_max = settings.log10mass_edges[im + 1];
                const double n = double(std::max(b.nhalos, 1LL));
                b.mean_mass /= n;
                b.mean_radius /= n;
                for (size_t ir = 0; ir < nr; ir++) {
                    const double * q = &stack[(im * nr + ir) * nsum];
                    const double mean = sum[im * nr + ir] / n;
                    b.density.push_back(mean);
                    b.density_error.push_back(
                        n > 1.0 ? std::sqrt(std::max(0.0, sum2[im * nr + ir] / n - mean * mean) / (n - 1.0)) : 0.0);
                    const double vr = q[0] > 0.0 ? q[1] / q[0] : 0.0;
                    b.v_radial.push_back(vr);
                    b.sigma_radial.push_back(q[0] > 0.0 ? std::sqrt(std::max(0.0, q[2] / q[0] - vr * vr)) : 0.0);
                    b.sigma_tangential.push_back(q[0] > 0.0 ? std::sqrt(0.5 * q[3] / q[0]) : 0.0);
                    b.npart.push_back(q[4]);
                }
            }
            return out;
        }

        inline void
        write_halo_profiles(const std::string & filename, const HaloProfiles & r, const std::string & header = "") {
            write_on_root(filename, [&](std::ostream & fp) {
                fp << header;
                for (size_t i = 0; i < r.bins.size(); i++)
                    fp << "# Bin " << i << ": log10 M = " << r.bins[i].log10mass_min << " to " << r.bins[i].log10mass_max
                       << ", halos = " << r.bins[i].nhalos << ", mean mass (Msun/h) = " << r.bins[i].mean_mass
                       << ", mean radius unit (Mpc/h) = " << r.bins[i].mean_radius << "\n";
                fp << "# Velocities in km/s relative to the halo; sigma_t is one tangential component\n"
                   << "#  bin   r_min   r_max (" << (r.radius_unit == "mpch" ? "Mpc/h" : "radius of the halo")
                   << ")   rho/mean   error   v_r   sigma_r   sigma_t   particles\n";
                for (size_t i = 0; i < r.bins.size(); i++)
                    for (size_t j = 0; j + 1 < r.edges.size(); j++) {
                        const auto & b = r.bins[i];
                        fp << std::setw(4) << i;
                        for (double v : {r.edges[j],
                                         r.edges[j + 1],
                                         b.density[j],
                                         b.density_error[j],
                                         b.v_radial[j],
                                         b.sigma_radial[j],
                                         b.sigma_tangential[j],
                                         b.npart[j]})
                            fp << " " << std::setw(17) << v;
                        fp << "\n";
                    }
            });
        }

    } // namespace ANALYSIS
} // namespace FML
#endif
