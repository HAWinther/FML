#ifndef FML_FIELD_LEVEL_EULERIAN_BIAS_H
#define FML_FIELD_LEVEL_EULERIAN_BIAS_H

#include <FML/FFTWGrid/GridInterface.h>
#include <FML/Global/MPICounts.h>
#include <array>
#include <limits>
#include <stdexcept>

namespace FML::FIELDLEVEL::EULERIAN {
    enum class BandGeometry { Sphere, Cube };

    // Physical wavenumbers; strict boundary. DC and every Nyquist plane are excluded.
    struct SharpKBand {
        double cutoff;
        BandGeometry geometry = BandGeometry::Sphere;
        bool contains(const std::array<int, 3> & n, double boxsize, int mesh) const {
            double n2 = 0, largest = 0;
            for (int v : n) {
                if (mesh % 2 == 0 && std::abs(v) == mesh / 2)
                    return false;
                n2 += double(v) * v;
                largest = std::max(largest, double(std::abs(v)));
            }
            const double radius = geometry == BandGeometry::Sphere ? std::sqrt(n2) : largest;
            return n2 > 0 && 2 * M_PI * radius / boxsize < cutoff;
        }
    };

    // A local real field is ordered exactly as Grid::get_real_range(), without ghosts.
    // All public operations are collective on FML::communicator, with replicated configuration.
    // Input: evolved matter overdensity. Output: Eulerian (not advected Lagrangian) operators.
    // Order 2: delta, delta^2, K^2, laplacian delta. Order 3 adds the four cubic operators of the Eulerian basis,
    // all built from the band-filtered evolved delta and K_ij = (d_i d_j / d^2 - delta_ij / 3) delta:
    //   delta^3, delta K^2, tr K^3 = K_ij K_jk K_ki, and
    //   O_td = 8/21 K_ij D_ij [delta^2 - 3/2 K^2],  D_ij = d_i d_j / d^2 - delta_ij / 3 (no band cut on D_ij),
    // the Eulerian form of the time-derivative / Gamma_3 operator (Mirbabayi, Schmidt & Zaldarriaga 2015).
    // No factorials, no renormalization counterterms (e.g. delta^3 - 3 sigma^2 delta: degenerate with b_delta).
    // Products of three band-limited fields reach 3 Lambda; with Lambda <= k_Nyquist / 2 (the constructor
    // requirement) their aliases land at |k_i| >= 2 k_N - 3 Lambda >= Lambda, outside every likelihood band.
    template <class Grid = FML::GRID::FFTWGrid<3>, int Order = 2>
    class EulerianBias {
        static_assert(Order == 2 || Order == 3, "Eulerian bias order must be 2 or 3");
        static_assert(std::tuple_size<decltype(std::declval<const Grid &>().get_fourier_integer_wavevector_from_index(
                              0))>::value == 3,
                      "Eulerian bias requires a three-dimensional grid");

      public:
        static constexpr size_t size = Order == 2 ? 4 : 8;
        using Field = std::vector<double>;
        using Columns = std::array<Field, size>;
        using ComplexType = FML::GRID::ComplexType;
        using Spectrum = std::vector<ComplexType>;
        enum Column { Density, DensitySquared, TidalSquared, Laplacian, DensityCubed, DensityTidal, TidalCubed, TimeDerivative };
        static constexpr double time_derivative_norm = 8. / 21;

      private:
        const double boxsize_;
        const SharpKBand band_;
        const int mesh_;
        const size_t cells_;
        const std::array<std::array<int, 2>, 3> ranges_;
        static constexpr int pairs_[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        static void require(bool ok, const char * message) {
            int bad = !ok;
            FML::MaxOverTasks(&bad);
            if (bad)
                throw std::invalid_argument(message);
        }
        static std::array<std::array<int, 2>, 3> ranges(const Grid & grid) {
            std::array<std::array<int, 2>, 3> out;
            for (int d = 0; d < 3; ++d) {
                auto r = grid.get_local_range(d);
                out[d] = {int(r[0]), int(r[1])};
            }
            return out;
        }
        static size_t cells(const Grid & grid) {
            size_t n = 0;
            for (auto i : grid.get_real_range()) {
                (void)i;
                ++n;
            }
            return n;
        }
        void validate(const Field & f) const {
            bool ok = f.size() == cells_;
            for (double v : f)
                ok &= std::isfinite(v);
            require(ok, "[EulerianBias] Invalid local field size or nonfinite value");
        }
        Field allocate() const {
            Field f;
            FML::COMMUNICATION::collective_try([&] { f.resize(cells_); }, "[EulerianBias] Allocate local field");
            return f;
        }
        double mean(const Field & f) const {
            double s = 0;
            for (double v : f)
                s += v;
            FML::SumOverTasks(&s);
            return s / (double(mesh_) * mesh_ * mesh_);
        }
        Field centered(const Field & f) const {
            auto out = allocate();
            std::copy(f.begin(), f.end(), out.begin());
            double m = mean(f);
            for (double & v : out)
                v -= m;
            return out;
        }

      public:
        struct Workspace {
            friend class EulerianBias;

          private:
            const EulerianBias * owner;
            Grid scratch;
            Columns columns;
            std::array<Field, 6> tidal;
            std::array<Field, 6> td; // Order 3: D_ij [delta^2 - 3/2 K^2] (unfiltered)
            Field tidal_raw;         // Order 3: uncentered K^2
            Spectrum spectrum, sum;  // local Fourier coefficients (get_fourier_range order)
            bool valid = false;
            Workspace(const EulerianBias * o, const Grid & prototype)
                : owner(o), scratch(make_grid_like(prototype, o->mesh_, 0, 0)) {}

          public:
            Workspace(Workspace && other) noexcept
                : owner(std::exchange(other.owner, nullptr)), scratch(std::move(other.scratch)),
                  columns(std::move(other.columns)), tidal(std::move(other.tidal)), td(std::move(other.td)),
                  tidal_raw(std::move(other.tidal_raw)), spectrum(std::move(other.spectrum)),
                  sum(std::move(other.sum)), valid(std::exchange(other.valid, false)) {}
            Workspace(const Workspace &) = delete;
        };

      private:
        void check(const Workspace & w) const { require(w.owner == this, "[EulerianBias] Foreign workspace"); }
        // Fourier multipliers (band mask times kernel) per local Fourier index, tabulated once in the constructor.
        // Real, even multipliers and the sharp band are self-adjoint under the global cell dot product.
        enum Multiplier { Identity, Laplacian_, Tidal0, TidalUnfiltered0 = Tidal0 + 6, multipliers = TidalUnfiltered0 + 6 };
        std::array<std::vector<double>, multipliers> mult_;
        // Each input is transformed once (forward) and each output once (inverse): the operators that share an
        // input (delta for delta, lap delta, K_ij; X for the six D_ij X) share one r2c, and the reverse sums all
        // filtered terms in Fourier space before a single c2r.
        void forward(const Field & f, Workspace & w, Spectrum & out) const {
            size_t q = 0;
            for (auto i : w.scratch.get_real_range())
                w.scratch.set_real_from_index(i, f[q++]);
            w.scratch.set_grid_status_real(true);
            w.scratch.fftw_r2c();
            out.resize(mult_[Identity].size());
            q = 0;
            for (auto i : w.scratch.get_fourier_range())
                out[q++] = w.scratch.get_fourier_from_index(i);
        }
        // sum += multiplier * FFT(f)
        void accumulate(const Field & f, int multiplier, Workspace & w) const {
            const auto & m = mult_[multiplier];
            size_t q = 0;
            for (auto i : w.scratch.get_real_range())
                w.scratch.set_real_from_index(i, f[q++]);
            w.scratch.set_grid_status_real(true);
            w.scratch.fftw_r2c();
            q = 0;
            for (auto i : w.scratch.get_fourier_range()) {
                w.sum[q] += w.scratch.get_fourier_from_index(i) * FML::GRID::FloatType(m[q]);
                ++q;
            }
        }
        // Inverse of spectrum * multiplier (multiplier < 0: the spectrum as is).
        Field inverse(const Spectrum & s, int multiplier, Workspace & w) const {
            size_t q = 0;
            for (auto i : w.scratch.get_fourier_range()) {
                w.scratch.set_fourier_from_index(
                    i, multiplier < 0 ? s[q] : s[q] * FML::GRID::FloatType(mult_[multiplier][q]));
                ++q;
            }
            w.scratch.set_grid_status_real(false);
            w.scratch.fftw_c2r();
            Field out = allocate();
            q = 0;
            for (auto i : w.scratch.get_real_range())
                out[q++] = w.scratch.get_real_from_index(i);
            return out;
        }
        Field inverse_sum(Workspace & w) const {
            auto out = inverse(w.sum, -1, w);
            w.sum.assign(w.sum.size(), ComplexType(0));
            return out;
        }
        double tidal_kernel(const std::array<int, 3> & n, int a) const {
            double n2 = 0;
            for (int v : n)
                n2 += double(v) * v;
            return double(n[pairs_[a][0]]) * n[pairs_[a][1]] / n2 - (a < 3 ? 1. / 3 : 0.);
        }
        double laplacian_kernel(const std::array<int, 3> & n) const {
            double n2 = 0;
            for (int v : n)
                n2 += double(v) * v;
            return -std::pow(2 * M_PI / boxsize_, 2) * n2;
        }

        // All modes except DC and the Nyquist planes (the unfiltered D_ij of O_td).
        static constexpr SharpKBand unfiltered_{std::numeric_limits<double>::infinity(), BandGeometry::Cube};
        // (K K)_a for the six symmetric components a = 00, 11, 22, 01, 02, 12 at cell q.
        static double tidal_product(const std::array<Field, 6> & t, size_t q, int a) {
            const double k00 = t[0][q], k11 = t[1][q], k22 = t[2][q], k01 = t[3][q], k02 = t[4][q], k12 = t[5][q];
            switch (a) {
                case 0: return k00 * k00 + k01 * k01 + k02 * k02;
                case 1: return k01 * k01 + k11 * k11 + k12 * k12;
                case 2: return k02 * k02 + k12 * k12 + k22 * k22;
                case 3: return k00 * k01 + k01 * k11 + k02 * k12;
                case 4: return k00 * k02 + k01 * k12 + k02 * k22;
                default: return k01 * k02 + k11 * k12 + k12 * k22;
            }
        }

      public:
        EulerianBias(const Grid & prototype, double boxsize, SharpKBand matter_band)
            : boxsize_(boxsize), band_(matter_band), mesh_(prototype.get_nmesh()), cells_(cells(prototype)),
              ranges_(ranges(prototype)) {
            static_assert(FML::GRID::has_fourier_grid_interface<Grid>::value, "Fourier grid required");
            require(prototype.get_ndim() == 3 && mesh_ >= 4 && std::isfinite(boxsize_) && boxsize_ > 0 &&
                        std::isfinite(band_.cutoff) && band_.cutoff > 0 &&
                        (band_.geometry == BandGeometry::Sphere || band_.geometry == BandGeometry::Cube),
                    "[EulerianBias] Invalid mesh, boxsize or matter band");
            // Conservative padding: all quadratic product modes fit strictly below Nyquist.
            require(band_.cutoff <= M_PI * mesh_ / (2 * boxsize_),
                    "[EulerianBias] Matter cutoff requires a larger product mesh");
#ifdef USE_MPI
            double v[4] = {boxsize_, band_.cutoff, double(band_.geometry == BandGeometry::Cube), double(mesh_)};
            double lo[4], hi[4];
            MPI_Allreduce(v, lo, 4, MPI_DOUBLE, MPI_MIN, FML::communicator);
            MPI_Allreduce(v, hi, 4, MPI_DOUBLE, MPI_MAX, FML::communicator);
            require(std::equal(lo, lo + 4, hi), "[EulerianBias] Configuration differs across ranks");
#endif
            for (auto i : prototype.get_fourier_range()) {
                const auto n = prototype.get_fourier_integer_wavevector_from_index(i);
                const bool in = band_.contains(n, boxsize_, mesh_), all = unfiltered_.contains(n, boxsize_, mesh_);
                mult_[Identity].push_back(in ? 1. : 0.);
                mult_[Laplacian_].push_back(in ? laplacian_kernel(n) : 0.);
                for (int a = 0; a < 6; ++a) {
                    mult_[Tidal0 + a].push_back(in ? tidal_kernel(n, a) : 0.);
                    mult_[TidalUnfiltered0 + a].push_back(all ? tidal_kernel(n, a) : 0.);
                }
            }
        }
        // The prototype must have the same real-space domain/layout as the constructor's grid.
        Workspace workspace(const Grid & prototype) const {
            require(prototype.get_nmesh() == mesh_ && ranges(prototype) == ranges_,
                    "[EulerianBias] Workspace prototype mismatch");
            return Workspace(this, prototype);
        }
        const Columns & columns(const Workspace & w) const {
            check(w);
            require(w.valid, "[EulerianBias] Columns require a successful evaluate");
            return w.columns;
        }
        // No factor 1/2 in delta^2; K^2 sums all nine tensor entries.
        // Laplacian uses physical length units, so its bias coefficient has units length^2.
        const Columns & evaluate(const Field & matter, Workspace & w) const {
            check(w);
            w.valid = false;
            validate(matter);
            forward(matter, w, w.spectrum);
            return evaluate_spectrum(w);
        }
        // Same, from the matter overdensity in Fourier space: a grid with the constructor's layout whose Fourier
        // coefficients are those of the real field (FML convention), so no forward transform is needed.
        const Columns & evaluate_fourier(const Grid & matter, Workspace & w) const {
            check(w);
            w.valid = false;
            require(matter.get_nmesh() == mesh_ && ranges(matter) == ranges_, "[EulerianBias] Fourier input layout mismatch");
            w.spectrum.resize(mult_[Identity].size());
            size_t q = 0;
            bool ok = true;
            for (auto i : matter.get_fourier_range()) {
                w.spectrum[q] = matter.get_fourier_from_index(i);
                ok &= std::isfinite(w.spectrum[q].real()) && std::isfinite(w.spectrum[q].imag());
                ++q;
            }
            require(ok, "[EulerianBias] Nonfinite Fourier input");
            return evaluate_spectrum(w);
        }
        // Transpose Jacobian of all columns at the latest successful evaluate().
        // Cotangents are local real-cell derivatives; no Fourier/volume factors are implicit.
        Field pullback(const Columns & cotangent, Workspace & w) const {
            pullback_sum(cotangent, w);
            Field result = inverse_sum(w);
            validate(result);
            return result;
        }
        // Same, left in Fourier space: writes the Fourier coefficients of pullback() into `out` (same layout).
        void pullback_fourier(const Columns & cotangent, Workspace & w, Grid & out) const {
            require(out.get_nmesh() == mesh_ && ranges(out) == ranges_, "[EulerianBias] Fourier output layout mismatch");
            pullback_sum(cotangent, w);
            size_t q = 0;
            bool ok = true;
            for (auto i : out.get_fourier_range()) {
                ok &= std::isfinite(w.sum[q].real()) && std::isfinite(w.sum[q].imag());
                out.set_fourier_from_index(i, w.sum[q++]);
            }
            out.set_grid_status_real(false);
            w.sum.assign(w.sum.size(), ComplexType(0));
            require(ok, "[EulerianBias] Nonfinite pullback");
        }

      private:
        // K_22 = -K_00 - K_11 (the diagonal kernels n_i^2/n^2 - 1/3 sum to zero on every mode), likewise D_22.
        void trace_free_22(std::array<Field, 6> & k) const {
            FML::COMMUNICATION::collective_try([&] { k[2].resize(cells_); }, "[EulerianBias] Allocate tidal column");
            for (size_t q = 0; q < cells_; ++q)
                k[2][q] = -(k[0][q] + k[1][q]);
        }
        const Columns & evaluate_spectrum(Workspace & w) const {
            auto & c = w.columns;
            c[Density] = inverse(w.spectrum, Identity, w);
            c[Laplacian] = inverse(w.spectrum, Laplacian_, w);
            for (int a : {0, 1, 3, 4, 5})
                w.tidal[a] = inverse(w.spectrum, Tidal0 + a, w);
            trace_free_22(w.tidal);
            FML::COMMUNICATION::collective_try(
                [&] {
                    c[DensitySquared].resize(cells_);
                    c[TidalSquared].assign(cells_, 0.);
                },
                "[EulerianBias] Allocate quadratic columns");
            for (size_t q = 0; q < cells_; ++q) {
                c[DensitySquared][q] = c[Density][q] * c[Density][q];
                for (int a = 0; a < 6; ++a)
                    c[TidalSquared][q] += (a < 3 ? 1 : 2) * w.tidal[a][q] * w.tidal[a][q];
            }
            if constexpr (Order == 3) {
                auto & d = c[Density];
                const auto & t = w.tidal;
                Field x;
                FML::COMMUNICATION::collective_try(
                    [&] {
                        w.tidal_raw = c[TidalSquared];
                        x.resize(cells_);
                        c[DensityCubed].resize(cells_);
                        c[DensityTidal].resize(cells_);
                        c[TidalCubed].assign(cells_, 0.);
                        c[TimeDerivative].assign(cells_, 0.);
                    },
                    "[EulerianBias] Allocate cubic columns");
                for (size_t q = 0; q < cells_; ++q) {
                    c[DensityCubed][q] = d[q] * d[q] * d[q];
                    c[DensityTidal][q] = d[q] * w.tidal_raw[q];
                    for (int a = 0; a < 6; ++a)
                        c[TidalCubed][q] += (a < 3 ? 1 : 2) * t[a][q] * tidal_product(t, q, a);
                    x[q] = d[q] * d[q] - 1.5 * w.tidal_raw[q];
                }
                forward(x, w, w.spectrum);
                for (int a : {0, 1, 3, 4, 5})
                    w.td[a] = inverse(w.spectrum, TidalUnfiltered0 + a, w);
                trace_free_22(w.td);
                for (int a = 0; a < 6; ++a) {
                    for (size_t q = 0; q < cells_; ++q)
                        c[TimeDerivative][q] += time_derivative_norm * (a < 3 ? 1 : 2) * t[a][q] * w.td[a][q];
                }
                for (int j : {DensityCubed, DensityTidal, TidalCubed, TimeDerivative})
                    c[j] = centered(c[j]);
            }
            c[DensitySquared] = centered(c[DensitySquared]);
            c[TidalSquared] = centered(c[TidalSquared]);
            for (const auto & column : c)
                validate(column);
            w.valid = true;
            return c;
        }
        // The Fourier coefficients of the column pullback, left in w.sum.
        void pullback_sum(const Columns & cotangent, Workspace & w) const {
            check(w);
            require(w.valid, "[EulerianBias] Pullback requires a successful evaluate");
            for (const auto & c : cotangent)
                validate(c);
            const auto g2 = centered(cotangent[DensitySquared]);
            const auto gk = centered(cotangent[TidalSquared]);
            const auto & d = w.columns[Density];
            const auto & t = w.tidal;
            Field source = allocate();
            std::array<Field, 6> tidal_source;
            for (auto & ts : tidal_source)
                ts = allocate();
            for (size_t q = 0; q < cells_; ++q) {
                source[q] = cotangent[Density][q] + 2 * d[q] * g2[q];
                for (int a = 0; a < 6; ++a)
                    tidal_source[a][q] = 2 * (a < 3 ? 1 : 2) * t[a][q] * gk[q];
            }
            if constexpr (Order == 3) {
                const auto g3 = centered(cotangent[DensityCubed]);
                const auto gdk = centered(cotangent[DensityTidal]);
                const auto gk3 = centered(cotangent[TidalCubed]);
                const auto gtd = centered(cotangent[TimeDerivative]);
                // O_td = c sum_a w_a t_a D_a X, X = d^2 - 3/2 K^2: X_bar = sum_a D_a (c w_a t_a g_td).
                // D_22 = -D_00 - D_11: sum_a D_a y_a = D_00 (y_0 - y_2) + D_11 (y_1 - y_2) + off-diagonal terms.
                Field y = allocate(), y2 = allocate();
                w.sum.assign(mult_[Identity].size(), ComplexType(0));
                for (size_t q = 0; q < cells_; ++q)
                    y2[q] = time_derivative_norm * t[2][q] * gtd[q];
                for (int a : {0, 1, 3, 4, 5}) {
                    const double wa = time_derivative_norm * (a < 3 ? 1 : 2);
                    for (size_t q = 0; q < cells_; ++q)
                        y[q] = wa * t[a][q] * gtd[q] - (a < 3 ? y2[q] : 0.);
                    accumulate(y, TidalUnfiltered0 + a, w);
                }
                const Field xbar = inverse_sum(w);
                for (size_t q = 0; q < cells_; ++q) {
                    source[q] += 3 * d[q] * d[q] * g3[q] + w.tidal_raw[q] * gdk[q] + 2 * d[q] * xbar[q];
                    for (int a = 0; a < 6; ++a) {
                        const double wa = a < 3 ? 1 : 2;
                        tidal_source[a][q] += wa * (2 * t[a][q] * d[q] * gdk[q] + 3 * tidal_product(t, q, a) * gk3[q] +
                                                    time_derivative_norm * w.td[a][q] * gtd[q] - 3 * t[a][q] * xbar[q]);
                    }
                }
            }
            // K_22 = -K_00 - K_11: fold the 22 cotangent into 00 and 11.
            for (size_t q = 0; q < cells_; ++q) {
                tidal_source[0][q] -= tidal_source[2][q];
                tidal_source[1][q] -= tidal_source[2][q];
            }
            w.sum.assign(mult_[Identity].size(), ComplexType(0));
            accumulate(source, Identity, w);
            accumulate(cotangent[Laplacian], Laplacian_, w);
            for (int a : {0, 1, 3, 4, 5})
                accumulate(tidal_source[a], Tidal0 + a, w);
        }
    };
    template <class Grid = FML::GRID::FFTWGrid<3>>
    using QuadraticBias = EulerianBias<Grid, 2>;
    template <class Grid = FML::GRID::FFTWGrid<3>>
    using CubicBias = EulerianBias<Grid, 3>;
} // namespace FML::FIELDLEVEL::EULERIAN
#endif
