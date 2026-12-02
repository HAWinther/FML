#include <FML/FieldLevel/EulerianBias.h>
#include <FML/tests/TestHelpers.h>
#ifdef USE_MPI
#include <FML/PencilDomain/PencilGrid.h>
#endif
#include <limits>
#include <string>
namespace E = FML::FIELDLEVEL::EULERIAN;
using FML::TESTS::check;
using Field = std::vector<double>;
static double dot(const Field & a, const Field & b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    FML::SumOverTasks(&s);
    return s;
}
template <class Grid>
void exercise(const FML::Domain & domain, E::BandGeometry geometry, const std::string & label, double boxsize = 100.) {
    auto grid = FML::GRID::make_grid<Grid>(16, 0, 0, domain);
    E::QuadraticBias<Grid> model(grid, boxsize, {2.5 * 2 * M_PI / boxsize, geometry});
    auto w = model.workspace(grid);
    using Columns = typename E::QuadraticBias<Grid>::Columns;
    Field matter, direction;
    Columns expected, cotangent;
    const std::array<std::array<int, 3>, 3> waves = {{{1, 0, 0}, {0, 1, 1}, {2, 2, 2}}};
    const bool cubic = geometry == E::BandGeometry::Cube;
    double variance = (.7 * .7 + .4 * .4 + (cubic ? .2 * .2 : 0)) / 2;
    for (auto i : grid.get_real_range()) {
        auto c = grid.get_coord_from_index(i);
        std::array<double, 3> x;
        for (int d = 0; d < 3; ++d)
            x[d] = (c[d] + grid.get_local_range(d)[0]) * 2 * M_PI / 16;
        const double f[3] = {.7 * std::cos(x[0]), .4 * std::sin(x[1] + x[2]), .2 * std::cos(2 * (x[0] + x[1] + x[2]))};
        matter.push_back(3.1 + f[0] + f[1] + f[2] + .13 * std::cos(5 * x[0]) + .06 * std::cos(8 * x[0]));
        direction.push_back(.7 * std::cos(x[0]) + .6 * std::sin(x[1] + x[2]) + .2 + std::sin(x[0] + 2 * x[2]) +
                            .3 * std::cos(3 * x[1]) + .1 * std::sin(x[0]));
        double delta = f[0] + f[1] + (cubic ? f[2] : 0), lap = 0, tidal2 = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double tidal = 0;
                for (int m = 0; m < (cubic ? 3 : 2); ++m) {
                    double n2 = 0;
                    for (int v : waves[m])
                        n2 += v * v;
                    tidal += (double(waves[m][a] * waves[m][b]) / n2 - (a == b ? 1. / 3 : 0.)) * f[m];
                    if (a == 0 && b == 0)
                        lap -= n2 * f[m];
                }
                tidal2 += tidal * tidal;
            }
        const double value[4] = {delta,
                                 delta * delta - variance,
                                 tidal2 - 2 * variance / 3,
                                 lap * std::pow(2 * M_PI / boxsize, 2)};
        for (int a = 0; a < 4; ++a) {
            expected[a].push_back(value[a]);
            cotangent[a].push_back(.7 * std::cos(x[0]) + .5 * std::cos(2 * x[0]) + .3 * std::cos(2 * (x[1] + x[2])) +
                                   2 + std::sin((a + 1) * x[0] + x[1]) + .3 * std::cos(x[1] + 2 * x[2]));
        }
    }
    check(FML::TESTS::throws([&] { model.pullback(cotangent, w); }), label + " reverse requires tape");
    const auto columns = model.evaluate(matter, w);
    for (int a = 0; a < 4; ++a) {
        double err = 0, sum = 0;
        for (size_t q = 0; q < matter.size(); ++q) {
            err = std::max(err, std::abs(columns[a][q] - expected[a][q]));
            sum += columns[a][q];
        }
        FML::MaxOverTasks(&err);
        FML::SumOverTasks(&sum);
        check(err < 2e-13 && std::abs(sum) < 2e-10,
              label + " analytic two/three-wave column " + std::to_string(a) + " and zero mean");
    }
    std::array<double, 4> adjoints;
    for (int a = 0; a < 4; ++a) {
        Columns isolated;
        for (auto & c : isolated)
            c.assign(matter.size(), 0.);
        isolated[a] = cotangent[a];
        adjoints[a] = dot(model.pullback(isolated, w), direction);
    }
    for (double h : {1e-3, 1e-4}) {
        auto plus = matter, minus = matter;
        for (size_t q = 0; q < matter.size(); ++q) {
            plus[q] += h * direction[q];
            minus[q] -= h * direction[q];
        }
        const auto cp = model.evaluate(plus, w);
        const auto cm = model.evaluate(minus, w);
        for (int a = 0; a < 4; ++a) {
            Field d(matter.size());
            for (size_t q = 0; q < d.size(); ++q)
                d[q] = (cp[a][q] - cm[a][q]) / (2 * h);
            const double difference = dot(d, cotangent[a]);
            check(std::abs(adjoints[a]) > .01 && FML::TESTS::near(difference, adjoints[a], 2e-9),
                  label + " column " + std::to_string(a) + " nonzero directional derivative h=" + std::to_string(h));
        }
    }
    model.evaluate(matter, w);
    Columns constants;
    for (int a = 0; a < 4; ++a)
        constants[a].assign(matter.size(), a + 1.);
    auto zero = model.pullback(constants, w);
    check(dot(zero, zero) < 1e-24, label + " global mean-subtraction transpose");
    auto foreign = model.workspace(grid);
    E::QuadraticBias<Grid> another(grid, boxsize, {2.5 * 2 * M_PI / boxsize, geometry});
    check(FML::TESTS::throws([&] { another.evaluate(matter, foreign); }), label + " foreign tape rejected");
    auto moved = std::move(foreign);
    check(FML::TESTS::throws([&] { model.evaluate(matter, foreign); }), label + " moved-from tape rejected");
    model.evaluate(matter, moved);
    auto malformed = cotangent;
    if (FML::ThisTask == FML::NTasks - 1)
        malformed[2].pop_back();
    check(FML::TESTS::throws([&] { model.pullback(malformed, moved); }),
          label + " rank-local malformed cotangent rejected");
    auto bad = matter;
    if (FML::ThisTask == FML::NTasks - 1)
        bad.pop_back();
    check(FML::TESTS::throws([&] { model.evaluate(bad, w); }), label + " rank-local shape rejected collectively");
    check(FML::TESTS::throws([&] { model.pullback(cotangent, w); }), label + " failed evaluate invalidates tape");
    bad = matter;
    if (FML::ThisTask == FML::NTasks - 1)
        bad[0] = std::numeric_limits<double>::quiet_NaN();
    check(FML::TESTS::throws([&] { model.evaluate(bad, w); }), label + " rank-local nonfinite rejected collectively");
    check(FML::TESTS::throws([&] {
              E::QuadraticBias<Grid> invalid(grid, boxsize, {4.01 * 2 * M_PI / boxsize, geometry});
          }),
          label + " unresolved quadratic products rejected");
#ifdef USE_MPI
    if (FML::NTasks > 1)
        check(FML::TESTS::throws([&] {
                  E::QuadraticBias<Grid> invalid(grid,
                                                 boxsize,
                                                 {(FML::ThisTask ? 2.4 : 2.5) * 2 * M_PI / boxsize, geometry});
              }),
              label + " inconsistent bands rejected collectively");
#endif
}
// Cubic operators (Order 3): the quadratic columns agree with QuadraticBias; delta^3, delta K^2 and tr K^3 match
// their cell-by-cell analytic values; O_td = 8/21 K_ij D_ij[delta^2 - 3/2 K^2] matches the analytic sum over the
// wave pairs (D_ij of cos(q.x) is (q_i q_j / q^2 - delta_ij / 3) cos(q.x), zero for q = 0), and vanishes for a
// single plane wave; every column's reverse matches central differences.
template <class Grid>
void exercise_cubic(const FML::Domain & domain, E::BandGeometry geometry, const std::string & label,
                    double boxsize = 100.) {
    auto grid = FML::GRID::make_grid<Grid>(16, 0, 0, domain);
    const E::SharpKBand band{2.5 * 2 * M_PI / boxsize, geometry};
    E::CubicBias<Grid> model(grid, boxsize, band);
    E::QuadraticBias<Grid> quadratic(grid, boxsize, band);
    auto w = model.workspace(grid);
    auto wq = quadratic.workspace(grid);
    using Columns = typename E::CubicBias<Grid>::Columns;
    const bool cube = geometry == E::BandGeometry::Cube;
    const int nwave = cube ? 3 : 2;
    const std::array<std::array<int, 3>, 3> waves = {{{1, 0, 0}, {0, 1, 1}, {2, 2, 2}}};
    const double amp[3] = {.7, .4, .2}, phase[3] = {0, -M_PI / 2, 0};
    auto projector = [](const std::array<double, 3> & q, int a, int b) {
        double q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
        return q2 == 0 ? 0. : q[a] * q[b] / q2 - (a == b ? 1. / 3 : 0.);
    };
    Field matter, direction, single;
    std::array<Field, 4> expected;
    Columns cotangent;
    for (auto i : grid.get_real_range()) {
        auto c = grid.get_coord_from_index(i);
        std::array<double, 3> x;
        for (int d = 0; d < 3; ++d)
            x[d] = (c[d] + grid.get_local_range(d)[0]) * 2 * M_PI / 16;
        double theta[3], f[3];
        for (int m = 0; m < 3; ++m) {
            theta[m] = waves[m][0] * x[0] + waves[m][1] * x[1] + waves[m][2] * x[2] + phase[m];
            f[m] = amp[m] * std::cos(theta[m]);
        }
        matter.push_back(3.1 + f[0] + f[1] + f[2] + .13 * std::cos(5 * x[0]) + .06 * std::cos(8 * x[0]));
        single.push_back(.8 * std::cos(x[1] + x[2] + .3));
        direction.push_back(.7 * std::cos(x[0]) + .6 * std::sin(x[1] + x[2]) + .2 + std::sin(x[0] + 2 * x[2]) +
                            .3 * std::cos(3 * x[1]) + .1 * std::sin(x[0]));
        double delta = 0, K[3][3] = {};
        for (int m = 0; m < nwave; ++m) {
            delta += f[m];
            std::array<double, 3> k = {double(waves[m][0]), double(waves[m][1]), double(waves[m][2])};
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    K[a][b] += projector(k, a, b) * f[m];
        }
        double k2 = 0, k3 = 0, td = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                k2 += K[a][b] * K[b][a];
                for (int e = 0; e < 3; ++e)
                    k3 += K[a][b] * K[b][e] * K[e][a];
            }
        // X = sum_mn (1 - 3/2 P^m:P^n) f_m f_n; f_m f_n = A_m A_n / 2 [cos(th_m + th_n) + cos(th_m - th_n)].
        for (int m = 0; m < nwave; ++m)
            for (int n = 0; n < nwave; ++n) {
                std::array<double, 3> km, kn, sum, diff;
                for (int d = 0; d < 3; ++d) {
                    km[d] = waves[m][d];
                    kn[d] = waves[n][d];
                    sum[d] = km[d] + kn[d];
                    diff[d] = km[d] - kn[d];
                }
                double pp = 0;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        pp += projector(km, a, b) * projector(kn, a, b);
                const double coefficient = (1 - 1.5 * pp) * amp[m] * amp[n] / 2;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        td += K[a][b] * coefficient *
                              (projector(sum, a, b) * std::cos(theta[m] + theta[n]) +
                               projector(diff, a, b) * std::cos(theta[m] - theta[n]));
            }
        const double value[4] = {delta * delta * delta, delta * k2, k3, 8. / 21 * td};
        for (int a = 0; a < 4; ++a)
            expected[a].push_back(value[a]);
        for (int a = 0; a < 8; ++a)
            cotangent[a].push_back(.7 * std::cos(x[0]) + .5 * std::cos(2 * x[0]) + .3 * std::cos(2 * (x[1] + x[2])) +
                                   2 + std::sin((a % 4 + 1) * x[0] + (a / 4 + 1) * x[1]) +
                                   .3 * std::cos(x[1] + 2 * x[2]));
    }
    for (auto & e : expected) {
        double mean = 0;
        for (double v : e)
            mean += v;
        FML::SumOverTasks(&mean);
        mean /= 16. * 16 * 16;
        for (double & v : e)
            v -= mean;
    }
    const auto & qcolumns = quadratic.evaluate(matter, wq);
    const auto columns = model.evaluate(matter, w);
    for (int a = 0; a < 4; ++a) {
        double err = 0;
        for (size_t q = 0; q < matter.size(); ++q)
            err = std::max(err, std::abs(columns[a][q] - qcolumns[a][q]));
        FML::MaxOverTasks(&err);
        check(err == 0, label + " cubic model keeps quadratic column " + std::to_string(a));
    }
    for (int a = 0; a < 4; ++a) {
        double err = 0, scale = 0, sum = 0;
        for (size_t q = 0; q < matter.size(); ++q) {
            err = std::max(err, std::abs(columns[4 + a][q] - expected[a][q]));
            scale = std::max(scale, std::abs(expected[a][q]));
            sum += columns[4 + a][q];
        }
        FML::MaxOverTasks(&err);
        FML::MaxOverTasks(&scale);
        FML::SumOverTasks(&sum);
        check(scale > .01 && err < 2e-13 && std::abs(sum) < 2e-10,
              label + " analytic cubic column " + std::to_string(4 + a) + " and zero mean");
    }
    {
        const auto plane = model.evaluate(single, w);
        double err = 0, k3 = 0;
        for (size_t q = 0; q < single.size(); ++q) {
            err = std::max(err, std::abs(plane[E::CubicBias<Grid>::TimeDerivative][q]));
            k3 = std::max(k3, std::abs(plane[E::CubicBias<Grid>::TidalCubed][q]));
        }
        FML::MaxOverTasks(&err);
        FML::MaxOverTasks(&k3);
        check(err < 1e-14 && k3 > .01, label + " O_td vanishes for a single plane wave (tr K^3 does not)");
    }
    model.evaluate(matter, w);
    std::array<double, 8> adjoints;
    for (int a = 0; a < 8; ++a) {
        Columns isolated;
        for (auto & c : isolated)
            c.assign(matter.size(), 0.);
        isolated[a] = cotangent[a];
        adjoints[a] = dot(model.pullback(isolated, w), direction);
    }
    // The columns are cubic polynomials of the matter field, so the central difference is f' + h^2 f''' / 6
    // exactly and the Richardson combination (4 D(h/2) - D(h)) / 3 is exact up to rounding.
    auto central = [&](double h) {
        auto plus = matter, minus = matter;
        for (size_t q = 0; q < matter.size(); ++q) {
            plus[q] += h * direction[q];
            minus[q] -= h * direction[q];
        }
        const auto cp = model.evaluate(plus, w);
        const auto cm = model.evaluate(minus, w);
        std::array<double, 8> out{};
        for (int a = 0; a < 8; ++a) {
            Field d(matter.size());
            for (size_t q = 0; q < d.size(); ++q)
                d[q] = (cp[a][q] - cm[a][q]) / (2 * h);
            out[a] = dot(d, cotangent[a]);
        }
        return out;
    };
    for (double h : {1e-2, 2e-3}) {
        const auto coarse = central(h), fine = central(h / 2);
        for (int a = 0; a < 8; ++a) {
            const double difference = (4 * fine[a] - coarse[a]) / 3;
            check(std::abs(adjoints[a]) > .01 && FML::TESTS::near(difference, adjoints[a], 1e-9),
                  label + " cubic-model column " + std::to_string(a) + " directional derivative h=" + std::to_string(h));
        }
    }
    // Reverse of all eight columns together is the sum of the isolated ones (one shared transform per tidal axis).
    model.evaluate(matter, w);
    const double together = dot(model.pullback(cotangent, w), direction);
    double separate = 0;
    for (double x : adjoints)
        separate += x;
    check(FML::TESTS::near(together, separate, 1e-11), label + " cubic reverse is linear in the cotangents");
    Columns constants;
    for (int a = 0; a < 8; ++a)
        constants[a].assign(matter.size(), a + 1.);
    constants[0].assign(matter.size(), 0.);
    constants[3].assign(matter.size(), 0.);
    auto zero = model.pullback(constants, w);
    check(dot(zero, zero) < 1e-24, label + " cubic global mean-subtraction transpose");
}
int main(int argc, char ** argv) {
    FML::FMLSetup::init(&argc, &argv);
    for (auto geometry : {E::BandGeometry::Sphere, E::BandGeometry::Cube}) {
        E::SharpKBand band{2 * M_PI * 2 / 100, geometry};
        check(!band.contains({2, 0, 0}, 100, 16) && band.contains({1, 0, 0}, 100, 16), "strict sharp band boundary");
        check(!band.contains({0, 0, 0}, 100, 16) && !band.contains({8, 0, 0}, 100, 16),
              "DC and Nyquist planes excluded");
        check(band.contains({1, 1, 1}, 100, 16), "interior oblique mode retained");
        band.cutoff = 2 * M_PI * 2.5 / 100;
        check(band.contains({2, 2, 2}, 100, 16) == (geometry == E::BandGeometry::Cube),
              "cube and sphere distinguish corner modes");
    }
    for (auto geometry : {E::BandGeometry::Sphere, E::BandGeometry::Cube}) {
        std::string name = geometry == E::BandGeometry::Cube ? "cube" : "sphere";
        exercise<FML::GRID::FFTWGrid<3>>(FML::Domain::uniform_slab(FML::NTasks), geometry, "slab " + name);
        exercise_cubic<FML::GRID::FFTWGrid<3>>(FML::Domain::uniform_slab(FML::NTasks), geometry, "slab " + name);
#ifdef USE_MPI
        for (int px = 1; px <= FML::NTasks; ++px) {
            if (FML::NTasks % px)
                continue;
            int py = FML::NTasks / px;
            std::vector<double> ex(px + 1), ey(py + 1);
            for (int p = 0; p <= px; ++p)
                ex[p] = double(p) / px;
            for (int p = 0; p <= py; ++p)
                ey[p] = double(p) / py;
            exercise<FML::GRID::PencilGrid<3>>(FML::Domain::pencil(ex, ey),
                                               geometry,
                                               "pencil " + std::to_string(px) + "x" + std::to_string(py) + " " + name);
            exercise_cubic<FML::GRID::PencilGrid<3>>(FML::Domain::pencil(ex, ey),
                                                     geometry,
                                                     "pencil " + std::to_string(px) + "x" + std::to_string(py) + " " + name);
        }
#endif
    }
    return FML::TESTS::summary("Eulerian bias");
}
