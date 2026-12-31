#include <FML/RandomFields/GaussianRandomField.h>
#include <FML/FFTWGrid/FourierResampling.h>
#include <FML/RandomFields/NonLocalGaussianRandomField.h>
#include <FML/SimulationCode/src/ParameterSchema.h>
#include <FML/SimulationCode/src/ICFromParameters.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <cstdint>
#ifdef USE_OMP
#include <omp.h>
#include <FML/tests/TestHelpers.h>

using FML::TESTS::check_local;
#endif
using namespace FML::RANDOM;
template <int N>
using Grid = FML::GRID::FFTWGrid<N>;
template <int N>
double difference(const Grid<N> & a, const Grid<N> & b) {
    double result = 0;
    for (auto i : a.get_fourier_range())
        result = std::max(result, double(std::abs(a.get_fourier_from_index(i) - b.get_fourier_from_index(i))));
    FML::MaxOverTasks(&result);
    return result;
}
template <int N>
void test_field(int mesh) {
    using namespace GAUSSIAN;
    RandomFieldOptions opts;
    opts.backend = RandomFieldBackend::Philox;
    opts.seed = 123456789;
    opts.stream = 7;
    auto power = [](double) { return 1.0; };
    Grid<N> field(mesh), fixed(mesh), other(mesh);
    generate_gaussian_random_field_fourier<N>(field, nullptr, power, false, opts);
    generate_gaussian_random_field_fourier<N>(fixed, nullptr, power, true, opts);
    double worst = 0;
    bool zeros = true;
    for (auto index : field.get_fourier_range()) {
        auto coord = field.get_fourier_coord_from_index(index);
        coord[0] += field.get_local_x_start();
        bool excluded = true, nyq = false;
        for (auto k : coord) {
            excluded = excluded && k == 0;
            nyq = nyq || (mesh % 2 == 0 && k == mesh / 2);
        }
        auto a = field.get_fourier_from_index(index), b = fixed.get_fourier_from_index(index);
        if (excluded || nyq)
            zeros = zeros && a == decltype(a)(0) && b == decltype(b)(0);
        else {
            worst = std::max(worst, double(std::abs(std::abs(b) - 1)));
            if (std::abs(a) > 0)
                worst = std::max(worst, double(std::abs(a / std::abs(a) - b)));
        }
    }
    FML::MaxOverTasks(&worst);
    int bad = !zeros;
    FML::MaxOverTasks(&bad);
    check_local(!bad && worst < FML::TESTS::grid_tol(2e-14, 1e-6),
                "Philox DC/Nyquist and fixed-amplitude phase conventions, " + std::to_string(N) + "D mesh " +
                    std::to_string(mesh));
    auto roundtrip = field;
    roundtrip.fftw_c2r();
    roundtrip.fftw_r2c();
    check_local(difference(field, roundtrip) < FML::TESTS::grid_tol(2e-14, 1e-5),
                "Philox satisfies Hermitian symmetry through FFT round trip");
    opts.stream++;
    generate_gaussian_random_field_fourier<N>(other, nullptr, power, false, opts);
    check_local(difference(field, other) > 0.1, "independent stream changes the realization");
    opts.stream--;
#ifdef USE_OMP
    int old = omp_get_max_threads();
    omp_set_num_threads(1);
    generate_gaussian_random_field_fourier<N>(other, nullptr, power, false, opts);
    omp_set_num_threads(old);
    check_local(difference(field, other) == 0, "Philox output is bit-identical across thread counts");
#endif
    unsigned long long hash = 0;
    for (auto index : field.get_fourier_range()) {
        auto coord = field.get_fourier_coord_from_index(index);
        coord[0] += field.get_local_x_start();
        auto value = field.get_fourier_from_index(index);
        uint64_t h = 1469598103934665603ull;
        for (auto k : coord)
            h = (h ^ uint64_t(k)) * 1099511628211ull;
        for (double v : {double(value.real()), double(value.imag())}) {
            uint64_t bits;
            std::memcpy(&bits, &v, sizeof bits);
            h = (h ^ bits) * 1099511628211ull;
        }
        hash ^= h;
    }
#ifdef USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, &hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_BXOR, FML::communicator);
#endif
    if (FML::ThisTask == 0)
        std::cout << "FIELD_HASH dim=" << N << " mesh=" << mesh << " value=" << hash << "\n";
}
/// With fixed amplitudes |delta(k)|^2 is P(k)/V in every mode, also for a P(k) that is very steep close to k = 0
void test_steep_power(GAUSSIAN::RandomFieldBackend backend) {
    GAUSSIAN::RandomFieldOptions options;
    options.backend = backend;
    RandomGenerator rng;
    rng.set_seed(1234);
    Grid<3> g(32);
    auto steep = [](double kBox) { return 1.0 / std::pow(std::max(kBox, 0.01), 2); };
    GAUSSIAN::generate_gaussian_random_field_fourier<3>(g, &rng, steep, true, options);
    double worst = 0;
    std::array<double, 3> kvec;
    double kmag = 0;
    for (auto index : g.get_fourier_range()) {
        const double value = std::norm(g.get_fourier_from_index(index));
        g.get_fourier_wavevector_and_norm_by_index(index, kvec, kmag);
        if (value > 0 and kmag > 0)
            worst = std::max(worst, std::abs(value / steep(kmag) - 1));
        else if (value != value)
            worst = 1e30;
    }
    FML::MaxOverTasks(&worst);
    check_local(worst < 1e-5,
                std::string("Fixed amplitudes give P(k) exactly for P ~ k^-2, ") +
                    (backend == GAUSSIAN::RandomFieldBackend::Philox ? "Philox" : "NGenIC"));
}

int main() {
    using COUNTER_BASED::philox4x32;
    check_local(philox4x32({0, 0, 0, 0}, {0, 0}) ==
                    std::array<uint32_t, 4>{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u},
                "Philox zero known-answer vector matches Random123");
    check_local(philox4x32({~0u, ~0u, ~0u, ~0u}, {~0u, ~0u}) ==
                    std::array<uint32_t, 4>{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu},
                "Philox all-ones known-answer vector matches Random123");
    check_local(philox4x32({0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, {0xa4093822u, 0x299f31d0u}) ==
                    std::array<uint32_t, 4>{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u},
                "Philox pi known-answer vector matches Random123");
    test_steep_power(GAUSSIAN::RandomFieldBackend::NGenIC);
    test_steep_power(GAUSSIAN::RandomFieldBackend::Philox);
    test_field<3>(16);
    test_field<2>(16);
    if (FML::NTasks == 1)
        test_field<3>(15);
    using namespace GAUSSIAN;
    RandomFieldOptions legacy;
    Grid<3> a(16), b(16);
    auto power = [](double) { return 1.0; };
    for (bool fixed : {false, true}) {
        RandomGenerator one(1234), two(1234);
        generate_gaussian_random_field_fourier<3>(a, &one, power, fixed);
        generate_gaussian_random_field_fourier<3>(b, &two, power, fixed, legacy);
        check_local(difference(a, b) == 0 && one.generate_uniform() == two.generate_uniform(),
                    "explicit N-GenIC backend preserves legacy field and RNG state");
#ifdef USE_GSL
        GSLRandomGenerator gsl_one(1234), gsl_two(1234);
        generate_gaussian_random_field_fourier<3>(a, &gsl_one, power, fixed);
        generate_gaussian_random_field_fourier<3>(b, &gsl_two, power, fixed, legacy);
        check_local(difference(a, b) == 0 && gsl_one.generate_uniform() == gsl_two.generate_uniform(),
                    "explicit N-GenIC backend preserves the GSL/2LPTic path");
#endif
    }
    // The random numbers of a larger grid: the modes both grids have are the same
    for (bool fixed : {false, true}) {
        const int nbig = 24;
        RandomGenerator one(1234), two(1234);
        Grid<3> big(nbig);
        RandomFieldOptions same_modes;
        same_modes.nmesh_random = nbig;
        generate_gaussian_random_field_fourier<3>(big, &one, power, fixed);
        generate_gaussian_random_field_fourier<3>(a, &two, power, fixed, same_modes);
        const int n = a.get_nmesh();
        // All the modes of the small and the large grid by wavevector (index from the signed components)
        auto modes = [&](Grid<3> & g) {
            const int m = g.get_nmesh();
            std::vector<double> v(size_t(2 * n * n * n), 0.0);
            for (auto && index : g.get_fourier_range()) {
                auto c = g.get_fourier_coord_from_index(index);
                int i = int(c[0]) + int(g.get_local_x_start()), j = int(c[1]), k = int(c[2]);
                i = i > m / 2 ? i - m : i;
                j = j > m / 2 ? j - m : j;
                if (std::abs(i) >= n / 2 or std::abs(j) >= n / 2 or k >= n / 2)
                    continue;
                const size_t at = size_t(((i + n / 2) * n + j + n / 2) * n + k);
                v[2 * at] = g.get_fourier_from_index(index).real();
                v[2 * at + 1] = g.get_fourier_from_index(index).imag();
            }
            FML::SumArrayOverTasks(v.data(), v.size());
            return v;
        };
        const auto va = modes(a), vb = modes(big);
        double err = 0.0, norm = 0.0;
        for (size_t i = 0; i < va.size(); i++) {
            err = std::max(err, std::abs(va[i] - vb[i]));
            norm = std::max(norm, std::abs(vb[i]));
        }
        check_local(norm > 0.5 && err == 0.0, "N-GenIC with nmesh_random: the modes of the larger grid");
    }
    RandomFieldOptions philox;
    philox.backend = RandomFieldBackend::Philox;
    philox.seed = 897;
    Grid<3> small(16), large(32);
    generate_gaussian_random_field_fourier<3>(small, nullptr, power, true, philox);
    generate_gaussian_random_field_fourier<3>(large, nullptr, power, true, philox);
    auto down = FML::GRID::resize_fourier_grid(large, 16);
    check_local(difference(small, down) == 0, "common signed Fourier modes match exactly across mesh resolutions");
    Grid<3> sample(32);
    generate_gaussian_random_field_fourier<3>(sample, nullptr, power, false, philox);
    double re = 0, im = 0, variance = 0, count = 0;
    for (auto i : sample.get_fourier_range()) {
        auto c = sample.get_fourier_coord_from_index(i);
        c[0] += sample.get_local_x_start();
        if (c[0] == 16 || c[1] == 16 || c[2] == 0 || c[2] == 16)
            continue;
        auto z = sample.get_fourier_from_index(i);
        re += z.real();
        im += z.imag();
        variance += std::norm(z);
        count++;
    }
    FML::SumOverTasks(&re);
    FML::SumOverTasks(&im);
    FML::SumOverTasks(&variance);
    FML::SumOverTasks(&count);
    check_local(std::abs(re / count) < 0.04 && std::abs(im / count) < 0.04 && std::abs(variance / count - 1) < 0.05,
                "Philox complex Gaussian sample has the expected mean and power");
    Grid<3> ng(16), g(16);
    NONGAUSSIAN::generate_nonlocal_gaussian_random_field_fourier<3>(ng,
                                                                    nullptr,
                                                                    power,
                                                                    true,
                                                                    0.0,
                                                                    "local",
                                                                    0.0,
                                                                    {},
                                                                    philox);
    generate_gaussian_random_field_fourier<3>(g, nullptr, power, true, philox);
    check_local(difference(ng, g) < 1e-13, "fNL=0 uses the selected Philox Gaussian backend");
    {
        SIMCODE::ICSettings ic{};
        check_local(ic.random_field_backend == SIMCODE::RandomFieldBackend::NGenIC,
                    "direct ICSettings construction retains the legacy backend");
        ic.random_field_type = SIMCODE::ICRandomFieldType::Gaussian;
        ic.random_field_backend = SIMCODE::RandomFieldBackend::Philox;
        ic.random_seed = 897;
        ic.fix_amplitude = true;
        FML::INTERPOLATION::SPLINE::Spline flat(std::vector<double>{0, 100, 1000},
                                                std::vector<double>{1, 1, 1},
                                                "flat power");
        SIMCODE::generate_initial_density_field<3>(ng, ic, 1.0, flat, flat, {}, {}, nullptr);
        check_local(difference(ng, g) < 1e-14, "SimulationCode Gaussian IC path dispatches to Philox");
        ic.random_field_backend = SIMCODE::RandomFieldBackend::NGenIC;
        RandomGenerator legacy_one(897), legacy_two(897);
        SIMCODE::generate_initial_density_field<3>(ng, ic, 1.0, flat, flat, {}, {}, &legacy_one);
        generate_gaussian_random_field_fourier<3>(g, &legacy_two, power, true);
        check_local(difference(ng, g) == 0, "SimulationCode explicit legacy IC path retains the original realization");
    }
    // whiten_and_set_power_spectrum: the phases kept, |delta(k)| = sqrt(P(k)/V); reverse_phases: delta -> -delta
    {
        using namespace GAUSSIAN;
        Grid<3> field(16), copy;
        auto power = [](double k) { return k > 0 ? 1e-3 / (1.0 + k * k) : 0.0; };
        RandomFieldOptions options;
        options.backend = RandomFieldBackend::Philox;
        options.seed = 7;
        generate_gaussian_random_field_fourier<3>(field, nullptr, power, false, options);
        copy = field;
        auto amplitude = [](double k) { return 2e-4 * (1.0 + k); };
        whiten_and_set_power_spectrum<3>(field, amplitude);
        double err_amp = 0.0, err_phase = 0.0;
        FML::GRID::for_each_fourier_mode<3>(field, [&](size_t i, double kmag) {
            const auto v = field.get_fourier_from_index(i), v0 = copy.get_fourier_from_index(i);
            if (std::abs(v0) == 0.0) {
                err_amp = std::max(err_amp, double(std::abs(v)));
                return;
            }
            err_amp = std::max(err_amp, std::abs(double(std::abs(v)) / std::sqrt(amplitude(kmag)) - 1.0));
            err_phase = std::max(err_phase, double(std::abs(v / std::abs(v) - v0 / std::abs(v0))));
        });
        FML::MaxOverTasks(&err_amp);
        FML::MaxOverTasks(&err_phase);
        check_local(err_amp < 1e-6 and err_phase < 1e-6,
                    "whiten_and_set_power_spectrum: |delta(k)| = sqrt(P(k)/V) (error " + std::to_string(err_amp) +
                        ") with the phases kept (error " + std::to_string(err_phase) + ")");
        copy = field;
        reverse_phases<3>(field);
        double err_rev = 0.0;
        for (auto i : field.get_fourier_range())
            err_rev = std::max(err_rev,
                               double(std::abs(field.get_fourier_from_index(i) + copy.get_fourier_from_index(i))));
        FML::MaxOverTasks(&err_rev);
        check_local(err_rev == 0.0, "reverse_phases: delta(k) -> -delta(k)");
    }

    const auto & schema = SIMCODE::parameter_schema<3>();
    auto option =
        std::find_if(schema.begin(), schema.end(), [](const auto & s) { return s.name == "ic_random_field_backend"; });
    check_local(option != schema.end() && option->need == SIMCODE::Need::AlwaysOptional &&
                    std::get<std::string>(option->default_value) == "ngenic" &&
                    option->choices == std::vector<std::string>{"ngenic", "philox"},
                "SimulationCode exposes both backends and defaults to N-GenIC compatibility");
    return FML::TESTS::summary("random field");
}
