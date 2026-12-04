// Field-level fit of a galaxy catalogue with known initial conditions (e.g. an HOD mock of a SimulationCode run;
// README.md), with the FieldLevel Eulerian-bias 2LPT model (DistributedEulerianLPT.h) and the fixed-IC sampler (FixedIC.h).
// MPI: build with USE_MPI=true and run with mpirun (x slabs; dmesh, product and mesh divisible by the task count).
// Field files are global (q order = global cell id, as in the serial build); rank 0 writes all outputs. predict,
// stiff, gradcheck and leapfrog are serial only.
//
//   fl_fixed_ic profile|chain|predict key=value ...
//
// Inputs (prepare.py): dir=  with ic_modes.txt (delta_L(k) at the analysis redshift), pk_fid.txt (P_fid at
// that redshift: the truth is alpha = sigma8/sigma8_fid = 1) and galaxies.txt (lattice frame).
//
// Model: the white field s has the FieldLevel normalization delta_k = sqrt(P_fid N^3 / V) s_k (s_k the FML r2c
// coefficient, N^3 cells of the compact mesh), so s_k = delta_k / sqrt(P_fid N^3 / V) for 0 < |k| < Lambda.
// Data: d_k = N_gal^-1 sum_g exp(-i k.x_g) by direct summation for every likelihood mode; fixed Poisson noise
// P = V / N_gal (C = 1 / N_gal).
// data=mock replaces the catalogue by a model mock (see main); noise_scale= scales the fixed Poisson noise.
// Cutoffs (h/Mpc): kmax (cubic likelihood band; like_geometry=sphere), Lambda = lambda_ratio kmax (spherical initial band), matter band
// = matter_ratio kmax (spherical by default; matter_geometry=cube). Meshes: mesh (white field), product (LPT /
// operators), dmesh (deposition), width (kernel).
//
// profile:  alpha = 0.5 .. 1.5: the best bias (linear least squares, no priors) and -2 ln L_max.
// chain:    sample_fixed_ic_joint_amplitude (or amplitude-only with joint=0); out=PREFIX.chain.csv/.meta.csv
// diagnose: out=FILE chains=A.chain.csv,B.chain.csv,...: rank-normalized Rhat, bulk/tail ESS (FML/MCMC)
// map:      free-field MAP (L-BFGS, WhitenedGaussian prior) with the scalars fixed at alpha= b1= b2= bK= blap=
//           (vary=1: also the scalars), from start=zero|random (seed=) or truth; iterations=, tol=. Writes
//           PREFIX.map_trace.csv and PREFIX.fields.bin (float64: per cell ix iy iz s_true s_map, q order) and the
//           target at the truth and at the MAP.
// hmc:      field HMC with fixed scalars (FF::sample, field mass = the posterior's Gaussian-field metric frozen at
//           the scalars), from start=map:FILE.fields.bin|truth|zero; warmup= samples= leapfrog= step= accept= seed=
//           verbose= adapt= jitter=; dress=1 adds M^-1/2 z (dress_seed=) to the start, so that the prior-only
//           modes are not all zero (a coherent start gives leapfrog energy errors ~ N eps^2). Writes PREFIX.samples.f32 (every sample: the white field in q order, float32),
//           PREFIX.truth.f32 (the true white field), PREFIX.hmc.csv (draw, U) and PREFIX.hmc.txt.
// stiff:    largest eigenvalue of M^-1/2 H M^-1/2 (H the target Hessian by central differences of the gradient,
//           M the HMC field mass) by power iteration at start=map:FILE|truth|zero; iterations=, eps=. The HMC step
//           must be below about 2/sqrt(lambda_max). Writes PREFIX.stiff.bin (q order: ix iy iz s u) with u the
//           top eigenvector in white-field coordinates.
// gradcheck: (U(x+e v) - U(x-e v)) / 2e against g.v for a random white direction v (seed=), at start=truth|zero|map:F,
//           for e = 1e-1 .. 1e-5; also with v restricted to one Fourier mode (mode=nx,ny,nz).
// gibbs:    joint field + alpha + bias posterior by Gibbs blocks: (1) field | scalars: hmc_traj= HMC trajectories
//           (fixed step=, leapfrog=, mass = Gaussian-field metric at the current scalars, no adaptation); (2) scalars |
//           field: scalar_sweeps= draws of sample_fixed_ic_joint_amplitude (astep=), or with scalar=collapsed
//           Metropolis on p(alpha | s) with the biases integrated out, then b exactly; bprior=physical|scaled. Start: start=map:F with dress=1,
//           alpha0= b1= b2= bK= blap=. iterations=, seed=, snap_every= (field snapshots). Writes PREFIX.gibbs.csv
//           (iteration, alpha, biases, U, HMC acceptance, scalar acceptance), PREFIX.snaps.f32, PREFIX.truth.f32.
// predict:  out=PREFIX.modes.csv with data, model and the four operator columns at alpha= b1= b2= bK= blap=.
// mhmc:     joint HMC on (white field, alpha) with the four biases integrated out analytically
//           (FF::sample_bias_marginalized, MarginalizedBias.h; needs bias_prior=gauss). Start:
//           start=map:F|f32:F:k|truth|zero (f32: record k of a .snaps.f32 file), alpha0=, dress=1 (dress_seed=);
//           warmup= samples= leapfrog= step= accept= seed= verbose= jitter= snap_every=. Writes PREFIX.mhmc.csv
//           (draw, alpha, conditional bias mean, one exact bias draw), PREFIX.snaps.f32 (every snap_every draws), PREFIX.truth.f32 and PREFIX.mhmc.txt.
// mclmc:    MAMS (mams=1, default; exact) or unadjusted MCLMC (mams=0) on the same bias-marginalized target as mhmc
//           (FF::sample_bias_marginalized_mclmc, FML/MCMC/MCLMC.h). Field unpreconditioned; alpha moves in units of
//           alpha_scale= (default: its prior scale). eps= (initial step), adapt=1 (dual averaging to accept=0.9 for
//           MAMS, to eevpd=1e-6 for MCLMC), L= (trajectory length; default sqrt(d)), adapt_L=0, jitter=1, thin=
//           (MCLMC), warmup= samples= (trajectories for MAMS) seed= verbose= snap_every=; start and dress as mhmc.
//           Writes PREFIX.mclmc.csv (columns as mhmc), PREFIX.snaps.f32, PREFIX.truth.f32 and PREFIX.mclmc.txt.
//           alpha is degenerate with the field amplitude: with alpha_scale near the alpha width at fixed field, alpha
//           moves ~ L / sqrt(d) alpha_scale per trajectory, so take L several times sqrt(d) (README).
// mgradcheck: finite differences of the bias-marginalized potential along a random (field, alpha) direction at
//           start=truth|zero|map:F, alpha0= (bias_prior=gauss).
// margalpha: like condalpha, but -U of the bias-marginalized posterior with the Gaussian bias priors
//           (bias_prior=gauss): the TI reference for mhmc. Writes PREFIX.margalpha.csv (field, alpha, U).
// bprior=scaled (mhmc/mgradcheck/margalpha): the Gaussian prior is on alpha^p b with p = gb_powers (1,2,2,1).
// bias_order=3: cubic Eulerian bias (EulerianBias.h): four more operators delta^3, delta K^2, tr K^3, O_td with
//           coefficients b3= b1K= bK3= btd= (columns b_delta3, b_delta_K2, b_K3, b_td; mock_b3= ...). Uniform
//           priors [-10, 10]; Gaussian defaults mean 0, sigma 5.774; scaled-prior powers 3. Lists (gb_mean, gb_sigma,
//           gb_powers) take 8 values, or 4 (the cubic entries then default).
// bias_prior=gauss: unbounded Gaussian bias priors (gb_mean=m1,m2,mK,mlap, gb_sigma=...; default: the mean and
//           standard deviation of the uniform priors, 3,0,0,0 and 1.732,5.774,5.774,173.2). Default: uniform.
#include <FML/FieldLevel/DistributedEulerianLPT.h>
#include <FML/FieldLevel/FixedIC.h>
#include <FML/FieldLevel/MAP.h>
#include <FML/FieldLevel/MarginalizedBias.h>
#include <FML/MCMC/Diagnostics.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <sstream>

namespace FF = FML::FIELDLEVEL::FRAMEWORK;
namespace E = FML::FIELDLEVEL::EULERIAN;
using Grid = FML::GRID::FFTWGrid<3>;
using Complex = FML::FIELDLEVEL::Complex;

static std::map<std::string, std::string> args;
static std::string arg(const std::string & k, const std::string & def = "") {
    auto it = args.find(k);
    if (it != args.end())
        return it->second;
    if (def.empty())
        throw std::invalid_argument("missing " + k + "=");
    return def;
}
static double num(const std::string & k, const std::string & def = "") { return std::stod(arg(k, def)); }

// Bias names: long (CSV columns, model parameters), short (command line). The first NB are used.
static const char * bias_long[] = {"b_delta", "b_delta2", "b_K2", "b_laplacian", "b_delta3", "b_delta_K2", "b_K3", "b_td"};
static const char * bias_short[] = {"b1", "b2", "bK", "blap", "b3", "b1K", "bK3", "btd"};
static std::string bias_header(const std::string & prefix, int nb) {
    std::string h;
    for (int a = 0; a < nb; ++a)
        h += "," + prefix + std::string(bias_long[a]).substr(2);
    return h;
}

// k= list of 4 (quadratic) or nb values; with nb = 8 and 4 given, the cubic entries are cubic_def.
static std::vector<double> numlist(const std::string & k, const std::string & def, int nb = 4,
                                   double cubic_def = 0) {
    std::vector<double> v;
    std::stringstream ss(arg(k, def));
    std::string x;
    while (std::getline(ss, x, ','))
        v.push_back(std::stod(x));
    if (v.size() == 4)
        while (int(v.size()) < nb)
            v.push_back(cubic_def);
    if (int(v.size()) != nb)
        throw std::invalid_argument(k + "= needs 4 or " + std::to_string(nb) + " comma-separated values");
    return v;
}

// Output path: rank 0 writes, the other ranks write to /dev/null.
static std::string opath(const std::string & path) { return FML::ThisTask == 0 ? path : "/dev/null"; }

// Global field (global cell id order) from the owned cells: zero-filled and summed over tasks (on every rank).
template <class M>
static std::vector<double> gather_global(const M & m, const FML::FIELDLEVEL::Field & x) {
    std::vector<double> g(m.layout().global_cells, 0.);
    for (size_t q = 0; q < x.size(); ++q)
        g[m.layout().global_cell_id(q)] = x[q];
    FML::SumArrayOverTasks(g.data(), g.size());
    return g;
}
// Owned cells of a global field
template <class M>
static void scatter_global(const M & m, const std::vector<double> & g, FML::FIELDLEVEL::Field & x) {
    if (g.size() != m.layout().global_cells)
        throw std::runtime_error("global field size mismatch");
    for (size_t q = 0; q < x.size(); ++q)
        x[q] = g[m.layout().global_cell_id(q)];
}
// Append one global float32 field record (collective; rank 0 writes)
template <class M>
static void write_f32(std::ofstream & f, const M & m, const FML::FIELDLEVEL::Field & x) {
    const auto g = gather_global(m, x);
    if (FML::ThisTask == 0) {
        for (double v : g) {
            const float y = float(v);
            f.write(reinterpret_cast<const char *>(&y), sizeof(y));
        }
        f.flush();
    }
}
// Read the next global float32 record into the owned cells; false at end of file
template <class M>
static bool read_f32(std::ifstream & f, const M & m, FML::FIELDLEVEL::Field & x) {
    std::vector<float> buf(m.layout().global_cells);
    if (!f.read(reinterpret_cast<char *>(buf.data()), buf.size() * sizeof(float)))
        return false;
    for (size_t q = 0; q < x.size(); ++q)
        x[q] = buf[m.layout().global_cell_id(q)];
    return true;
}
// Rows (ix, iy, iz, a, b) in global cell order, float64 (MAP / stiff field files; collective)
template <class M>
static void write_rows(const std::string & file, const M & m, const FML::FIELDLEVEL::Field & a,
                       const FML::FIELDLEVEL::Field & b) {
    const auto ga = gather_global(m, a), gb = gather_global(m, b);
    if (FML::ThisTask != 0)
        return;
    std::ofstream f(file, std::ios::binary);
    const size_t n = m.layout().global_mesh;
    for (size_t g = 0; g < ga.size(); ++g) {
        const double row[5] = {double(g / (n * n)), double(g / n % n), double(g % n), ga[g], gb[g]};
        f.write(reinterpret_cast<const char *>(row), sizeof(row));
    }
}
// Column 4 (the MAP field) of a rows file into the owned cells
template <class M>
static void read_map(const std::string & file, const M & m, FML::FIELDLEVEL::Field & x) {
    std::ifstream f(file, std::ios::binary);
    std::vector<double> rows(5 * m.layout().global_cells);
    if (!f.read(reinterpret_cast<char *>(rows.data()), rows.size() * sizeof(double)))
        throw std::runtime_error("short MAP field file " + file);
    for (size_t q = 0; q < x.size(); ++q)
        x[q] = rows[5 * m.layout().global_cell_id(q) + 4];
}

template <int NB>
static std::array<FF::Parameter, NB> biases() {
    std::array<FF::Parameter, NB> b;
    if (arg("bias_prior", "uniform") == "gauss") {
        const auto mu = numlist("gb_mean", "3,0,0,0", NB, 0), sd = numlist("gb_sigma", "1.732,5.774,5.774,173.2", NB, 5.774);
        for (int a = 0; a < NB; ++a)
            b[a] = {bias_long[a], mu[a], mu[a], sd[a], -HUGE_VAL, HUGE_VAL, FF::Prior::Gaussian};
        return b;
    }
    const FF::Parameter quadratic[4] = {{"b_delta", 2.0, 0, 1, 0, 6, FF::Prior::Uniform},
                                        {"b_delta2", 0.0, 0, 1, -10, 10, FF::Prior::Uniform},
                                        {"b_K2", 0.0, 0, 1, -10, 10, FF::Prior::Uniform},
                                        {"b_laplacian", 0.0, 0, 1, -300, 300, FF::Prior::Uniform}};
    for (int a = 0; a < NB; ++a)
        b[a] = a < 4 ? quadratic[a] : FF::Parameter{bias_long[a], 0.0, 0, 1, -10, 10, FF::Prior::Uniform};
    return b;
}
// Scaled-prior powers p_a (prior on alpha^p_a b_a): the order of each operator in delta (gb_powers=).
template <int NB>
static std::vector<double> bias_powers() { return numlist("gb_powers", "1,2,2,1", NB, 3); }

struct Problem {
    double box{}, kmax{}, lambda{}, kmatter{};
    std::vector<std::array<double, 2>> pk;
    std::map<std::array<int, 3>, Complex> ic;
    std::vector<std::array<double, 3>> gal;
    double pfid(double k) const { // log-log interpolation
        size_t i = 1;
        while (i + 1 < pk.size() && pk[i][0] < k)
            i++;
        const double t = std::log(k / pk[i - 1][0]) / std::log(pk[i][0] / pk[i - 1][0]);
        return std::exp(std::log(pk[i - 1][1]) + t * std::log(pk[i][1] / pk[i - 1][1]));
    }
};

static Problem load() {
    Problem p;
    const std::string dir = arg("dir");
    std::string line;
    {
        std::ifstream f(dir + "/info.txt");
        while (std::getline(f, line))
            if (line.rfind("box ", 0) == 0)
                p.box = std::stod(line.substr(4));
    }
    {
        std::ifstream f(dir + "/pk_fid.txt");
        while (std::getline(f, line))
            if (!line.empty() && line[0] != '#') {
                std::istringstream s(line);
                double k, v;
                s >> k >> v;
                p.pk.push_back({k, v});
            }
    }
    {
        std::ifstream f(dir + "/ic_modes.txt");
        while (std::getline(f, line))
            if (!line.empty() && line[0] != '#') {
                std::istringstream s(line);
                int a, b, c;
                double re, im;
                s >> a >> b >> c >> re >> im;
                p.ic[{a, b, c}] = Complex(re, im);
            }
    }
    {
        std::ifstream f(dir + "/galaxies.txt");
        while (std::getline(f, line))
            if (!line.empty() && line[0] != '#') {
                std::istringstream s(line);
                std::array<double, 3> x;
                s >> x[0] >> x[1] >> x[2];
                p.gal.push_back(x);
            }
    }
    if (!(p.box > 0) || p.pk.size() < 2 || p.ic.empty() || p.gal.empty())
        throw std::runtime_error("Incomplete inputs in " + dir);
    p.kmax = num("kmax", "0.1");
    p.lambda = num("lambda_ratio", "1.4") * p.kmax;
    p.kmatter = num("matter_ratio", arg("lambda_ratio", "1.4")) * p.kmax;
    return p;
}

static FF::EulerianLPTConfiguration configuration(const Problem & p) {
    FF::EulerianLPTConfiguration c;
    c.boxsize = p.box;
    c.mesh = int(num("mesh", "32"));
    c.product_mesh = int(num("product", "64"));
    c.density_mesh = int(num("dmesh", "128"));
    c.kernel_width = int(num("width", "8"));
    c.initial_cutoff = p.lambda;
    c.matter_band = {p.kmatter, arg("matter_geometry", "sphere") == "cube" ? E::BandGeometry::Cube
                                                                            : E::BandGeometry::Sphere};
    c.likelihood_band = {p.kmax, arg("like_geometry", "cube") == "sphere" ? E::BandGeometry::Sphere
                                                                          : E::BandGeometry::Cube};
    return c;
}

// The white field of the known ICs on the compact mesh (direct sum over the modes inside Lambda)
template <class Model>
static FML::FIELDLEVEL::Field initial_field(const Model & m, const Problem & p) {
    auto s = m.white_noise(0);
    std::fill(s.begin(), s.end(), 0.);
    const int n = m.configuration().mesh;
    const double kf = 2 * M_PI / p.box, n3 = double(m.layout().global_cells), V = std::pow(p.box, 3);
    std::vector<std::pair<std::array<int, 3>, Complex>> use;
    for (auto & [key, d] : p.ic) {
        const int nx = key[0], ny = key[1], nz = key[2];
        const bool positive = nz > 0 || (nz == 0 && ny > 0) || (nz == 0 && ny == 0 && nx > 0);
        const double k = kf * std::sqrt(double(nx * nx + ny * ny + nz * nz));
        if (!positive || !(k < p.lambda))
            continue;
        use.push_back({key, d / std::sqrt(p.pfid(k) * n3 / V)});
    }
    double kmax_ic = 0;
    for (auto & [key, d] : p.ic)
        kmax_ic = std::max(kmax_ic, kf * std::sqrt(double(key[0] * key[0] + key[1] * key[1] + key[2] * key[2])));
    if (kmax_ic < p.lambda)
        throw std::runtime_error("ic_modes.txt does not reach Lambda");
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < s.size(); ++q) {
        const auto x = m.layout().global_coordinate(q);
        double v = 0;
        for (auto & [key, w] : use) {
            const double ph = 2 * M_PI * (key[0] * double(x[0]) + key[1] * double(x[1]) + key[2] * double(x[2])) / n;
            v += 2 * (w.real() * std::cos(ph) - w.imag() * std::sin(ph));
        }
        s[q] = v;
    }
    std::cout << "# white field: " << use.size() << " independent modes inside Lambda = " << p.lambda << " h/Mpc, mesh "
              << n << "^3\n";
    return s;
}

template <class Model>
static FF::Modes data_modes(const Model & m, const Problem & p) {
    const auto & modes = m.modes();
    FF::Modes d(modes.size());
    const double kf = 2 * M_PI / p.box;
#pragma omp parallel for schedule(dynamic)
    for (size_t j = 0; j < modes.size(); ++j) {
        long double re = 0, im = 0;
        for (auto & x : p.gal) {
            const double ph = kf * (modes[j].n[0] * x[0] + modes[j].n[1] * x[1] + modes[j].n[2] * x[2]);
            re += std::cos(ph);
            im -= std::sin(ph);
        }
        d[j] = Complex(double(re / p.gal.size()), double(im / p.gal.size()));
    }
    m.validate_modes(d);
    return d;
}


// Gram statistics of the bias columns: U(b) = 1/2 [dd - 2 b.v + b.G.b] (U = -ln L up to a constant)
template <int NB>
struct GramStats {
    double G[NB][NB]{}, v[NB]{}, dd{};
};
template <int NB>
static GramStats<NB> gram_stats(const std::array<FF::Modes, NB> & c, const FF::Modes & d, const std::vector<double> & w,
                                double C) {
    GramStats<NB> s;
    for (size_t k = 0; k < d.size(); ++k) {
        s.dd += w[k] * std::norm(d[k]) / C;
        for (int a = 0; a < NB; a++) {
            s.v[a] += w[k] * std::real(std::conj(c[a][k]) * d[k]) / C;
            for (int b = 0; b < NB; b++)
                s.G[a][b] += w[k] * std::real(std::conj(c[a][k]) * c[b][k]) / C;
        }
    }
    FML::SumArrayOverTasks(&s.G[0][0], NB * NB);
    FML::SumArrayOverTasks(s.v, NB);
    FML::SumOverTasks(&s.dd);
    return s;
}
// Cholesky of G (lower L), mean m = G^-1 v, chi2_min = dd - v.m, log det G
template <int NB>
struct Collapsed {
    double L[NB][NB]{}, mean[NB]{}, chi2min{}, logdet{};
    bool ok{true};
};
template <int NB>
static Collapsed<NB> collapse(const GramStats<NB> & s) {
    Collapsed<NB> r;
    for (int i = 0; i < NB; i++)
        for (int j = 0; j <= i; j++) {
            double x = s.G[i][j];
            for (int k = 0; k < j; k++)
                x -= r.L[i][k] * r.L[j][k];
            if (i == j) {
                if (!(x > 0)) {
                    r.ok = false;
                    return r;
                }
                r.L[i][i] = std::sqrt(x);
            } else
                r.L[i][j] = x / r.L[j][j];
        }
    double y[NB];
    for (int i = 0; i < NB; i++) {
        double x = s.v[i];
        for (int k = 0; k < i; k++)
            x -= r.L[i][k] * y[k];
        y[i] = x / r.L[i][i];
    }
    for (int i = NB - 1; i >= 0; i--) {
        double x = y[i];
        for (int k = i + 1; k < NB; k++)
            x -= r.L[k][i] * r.mean[k];
        r.mean[i] = x / r.L[i][i];
    }
    r.chi2min = s.dd;
    for (int a = 0; a < NB; a++)
        r.chi2min -= s.v[a] * r.mean[a];
    for (int i = 0; i < NB; i++)
        r.logdet += 2 * std::log(r.L[i][i]);
    return r;
}

// Best bias at fixed alpha (unweighted by priors) from the operator columns: (G, v) of sum w |sum b c - d|^2 / C.
// Returns (chi2_min, b_1 .. b_NB).
template <int NB>
static std::array<double, NB + 1> best_bias(const std::array<FF::Modes, NB> & c, const FF::Modes & d,
                                            const std::vector<double> & w, double C) {
    const auto st = gram_stats<NB>(c, d, w, C);
    // Gaussian elimination with partial pivoting
    double A[NB][NB + 1];
    for (int a = 0; a < NB; a++) {
        for (int b = 0; b < NB; b++)
            A[a][b] = st.G[a][b];
        A[a][NB] = st.v[a];
    }
    for (int i = 0; i < NB; i++) {
        int piv = i;
        for (int r = i + 1; r < NB; r++)
            if (std::abs(A[r][i]) > std::abs(A[piv][i]))
                piv = r;
        for (int col = 0; col <= NB; col++)
            std::swap(A[i][col], A[piv][col]);
        for (int r = 0; r < NB; r++)
            if (r != i) {
                const double f = A[r][i] / A[i][i];
                for (int col = i; col <= NB; col++)
                    A[r][col] -= f * A[i][col];
            }
    }
    std::array<double, NB + 1> out;
    double chi2 = st.dd;
    for (int a = 0; a < NB; a++) {
        out[1 + a] = A[a][NB] / A[a][a];
        chi2 -= out[1 + a] * st.v[a];
    }
    out[0] = chi2;
    return out;
}

template <int Order>
static int run(const std::string & cmd);

int main(int argc, char ** argv) {
    FML::FMLSetup::init(&argc, &argv);
    std::ofstream null_out("/dev/null");
    // Ranks > 0 print to /dev/null; the original buffer is restored before null_out is destroyed (std::cout is
    // flushed at exit, after main's locals are gone).
    struct RestoreCout {
        std::streambuf * buffer;
        ~RestoreCout() { std::cout.rdbuf(buffer); }
    } restore_cout{std::cout.rdbuf()};
    if (FML::ThisTask != 0)
        std::cout.rdbuf(null_out.rdbuf());
    try {
        if (argc < 2)
            throw std::invalid_argument("fl_fixed_ic profile|chain|predict key=value ...");
        const std::string cmd = argv[1];
        for (int i = 2; i < argc; i++) {
            std::string s = argv[i];
            auto e = s.find('=');
            if (e == std::string::npos)
                throw std::invalid_argument("argument without =: " + s);
            args[s.substr(0, e)] = s.substr(e + 1);
        }
        if (cmd == "diagnose") {
            std::array<std::vector<std::vector<double>>, 5> values;
            std::stringstream list(arg("chains"));
            std::string file, line;
            while (std::getline(list, file, ',')) {
                std::ifstream in(file);
                if (!in)
                    throw std::runtime_error("missing chain " + file);
                std::getline(in, line);
                std::array<std::vector<double>, 5> chain;
                while (std::getline(in, line)) {
                    std::stringstream row(line);
                    std::string cell;
                    std::vector<double> v;
                    while (std::getline(row, cell, ','))
                        v.push_back(std::stod(cell));
                    for (int j = 0; j < 5; ++j)
                        chain[j].push_back(v.at(j + 1));
                }
                for (int j = 0; j < 5; ++j)
                    values[j].push_back(std::move(chain[j]));
            }
            std::ofstream f(arg("out"));
            f << std::setprecision(8) << "parameter,status,rhat,bulk_ess,tail_ess\n";
            const char * names[] = {"alpha", "b_delta", "b_delta2", "b_K2", "b_laplacian"};
            for (int j = 0; j < 5; ++j) {
                auto d = FML::MCMC::diagnose_chains(values[j]);
                f << names[j] << ',' << FML::MCMC::diagnostic_status_name(d.status) << ',' << d.rhat << ','
                  << d.ess_bulk << ',' << d.ess_tail << '\n';
            }
            return 0;
        }
        const int order = int(num("bias_order", "2"));
        if (order == 2)
            return run<2>(cmd);
        if (order == 3)
            return run<3>(cmd);
        throw std::invalid_argument("bias_order=2|3");
    } catch (const std::exception & e) {
        std::cerr << "fl_fixed_ic: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

template <int Order>
static int run(const std::string & cmd) {
    using Model = FF::DistributedEulerianLPTModelT<Grid, Order>;
    constexpr int NB = int(Model::NBias);
    {
        const auto p = load();
        const auto c = configuration(p);
        const auto t0 = std::chrono::steady_clock::now();
        Model m(c, FF::sigma8_spectrum([&](double k) { return p.pfid(k); }), biases<NB>(),
                FML::Domain::uniform_slab(FML::NTasks));
        auto w = m.workspace();
        const auto s = initial_field(m, p);
        auto data = data_modes(m, p);
        // noise_scale=: the fixed noise power in units of Poisson (the likelihood, and the mock noise with data=mock)
        const double noise_power = num("noise_scale", "1") * std::pow(p.box, 3) / p.gal.size(),
                     C = noise_power / m.volume();
        if (arg("data", "catalog").rfind("file:", 0) == 0) {
            // data=file:PATH: one line per likelihood mode in model order: nx ny nz re im (tools/hybrid_data.py)
            std::ifstream f(arg("data").substr(5));
            std::string line;
            std::map<std::array<int, 3>, Complex> filed;
            while (std::getline(f, line)) {
                if (line.empty() || line[0] == '#')
                    continue;
                std::istringstream ss(line);
                int a, b, c2;
                double re, im;
                ss >> a >> b >> c2 >> re >> im;
                filed[{a, b, c2}] = Complex(re, im);
            }
            long missing = 0, total = long(filed.size()), owned = long(data.size());
            for (size_t j = 0; j < data.size(); ++j) {
                const auto & mode = m.modes()[j];
                auto it = filed.find({mode.n[0], mode.n[1], mode.n[2]});
                if (it == filed.end())
                    missing++;
                else
                    data[j] = it->second;
            }
            FML::SumOverTasks(&missing);
            FML::SumOverTasks(&owned);
            if (missing != 0 || owned != total)
                throw std::runtime_error("data file has " + std::to_string(total) + " modes, model " +
                                         std::to_string(owned) + ", missing " + std::to_string(missing));
            m.validate_modes(data);
            std::cout << "# data: " << arg("data") << "\n";
        } else if (arg("data", "catalog") == "mock") {
            // data=mock: data from the model itself, with the true field, mock_alpha= mock_b1= mock_b2= mock_bK=
            // mock_blap= and Gaussian noise of power noise_power (mock_seed=)
            auto q = m.initial_parameters();
            q[0] = num("mock_alpha", "1");
            q[1] = num("mock_b1", "2.2077");
            q[2] = num("mock_b2", "0.4247");
            q[3] = num("mock_bK", "-0.7118");
            q[4] = num("mock_blap", "-3.85");
            for (int a = 4; a < NB; ++a)
                q[1 + a] = num(std::string("mock_") + bias_short[a], "0");
            data = m.mock(s, q, noise_power, std::stoull(arg("mock_seed", "4242")), w);
            std::cout << "# data: model mock at alpha " << q[0] << " b";
            for (int a = 0; a < NB; ++a)
                std::cout << " " << q[1 + a];
            std::cout << ", noise power " << noise_power << "\n";
        }
        std::vector<double> weights;
        double ndof = 0;
        for (auto & mode : m.modes()) {
            weights.push_back(mode.weight);
            ndof += mode.weight; // real degrees of freedom (2 per complex mode with its conjugate)
        }
        FML::SumOverTasks(&ndof);
        long nmodes_global = long(m.modes().size());
        FML::SumOverTasks(&nmodes_global);
        std::cout << std::setprecision(6) << "# box " << p.box << ", " << p.gal.size() << " galaxies, P_noise "
                  << noise_power << "; bias order " << Order << " (" << NB << " operators); kmax " << p.kmax << " ("
                  << arg("like_geometry", "cube") << "), Lambda " << p.lambda << ", matter band "
                  << p.kmatter << "; mesh " << c.mesh << " product " << c.product_mesh << " dmesh "
                  << c.density_mesh << " width " << c.kernel_width << "; " << nmodes_global
                  << " likelihood modes (" << ndof << " real dof); " << FML::NTasks << " tasks; setup "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
        auto par = m.initial_parameters();
        const std::string out = arg("out");
        if (FML::NTasks > 1 && (cmd == "predict" || cmd == "stiff" || cmd == "gradcheck" || cmd == "leapfrog"))
            throw std::invalid_argument(cmd + " is serial only (local mode output / dot products)");

        if (cmd == "profile") {
            std::ofstream f(opath(out + ".profile.csv"));
            f << std::setprecision(10) << "alpha,chi2" << bias_header("b_", NB) << ",ndof\n";
            for (double alpha = num("amin", "0.6"); alpha <= num("amax", "1.4") + 1e-9; alpha += num("da", "0.02")) {
                par[0] = alpha;
                m.predict(s, par, w);
                auto r = best_bias<NB>(m.bias_modes(w), data, weights, C);
                f << alpha;
                for (double x : r)
                    f << ',' << x;
                f << ',' << ndof << '\n' << std::flush;
                std::cout << "alpha " << alpha << " chi2 " << r[0] << " b";
                for (int a = 0; a < NB; ++a)
                    std::cout << " " << r[1 + a];
                std::cout << "\n" << std::flush;
            }
        } else if (cmd == "predict") {
            par[0] = num("alpha", "1");
            for (int j = 0; j < NB; j++)
                par[1 + j] = num(bias_short[j], j < 4 ? "" : "0");
            const auto pred = m.predict(s, par, w);
            const auto cols = m.bias_modes(w);
            std::ofstream f(opath(out + ".modes.csv"));
            f << std::setprecision(12) << "nx,ny,nz,k,weight,data_re,data_im,model_re,model_im";
            for (int a = 0; a < NB; a++)
                f << ",op" << a << "_re,op" << a << "_im";
            f << '\n';
            for (size_t j = 0; j < pred.size(); ++j) {
                const auto & mode = m.modes()[j];
                f << mode.n[0] << ',' << mode.n[1] << ',' << mode.n[2] << ',' << mode.k << ',' << mode.weight << ','
                  << data[j].real() << ',' << data[j].imag() << ',' << pred[j].real() << ',' << pred[j].imag();
                for (int a = 0; a < NB; a++)
                    f << ',' << cols[a][j].real() << ',' << cols[a][j].imag();
                f << '\n';
            }
        } else if (cmd == "map") {
            par[0] = num("alpha", "1");
            for (int j = 0; j < NB; j++)
                par[1 + j] = num(bias_short[j], j < 4 ? "" : "0");
            auto post = FF::fixed_noise_posterior(m, data, noise_power, FF::InitialFieldPrior::WhitenedGaussian);
            const double U_truth = post.value(s, par, w);
            FML::FIELDLEVEL::Field start;
            const std::string st = arg("start", "zero");
            if (st == "truth")
                start = s;
            else if (st == "random")
                start = m.white_noise(std::stoull(arg("seed", "1")));
            else {
                start = s;
                std::fill(start.begin(), start.end(), 0.);
            }
            const double U_start = post.value(start, par, w);
            FF::MAPOptions o;
            o.vary_parameters = arg("vary", "0") == "1";
            o.max_iterations = int(num("iterations", "300"));
            o.tolerance = num("tol", "1e-6");
            o.history = int(num("history", "10"));
            const auto t1 = std::chrono::steady_clock::now();
            auto rep = FF::map(post, start, par, o);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            const auto & fit = rep.fit;
            const char * status[] = {"Converged", "MaximumIterations", "LineSearchFailed"};
            std::cout << std::setprecision(10) << "MAP " << status[int(fit.status)] << " iterations " << fit.iterations
                      << " U_start " << U_start << " U_truth " << U_truth << " U_map " << fit.potential
                      << " gradient_norm " << fit.gradient_norm << " seconds " << sec << " value_evals "
                      << rep.value_evaluations << " gradient_evals " << rep.gradient_evaluations << "\nparameters";
            for (double x : fit.parameters)
                std::cout << " " << x;
            std::cout << "\n";
            {
                std::ofstream f(opath(out + ".map_trace.csv"));
                f << std::setprecision(12) << "iteration,potential,gradient_norm,field_gradient_l2,step\n";
                for (auto & t : rep.trace)
                    f << t.iteration << ',' << t.potential << ',' << t.gradient_norm << ',' << t.field_gradient_l2
                      << ',' << t.step << '\n';
            }
            write_rows(opath(out + ".fields.bin"), m, s, fit.white);
            std::ofstream info(opath(out + ".map.txt"));
            info << std::setprecision(10) << "status " << status[int(fit.status)] << "\niterations " << fit.iterations
                 << "\nU_start " << U_start << "\nU_truth " << U_truth << "\nU_map " << fit.potential
                 << "\ngradient_norm " << fit.gradient_norm << "\nseconds " << sec << "\nmesh "
                 << m.configuration().mesh << "\nlambda " << p.lambda << "\nkmax " << p.kmax << "\nparameters";
            for (double x : fit.parameters)
                info << " " << x;
            info << "\n";
        } else if (cmd == "hmc") {
            par[0] = num("alpha", "1");
            for (int j = 0; j < NB; j++)
                par[1 + j] = num(bias_short[j], j < 4 ? "" : "0");
            auto post = FF::fixed_noise_posterior(m, data, noise_power, FF::InitialFieldPrior::WhitenedGaussian);
            FML::FIELDLEVEL::Field start = s;
            const std::string st = arg("start", "truth");
            if (st == "zero")
                std::fill(start.begin(), start.end(), 0.);
            else if (st.rfind("map:", 0) == 0) {
                read_map(st.substr(4), m, start);
            } else if (st != "truth")
                throw std::invalid_argument("start=map:FILE|truth|zero");
            if (arg("dress", "0") == "1") { // add an approximate posterior draw: M^-1/2 z (fills the prior-only modes)
                auto z = m.white_noise(std::stoull(arg("dress_seed", "77")));
                const auto d = post.apply_field_metric(z, par, w, -0.5);
                for (size_t q = 0; q < start.size(); ++q)
                    start[q] += d[q];
            }
            {
                std::ofstream f(opath(out + ".truth.f32"), std::ios::binary);
                write_f32(f, m, s);
            }
            FML::MCMC::HMCOptions o;
            o.warmup = int(num("warmup", "100"));
            o.samples = int(num("samples", "500"));
            o.n_leapfrog = int(num("leapfrog", "16"));
            o.step_size = num("step", "0.1");
            o.target_acceptance = num("accept", "0.8");
            o.seed = std::stoull(arg("seed", "1"));
            o.verbose_every = int(num("verbose", "10"));
            o.adapt_step_size = arg("adapt", "1") == "1";
            o.jitter = arg("jitter", "1") == "1";
            std::ofstream samples(opath(out + ".samples.f32"), std::ios::binary);
            auto w_u = m.workspace();
            std::ofstream trace(opath(out + ".hmc.csv"));
            trace << std::setprecision(12) << "draw,U\n";
            auto sink = [&](const FML::FIELDLEVEL::Field & field, const std::vector<double> &, size_t draw) {
                write_f32(samples, m, field);
                trace << draw << ',' << post.value(field, par, w_u) << '\n' << std::flush;
            };
            const auto t1 = std::chrono::steady_clock::now();
            auto r = FF::sample(post, start, par, o, false, sink);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::ofstream info(opath(out + ".hmc.txt"));
            info << std::setprecision(10) << "start " << st << "\nwarmup " << o.warmup << "\nsamples " << o.samples
                 << "\nleapfrog " << o.n_leapfrog << "\nseed " << o.seed << "\nacceptance " << r.acceptance
                 << "\ndivergences " << r.divergences << "\nstep_size " << r.step_size << "\nseconds " << sec
                 << "\nU_truth " << post.value(s, par, w_u) << "\nmesh " << m.configuration().mesh << "\nlambda "
                 << p.lambda << "\nkmax " << p.kmax << "\n";
            std::cout << "HMC acceptance " << r.acceptance << " divergences " << r.divergences << " step " << r.step_size
                      << " seconds " << sec << std::endl;
        } else if (cmd == "stiff") {
            par[0] = num("alpha", "1");
            for (int j = 0; j < NB; j++)
                par[1 + j] = num(bias_short[j], j < 4 ? "" : "0");
            auto post = FF::fixed_noise_posterior(m, data, noise_power, FF::InitialFieldPrior::WhitenedGaussian);
            FML::FIELDLEVEL::Field x0 = s;
            const std::string st = arg("start", "truth");
            if (st == "zero")
                std::fill(x0.begin(), x0.end(), 0.);
            else if (st.rfind("map:", 0) == 0) {
                std::ifstream f(st.substr(4), std::ios::binary);
                std::vector<double> row(5);
                for (size_t q = 0; q < x0.size(); ++q) {
                    f.read(reinterpret_cast<char *>(row.data()), 5 * sizeof(double));
                    x0[q] = row[4];
                }
            }
            const double eps = num("eps", "1e-3");
            const int iters = int(num("iterations", "20"));
            auto grad = [&](const FML::FIELDLEVEL::Field & f) {
                FML::FIELDLEVEL::Field gs;
                std::vector<double> gp;
                post.evaluate(f, par, w, gs, gp);
                return gs;
            };
            // Whitened Hessian-vector product: y = M^-1/2 H M^-1/2 v
            auto hv = [&](const FML::FIELDLEVEL::Field & v) {
                auto u = post.apply_field_metric(v, par, w, -0.5);
                FML::FIELDLEVEL::Field xp = x0, xm = x0;
                for (size_t q = 0; q < u.size(); ++q) {
                    xp[q] += eps * u[q];
                    xm[q] -= eps * u[q];
                }
                auto gpl = grad(xp), gmi = grad(xm);
                for (size_t q = 0; q < u.size(); ++q)
                    gpl[q] = (gpl[q] - gmi[q]) / (2 * eps);
                return post.apply_field_metric(gpl, par, w, -0.5);
            };
            auto v = m.white_noise(std::stoull(arg("seed", "5")));
            auto norm = [](const FML::FIELDLEVEL::Field & a) {
                double n2 = 0;
                for (double x : a)
                    n2 += x * x;
                return std::sqrt(n2);
            };
            double lam = 0, nv = norm(v);
            for (auto & x : v)
                x /= nv;
            for (int it = 0; it < iters; it++) {
                auto y = hv(v);
                double ray = 0;
                for (size_t q = 0; q < v.size(); ++q)
                    ray += v[q] * y[q];
                lam = ray;
                const double ny = norm(y);
                for (size_t q = 0; q < v.size(); ++q)
                    v[q] = y[q] / ny;
                std::cout << "power iteration " << it << " Rayleigh " << ray << " |Hv| " << ny << std::endl;
            }
            auto u = post.apply_field_metric(v, par, w, -0.5);
            std::ofstream f(opath(out + ".stiff.bin"), std::ios::binary);
            for (size_t q = 0; q < s.size(); ++q) {
                const auto x = m.layout().global_coordinate(q);
                const double row[5] = {double(x[0]), double(x[1]), double(x[2]), x0[q], u[q]};
                f.write(reinterpret_cast<const char *>(row), sizeof(row));
            }
            std::cout << "lambda_max " << lam << " -> step < " << 2 / std::sqrt(lam) << std::endl;
        } else if (cmd == "gradcheck") {
            par[0] = num("alpha", "1");
            for (int j = 0; j < NB; j++)
                par[1 + j] = num(bias_short[j], j < 4 ? "" : "0");
            auto post = FF::fixed_noise_posterior(m, data, noise_power, FF::InitialFieldPrior::WhitenedGaussian);
            FML::FIELDLEVEL::Field x0 = s;
            const std::string st = arg("start", "truth");
            if (st == "zero")
                std::fill(x0.begin(), x0.end(), 0.);
            else if (st.rfind("map:", 0) == 0) {
                std::ifstream f(st.substr(4), std::ios::binary);
                std::vector<double> row(5);
                for (size_t q = 0; q < x0.size(); ++q) {
                    f.read(reinterpret_cast<char *>(row.data()), 5 * sizeof(double));
                    x0[q] = row[4];
                }
            }
            auto v = m.white_noise(std::stoull(arg("seed", "7")));
            if (args.count("mode")) {
                int a, b, c;
                char d1, d2;
                std::istringstream ms(arg("mode"));
                ms >> a >> d1 >> b >> d2 >> c;
                const int n = m.configuration().mesh;
                for (size_t q = 0; q < v.size(); ++q) {
                    const auto x = m.layout().global_coordinate(q);
                    v[q] = std::cos(2 * M_PI * (a * double(x[0]) + b * double(x[1]) + c * double(x[2])) / n);
                }
            }
            FML::FIELDLEVEL::Field gs;
            std::vector<double> gp;
            const double U0 = post.evaluate(x0, par, w, gs, gp);
            double gv = 0;
            for (size_t q = 0; q < v.size(); ++q)
                gv += gs[q] * v[q];
            std::cout << std::setprecision(12) << "U0 " << U0 << " (value() " << post.value(x0, par, w) << ") g.v " << gv
                      << std::endl;
            for (double e : {1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5}) {
                FML::FIELDLEVEL::Field xp = x0, xm = x0;
                for (size_t q = 0; q < v.size(); ++q) {
                    xp[q] += e * v[q];
                    xm[q] -= e * v[q];
                }
                const double up = post.value(xp, par, w), um = post.value(xm, par, w);
                std::cout << "eps " << e << " FD " << (up - um) / (2 * e) << " ratio FD/g.v " << (up - um) / (2 * e) / gv
                          << " curvature " << (up + um - 2 * U0) / (e * e) << std::endl;
            }
        } else if (cmd == "leapfrog") {
            // One leapfrog trajectory with the HMC field mass (p = M^1/2 z, dx = eps M^-1 p): H along it
            par[0] = num("alpha", "1");
            for (int j = 0; j < NB; j++)
                par[1 + j] = num(bias_short[j], j < 4 ? "" : "0");
            auto post = FF::fixed_noise_posterior(m, data, noise_power, FF::InitialFieldPrior::WhitenedGaussian);
            FML::FIELDLEVEL::Field x = s;
            if (arg("start", "truth") == "zero")
                std::fill(x.begin(), x.end(), 0.);
            if (arg("dress", "0") == "1") {
                auto z = m.white_noise(std::stoull(arg("dress_seed", "77")));
                const auto d = post.apply_field_metric(z, par, w, -0.5);
                for (size_t q = 0; q < x.size(); ++q)
                    x[q] += d[q];
            }
            const double e = num("step", "0.1");
            const int L = int(num("leapfrog", "8"));
            auto z = m.white_noise(std::stoull(arg("seed", "3")));
            auto pm = post.apply_field_metric(z, par, w, 0.5);
            auto kin = [&](const FML::FIELDLEVEL::Field & mom) {
                auto vv = post.apply_field_metric(mom, par, w, -1.0);
                double k = 0;
                for (size_t q = 0; q < mom.size(); ++q)
                    k += 0.5 * mom[q] * vv[q];
                return k;
            };
            FML::FIELDLEVEL::Field g;
            std::vector<double> gp;
            double U = post.evaluate(x, par, w, g, gp);
            const double H0 = U + kin(pm);
            std::cout << std::setprecision(10) << "H0 " << H0 << " U " << U << " K " << H0 - U << " (expect K ~ N/2 = "
                      << x.size() / 2 << ")" << std::endl;
            for (int l = 0; l < L; l++) {
                for (size_t q = 0; q < x.size(); ++q)
                    pm[q] -= 0.5 * e * g[q];
                auto vel = post.apply_field_metric(pm, par, w, -1.0);
                for (size_t q = 0; q < x.size(); ++q)
                    x[q] += e * vel[q];
                U = post.evaluate(x, par, w, g, gp);
                for (size_t q = 0; q < x.size(); ++q)
                    pm[q] -= 0.5 * e * g[q];
                const double K = kin(pm);
                std::cout << "step " << l + 1 << " U " << U << " K " << K << " dH " << U + K - H0 << std::endl;
            }
        } else if (cmd == "gibbs") {
            par[0] = num("alpha0", "1");
            for (int j = 0; j < NB; j++)
                par[1 + j] = num(bias_short[j], j < 4 ? "" : "0");
            auto post = FF::fixed_noise_posterior(m, data, noise_power, FF::InitialFieldPrior::WhitenedGaussian);
            FML::FIELDLEVEL::Field field = s;
            const std::string st = arg("start", "truth");
            if (st.rfind("map:", 0) == 0) {
                read_map(st.substr(4), m, field);
            } else if (st == "zero")
                std::fill(field.begin(), field.end(), 0.);
            if (arg("dress", "1") == "1") {
                auto z = m.white_noise(std::stoull(arg("dress_seed", "77")));
                const auto d = post.apply_field_metric(z, par, w, -0.5);
                for (size_t q = 0; q < field.size(); ++q)
                    field[q] += d[q];
            }
            {
                std::ofstream f(opath(out + ".truth.f32"), std::ios::binary);
                write_f32(f, m, s);
            }
            const int iters = int(num("iterations", "200")), ntraj = int(num("hmc_traj", "2"));
            const int nsweep = int(num("scalar_sweeps", "5")), snap_every = int(num("snap_every", "5"));
            const uint64_t seed = std::stoull(arg("seed", "1"));
            std::ofstream g(opath(out + ".gibbs.csv")), snaps(opath(out + ".snaps.f32"), std::ios::binary);
            g << std::setprecision(10)
              << "iteration,alpha" << bias_header("b_", NB) << ",U,hmc_acceptance,scalar_acceptance,seconds\n";
            std::vector<double> weights;
            for (auto & mode : m.modes())
                weights.push_back(mode.weight);
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                // (1) field | scalars
                FML::MCMC::HMCOptions o;
                o.warmup = 0;
                o.samples = ntraj;
                o.n_leapfrog = int(num("leapfrog", "16"));
                o.step_size = num("step", "0.1");
                o.adapt_step_size = false;
                o.adapt_mass = false;
                o.seed = seed * 1000003ULL + it;
                o.verbose_every = 0;
                FML::MCMC::HMCResult r;
                if (ntraj > 0) {
                    r = FF::sample(post, field, par, o, false);
                    std::copy_n(r.last.begin(), field.size(), field.begin());
                }
                // (2) scalars | field
                double sacc = 0;
                if (arg("scalar", "fixedic") == "collapsed") {
                    // Collapsed Gibbs: alpha by Metropolis on p(alpha | s) = int db L p(b) (biases analytic, the box
                    // truncation of the bias prior ignored), then b | alpha, s exactly from its Gaussian (redrawn
                    // if outside the box). bprior=physical: uniform in b; scaled: uniform in (alpha b1, alpha^2 b2,
                    // alpha^2 bK, alpha blap), i.e. an extra alpha^6 (cubic: alpha^p for all, gb_powers, alpha^18).
                    const bool scaled = arg("bprior", "physical") == "scaled";
                    double power_sum = 0;
                    for (double x : bias_powers<NB>())
                        power_sum += x;
                    std::mt19937_64 rng(seed * 7919ULL + 100000ULL * (it + 1));
                    std::normal_distribution<double> nd(0, 1);
                    std::uniform_real_distribution<double> ud(0, 1);
                    auto logp = [&](double a, Collapsed<NB> & cl) {
                        auto q = par;
                        q[0] = a;
                        m.predict(field, q, w);
                        cl = collapse<NB>(gram_stats<NB>(m.bias_modes(w), data, weights, C));
                        if (!cl.ok)
                            return -HUGE_VAL;
                        return -0.5 * cl.chi2min - 0.5 * cl.logdet + (scaled ? power_sum * std::log(a) : 0.0);
                    };
                    Collapsed<NB> cur, prop;
                    double lc = logp(par[0], cur);
                    const double lo = m.parameters()[0].lower, hi = m.parameters()[0].upper, st = num("astep", "0.05");
                    for (int sw = 0; sw < nsweep; sw++) {
                        double a = par[0] + st * nd(rng);
                        while (a < lo || a > hi)
                            a = a < lo ? 2 * lo - a : 2 * hi - a;
                        const double lp = logp(a, prop);
                        if (std::log(ud(rng)) < lp - lc) {
                            par[0] = a;
                            lc = lp;
                            cur = prop;
                            sacc += 1.0 / nsweep;
                        }
                    }
                    const auto bp = biases<NB>();
                    for (int tries = 0; tries < 1000; tries++) {
                        double z[NB], u[NB];
                        for (auto & x : z)
                            x = nd(rng);
                        // b = mean + L^-T z
                        for (int i = NB - 1; i >= 0; i--) {
                            double x = z[i];
                            for (int k = i + 1; k < NB; k++)
                                x -= cur.L[k][i] * u[k];
                            u[i] = x / cur.L[i][i];
                        }
                        bool inside = true;
                        for (int j = 0; j < NB; j++)
                            inside &= cur.mean[j] + u[j] >= bp[j].lower && cur.mean[j] + u[j] <= bp[j].upper;
                        if (inside) {
                            for (int j = 0; j < NB; j++)
                                par[1 + j] = cur.mean[j] + u[j];
                            break;
                        }
                    }
                } else {
                FF::FixedICOptions fo;
                fo.amplitude_step = num("astep", "0.05");
                fo.bias_sweeps = 0;
                fo.warmup = 0;
                fo.samples = nsweep;
                fo.seed = seed * 7919ULL + 100000ULL * (it + 1);
                std::array<double, NB + 1> start5;
                std::array<double, NB> reference;
                for (int j = 0; j <= NB; ++j)
                    start5[j] = par[j];
                for (int j = 0; j < NB; ++j)
                    reference[j] = par[1 + j];
                auto provider = [&](double alpha) {
                    auto q = par;
                    q[0] = alpha;
                    m.predict(field, q, w);
                    return FF::FixedNoiseLinearBiasLikelihood<NB>(m.bias_modes(w), data, weights, C, reference);
                };
                auto sr = FF::sample_fixed_ic_joint_amplitude<NB>(provider, m.parameters()[0], biases<NB>(), start5, fo);
                for (int j = 0; j <= NB; ++j)
                    par[j] = sr.draws.back()[j];
                sacc = sr.sampling_acceptance;
                }
                const double U = post.value(field, par, w);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                g << it;
                for (double x : par)
                    g << ',' << x;
                g << ',' << U << ',' << r.acceptance << ',' << sacc << ',' << sec << '\n'
                  << std::flush;
                if (snap_every > 0 && it % snap_every == 0) {
                    write_f32(snaps, m, field);
                }
            }
        } else if (cmd == "condalpha") {
            // Collapsed conditional ln p(alpha | s) (biases integrated out, flat bias prior) on an alpha grid
            // (amin= amax= da=) for every field in fields=FILE.f32 (white fields in q order, float32, concatenated;
            // fields=truth uses the true field); first= last= every= select fields. Writes PREFIX.condalpha.csv
            // (field, alpha, chi2min, logdet, logp, bias means).
            std::vector<FML::FIELDLEVEL::Field> fs;
            std::vector<long> ids;
            const std::string ff = arg("fields");
            if (ff == "truth") {
                fs.push_back(s);
                ids.push_back(-1);
            } else {
                std::ifstream f(ff, std::ios::binary);
                if (!f)
                    throw std::runtime_error("missing " + ff);
                const long first = long(num("first", "0")), last = long(num("last", "1000000000")),
                           every = long(num("every", "1"));
                FML::FIELDLEVEL::Field x = s;
                for (long i = 0; read_f32(f, m, x); ++i) {
                    if (i < first || i > last || (i - first) % every != 0)
                        continue;
                    fs.push_back(x);
                    ids.push_back(i);
                }
            }
            std::ofstream f(opath(out + ".condalpha.csv"));
            f << std::setprecision(10) << "field,alpha,chi2min,logdet,logp" << bias_header("b_", NB) << "\n";
            for (size_t i = 0; i < fs.size(); ++i) {
                for (double alpha = num("amin", "0.5"); alpha <= num("amax", "1.5") + 1e-9; alpha += num("da", "0.025")) {
                    par[0] = alpha;
                    m.predict(fs[i], par, w);
                    const auto cl = collapse<NB>(gram_stats<NB>(m.bias_modes(w), data, weights, C));
                    f << ids[i] << ',' << alpha << ',' << cl.chi2min << ',' << cl.logdet << ','
                      << -0.5 * cl.chi2min - 0.5 * cl.logdet;
                    for (int j = 0; j < NB; j++)
                        f << ',' << cl.mean[j];
                    f << '\n';
                }
                f << std::flush;
                std::cout << "field " << ids[i] << " done\n" << std::flush;
            }
        } else if (cmd == "mhmc" || cmd == "mgradcheck" || cmd == "margalpha" || cmd == "mclmc") {
            if (arg("bias_prior", "uniform") != "gauss")
                throw std::invalid_argument(cmd + " needs bias_prior=gauss (exact marginalization)");
            FF::BiasMarginalizedPosterior<Grid, Order> post(m, data, noise_power);
            // bprior=scaled: the Gaussian bias prior is on (alpha b1, alpha^2 b2, alpha^2 bK, alpha blap) (powers
            // gb_powers=1,2,2,1), which removes the alpha^-6 prior volume; gb_mean/gb_sigma then refer to those.
            if (arg("bprior", "physical") == "scaled") {
                const auto pw = bias_powers<NB>();
                std::array<double, NB> powers;
                std::copy(pw.begin(), pw.end(), powers.begin());
                post.set_bias_scaling(powers, 0);
            } else if (arg("bprior", "physical") != "physical")
                throw std::invalid_argument("bprior=physical|scaled");
            auto field_from = [&](const std::string & st) {
                FML::FIELDLEVEL::Field x = s;
                if (st == "zero")
                    std::fill(x.begin(), x.end(), 0.);
                else if (st.rfind("map:", 0) == 0) {
                    read_map(st.substr(4), m, x);
                } else if (st.rfind("f32:", 0) == 0) { // f32:FILE:k, record k (0-based) of a .snaps.f32 file
                    const auto c = st.rfind(':');
                    std::ifstream f(st.substr(4, c - 4), std::ios::binary);
                    if (!f)
                        throw std::runtime_error("missing " + st.substr(4, c - 4));
                    for (int k = 0; k <= std::stoi(st.substr(c + 1)); ++k)
                        if (!read_f32(f, m, x))
                            throw std::runtime_error("start=f32: the file has fewer records");
                } else if (st != "truth")
                    throw std::invalid_argument("start=map:FILE|f32:FILE:k|truth|zero");
                return x;
            };
            if (cmd == "margalpha") {
                // Same field selection as condalpha
                const std::string ff = arg("fields");
                std::ofstream f(opath(out + ".margalpha.csv"));
                f << std::setprecision(12) << "field,alpha,U\n";
                std::ifstream in(ff, std::ios::binary);
                if (!in)
                    throw std::runtime_error("missing " + ff);
                const long first = long(num("first", "0")), last = long(num("last", "1000000000")),
                           every = long(num("every", "1"));
                FML::FIELDLEVEL::Field x = s, gs;
                std::vector<double> gt;
                for (long i = 0; read_f32(in, m, x); ++i) {
                    if (i < first || i > last || (i - first) % every != 0)
                        continue;
                    for (double alpha = num("amin", "0.5"); alpha <= num("amax", "1.5") + 1e-9;
                         alpha += num("da", "0.025"))
                        f << i << ',' << alpha << ',' << post.evaluate(x, {alpha}, w, gs, gt) << '\n';
                    f << std::flush;
                }
                return 0;
            }
            FML::FIELDLEVEL::Field start = field_from(arg("start", "truth"));
            std::vector<double> theta = {num("alpha0", "1")};
            if (cmd == "mgradcheck") {
                auto v = m.white_noise(std::stoull(arg("seed", "3")));
                const double va = num("dalpha", "1");
                FML::FIELDLEVEL::Field gs, xp, xm, g2;
                std::vector<double> gt, gt2;
                const double U0 = post.evaluate(start, theta, w, gs, gt);
                double gv = gt[0] * va;
                double gv_field = 0;
                for (size_t q = 0; q < v.size(); ++q)
                    gv_field += gs[q] * v[q];
                FML::SumOverTasks(&gv_field);
                gv += gv_field;
                std::cout << std::setprecision(12) << "U " << U0 << " dU/dalpha " << gt[0] << " g.v " << gv << "\n";
                for (double e : {1e-2, 1e-3, 1e-4, 1e-5, 1e-6}) {
                    xp = start;
                    xm = start;
                    for (size_t q = 0; q < v.size(); ++q) {
                        xp[q] += e * v[q];
                        xm[q] -= e * v[q];
                    }
                    const double Up = post.evaluate(xp, {theta[0] + e * va}, w, g2, gt2);
                    const double Um = post.evaluate(xm, {theta[0] - e * va}, w, g2, gt2);
                    const double fd = (Up - Um) / (2 * e);
                    std::cout << "eps " << e << " fd " << fd << " rel.err " << (fd - gv) / std::abs(gv) << "\n";
                }
                // alpha only
                for (double e : {1e-3, 1e-4, 1e-5}) {
                    const double fd = (post.evaluate(start, {theta[0] + e}, w, g2, gt2) -
                                       post.evaluate(start, {theta[0] - e}, w, g2, gt2)) /
                                      (2 * e);
                    std::cout << "alpha only eps " << e << " fd " << fd << " analytic " << gt[0] << "\n";
                }
                return 0;
            }
            if (arg("dress", "0") == "1") { // M^-1/2 z at the start scalars (fills the prior-only modes)
                const auto cb = post.conditional_bias(start, theta, w);
                auto z = m.white_noise(std::stoull(arg("dress_seed", "77")));
                const auto d = post.apply_field_metric(z, theta, cb.mean, w, -0.5);
                for (size_t q = 0; q < start.size(); ++q)
                    start[q] += d[q];
            }
            {
                std::ofstream f(opath(out + ".truth.f32"), std::ios::binary);
                write_f32(f, m, s);
            }
            const int snap_every = int(num("snap_every", "5"));
            std::ofstream snaps(opath(out + ".snaps.f32"), std::ios::binary);
            std::ofstream trace(opath(out + "." + cmd + ".csv"));
            trace << std::setprecision(10)
                  << "draw,alpha" << bias_header("bm_", NB) << bias_header("b_", NB) << ",seconds\n";
            auto w_s = m.workspace();
            std::mt19937_64 rng(std::stoull(arg("seed", "1")) + 999);
            std::normal_distribution<double> gauss;
            const auto t1 = std::chrono::steady_clock::now();
            auto sink = [&](const FML::FIELDLEVEL::Field & field, const std::vector<double> & th, size_t draw) {
                const auto cb = post.conditional_bias(field, th, w_s);
                std::array<double, NB> z, b;
                for (auto & x : z)
                    x = gauss(rng);
                for (int i = 0; i < NB; ++i) {
                    b[i] = cb.mean[i];
                    for (int j = 0; j <= i; ++j)
                        b[i] += cb.cholesky[i * NB + j] * z[j];
                }
                trace << draw << ',' << th[0];
                for (double x : cb.mean)
                    trace << ',' << x;
                for (double x : b)
                    trace << ',' << x;
                trace << ',' << std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() << '\n'
                      << std::flush;
                if (draw % size_t(snap_every) == 0) {
                    write_f32(snaps, m, field);
                }
            };
            if (cmd == "mclmc") {
                FML::MCMC::MCLMCOptions o;
                o.adjustment = arg("mams", "1") == "1" ? FML::MCMC::MCLMCAdjustment::Metropolis
                                                       : FML::MCMC::MCLMCAdjustment::Unadjusted;
                o.warmup = int(num("warmup", "100"));
                o.samples = int(num("samples", "500"));
                o.thin = int(num("thin", "1"));
                o.step_size = num("eps", "10");
                o.adapt_step_size = arg("adapt", "1") == "1";
                o.target_acceptance = num("accept", "0.9");
                o.target_eevpd = num("eevpd", "1e-6");
                o.L = num("L", "0");
                o.adapt_L = arg("adapt_L", "0") == "1";
                o.jitter = arg("jitter", "1") == "1";
                o.seed = std::stoull(arg("seed", "1"));
                o.verbose_every = int(num("verbose", "10"));
                std::vector<double> scale;
                if (arg("alpha_scale", "prior") != "prior")
                    scale = {num("alpha_scale")};
                const auto r = FF::sample_bias_marginalized_mclmc(post, start, theta, o, scale, sink);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                std::ofstream info(opath(out + ".mclmc.txt"));
                info << std::setprecision(10) << "start " << arg("start", "truth") << "\nalpha0 " << theta[0]
                     << "\nmams " << arg("mams", "1") << "\nwarmup " << o.warmup << "\nsamples " << o.samples
                     << "\nseed " << o.seed << "\nstep_size " << r.step_size << "\nL " << r.L << "\nacceptance "
                     << r.acceptance << "\neevpd " << r.eevpd << "\ndivergences " << r.divergences
                     << "\ngradient_evaluations " << r.gradient_evaluations << "\nseconds " << sec << "\nevaluations "
                     << post.evaluations() << "\n";
                std::cout << "MCLMC step " << r.step_size << " L " << r.L << " acceptance " << r.acceptance
                          << " eevpd " << r.eevpd << " divergences " << r.divergences << " seconds " << sec
                          << std::endl;
                return 0;
            }
            FML::MCMC::HMCOptions o;
            o.warmup = int(num("warmup", "100"));
            o.samples = int(num("samples", "500"));
            o.n_leapfrog = int(num("leapfrog", "16"));
            o.step_size = num("step", "0.05");
            o.target_acceptance = num("accept", "0.8");
            o.seed = std::stoull(arg("seed", "1"));
            o.verbose_every = int(num("verbose", "10"));
            o.jitter = arg("jitter", "1") == "1";
            auto r = FF::sample_bias_marginalized(post, start, theta, o, sink);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::ofstream info(opath(out + ".mhmc.txt"));
            info << std::setprecision(10) << "start " << arg("start", "truth") << "\nalpha0 " << theta[0] << "\nwarmup "
                 << o.warmup << "\nsamples " << o.samples << "\nleapfrog " << o.n_leapfrog << "\nseed " << o.seed
                 << "\nacceptance " << r.acceptance << "\ndivergences " << r.divergences << "\nstep_size "
                 << r.step_size << "\nalpha_mass " << (r.diagonal.empty() ? 0. : r.diagonal[0]) << "\nseconds " << sec
                 << "\nevaluations " << post.evaluations() << "\n";
            std::cout << "MHMC acceptance " << r.acceptance << " divergences " << r.divergences << " step "
                      << r.step_size << " seconds " << sec << std::endl;
        } else if (cmd == "chain") {
            FF::FixedICOptions o;
            o.amplitude_step = num("step", "0.01");
            o.seed = std::stoull(arg("seed", "1"));
            o.warmup = int(num("warmup", "256"));
            o.samples = int(num("draws", "2048"));
            const bool joint = arg("joint", "1") == "1";
            if (joint)
                o.bias_sweeps = 0;
            std::array<double, NB + 1> start;
            std::array<double, NB> reference;
            start[0] = num("alpha0", "1");
            for (int j = 0; j < NB; ++j)
                reference[j] = start[1 + j] = num(bias_short[j], j == 0 ? "2" : "0");
            int evals = 0;
            auto provider = [&](double alpha) {
                par[0] = alpha;
                m.predict(s, par, w);
                evals++;
                return FF::FixedNoiseLinearBiasLikelihood<NB>(m.bias_modes(w), data, weights, C, reference);
            };
            std::array<double, NB> powers;
            const auto pw = bias_powers<NB>();
            std::copy(pw.begin(), pw.end(), powers.begin());
            const auto t1 = std::chrono::steady_clock::now();
            auto r = joint ? FF::sample_fixed_ic_joint_amplitude<NB>(provider, m.parameters()[0], biases<NB>(), start, o)
                           : FF::sample_fixed_ic_amplitude<NB>(provider, m.parameters()[0], biases<NB>(), powers,
                                                               start, o);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::ofstream f(opath(out + ".chain.csv"));
            f << std::setprecision(12) << "draw,alpha" << bias_header("b_", NB) << ",potential\n";
            for (size_t i = 0; i < r.draws.size(); ++i) {
                f << i;
                for (auto x : r.draws[i])
                    f << ',' << x;
                f << ',' << r.potential[i] << '\n';
            }
            std::ofstream meta(opath(out + ".meta.csv"));
            meta << "seed,warmup,draws,step,joint,acceptance,forward_evaluations,support_rejections,seconds\n"
                 << o.seed << ',' << o.warmup << ',' << o.samples << ',' << o.amplitude_step << ',' << joint << ','
                 << r.sampling_acceptance << ',' << r.forward_evaluations << ',' << r.support_rejections << ',' << sec
                 << '\n';
            std::cout << "CHAIN " << out << " acceptance " << r.sampling_acceptance << " seconds " << sec << "\n";
        } else
            throw std::invalid_argument("unknown command " + cmd);
    }
    return 0;
}
