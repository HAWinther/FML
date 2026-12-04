#ifndef FML_FIELD_LEVEL_MARGINALIZED_BIAS_H
#define FML_FIELD_LEVEL_MARGINALIZED_BIAS_H
// Exact analytic marginalization of the Eulerian bias coefficients.
//
// The Eulerian tracer is linear in the four bias coefficients, d_pred = sum_a b_a C_a(s, theta), with the
// columns C_a computed from the evolved matter. With fixed Gaussian noise and independent Gaussian priors
// b_a ~ N(mu_a, sigma_a^2) (unbounded), the integral over b is Gaussian:
//
//   -ln p(d | s, theta) = U(b_hat) + P(b_hat) + 1/2 ln det A - 1/2 ln det Lambda,
//   A = G + Lambda,  G_ab = <C_a, C_b>,  Lambda = diag(1/sigma_a^2),  b_hat = argmin (U + P),
//
// with <x, y> = sum_k w_k Re(conj(x_k) y_k) / v the likelihood inner product (v = P_noise / V). By the
// envelope theorem the gradient of the first two terms is the likelihood gradient at fixed b = b_hat, and
// 1/2 d ln det A = sum_ab (A^-1)_ab <C_b, dC_a>. Both act on the columns, so one column pullback gives the
// exact gradient: G_a = [b_hat_a (C b_hat - d) + sum_b (A^-1)_ab C_b] / v.
//
// The sampled target is (white field s, spectrum parameters theta); b given (s, theta, d) is Gaussian with
// mean b_hat and covariance A^-1 (conditional_bias), so exact bias draws can be added to every sample.
//
// Optional amplitude-scaled bias prior (set_bias_scaling): the Gaussian prior is placed on c_a = theta_j^p_a b_a
// instead of b_a, with theta_j one spectrum parameter (e.g. the sigma8 ratio). Then d_pred = sum_a c_a C'_a with
// C'_a = theta_j^-p_a C_a, and the same exact marginal is taken over c. The explicit theta_j dependence of the
// columns adds sum_a (-p_a / theta_j) <G'_a, C'_a> to the gradient, and the column cotangents are G_a =
// theta_j^-p_a G'_a. conditional_bias still reports b (mean and Cholesky factor scaled back).
#include <FML/FieldLevel/DistributedEulerianLPT.h>
#include <FML/FieldLevel/FixedIC.h>
#include <FML/MCMC/MCLMC.h>

namespace FML::FIELDLEVEL::FRAMEWORK {
    template <class Grid = FML::GRID::FFTWGrid<3>, int BiasOrder = 2>
    class BiasMarginalizedPosterior {
      public:
        using Model = DistributedEulerianLPTModelT<Grid, BiasOrder>;
        static constexpr int N = int(Model::NBias);
        using Workspace = typename Model::Workspace;
        struct Conditional {
            std::array<double, N> mean{};
            std::array<double, N * N> covariance{}; // row-major A^-1
            std::array<double, N * N> cholesky{};   // lower L with L L^T = A^-1
        };

      private:
        const Model & model_;
        Modes data_;
        double noise_power_, variance_;
        size_t spectrum_size_;
        std::array<double, N> mean_{}, precision_{};
        std::array<double, N> scaling_powers_{};
        size_t scaling_index_{};
        bool scaled_{false};
        // Column scales s_a = theta_j^-p_a (all 1 without set_bias_scaling).
        std::array<double, N> column_scales(const std::vector<double> & theta) const {
            std::array<double, N> sc;
            sc.fill(1.);
            if (scaled_)
                for (int a = 0; a < N; ++a)
                    sc[a] = std::pow(theta[scaling_index_], -scaling_powers_[a]);
            return sc;
        }
        void scale_columns(std::array<Modes, N> & columns, const std::array<double, N> & sc) const {
            if (scaled_)
                FML::COMMUNICATION::collective_try(
                    [&] {
                        for (int a = 0; a < N; ++a)
                            for (auto & x : columns[a])
                                x *= sc[a];
                    },
                    "[MarginalizedBias] Column scaling");
        }
        std::vector<double> weights_;
        GaussianFieldLikelihood metric_likelihood_;
        mutable std::size_t evaluations_{};
        void require(bool ok, const char * message) const {
            if (model_.maximum(ok ? 0 : 1) != 0)
                throw std::invalid_argument(message);
        }
        struct Solve {
            std::array<double, N> b_hat{};
            std::array<double, N * N> inverse{}, lower{};
            double log_det{}, value{};
        };
        // A = G + Lambda (N x N, SPD): Cholesky, inverse and log determinant; b_hat from the cached quadratic.
        Solve solve(const FixedNoiseLinearBiasLikelihood<N> & like) const {
            const auto g0 = like.gradient(mean_); // dU/db at b = mu (the cache's reference point)
            std::array<double, N * N> A = like.gram();
            for (int a = 0; a < N; ++a)
                A[a * N + a] += precision_[a];
            Solve r;
            auto & L = r.lower;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j <= i; ++j) {
                    long double v = A[i * N + j];
                    for (int k = 0; k < j; ++k)
                        v -= (long double)L[i * N + k] * L[j * N + k];
                    if (i == j) {
                        if (!(v > 0) || !std::isfinite(double(v)))
                            throw UnrepresentableState("[MarginalizedBias] Bias precision not positive definite");
                        L[i * N + i] = std::sqrt(double(v));
                        r.log_det += 2 * std::log(L[i * N + i]);
                    } else
                        L[i * N + j] = double(v) / L[j * N + j];
                }
            auto solve_vector = [&](std::array<double, N> x) {
                for (int i = 0; i < N; ++i) {
                    for (int k = 0; k < i; ++k)
                        x[i] -= L[i * N + k] * x[k];
                    x[i] /= L[i * N + i];
                }
                for (int i = N - 1; i >= 0; --i) {
                    for (int k = i + 1; k < N; ++k)
                        x[i] -= L[k * N + i] * x[k];
                    x[i] /= L[i * N + i];
                }
                return x;
            };
            const auto step = solve_vector(g0);
            for (int a = 0; a < N; ++a)
                r.b_hat[a] = mean_[a] - step[a];
            for (int b = 0; b < N; ++b) {
                std::array<double, N> e{};
                e[b] = 1;
                const auto column = solve_vector(e);
                for (int a = 0; a < N; ++a)
                    r.inverse[a * N + b] = column[a];
            }
            r.value = like.value(r.b_hat);
            for (int a = 0; a < N; ++a)
                r.value += .5 * precision_[a] * (r.b_hat[a] - mean_[a]) * (r.b_hat[a] - mean_[a]);
            return r;
        }
        std::vector<double> parameters_for(const std::vector<double> & theta, const std::array<double, N> & b) const {
            std::vector<double> p(theta);
            p.insert(p.end(), b.begin(), b.end());
            return p;
        }

      public:
        // The model's bias priors must be Gaussian and unbounded (the marginal is then exact).
        BiasMarginalizedPosterior(const Model & model, Modes data, double noise_power)
            : model_(model), data_(std::move(data)), noise_power_(noise_power),
              variance_(noise_power / model.volume()),
              spectrum_size_(model.parameters().size() - N),
              metric_likelihood_(Execution<Model>::template likelihood<GaussianFieldLikelihood>(model, data_)) {
            require(std::isfinite(noise_power) && noise_power > 0, "[MarginalizedBias] Invalid noise power");
            model.controls({noise_power});
            bool gaussian = true;
            for (int a = 0; a < N; ++a) {
                const auto & prior = model.parameters()[spectrum_size_ + a];
                gaussian &= prior.prior == Prior::Gaussian && std::isinf(prior.lower) && std::isinf(prior.upper);
                mean_[a] = prior.mean;
                precision_[a] = 1 / (prior.sigma * prior.sigma);
            }
            require(gaussian, "[MarginalizedBias] Exact marginalization needs unbounded Gaussian bias priors");
            FML::COMMUNICATION::collective_try(
                [&] {
                    weights_.clear();
                    for (const auto & m : model.modes())
                        weights_.push_back(m.weight);
                },
                "[MarginalizedBias] Weights");
        }
        BiasMarginalizedPosterior(Model &&, Modes, double) = delete;
        const Model & model() const { return model_; }
        const Modes & data() const { return data_; }
        double noise_power() const { return noise_power_; }
        size_t parameter_count() const { return spectrum_size_; }
        // Number of evaluate() calls (forward + adjoint) made through this object.
        std::size_t evaluations() const { return evaluations_; }
        // Gaussian prior on c_a = theta[index]^powers[a] b_a instead of b_a (the model's bias prior means and
        // widths are then read as those of c). theta[index] must stay positive (its prior support).
        void set_bias_scaling(const std::array<double, N> & powers, size_t index = 0) {
            require(index < spectrum_size_, "[MarginalizedBias] Scaling parameter index");
            scaling_powers_ = powers;
            scaling_index_ = index;
            scaled_ = false;
            for (double x : powers)
                scaled_ |= x != 0;
        }
        const std::vector<Parameter> spectrum_parameters() const {
            return {model_.parameters().begin(), model_.parameters().begin() + spectrum_size_};
        }
        // Exact Gaussian conditional of the bias coefficients (replicated on all ranks).
        Conditional conditional_bias(const Field & white, const std::vector<double> & theta, Workspace & w) const {
            require(theta.size() == spectrum_size_, "[MarginalizedBias] Spectrum parameter dimension");
            model_.predict(white, parameters_for(theta, mean_), w);
            const auto sc = column_scales(theta);
            auto columns = model_.bias_modes(w);
            scale_columns(columns, sc);
            const FixedNoiseLinearBiasLikelihood<N> like(columns, data_, weights_, variance_, mean_);
            const auto r = solve(like);
            Conditional c;
            for (int a = 0; a < N; ++a) {
                c.mean[a] = sc[a] * r.b_hat[a]; // b = s c
                for (int b = 0; b < N; ++b)
                    c.covariance[a * N + b] = sc[a] * r.inverse[a * N + b] * sc[b];
            }
            for (int i = 0; i < N; ++i)
                for (int j = 0; j <= i; ++j) {
                    double v = c.covariance[i * N + j];
                    for (int k = 0; k < j; ++k)
                        v -= c.cholesky[i * N + k] * c.cholesky[j * N + k];
                    c.cholesky[i * N + j] = i == j ? std::sqrt(v) : v / c.cholesky[j * N + j];
                }
            return c;
        }
        // -ln of the bias-marginalized posterior of (white, theta) up to a constant, and its gradient.
        double evaluate(const Field & white, const std::vector<double> & theta, Workspace & w, Field & gs,
                        std::vector<double> & gtheta) const {
            require(white.size() == model_.cells() && theta.size() == spectrum_size_,
                    "[MarginalizedBias] State dimension mismatch");
            ++evaluations_;
            auto p = parameters_for(theta, mean_);
            if (!model_.in_support(p)) {
                gs.assign(white.size(), 0);
                gtheta.assign(theta.size(), 0);
                return HUGE_VAL;
            }
            double U = 0;
            try {
                model_.predict(white, p, w);
                const auto sc = column_scales(theta);
                auto columns = model_.bias_modes(w);
                scale_columns(columns, sc);
                const FixedNoiseLinearBiasLikelihood<N> like(columns, data_, weights_, variance_, mean_);
                const auto r = solve(like);
                U = r.value + .5 * r.log_det; // replicated (statistics are reduced)
                std::array<Modes, N> g;
                double explicit_theta = 0; // local: sum_a (-p_a / theta_j) <G'_a, C'_a>
                FML::COMMUNICATION::collective_try(
                    [&] {
                        for (auto & column : g)
                            column.assign(data_.size(), Complex(0));
                        for (size_t k = 0; k < data_.size(); ++k) {
                            Complex residual = -data_[k];
                            for (int a = 0; a < N; ++a)
                                residual += r.b_hat[a] * columns[a][k];
                            for (int a = 0; a < N; ++a) {
                                Complex value = r.b_hat[a] * residual;
                                for (int b = 0; b < N; ++b)
                                    value += r.inverse[a * N + b] * columns[b][k];
                                g[a][k] = value / variance_;
                            }
                        }
                        if (scaled_)
                            for (int a = 0; a < N; ++a)
                                for (size_t k = 0; k < data_.size(); ++k) {
                                    explicit_theta -= scaling_powers_[a] / theta[scaling_index_] * weights_[k] *
                                                      std::real(std::conj(g[a][k]) * columns[a][k]);
                                    g[a][k] *= sc[a]; // cotangent of the unscaled column
                                }
                    },
                    "[MarginalizedBias] Column cotangents");
                std::vector<double> gp;
                model_.pullback_columns(p, g, w, gs, gp);
                gtheta.assign(gp.begin(), gp.begin() + spectrum_size_);
                if (scaled_)
                    gtheta[scaling_index_] += explicit_theta;
            } catch (const UnrepresentableState &) {
                gs.assign(white.size(), 0);
                gtheta.assign(theta.size(), 0);
                return HUGE_VAL;
            }
            double prior = 0;
            for (size_t q = 0; q < white.size(); ++q) {
                prior += .5 * white[q] * white[q];
                gs[q] += white[q];
            }
            U += model_.sum(prior);
            for (auto & x : gtheta)
                x = model_.sum(x);
            for (size_t j = 0; j < spectrum_size_; ++j) {
                const auto & spec = model_.parameters()[j];
                U += spec.penalty(theta[j]);
                gtheta[j] += spec.derivative(theta[j]);
            }
            return U;
        }
        // The Eulerian posterior-aware field metric at the given bias values (frozen by the sampler).
        Field apply_field_metric(const Field & input, const std::vector<double> & theta,
                                 const std::array<double, N> & bias, Workspace & w, double exponent) const {
            return model_.apply_gaussian_field_metric(input, parameters_for(theta, bias), w, exponent,
                                                      metric_likelihood_, std::log(noise_power_));
        }
    };

    // HMC on (white field, spectrum parameters) of the bias-marginalized posterior. The field metric is the
    // Eulerian one at the initial point with the bias at its conditional mean (frozen, as for sample()).
    // The sink receives (white, theta, draw); draw exact bias samples with conditional_bias if needed.
    template <class Grid, int BiasOrder>
    FML::MCMC::HMCResult sample_bias_marginalized(const BiasMarginalizedPosterior<Grid, BiasOrder> & posterior, Field white,
                                                  std::vector<double> theta, FML::MCMC::HMCOptions options,
                                                  FieldSink sink = {}) {
        const auto & model = posterior.model();
        using E = Execution<typename BiasMarginalizedPosterior<Grid, BiasOrder>::Model>;
        E::hmc_controls(model, true, options);
        auto w = model.workspace();
        const size_t n = model.cells(), np = theta.size();
        if (white.size() != n || np != posterior.parameter_count())
            throw std::invalid_argument("[MarginalizedBias] Invalid HMC initial state");
        const auto frozen_theta = theta;
        const auto frozen_bias = posterior.conditional_bias(white, theta, w).mean;
        FML::MCMC::HMCMass mass;
        mass.n_custom = n;
        mass.apply_sqrt = [&](auto & x) { x = posterior.apply_field_metric(x, frozen_theta, frozen_bias, w, .5); };
        mass.apply_inverse = [&](auto & x) { x = posterior.apply_field_metric(x, frozen_theta, frozen_bias, w, -1); };
        options.lower.clear();
        options.upper.clear();
        for (const auto & v : posterior.spectrum_parameters()) {
            mass.diagonal.push_back(1 / (v.scale() * v.scale()));
            options.lower.push_back(v.lower);
            options.upper.push_back(v.upper);
        }
        Field field(n), gs;
        std::vector<double> gt, params = theta;
        auto potential = [&](const auto & state, auto & gradient) {
            std::copy_n(state.begin(), n, field.begin());
            std::copy_n(state.begin() + n, np, params.begin());
            const double U = posterior.evaluate(field, params, w, gs, gt);
            std::copy(gs.begin(), gs.end(), gradient.begin());
            std::copy(gt.begin(), gt.end(), gradient.begin() + n);
            return U;
        };
        size_t draw = 0;
        auto recorder = [&](const auto & state) {
            std::copy_n(state.begin(), n, field.begin());
            std::copy_n(state.begin() + n, np, params.begin());
            if (sink)
                sink(field, params, draw);
            ++draw;
            return params;
        };
        white.insert(white.end(), theta.begin(), theta.end());
        return FML::MCMC::run_hmc(potential, std::move(white), std::move(mass), options, recorder, E::hmc(model));
    }

    // MCLMC or MAMS (FML/MCMC/MCLMC.h; options.adjustment) on the same target. The field block is not preconditioned
    // (unit scale, as under the white prior); spectrum parameter j moves in units of parameter_scale[j] (default: its
    // prior scale), i.e. diagonal mass 1 / scale^2, within its bounds. The sink receives (white, theta, draw) for every
    // recorded sample. When a parameter is degenerate with the field amplitude (the sigma8 ratio: the likelihood sees
    // only theta s), give it a scale comparable to its width at fixed field and a trajectory length L well above the
    // default sqrt(d): the parameter then moves about L / sqrt(d) times its scale per trajectory.
    template <class Grid, int BiasOrder>
    FML::MCMC::MCLMCResult sample_bias_marginalized_mclmc(const BiasMarginalizedPosterior<Grid, BiasOrder> & posterior,
                                                          Field white, std::vector<double> theta,
                                                          FML::MCMC::MCLMCOptions options,
                                                          std::vector<double> parameter_scale = {}, FieldSink sink = {}) {
        const auto & model = posterior.model();
        using E = Execution<typename BiasMarginalizedPosterior<Grid, BiasOrder>::Model>;
        auto w = model.workspace();
        const size_t n = model.cells(), np = theta.size();
        if (white.size() != n || np != posterior.parameter_count())
            throw std::invalid_argument("[MarginalizedBias] Invalid MCLMC initial state");
        if (!parameter_scale.empty() && parameter_scale.size() != np)
            throw std::invalid_argument("[MarginalizedBias] parameter_scale needs one entry per spectrum parameter");
        FML::MCMC::MCLMCPreconditioner pre;
        pre.n_custom = n;
        options.lower.clear();
        options.upper.clear();
        const auto spectrum = posterior.spectrum_parameters();
        for (size_t j = 0; j < np; ++j) {
            const auto & v = spectrum[j];
            const double sc = parameter_scale.empty() ? v.scale() : parameter_scale[j];
            pre.diagonal.push_back(1 / (sc * sc));
            options.lower.push_back(v.lower);
            options.upper.push_back(v.upper);
        }
        Field field(n), gs;
        std::vector<double> gt, params = theta;
        auto potential = [&](const auto & state, auto & gradient) {
            std::copy_n(state.begin(), n, field.begin());
            std::copy_n(state.begin() + n, np, params.begin());
            const double U = posterior.evaluate(field, params, w, gs, gt);
            std::copy(gs.begin(), gs.end(), gradient.begin());
            std::copy(gt.begin(), gt.end(), gradient.begin() + n);
            return U;
        };
        size_t draw = 0;
        auto recorder = [&](const auto & state) {
            std::copy_n(state.begin(), n, field.begin());
            std::copy_n(state.begin() + n, np, params.begin());
            if (sink)
                sink(field, params, draw);
            ++draw;
            return params;
        };
        white.insert(white.end(), theta.begin(), theta.end());
        return FML::MCMC::run_mclmc(potential, white, std::move(pre), options, recorder, E::hmc(model));
    }
} // namespace FML::FIELDLEVEL::FRAMEWORK
#endif
