#ifndef FML_COSMOLOGY_PERTURBATIONS_PERTURBEDFIELDEQUATION_SCALARTENSOR_H
#define FML_COSMOLOGY_PERTURBATIONS_PERTURBEDFIELDEQUATION_SCALARTENSOR_H

// =====================================================================================================================
// The perturbations of a horndeski_lagrangian theory without cubic term (G3 = 0),
//   S = int sqrt(-g) [ F(phi) R/2 + K(phi, X) ] + S_m,   F = 2 G4(phi),
// written for the field perturbation delta phi itself. The alpha parameterization (PerturbedFieldEquation_HorndeskiAlpha.h)
// evolves v = -delta phi/phi', which is singular where the background field turns round (phi' = 0): its equations divide
// by D = alpha_K + 3 alpha_B^2/2 ~ phi'^2. Here nothing is divided by phi' (hl_dphi_perturbations = 1).
//
// Equations (Newtonian gauge, conformal time, H0 = c = kappa = 1; derived in
// Cosmology/EinsteinBoltzmannSolver/python/derive_scalar_tensor_dphi.py), with PhiP = -Phi, P1 = phi', P2 = phi'',
// H = a'/a, Hd = H', F_n = d^n F/dphi^n, K_i_j = d^i_phi d^j_X K on the background, and the variables Phi, dphi = delta phi
// and w = dphi' - phi' Psi (which removes Psi' from the scalar equation):
//   Psi    = PhiP - F1 dphi/F0 - Sig/(F0 k^2)                                                      (traceless ij)
//   PhiP'  from the 00 equation, w' from the scalar equation with delta R from the trace of the field equations
//          (which removes PhiP''); the coefficient of w' is (2 F0 (K_0_1 + 2 X K_0_2) + 3 F1^2)/(2 F0), regular at phi' = 0
//   dphi'  = w + phi' Psi
// with the matter (all species but the scalar) DR = a^2 delta rho, DP = a^2 delta p, Sig = (3/2) a^2 (rho + p) sigma.
//
// The background: phi(x) and dphi/dlna from the solution's table (columns 8, 9), the expansion of the background (the
// tabulated GR sum, as the alpha path), phi'' from the scalar field equation; F0..F2 and K_i_j (i + j <= 2) exactly from
// the expressions, F3 and K_0_3, K_1_2, K_2_1 by central differences of the second derivatives. All are tabulated on the
// solution's grid at construction and splined. Before the table (a < hl_a_ini) the field is held at its first value with
// dphi/dlna ~ a (as the attractor start). Initial conditions dphi = w = 0. Outputs delta_phi and w_dphi. Tensors:
// M*^2 = F, alpha_M = F1 dphi/dlna / F. Stability (optional): F > 0, no ghost 2 F (K_X + 2 X K_XX) + 3 F_phi^2 > 0 and
// c_s^2 = (2 F K_X + 3 F_phi^2) / (2 F (K_X + 2 X K_XX) + 3 F_phi^2) >= 0, from a_min to a_max.
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundModel_HorndeskiLagrangian.h>
#include <FML/Cosmology/Background/ComponentBackground.h>
#include <FML/Cosmology/Perturbations/PerturbationModel.h>
#include <FML/Cosmology/Perturbations/PerturbationTypes.h>
#include <FML/Cosmology/Perturbations/PerturbedFieldEquation.h>
#include <FML/Spline/Spline.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace FML::COSMOLOGY::PERTURBATIONS {

    /// The background coefficients of the delta phi equations, tabulated on the solution's grid
    class ScalarTensorBackground {
      public:
        enum { F0, F1, F2, F3, K10, K01, K02, K03, K11, K12, K20, K21, PX, PXX, NQ };

        ScalarTensorBackground(const BACKGROUND::ComponentBackground & bg,
                               bool check_stability,
                               double stability_a_max,
                               double stability_a_min) {
            const BACKGROUND::LagrangianDarkEnergySpecies * de = nullptr;
            for (const auto & s : bg.species())
                if (const auto * d = dynamic_cast<const BACKGROUND::LagrangianDarkEnergySpecies *>(s.get()))
                    de = d;
            const std::string msg = "[horndeski_lagrangian, delta phi perturbations] ";
            if (not de or not de->lagrangian())
                throw std::invalid_argument(msg + "the background is not a horndeski_lagrangian one");
            if (bg.parameters().Omega_k != 0.0)
                throw std::invalid_argument(msg + "only flat cosmologies");
            const auto & L = *de->lagrangian();
            if (L.G3.text() != "0")
                throw std::invalid_argument(msg + "need G3 = 0 (hl_dphi_perturbations = 1 is for F(phi) R/2 + K(phi, X))");
            const auto & t = de->table();
            const size_t n = t.a().size();
            if (n < 4 or t.col[8].size() != n or t.col[9].size() != n)
                throw std::invalid_argument(msg + "the solution table has no phi");
            std::vector<double> xs(n);
            std::array<std::vector<double>, NQ> q;
            for (auto & v : q)
                v.resize(n);
            double minF = 1e300, minDk = 1e300, mincs2 = 1e300, xF = 2.0, xD = 2.0, xc = 2.0;
            const double x_chk_hi = std::log(stability_a_max), x_chk_lo = stability_a_min > 0 ? std::log(stability_a_min) : -1e300;
            for (size_t i = 0; i < n; i++) {
                const double x = std::log(t.a()[i]), phi = t.col[8][i], phix = t.col[9][i];
                xs[i] = x;
                const double E = bg.E(x), Lg = bg.dlogEdx(x);
                const double pd = E * phix, X = 0.5 * pd * pd; // cosmic time, H0 = 1
                const auto g4 = L.G4.eval(phi, X, L.params);
                const auto k0 = L.K.eval(phi, X, L.params);
                const double hp = 1e-4 * std::max(1.0, std::abs(phi));
                const auto g4p = L.G4.eval(phi + hp, X, L.params), g4m = L.G4.eval(phi - hp, X, L.params);
                const auto kp = L.K.eval(phi + hp, X, L.params), km = L.K.eval(phi - hp, X, L.params);
                double k03 = 0.0;
                if (X > 0.0) {
                    const double hx = 1e-4 * X;
                    k03 = (L.K.eval(phi, X + hx, L.params).xx - L.K.eval(phi, X - hx, L.params).xx) / (2.0 * hx);
                }
                q[F0][i] = 2.0 * g4.v;
                q[F1][i] = 2.0 * g4.p;
                q[F2][i] = 2.0 * g4.pp;
                q[F3][i] = (g4p.pp - g4m.pp) / hp; // 2 x (difference / 2h)
                q[K10][i] = k0.p;
                q[K01][i] = k0.x;
                q[K02][i] = k0.xx;
                q[K03][i] = k03;
                q[K11][i] = k0.px;
                q[K12][i] = (kp.xx - km.xx) / (2.0 * hp);
                q[K20][i] = k0.pp;
                q[K21][i] = (kp.px - km.px) / (2.0 * hp);
                // phiddot from the scalar field equation (G3 = 0):
                // (K_X + 2 X K_XX) phiddot + 2 X K_Xphi + 3 H phidot K_X - K_phi - 6 G4_phi (2 H^2 + Hdot) = 0
                const double kin = k0.x + 2.0 * X * k0.xx;
                if (not(kin != 0.0) or not std::isfinite(kin))
                    throw std::invalid_argument(msg + "K_X + 2 X K_XX = 0: the field equation is singular");
                const double Hdot = E * E * Lg;
                const double pdd = -(2.0 * X * k0.px + 3.0 * E * pd * k0.x - k0.p - 6.0 * g4.p * (2.0 * E * E + Hdot)) / kin;
                q[PX][i] = phix;
                q[PXX][i] = pdd / (E * E) - phix * Lg;
                for (int c = 0; c < NQ; c++)
                    if (not std::isfinite(q[c][i]))
                        throw std::runtime_error(msg + "non-finite background coefficient at a = " + std::to_string(t.a()[i]));
                if (x >= x_chk_lo and x <= x_chk_hi) {
                    const double Fv = q[F0][i], Fp = q[F1][i];
                    const double Dk = 2.0 * Fv * kin + 3.0 * Fp * Fp, Nk = 2.0 * Fv * k0.x + 3.0 * Fp * Fp;
                    if (Fv < minF) {
                        minF = Fv;
                        if (Fv <= 0.0)
                            xF = std::min(xF, x);
                    }
                    if (Dk < minDk) {
                        minDk = Dk;
                        if (Dk <= 0.0)
                            xD = std::min(xD, x);
                    }
                    if (Dk > 0.0) {
                        mincs2 = std::min(mincs2, Nk / Dk);
                        if (Nk < 0.0)
                            xc = std::min(xc, x);
                    }
                }
            }
            x_lo = xs.front();
            x_hi = xs.back();
            const char * names[NQ] = {"F0", "F1", "F2", "F3", "K10", "K01", "K02", "K03", "K11", "K12", "K20", "K21", "phix", "phixx"};
            for (int c = 0; c < NQ; c++) {
                first[c] = q[c].front();
                spl[c].create(xs, q[c], std::string("scalar-tensor ") + names[c]);
            }
            std::ostringstream os;
            os << "horndeski_lagrangian (F(phi) R/2 + K), delta phi perturbations: min F = " << minF
               << ", min 2F(K_X + 2X K_XX) + 3F_phi^2 = " << minDk << ", min c_s^2 = " << mincs2;
            text = os.str();
            if (check_stability) {
                std::ostringstream e;
                e << msg;
                if (xF <= 1.5) {
                    e << "M*^2 = F <= 0 from a = " << std::exp(xF);
                    throw std::invalid_argument(e.str());
                }
                if (xD <= 1.5) {
                    e << "ghost instability (2 F (K_X + 2 X K_XX) + 3 F_phi^2 <= 0 from a = " << std::exp(xD) << ")";
                    throw std::invalid_argument(e.str());
                }
                if (xc <= 1.5) {
                    e << "gradient instability (c_s^2 < 0 from a = " << std::exp(xc) << ")";
                    throw std::invalid_argument(e.str());
                }
            }
        }
        std::string info() const { return text; }

        /// The coefficients at x (before the table: phi held, dphi/dlna ~ a; after it: the last values)
        void at(double x, double * out) const {
            if (x < x_lo) {
                for (int c = 0; c < NQ; c++)
                    out[c] = first[c];
                out[PX] = first[PX] * std::exp(x - x_lo);
                out[PXX] = out[PX];
                return;
            }
            const double xc = std::min(x, x_hi);
            for (int c = 0; c < NQ; c++)
                out[c] = spl[c](xc);
        }
        /// M*^2 = F and alpha_M = F_phi dphi/dlna / F
        void tensor(double x, double & M2, double & aM) const {
            double c[NQ];
            at(x, c);
            M2 = c[F0];
            aM = c[F1] * c[PX] / c[F0];
        }

      private:
        double x_lo = 0.0, x_hi = 0.0;
        std::array<double, NQ> first{};
        std::array<FML::INTERPOLATION::SPLINE::GSLSpline, NQ> spl;
        std::string text;
    };

    class PerturbedFieldEquation_ScalarTensor : public PerturbedFieldEquation {
      public:
        PerturbedFieldEquation_ScalarTensor(std::shared_ptr<const ScalarTensorBackground> st, const PerturbationContext & ctx)
            : PerturbedFieldEquation(ctx), st(std::move(st)) {
            if (not this->st)
                throw std::invalid_argument("[PerturbedFieldEquation_ScalarTensor] no background");
        }
        std::string name() const override { return "horndeski_lagrangian (delta phi)"; }
        std::string info() const override { return st->info(); }

        int n_vars() const override { return 3; }
        int cache_size() const override { return ScalarTensorBackground::NQ; }
        void update_cache(const ModeAtX & b, double * cache) const override { st->at(b.x, cache); }
        void initial_conditions(const ModeAtX &, const InitialData & ic, double * y) const override {
            y[0] = ic.Phi;
            y[1] = 0.0;
            y[2] = 0.0;
        }

        /// See the header; units H0 = c = kappa = 1, conformal time (as PerturbedFieldEquation_HorndeskiAlpha)
        MetricAtX metric(const ModeAtX & b,
                         const double * c,
                         const double * y,
                         const Moments & total,
                         double * dydx) const override {
            using Q = ScalarTensorBackground;
            const double a = b.a, H0sq = b.H0a2 / (a * a), H0 = std::sqrt(H0sq);
            const double H = b.Hp / H0, k = b.ckH * H, k2 = k * k;
            const double Hd = H * H * b.dHpH;
            const double DR = 3.0 * total.drho / H0sq, DP = 3.0 * total.dp / H0sq, Sig = 3.0 * total.shear / H0sq;
            const double F0 = c[Q::F0], F1 = c[Q::F1], F2 = c[Q::F2], F3 = c[Q::F3];
            const double K_1_0 = c[Q::K10], K_0_1 = c[Q::K01], K_0_2 = c[Q::K02], K_0_3 = c[Q::K03], K_1_1 = c[Q::K11],
                         K_1_2 = c[Q::K12], K_2_0 = c[Q::K20], K_2_1 = c[Q::K21];
            const double P1 = H * c[Q::PX], P2 = H * H * (b.dHpH * c[Q::PX] + c[Q::PXX]);
            const double PhiP = -y[0], dphi = y[1], W = y[2];
            const double a2 = a * a, a4 = a2 * a2, H2 = H * H, H3 = H2 * H, F02 = F0 * F0, F12 = F1 * F1, F13 = F12 * F1;
            const double P12 = P1 * P1, P13 = P12 * P1, P14 = P12 * P12, P15 = P14 * P1;

            const double Psi = PhiP - F1 * dphi / F0 - Sig / (F0 * k2);
            const double den00 = 2.0 * F0 * H + F1 * P1;
            const double PhiPd = (-DR * a2 - 6.0 * F0 * H2 * Psi * a2 - 2.0 * F0 * PhiP * a2 * k2 + 3.0 * F1 * H2 * a2 * dphi -
                                  3.0 * F1 * H * P1 * Psi * a2 + 3.0 * F1 * H * W * a2 + F1 * a2 * dphi * k2 +
                                  3.0 * F2 * H * P1 * a2 * dphi - K_0_1 * P1 * W * a2 - K_0_2 * P13 * W + K_1_0 * a4 * dphi -
                                  K_1_1 * P12 * a2 * dphi) /
                                 (3.0 * a2 * den00);
            const double kin = 2.0 * F0 * K_0_1 * a2 + 2.0 * F0 * K_0_2 * P12 + 3.0 * F12 * a2;
            const double den = a2 * den00 * kin;
            const double c_DP = 3.0 * F1 * a4 * (-2.0 * F0 * H - F1 * P1);
            const double c_DR = 2.0 * a4 * (F0 * F1 * H - F0 * K_0_1 * P1 - F12 * P1);
            const double c_dphi =
                a2 * (12.0 * F02 * F2 * H3 * a2 + 12.0 * F02 * F2 * H * Hd * a2 - 8.0 * F02 * H2 * K_1_1 * P1 * a2 +
                      4.0 * F02 * H2 * K_1_2 * P13 - 4.0 * F02 * H * K_0_1 * a2 * k2 - 4.0 * F02 * H * K_1_1 * P2 * a2 -
                      4.0 * F02 * H * K_1_2 * P12 * P2 + 4.0 * F02 * H * K_2_0 * a4 - 4.0 * F02 * H * K_2_1 * P12 * a2 -
                      12.0 * F0 * F12 * H3 * a2 - 12.0 * F0 * F12 * H * Hd * a2 - 6.0 * F0 * F12 * H * a2 * k2 -
                      6.0 * F0 * F1 * F2 * H2 * P1 * a2 - 6.0 * F0 * F1 * F2 * H * P2 * a2 + 6.0 * F0 * F1 * F2 * Hd * P1 * a2 -
                      6.0 * F0 * F1 * F3 * H * P12 * a2 + 6.0 * F0 * F1 * H2 * K_0_1 * P1 * a2 - 8.0 * F0 * F1 * H * K_1_0 * a4 -
                      2.0 * F0 * F1 * H * K_1_1 * P12 * a2 + 2.0 * F0 * F1 * H * K_1_2 * P14 - 2.0 * F0 * F1 * K_1_1 * P1 * P2 * a2 -
                      2.0 * F0 * F1 * K_1_2 * P13 * P2 + 2.0 * F0 * F1 * K_2_0 * P1 * a4 - 2.0 * F0 * F1 * K_2_1 * P13 * a2 +
                      6.0 * F0 * F2 * H * K_0_1 * P12 * a2 + 2.0 * F0 * K_0_1 * K_1_0 * P1 * a4 -
                      2.0 * F0 * K_0_1 * K_1_1 * P13 * a2 + 3.0 * F13 * H2 * P1 * a2 - 6.0 * F13 * Hd * P1 * a2 +
                      3.0 * F12 * F2 * H * P12 * a2 - 3.0 * F12 * F2 * P1 * P2 * a2 - 3.0 * F12 * F3 * P13 * a2 -
                      F12 * K_1_0 * P1 * a4 - 2.0 * F12 * K_1_1 * P13 * a2);
            const double c_W =
                -8.0 * F02 * H2 * K_0_1 * a4 + 4.0 * F02 * H2 * K_0_2 * P12 * a2 + 4.0 * F02 * H2 * K_0_3 * P14 -
                12.0 * F02 * H * K_0_2 * P1 * P2 * a2 - 4.0 * F02 * H * K_0_3 * P13 * P2 - 4.0 * F02 * H * K_1_1 * P1 * a4 -
                4.0 * F02 * H * K_1_2 * P13 * a2 - 12.0 * F0 * F12 * H2 * a4 - 12.0 * F0 * F1 * F2 * H * P1 * a4 -
                2.0 * F0 * F1 * H * K_0_1 * P1 * a4 + 4.0 * F0 * F1 * H * K_0_2 * P13 * a2 + 2.0 * F0 * F1 * H * K_0_3 * P15 -
                6.0 * F0 * F1 * K_0_2 * P12 * P2 * a2 - 2.0 * F0 * F1 * K_0_3 * P14 * P2 - 2.0 * F0 * F1 * K_1_1 * P12 * a4 -
                2.0 * F0 * F1 * K_1_2 * P14 * a2 - 2.0 * F0 * K_0_1 * K_0_1 * P12 * a4 - 2.0 * F0 * K_0_1 * K_0_2 * P14 * a2 +
                3.0 * F13 * H * P1 * a4 - 6.0 * F12 * F2 * P12 * a4 - 5.0 * F12 * K_0_1 * P12 * a4 -
                2.0 * F12 * K_0_2 * P14 * a2;
            const double c_Psi =
                a2 * (-4.0 * F02 * H2 * K_0_1 * P1 * a2 - 4.0 * F02 * H2 * K_0_2 * P13 + 4.0 * F02 * H * K_0_1 * P2 * a2 +
                      4.0 * F02 * H * K_0_2 * P12 * P2 - 6.0 * F0 * F12 * H2 * P1 * a2 + 6.0 * F0 * F12 * H * P2 * a2 -
                      2.0 * F0 * F1 * H * K_0_1 * P12 * a2 - 2.0 * F0 * F1 * H * K_0_2 * P14 + 2.0 * F0 * F1 * K_0_1 * P1 * P2 * a2 +
                      2.0 * F0 * F1 * K_0_2 * P13 * P2 - 3.0 * F13 * H * P12 * a2 + 3.0 * F13 * P1 * P2 * a2);
            const double c_PhiP = 2.0 * F0 * P1 * a4 * k2 * (-2.0 * F0 * K_0_1 - 3.0 * F12);
            const double Wd = (c_DP * DP + c_DR * DR + c_dphi * dphi + c_W * W + c_Psi * Psi + c_PhiP * PhiP) / den;

            MetricAtX m;
            m.Phi = y[0];
            m.Psi = Psi;
            dydx[0] = -PhiPd / H; // d/dx = (1/H) d/dtau
            dydx[1] = (W + P1 * Psi) / H;
            dydx[2] = Wd / H;
            m.dPhi = dydx[0];
            return m;
        }
        std::vector<std::string> output_names() const override { return {"delta_phi", "w_dphi"}; }
        void outputs(const ModeAtX &, const double *, const double * y, const MetricAtX &, double * out) const override {
            out[0] = y[1];
            out[1] = y[2];
        }
        TensorCoefficients tensor(double x) const override {
            double M2, aM;
            st->tensor(x, M2, aM);
            return {M2, aM, 0.0};
        }

      private:
        std::shared_ptr<const ScalarTensorBackground> st;
    };

    /// horndeski_lagrangian with G3 = 0 and the delta phi perturbations: the standard species and the field equations
    /// above
    class PerturbationModel_ScalarTensor : public PerturbationModel {
      public:
        PerturbationModel_ScalarTensor(BACKGROUND::ComponentBackgroundPtr background,
                                       bool check_stability = true,
                                       double stability_a_max = 1.0,
                                       double stability_a_min = 0.0)
            : PerturbationModel(std::move(background)), standard(*bg),
              st(std::make_shared<const ScalarTensorBackground>(*bg, check_stability, stability_a_max, stability_a_min)) {}
        std::string name() const override { return "horndeski_lagrangian"; }
        const ScalarTensorBackground & scalar_tensor_background() const { return *st; }

        SpeciesPerturbationList species_perturbations(const PerturbationContext & ctx) const override {
            check(ctx);
            SpeciesPerturbationList list;
            standard.add_to(ctx, list);
            return list;
        }
        std::unique_ptr<PerturbedFieldEquation>
        field_equation_perturbations(const PerturbationContext & ctx) const override {
            check(ctx);
            return std::make_unique<PerturbedFieldEquation_ScalarTensor>(st, ctx);
        }

      private:
        StandardSpeciesPerturbations standard;
        std::shared_ptr<const ScalarTensorBackground> st;
    };

} // namespace FML::COSMOLOGY::PERTURBATIONS

#endif
