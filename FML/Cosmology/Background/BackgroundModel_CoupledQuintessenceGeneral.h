#ifndef FML_COSMOLOGY_BACKGROUND_BACKGROUNDMODEL_COUPLEDQUINTESSENCEGENERAL_H
#define FML_COSMOLOGY_BACKGROUND_BACKGROUNDMODEL_COUPLEDQUINTESSENCEGENERAL_H

// =====================================================================================================================
// Coupled quintessence with a general potential and coupling (coupled_quintessence_general): a scalar field phi (in
// reduced Planck masses) with V = 3 H0^2 M_pl^2 V0 u(phi) that exchanges energy with the cold dark matter, whose
// particles have the mass m(phi) ~ A(phi). u and A are expressions in phi and p0 ... p9 (cq_V, cq_A; Expression.h,
// with exact derivatives). With x = ln a, densities in units of rho_c0, v = V0 u and beta(phi) = -dlnA/dphi:
//   rho_c = C A(phi)/A(phi_ini) e^{-3x},     rho_c' = -(3 + beta phi_x) rho_c
//   phi_xx = -(3 + dlnE/dx) phi_x - 3 v_phi/E^2 + 3 beta rho_c/E^2
//   E^2 = (rho_o + rho_c + v) / (1 - phi_x^2/6)          (rho_o: all other species + Omega_k e^{-2x})
// as coupled_quintessence (BackgroundModel_CoupledQuintessence.h, the exponential case, which is kept as it is: this
// is a separate class, GeneralCoupledDarkSector). The field is at rest at phi_ini at a = cqg_a_ini and is evolved from
// e^-25 on the radiation-era solution that joins that start (cqg_held = 1: held at phi_ini until cqg_a_ini, the
// perturbation held too); the early CDM density is Omega_cdm and V0 is shot for E(0) = 1, or (cqg_today = 1) Omega_cdm
// and Omega_phi today as coupled_quintessence. A breakdown after today ends the solution shortly before
// it. The species are GeneralCoupledCDMSpecies (Component::CDM) and GeneralCoupledFieldSpecies (DarkEnergy); the field
// equations are GR. Perturbations: Perturbations/PerturbationModel_CoupledQuintessenceGeneral.h. This model is in the
// Einstein-Boltzmann solver only (SimulationCode, TreePMCode and AMRCode use coupled_quintessence).
// From Kazuya's theory-scan patches, where it generalized CoupledDarkSector itself; kept separate here so that
// coupled_quintessence, fading_dark_sector and the N-body codes are untouched.
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundParameters.h>
#include <FML/Cosmology/Background/ComponentBackground.h>
#include <FML/Cosmology/Background/Expression.h>
#include <FML/Cosmology/Background/FieldEquation_GeneralRelativity.h>
#include <FML/Cosmology/Background/Species.h>
#include <FML/ODESolver/ODESolver.h>
#include <FML/Spline/Spline.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace FML::COSMOLOGY::BACKGROUND {

    /// The potential shape u (V = V0 u) and the CDM mass function A (m ~ A(phi), beta = -dlnA/dphi) of a coupled dark
    /// sector, each as value, d/dphi and d2/dphi2 (Jet2: v, p, pp)
    struct GeneralCoupledDarkSectorFunctions {
        std::function<Jet2(double)> u, A;
        // Precision of the field integration: output points per e-fold (the splines of phi and phi') and the relative and
        // absolute tolerances of the rk8pd steps. The defaults are those of the validation runs (the absolute tolerance
        // 1e-12, its value before these options); 100 and 1e-11 change chi^2 of background data by < 1e-5 at a third of
        // the cost (parameter scans).
        double points_per_efold = 400.0, rtol = 1e-14, atol = 1e-12;
        // > 0: the field is integrated to x = future only (fits of background data: a breakdown after today does not
        // matter; phi is held at its last value beyond); 0: to max(0, the range's x_max) + 1
        double future = 0.0;
        // != 0: the first guess of V0 for E(0) = 1 (e.g. from a fit of a nearby point); 0: the LCDM-like guess
        double V0_guess = 0.0;
    };

    /// The background solution of the coupled field and CDM
    class GeneralCoupledDarkSector {
      public:
        /// Today: C and V0 such that rho_c(0) = Omega_c and rho_phi(0) = Omega_phi (coupled_quintessence).
        /// Early: rho_c = Omega_c A(phi)/A(phi_ini) e^{-3x} (Omega_c is the early value, omega_cdm before the coupling
        /// acts) and V0 such that E(0) = 1 (coupled_quintessence_general; as the scan of the theory space)
        enum class Normalization { Today, Early };

        /// General potential shape u and mass function A; the field starts at rest at phi_ini at x_ini (and stays
        /// there before). Omega_phi is used only with Normalization::Today. With x_rest > x_start the field instead
        /// starts at rest at x_start at phi_ini - 2 y, y = dphi/dlna of the radiation-era solution phi' ~ a at x_rest:
        /// later it is the solution that starts at rest at phi_ini at x_rest (phi = phi_ini + y (a/a_r + a_r/a - 2)
        /// in the radiation era), but it solves its equations at all times, as the perturbations need (held at rest
        /// until x_rest, the field's force is switched off before x_rest, which the perturbations cannot follow
        /// adiabatically). rho_c = Omega_c A(phi)/A(phi_ini) a^-3 in both cases.
        GeneralCoupledDarkSector(GeneralCoupledDarkSectorFunctions functions,
                          double phi_ini,
                          double x_start,
                          Normalization normalization,
                          ComponentBackground::SpeciesList others,
                          double Omega_k,
                          double Omega_c,
                          double Omega_phi,
                          BackgroundRange r = {},
                          double x_rest = -1e300)
            : C(Omega_c), fn(std::move(functions)), phi0(phi_ini), phi_start(phi_ini), x_rest_(x_rest), Omega_k(Omega_k),
              others(std::move(others)) {
            const std::string msg = "[coupled_quintessence_general] ";
            if (not fn.u or not fn.A)
                throw std::invalid_argument(msg + "Need the potential shape and the coupling function");
            if (not(Omega_c > 0.0))
                throw std::invalid_argument(msg + "Need Omega_c > 0");
            x_ini = x_start;
            x_fin = x_target = fn.future > 0.0 ? fn.future : std::max(r.x_max, 0.0) + 1.0;
            if (not(x_ini < -2.0))
                throw std::invalid_argument(msg + "The field must start before a = e^-2");
            lnA0 = lnA(phi0).v;
            if (not std::isfinite(lnA0))
                throw std::invalid_argument(msg + "Need A(phi_ini) > 0");
            if (normalization == Normalization::Today)
                normalize_today(Omega_c, Omega_phi);
            else
                normalize_early();
        }

        double phi(double x) const { return x < x_ini ? phi_start : phi_spline(std::min(x, x_fin)); }
        double dphidx(double x) const { return x < x_ini or x > x_fin ? 0.0 : dphi_spline(x); }
        double v(double f) const { return V0 * fn.u(f).v; }
        double v_phi(double f) const { return V0 * fn.u(f).p; }
        double v_phiphi(double f) const { return V0 * fn.u(f).pp; }
        /// The coupling beta(phi) = -dlnA/dphi and its derivative (constant beta for the exponential model)
        double beta_of(double f) const { return -lnA(f).p; }
        double dbeta_of(double f) const { return -lnA(f).pp; }
        /// d^2phi/dx^2 from the field equation (0 before the start, where the field is held), and dlnE/dx
        double ddphidx(double x) const {
            if (x < x_ini or x > x_fin)
                return 0.0;
            const double f = phi(x), df = dphidx(x);
            const double e2 = E2(x, f, df);
            return -(3.0 + dlnE(x, f, df)) * df - 3.0 * v_phi(f) / e2 + 3.0 * beta_of(f) * rc_of(x, f) / e2;
        }
        double dlnEdx(double x) const {
            if (x > x_fin)
                return 0.5 * (drho_o(x) - 3.0 * rho_c(x)) / E2(x);
            return dlnE(x, phi(x), dphidx(x));
        }
        double rho_c(double x) const {
            if (x > x_fin)
                return rc_of(x_fin, phi(x_fin)) * std::exp(-3.0 * (x - x_fin));
            return rc_of(x, phi(x));
        }
        double drho_c(double x) const { return -(3.0 + beta_of(phi(x)) * dphidx(x)) * rho_c(x); }
        double E2(double x) const {
            if (x > x_fin)
                return rho_o(x) + rho_c(x) + rho_phi(x);
            return E2(x, phi(x), dphidx(x));
        }
        double rho_phi(double x) const {
            const double xx = std::min(x, x_fin), f = phi(xx), df = dphidx(xx);
            return E2(xx, f, df) * df * df / 6.0 + v(f);
        }
        double p_phi(double x) const {
            if (x > x_fin)
                return -rho_phi(x);
            const double f = phi(x), df = dphidx(x);
            return E2(x, f, df) * df * df / 6.0 - v(f);
        }
        double drho_phi(double x) const {
            if (x > x_fin)
                return 0.0;
            const double df = dphidx(x);
            return -E2(x) * df * df + beta_of(phi(x)) * df * rho_c(x);
        }
        /// The end of the field solution: x_max + 1, or earlier where it breaks down in the future (the kinetic energy
        /// reaches the limit phi_x^2 = 6 or the total density turns negative). After it (x > 0 only) the field's
        /// density is held (as a cosmological constant) and the CDM dilutes as a^-3, a continuation for the future
        double x_solution_end() const { return x_fin; }
        double x_start() const { return x_ini; }
        double x_end() const { return x_fin; }
        double phi_ini() const { return phi0; }

        /// The exponential model's constants (NaN for a general one)
        double V0{0.0}, C; ///< v = V0 u(phi), rho_c = C A(phi)/A(phi_ini) e^{-3x}

      private:
        GeneralCoupledDarkSectorFunctions fn;
        double phi0{0.0}, lnA0{0.0}, phi_start{0.0}, x_rest_{-1e300};
        double Omega_k;
        ComponentBackground::SpeciesList others;
        double x_ini{-25.0}, x_fin{10.0}, x_target{10.0}, x_bad{10.0};
        FML::INTERPOLATION::SPLINE::GSLSpline phi_spline, dphi_spline;

        /// ln A and its derivatives from A
        Jet2 lnA(double f) const {
            const Jet2 a = fn.A(f);
            const double g = a.p / a.v;
            return Jet2{std::log(a.v), g, 0.0, a.pp / a.v - g * g, 0.0, 0.0};
        }
        double rc_of(double x, double f) const { return C * std::exp(-3.0 * x + lnA(f).v - lnA0); }

        double rho_o(double x) const {
            double r = Omega_k * std::exp(-2.0 * x);
            for (const auto & s : others)
                r += s->rho(x);
            return r;
        }
        double drho_o(double x) const {
            double r = -2.0 * Omega_k * std::exp(-2.0 * x);
            for (const auto & s : others)
                r += s->drhodx(x);
            return r;
        }
        double E2(double x, double f, double df) const {
            return (rho_o(x) + rc_of(x, f) + v(f)) / (1.0 - df * df / 6.0);
        }
        double dlnE(double x, double f, double df) const {
            const double e2 = E2(x, f, df), rc = rc_of(x, f);
            return (drho_o(x) - 3.0 * rc - e2 * df * df) / (2.0 * e2);
        }
        /// Integrates the field from x_ini (at rest at phi_ini); false if E^2 or 1 - phi_x^2/6 turns negative, the
        /// field runs away (|phi| > 50) or the integration fails
        bool solve() {
            x_fin = x_target;
            if (integrate())
                return true;
            // broke down after today: end the solution shortly before (see x_solution_end)
            if (not(x_bad > 0.05))
                return false;
            x_fin = std::max(0.03, x_bad - 0.02);
            return integrate();
        }
        bool integrate() {
            phi_start = phi0;
            if (x_rest_ > x_ini) { // y = S / (4 + dlnE/dx): phi'' = phi' with the force S at (x_rest, phi_ini)
                double y = 0.0;
                for (int it = 0; it < 50; it++) {
                    const double e2 = E2(x_rest_, phi0, y);
                    const double S = -3.0 * v_phi(phi0) / e2 + 3.0 * beta_of(phi0) * rc_of(x_rest_, phi0) / e2;
                    const double yn = S / (4.0 + dlnE(x_rest_, phi0, y));
                    const bool done = std::abs(yn - y) <= 1e-15 * std::abs(yn);
                    y = yn;
                    if (done)
                        break;
                }
                if (not std::isfinite(y))
                    return false;
                phi_start = phi0 - 2.0 * y;
            }
            bool bad = false;
            x_bad = x_fin;
            double x_last = x_ini;
            FML::SOLVERS::ODESOLVER::ODEFunction rhs = [&](double x, const double * y, double * dydx) {
                const double f = y[0], df = y[1];
                x_last = x;
                const double den = 1.0 - df * df / 6.0, num = rho_o(x) + rc_of(x, f) + v(f);
                if (not(den > 0.0) or not(num > 0.0) or not(std::abs(f) < 50.0)) {
                    if (not bad)
                        x_bad = x;
                    bad = true;
                    dydx[0] = dydx[1] = 0.0;
                    return GSL_SUCCESS;
                }
                const double e2 = num / den, rc = rc_of(x, f);
                dydx[0] = df;
                dydx[1] = -(3.0 + dlnE(x, f, df)) * df - 3.0 * v_phi(f) / e2 + 3.0 * beta_of(f) * rc / e2;
                return GSL_SUCCESS;
            };
            const int n = int(std::ceil((x_fin - x_ini) * fn.points_per_efold)) + 1;
            std::vector<double> xs(n);
            for (int i = 0; i < n; i++)
                xs[i] = x_ini + (x_fin - x_ini) * i / double(n - 1);
            FML::SOLVERS::ODESOLVER::ODESolver ode(1e-4, fn.rtol, fn.atol);
            // a solution running into a singular point (e.g. after today, where only the age and the growth need it)
            // takes ever smaller steps: fail after 20000 steps between two output points, which solve() treats as
            // a breakdown at that point
            ode.set_max_steps(20000);
            try {
                ode.solve(rhs, xs, {phi_start, 0.0}, gsl_odeiv2_step_rk8pd);
            } catch (const std::exception &) {
                x_bad = x_last;
                return false;
            }
            if (bad)
                return false;
            const auto f = ode.get_data_by_component(0), df = ode.get_data_by_component(1);
            for (int i = 0; i < n; i++)
                if (not std::isfinite(f[i]) or not std::isfinite(df[i]))
                    return false;
            phi_spline.create(xs, f, "CoupledQuintessence phi(x)");
            dphi_spline.create(xs, df, "CoupledQuintessence dphi/dx(x)");
            return true;
        }
        /// Newton iteration in (ln V0, ln C) for rho_phi(0) = Omega_phi and rho_c(0) = Omega_c (the Jacobian by finite
        /// differences; rho_c(0) depends on phi(0), which depends on both)
        void normalize_today(double Omega_c, double Omega_phi) {
            const std::string msg = "[coupled_quintessence_general] ";
            if (not(Omega_phi > 0.0))
                throw std::invalid_argument(msg + "Need Omega_c > 0 and Omega_phi > 0");
            const auto residuals = [&](double u, double w, double & r1, double & r2) {
                V0 = std::exp(u);
                C = std::exp(w);
                if (not solve()) {
                    r1 = r2 = std::numeric_limits<double>::quiet_NaN();
                    return;
                }
                r1 = std::log(rho_phi(0.0) / Omega_phi);
                r2 = std::log(rho_c(0.0) / Omega_c);
            };
            double u = std::log(Omega_phi / fn.u(phi0).v), w = std::log(Omega_c);
            if (not std::isfinite(u))
                u = std::log(Omega_phi);
            for (int it = 0;; it++) {
                double r1, r2;
                residuals(u, w, r1, r2);
                if (std::abs(r1) < 1e-13 and std::abs(r2) < 1e-13)
                    break;
                if (it > 50 or not std::isfinite(r1) or not std::isfinite(r2))
                    throw std::runtime_error(msg + "The background iteration did not converge");
                const double h = 1e-6;
                double a11, a21, a12, a22;
                residuals(u + h, w, a11, a21);
                residuals(u, w + h, a12, a22);
                a11 = (a11 - r1) / h;
                a21 = (a21 - r2) / h;
                a12 = (a12 - r1) / h;
                a22 = (a22 - r2) / h;
                const double det = a11 * a22 - a12 * a21;
                double du = -(a22 * r1 - a12 * r2) / det, dw = -(a11 * r2 - a21 * r1) / det;
                const double step = std::max({std::abs(du), std::abs(dw), 1.0});
                u += du / step;
                w += dw / step;
            }
        }
        /// V0 such that E(0) = 1 (secant from the LCDM-like guess; if that fails, the sign changes of E(0)^2 - 1 over
        /// V0 = +-10^[-4, 3] are bracketed and the root nearest the guess is refined by bisection)
        void normalize_early() {
            const std::string msg = "[coupled_quintessence_general] ";
            const auto F = [&](double v0) {
                V0 = v0;
                if (not solve())
                    return std::numeric_limits<double>::quiet_NaN();
                return E2(0.0) - 1.0;
            };
            double u0 = fn.u(phi0).v;
            if (not(std::abs(u0) > 1e-2) or not std::isfinite(u0))
                u0 = 1.0;
            const double guess = fn.V0_guess != 0.0 ? fn.V0_guess : (1.0 - Omega_k - rho_o(0.0) - C) / u0;
            double v0 = guess, v1 = 1.05 * guess, F0 = F(v0), F1 = F(v1);
            bool ok = false;
            for (int it = 0; it < 40 and std::isfinite(F0) and std::isfinite(F1); it++) {
                if (std::abs(F1) < 1e-11) {
                    ok = true;
                    break;
                }
                if (F1 == F0)
                    break;
                double v2 = v1 - F1 * (v1 - v0) / (F1 - F0), F2 = F(v2);
                for (int k = 0; k < 8 and not std::isfinite(F2); k++) {
                    v2 = 0.5 * (v1 + v2);
                    F2 = F(v2);
                }
                v0 = v1;
                F0 = F1;
                v1 = v2;
                F1 = F2;
            }
            if (not ok) { // bracket
                std::vector<double> grid;
                for (double s = -4.0; s <= 3.0 + 1e-9; s += 0.05) {
                    grid.push_back(-std::pow(10.0, s));
                    grid.push_back(std::pow(10.0, s));
                }
                std::sort(grid.begin(), grid.end());
                double best = std::numeric_limits<double>::infinity(), lo = 0, hi = 0;
                double fprev = F(grid[0]);
                for (size_t i = 1; i < grid.size(); i++) {
                    const double fi = F(grid[i]);
                    if (std::isfinite(fprev) and std::isfinite(fi) and fprev * fi <= 0.0) {
                        const double mid = 0.5 * (grid[i - 1] + grid[i]);
                        if (std::abs(mid - guess) < best) {
                            best = std::abs(mid - guess);
                            lo = grid[i - 1];
                            hi = grid[i];
                        }
                    }
                    fprev = fi;
                }
                if (not std::isfinite(best))
                    throw std::runtime_error(msg + "No potential amplitude V0 gives E(0) = 1");
                double flo = F(lo);
                for (int it = 0; it < 200; it++) {
                    const double m = 0.5 * (lo + hi), fm = F(m);
                    if (not std::isfinite(fm))
                        throw std::runtime_error(msg + "The background fails inside the bracket of V0");
                    if ((fm < 0.0) == (flo < 0.0)) {
                        lo = m;
                        flo = fm;
                    } else
                        hi = m;
                    if (std::abs(fm) < 1e-11 or std::abs(hi - lo) < 1e-15 * std::abs(m))
                        break;
                }
                v1 = 0.5 * (lo + hi);
            }
            if (not std::isfinite(F(v1)) or not(std::abs(E2(0.0) - 1.0) < 1e-8))
                throw std::runtime_error(msg + "The background iteration did not converge");
        }
    };

    /// The CDM of the general coupled quintessence, rho_c = C A(phi)/A(phi_ini) e^{-3x}
    class GeneralCoupledCDMSpecies : public Species {
      public:
        explicit GeneralCoupledCDMSpecies(std::shared_ptr<const GeneralCoupledDarkSector> d) : d(std::move(d)) {}
        std::string name() const override { return "cdm (coupled)"; }
        Component component() const override { return Component::CDM; }
        double rho(double x) const override { return d->rho_c(x); }
        double p(double) const override { return 0.0; }
        double drhodx(double x) const override { return d->drho_c(x); }
        /// rho_c'' = [(3 + beta phi_x)^2 - beta phi_xx - beta_phi phi_x^2] rho_c
        double d2rhodx2(double x) const override {
            const double f = d->phi(x), df = d->dphidx(x), bt = d->beta_of(f);
            const double a = 3.0 + bt * df;
            return (a * a - bt * d->ddphidx(x) - d->dbeta_of(f) * df * df) * d->rho_c(x);
        }

      private:
        std::shared_ptr<const GeneralCoupledDarkSector> d;
    };

    /// The scalar field of the general coupled quintessence
    class GeneralCoupledFieldSpecies : public Species {
      public:
        explicit GeneralCoupledFieldSpecies(std::shared_ptr<const GeneralCoupledDarkSector> d) : d(std::move(d)) {}
        std::string name() const override { return "coupled_quintessence_general"; }
        Component component() const override { return Component::DarkEnergy; }
        double rho(double x) const override { return d->rho_phi(x); }
        double p(double x) const override { return d->p_phi(x); }
        double drhodx(double x) const override { return d->drho_phi(x); }
        /// rho_phi'' = -(E^2' phi_x^2 + 2 E^2 phi_x phi_xx) + beta (phi_xx rho_c + phi_x rho_c') + beta_phi phi_x^2 rho_c
        double d2rhodx2(double x) const override {
            const double df = d->dphidx(x), ddf = d->ddphidx(x), e2 = d->E2(x), de2 = 2.0 * d->dlnEdx(x) * e2;
            const double rc = d->rho_c(x), drc = d->drho_c(x), f = d->phi(x);
            return -(de2 * df * df + 2.0 * e2 * df * ddf) + d->beta_of(f) * (ddf * rc + df * drc) +
                   d->dbeta_of(f) * df * df * rc;
        }
        std::string info() const override {
            std::ostringstream s;
            s << "coupled quintessence (general V, A): beta(0) = " << d->beta_of(d->phi(0.0)) << ", phi(0) = " << d->phi(0.0);
            s << ", V0 = " << d->V0 << ", Omega0 = " << rho(0.0);
            return s.str();
        }
        const GeneralCoupledDarkSector & sector() const { return *d; }

      private:
        std::shared_ptr<const GeneralCoupledDarkSector> d;
    };


    /// Coupled quintessence with a general potential V = V0 u(phi) and CDM mass function A(phi) (the expressions
    /// p.model_functions cq_V and cq_A in phi and p0 ... p9): the field starts at rest at phi_ini at a_ini (held: held
    /// there before; else the same solution evolved from a = e^-25, see GeneralCoupledDarkSector's x_rest); with
    /// early_normalization Omega_cdm is the early value (rho_c = Omega_cdm A(phi)/A(phi_ini) a^-3) and V0 is found for
    /// E(0) = 1, else as coupled_quintessence (Omega_cdm today, the field's density from closure)
    inline ComponentBackgroundPtr make_coupled_quintessence_general(const BackgroundParameters & p,
                                                                    const std::vector<double> & shape_parameters,
                                                                    double phi_ini,
                                                                    double a_ini,
                                                                    bool early_normalization,
                                                                    BackgroundRange r = {},
                                                                    bool held = false,
                                                                    double points_per_efold = 400.0,
                                                                    double rtol = 1e-14,
                                                                    double future = 0.0,
                                                                    double V0_guess = 0.0,
                                                                    double atol = 1e-12) {
        const std::string msg = "[coupled_quintessence_general] ";
        const auto names = expression_parameter_names();
        auto V = std::make_shared<Expression>(p.model_function("cq_V"), names);
        auto A = std::make_shared<Expression>(p.model_function("cq_A", "1"), names);
        if (V->depends_on_X() or A->depends_on_X())
            throw std::invalid_argument(msg + "cq_V and cq_A are functions of phi only");
        if (not(a_ini > 0.0 and a_ini < 0.1))
            throw std::invalid_argument(msg + "need 0 < cqg_a_ini < 0.1");
        GeneralCoupledDarkSectorFunctions fn;
        fn.u = [V, shape_parameters](double f) { return V->eval(f, 0.0, shape_parameters); };
        fn.A = [A, shape_parameters](double f) { return A->eval(f, 0.0, shape_parameters); };
        if (not(points_per_efold >= 10.0) or not(rtol > 0.0 and rtol < 1e-4))
            throw std::invalid_argument(msg + "need cqg_points_per_efold >= 10 and 0 < cqg_rtol < 1e-4");
        fn.points_per_efold = points_per_efold;
        fn.rtol = rtol;
        if (not(atol > 0.0))
            throw std::invalid_argument(msg + "need cqg_atol > 0");
        fn.atol = atol;
        if (not(future == 0.0 or future >= 0.005))
            throw std::invalid_argument(msg + "need cqg_future = 0 or >= 0.005");
        fn.future = future;
        fn.V0_guess = V0_guess;
        const auto standard = standard_species(p);
        ComponentBackground::SpeciesList others;
        for (const auto & s : standard)
            if (s->component() != Component::CDM)
                others.push_back(s);
        const double Omega_phi = 1.0 - p.Omega_k - density_today(standard);
        auto d = std::make_shared<const GeneralCoupledDarkSector>(
            fn,
            phi_ini,
            held ? std::log(a_ini) : std::min(std::log(a_ini), -25.0),
            early_normalization ? GeneralCoupledDarkSector::Normalization::Early : GeneralCoupledDarkSector::Normalization::Today,
            others,
            p.Omega_k,
            p.Omega_cdm,
            Omega_phi,
            r,
            held ? -1e300 : std::log(a_ini));
        ComponentBackground::SpeciesList s;
        for (const auto & sp : standard)
            s.push_back(sp->component() == Component::CDM ? std::make_shared<GeneralCoupledCDMSpecies>(d) : sp);
        s.push_back(std::make_shared<GeneralCoupledFieldSpecies>(d));
        return std::make_shared<const ComponentBackground>("coupled_quintessence_general",
                                                           p,
                                                           s,
                                                           std::make_shared<GeneralRelativity>(),
                                                           r);
    }

} // namespace FML::COSMOLOGY::BACKGROUND

#endif
