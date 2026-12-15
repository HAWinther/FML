#ifndef FML_COSMOLOGY_BACKGROUND_BACKGROUNDMODEL_HORNDESKILAGRANGIAN_H
#define FML_COSMOLOGY_BACKGROUND_BACKGROUNDMODEL_HORNDESKILAGRANGIAN_H

// =====================================================================================================================
// A reduced Horndeski theory given by its Lagrangian (the model horndeski_lagrangian), solved at every parameter point:
//   S = int d^4x sqrt(-g) [ K(phi, X) - G3(phi, X) box phi + G4(phi) R ] + S_m,   X = -(1/2) (d phi)^2
// with K, G3, G4 expressions in phi, X and the parameters p0 ... p9 (Expression.h: exact first and second derivatives)
// in the conventions of SimulationCode/scripts/horndeski_frontend.py (M_pl = 1: G4 = 1/2 is GR; H0 = 1; phi
// dimensionless; luminal gravitational waves: G4 = G4(phi), no G5). This is the same theory as horndeski_table, whose
// background the frontend solves in Python for one cosmology and without massive neutrinos; here the background is
// solved in C++ on the standard species of the run (massive neutrinos included), so that a fit can vary every
// parameter.
//
// Background (cosmic time t in 1/H0, rho and p in units of 3 H0^2 M_pl^2 / 3, i.e. rho = 3 x the species' density in
// units of the critical density; Kobayashi, Yamaguchi & Yokoyama 2011, arXiv:1105.5723, with G4X = G5 = 0):
//   Friedmann:  6 G4 H^2 + 6 H phidot (G4_phi - X G3_X) = 2 X K_X - K - 2 X G3_phi + rho_m       (solved for H > 0)
//   pressure:   4 G4 Hdot + 2 (G4_phi - X G3_X) phiddot = -p_m - K + 2 X G3_phi - 6 H^2 G4 - 4 H phidot G4_phi
//               - 4 X G4_phiphi
//   field:      [K_X + 2 X K_XX + 6 H phidot (G3_X + X G3_XX) - 2 G3_phi - 2 X G3_phiX] phiddot
//               + 6 (X G3_X - G4_phi) Hdot + 2 X K_Xphi + 6 H phidot X G3_phiX - 2 X G3_phiphi + 3 H phidot K_X
//               + 18 H^2 X G3_X - 6 H phidot G3_phi - K_phi - 12 H^2 G4_phi = 0
// (phi, phidot) are integrated in x = ln a (H from the constraint, (phiddot, Hdot) from the 2x2 system) from a_ini to
// a = e (or, if the solution breaks down after today, to shortly before that point; it must reach x = 0.0025, the
// grid point after today).
//
// Initial conditions at a_ini: phi_ini, and either dphi/dlna_ini (velocity), or (attractor = 1) the velocity with
// d2phi/dlna2 = dphi/dlna, the growing particular solution phi' ~ a of a field sourced by the matter in the radiation era
// at phi_ini - dphi/dlna (a field at rest there has v = -delta phi/phi' singular for the alpha perturbations, so an
// F(phi) R model that starts at rest at phi_ini is started on this solution instead, which joins it once the decaying
// mode ~ a_ini/a of the start from rest has gone), or (rho_frac_ini >= 0, as the scan of
// kinetic gravity braiding) phidot > 0 such that the scalar's energy density 2 X K_X - K + 6 H phidot X G3_X - 2 X
// G3_phi - 6 H phidot G4_phi (with the shot parameter set to 0, i.e. without a cosmological constant shot in K) is
// rho_frac_ini x 3 (1 - sum of the species today), with H the GR estimate (the smallest root on log10 |phidot| in
// [-30, 6]; phidot_sign gives the sign of phidot). Shooting: the parameter named by lagrangian_shoot is adjusted so that E(a = 1) = 1 (secant from its value
// in the parameter file, first step 1e-4 of it; if that fails, a bracket of the sign changes of E(0) - 1 around it, the
// root nearest). hl_require_x_end = 1: a solution must reach hl_x_end (no breakdown after today either).
// hl_a_back (default 1e-9): the initial conditions are still those at a_ini, but if a_back < a_ini the solution is also
// integrated backward from a_ini to a_back, and the forward solution (and the table, so the perturbations and their
// stability check) starts there; a solution that is singular or leaves the admissible region on the way back is no
// solution. The perturbations read the alphas from the table and are not given any before its first point (an error,
// Perturbations/PerturbationModel_HorndeskiTable.h): the default covers the perturbations' start (pert_x_start = -18,
// a = 1.5e-8) and the stability check (from a = 3e-7). hl_a_back = 0 or >= a_ini: no backward start (the table starts at
// a_ini). With hl_stability_a_min = a_back e^0.25 a fit requires the model to be regular and stable from a_back. Only
// starts with a velocity or a density are continued back. The attractor start's table starts at a_ini (its decaying
// mode a_ini/a would grow backward); before it the field is on the radiation-era solution phi' ~ a, and the alphas are
// continued to zero as a (the one case of an extrapolation: the old fade to GR, validated against the start from rest).
// A start from rest (dphi/dlna_ini = 0 without hl_attractor_ini) is not continued back either (a_ini would become a
// turning point): its alpha perturbations, singular at rest, need hl_attractor_ini = 1 or hl_dphi_perturbations = 1.
//
// The result: the expansion as a tabulated dark energy on the standard species (BackgroundModel_Tabulated.h, rho_DE =
// E^2 - the species, GR sum; the species LagrangianDarkEnergySpecies), and the alphas of Bellini & Sawicki (2014) with
// the matter term Rx (as horndeski_frontend.py, a HorndeskiTable in memory) for the perturbations
// (Perturbations/PerturbationModel_HorndeskiLagrangian.h):
//   M*^2 = 2 G4,  H M*^2 alpha_M = 2 G4_phi phidot,  H M*^2 alpha_B = 2 phidot (X G3_X - G4_phi),
//   H^2 M*^2 alpha_K = 2 X (K_X + 2 X K_XX - 2 G3_phi - 2 X G3_phiX) + 12 phidot X H (G3_X + X G3_XX),
//   Rx = a^2 [-2 M*^2 Hdot - (rho + p)_m]
//      = a^2 [2 X K_X - 4 X G3_phi + 6 H phidot X G3_X - 2 X phiddot G3_X + 2 phiddot G4_phi - 2 H phidot G4_phi
//             + 4 X G4_phiphi]    (rho_m, p_m eliminated with the Friedmann and pressure equations: no cancellation)
// with dalpha_K/dlna and dalpha_B/dlna by central differences along the solution (exact to O(1e-8)).
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundModel_HorndeskiTable.h>
#include <FML/Cosmology/Background/BackgroundModel_Tabulated.h>
#include <FML/Cosmology/Background/BackgroundParameters.h>
#include <FML/Cosmology/Background/Expression.h>
#include <FML/ODESolver/ODESolver.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace FML::COSMOLOGY::BACKGROUND {

    /// The Lagrangian of horndeski_lagrangian: K(phi, X), G3(phi, X), G4(phi) and their parameters
    struct HorndeskiLagrangian {
        Expression K, G3, G4;
        std::vector<double> params; ///< p0 ... p9
        int shoot = -1;             ///< the parameter adjusted for E(0) = 1

        /// The Lagrangian functions and the derivatives the equations need
        struct Derivs {
            double K, Kp, Kx, Kxx, Kpx, G3p, G3x, G3xx, G3px, G3pp, G4, G4p, G4pp;
        };
        Derivs at(double phi, double X) const {
            const Jet2 k = K.eval(phi, X, params), g3 = G3.eval(phi, X, params), g4 = G4.eval(phi, X, params);
            return {k.v, k.p, k.x, k.xx, k.px, g3.p, g3.x, g3.xx, g3.px, g3.pp, g4.v, g4.p, g4.pp};
        }
    };

    /// The options of the initial conditions
    struct HorndeskiLagrangianStart {
        double a_ini = 1e-6, phi_ini = 0.0, dphidlna_ini = 0.0;
        double rho_frac_ini = -1.0; ///< >= 0: the density initial condition (see the header)
        double phidot_sign = 1.0;   ///< the sign of phidot in the density initial condition
        bool attractor = false;     ///< velocity: the growing particular solution dphi/dlna ~ a (see the header)
        /// Precision: grid points per e-fold, the relative and absolute tolerances of the rk8pd steps and the end of the
        /// solution (ln a; the defaults are those of the validation runs, 100, 1e-11 and 0.05 change chi^2 of background
        /// data by < 1e-4 at a fraction of the cost: parameter scans). The absolute tolerance matters where a component
        /// starts at 0 (a field at rest): 1e-11, the value before these options; a much smaller one (e.g. 1e-15) makes a
        /// start from rest at a = 1e-9 take ever smaller steps and fail
        double points_per_efold = 400.0, rtol = 1e-13, x_end = 1.0, atol = 1e-11;
        /// true: a solution that breaks down before x_end is no solution (default: one that breaks down after today,
        /// x > 0.0035, is kept to shortly before the breakdown)
        bool require_x_end = false;
        /// < a_ini: integrate back from a_ini to this scale factor and start the solution there (0 or >= a_ini: start at
        /// a_ini; see the header)
        double a_back = 1e-9;
    };

    /// The tabulated dark energy of horndeski_lagrangian: the expansion (rho_DE = E^2 - the other species), with the
    /// alphas of the theory (table()) for the perturbations
    class LagrangianDarkEnergySpecies : public Species {
      public:
        LagrangianDarkEnergySpecies(std::shared_ptr<const Species> tabulated,
                                    std::shared_ptr<const HorndeskiTable> table,
                                    std::string description,
                                    std::shared_ptr<const HorndeskiLagrangian> lagrangian = nullptr)
            : de(std::move(tabulated)), t(std::move(table)), desc(std::move(description)), lag(std::move(lagrangian)) {}
        std::string name() const override { return "horndeski_lagrangian"; }
        Component component() const override { return Component::DarkEnergy; }
        double rho(double x) const override { return de->rho(x); }
        double p(double x) const override { return de->p(x); }
        double drhodx(double x) const override { return de->drhodx(x); }
        double d2rhodx2(double x) const override { return de->d2rhodx2(x); }
        std::string info() const override { return desc; }
        const HorndeskiTable & table() const { return *t; }
        /// The Lagrangian with the shot parameter at its solved value (null if not given); the table holds phi (column
        /// 8) and dphi/dlna (column 9) of the solution (the delta phi perturbations, PerturbedFieldEquation_ScalarTensor.h)
        const HorndeskiLagrangian * lagrangian() const { return lag.get(); }

      private:
        std::shared_ptr<const Species> de;
        std::shared_ptr<const HorndeskiTable> t;
        std::string desc;
        std::shared_ptr<const HorndeskiLagrangian> lag;
    };

    /// Solves the background of a HorndeskiLagrangian on the standard species of p (flat)
    class HorndeskiLagrangianBackground {
      public:
        HorndeskiLagrangianBackground(const BackgroundParameters & p, HorndeskiLagrangian L, HorndeskiLagrangianStart s)
            : lag(std::move(L)), st(s), species(standard_species(p)) {
            const std::string msg = "[horndeski_lagrangian] ";
            if (p.Omega_k != 0.0)
                throw std::invalid_argument(msg + "only flat cosmologies");
            if (lag.G4.depends_on_X())
                throw std::invalid_argument(msg + "G4 must be a function of phi only (luminal gravitational waves)");
            if (lag.shoot < 0 or lag.shoot >= int(lag.params.size()))
                throw std::invalid_argument(msg + "set lagrangian_shoot: the parameter p0 ... p9 adjusted for E(0) = 1");
            if (not(st.a_ini > 0.0 and st.a_ini < 0.05))
                throw std::invalid_argument(msg + "need 0 < hl_a_ini < 0.05");
            x_ini = std::log(st.a_ini);
            if (not(st.a_back >= 0.0))
                throw std::invalid_argument(msg + "need hl_a_back >= 0 (0 or >= hl_a_ini: no backward start)");
            // only a start with a velocity or a density is continued back: through a start from rest the backward solution
            // makes a_ini a turning point (not the field held there), and the attractor's decaying mode a_ini/a grows
            // backward (its table starts at a_ini; before it the radiation-era scaling, see build_table)
            const bool rest_or_attractor = st.rho_frac_ini < 0.0 and (st.attractor or st.dphidlna_ini == 0.0);
            back = st.a_back > 0.0 and st.a_back < st.a_ini and not rest_or_attractor;
            const double x_lo = back ? std::log(st.a_back) : x_ini;
            if (not(st.points_per_efold >= 10.0) or not(st.rtol > 0.0 and st.rtol < 1e-4) or not(st.x_end >= 0.005) or
                not(st.atol > 0.0))
                throw std::invalid_argument(msg + "need hl_points_per_efold >= 10, 0 < hl_rtol < 1e-4, hl_x_end >= 0.005, "
                                                  "hl_atol > 0");
            // the grid: points_per_efold points per unit x, with x = 0 on it, to x_end
            const int n1 = int(std::ceil(-x_lo * st.points_per_efold)),
                      n2 = std::max(2, int(std::ceil(st.x_end * st.points_per_efold)));
            for (int i = 0; i <= n1; i++)
                grid.push_back(x_lo * (1.0 - double(i) / n1));
            for (int i = 1; i <= n2; i++)
                grid.push_back(st.x_end * i / n2);
            shoot();
            build_table();
        }
        std::shared_ptr<const HorndeskiTable> table() const { return t; }
        const std::vector<double> & x() const { return xs_out; }
        const std::vector<double> & E() const { return E_out; }
        double shot_value() const { return lag.params[size_t(lag.shoot)]; }
        double phidot_ini() const { return pd_ini; }
        /// The end of the solution (a = e, or shortly before a breakdown after today)
        double x_end() const { return xs_out.back(); }

        /// rho_m and p_m (3 x the species' densities in units of the critical density)
        void matter(double x, double & rho, double & p) const {
            rho = p = 0.0;
            for (const auto & s : species) {
                rho += s->rho(x);
                p += s->p(x);
            }
            rho *= 3.0;
            p *= 3.0;
        }
        /// H from the Friedmann constraint (the positive root); NaN if there is none
        double H_of(double x, double phi, double pd) const {
            double rm, pm;
            matter(x, rm, pm);
            const double X = 0.5 * pd * pd;
            const auto d = lag.at(phi, X);
            const double A2 = 6.0 * d.G4, A1 = 6.0 * pd * (d.G4p - X * d.G3x),
                         A0 = 2.0 * X * d.Kx - d.K - 2.0 * X * d.G3p + rm;
            if (not(A2 > 0.0))
                return std::numeric_limits<double>::quiet_NaN();
            const double disc = A1 * A1 + 4.0 * A2 * A0;
            if (not(disc >= 0.0))
                return std::numeric_limits<double>::quiet_NaN();
            const double H = (-A1 + std::sqrt(disc)) / (2.0 * A2);
            return H > 0.0 ? H : std::numeric_limits<double>::quiet_NaN();
        }
        /// (phiddot, Hdot) from the pressure and field equations at (x, phi, phidot, H); false if singular
        bool accelerations(double x, double phi, double pd, double H, double & pdd, double & Hd) const {
            double rm, pm;
            matter(x, rm, pm);
            const double X = 0.5 * pd * pd;
            const auto d = lag.at(phi, X);
            // pressure: a11 Hdot + a12 phiddot = b1;  field: a21 Hdot + a22 phiddot = b2
            const double a11 = 4.0 * d.G4, a12 = 2.0 * (d.G4p - X * d.G3x);
            const double b1 = -pm - d.K + 2.0 * X * d.G3p - 6.0 * H * H * d.G4 - 4.0 * H * pd * d.G4p - 4.0 * X * d.G4pp;
            const double a21 = 6.0 * (X * d.G3x - d.G4p);
            const double a22 =
                d.Kx + 2.0 * X * d.Kxx + 6.0 * H * pd * (d.G3x + X * d.G3xx) - 2.0 * d.G3p - 2.0 * X * d.G3px;
            const double b2 = -(2.0 * X * d.Kpx + 6.0 * H * pd * X * d.G3px - 2.0 * X * d.G3pp + 3.0 * H * pd * d.Kx +
                                18.0 * H * H * X * d.G3x - 6.0 * H * pd * d.G3p - d.Kp - 12.0 * H * H * d.G4p);
            const double det = a11 * a22 - a12 * a21;
            if (not std::isfinite(det) or det == 0.0)
                return false;
            Hd = (b1 * a22 - a12 * b2) / det;
            pdd = (a11 * b2 - a21 * b1) / det;
            return std::isfinite(Hd) and std::isfinite(pdd);
        }

        /// The alphas and Rx at (x, phi, phidot) (H from the constraint)
        struct AlphaValues {
            double H, Hd, M2, dM2, aK, aB, aM, Rx;
            bool ok = false;
        };
        AlphaValues alphas(double x, double phi, double pd) const {
            AlphaValues r{};
            r.H = H_of(x, phi, pd);
            double pdd;
            if (not std::isfinite(r.H) or not accelerations(x, phi, pd, r.H, pdd, r.Hd))
                return r;
            const double X = 0.5 * pd * pd, H = r.H, a2 = std::exp(2.0 * x);
            const auto d = lag.at(phi, X);
            r.M2 = 2.0 * d.G4;
            r.dM2 = 2.0 * (d.G4 - 0.5);
            r.aK = (2.0 * X * (d.Kx + 2.0 * X * d.Kxx - 2.0 * d.G3p - 2.0 * X * d.G3px) +
                    12.0 * pd * X * H * (d.G3x + X * d.G3xx)) /
                   (H * H * r.M2);
            r.aB = 2.0 * pd * (X * d.G3x - d.G4p) / (H * r.M2);
            r.aM = 2.0 * d.G4p * pd / (H * r.M2);
            // Rx = a^2 [-2 M*^2 Hdot - (rho + p)_m] with rho_m and p_m from the Friedmann and pressure equations: the
            // Hdot terms cancel and every term has phidot or phiddot (no cancellation where the scalar is negligible)
            r.Rx = a2 * (2.0 * X * d.Kx - 4.0 * X * d.G3p + 6.0 * H * pd * X * d.G3x - 2.0 * X * pdd * d.G3x +
                         2.0 * pdd * d.G4p - 2.0 * H * pd * d.G4p + 4.0 * X * d.G4pp);
            r.ok = std::isfinite(r.aK) and std::isfinite(r.aB) and std::isfinite(r.aM) and std::isfinite(r.Rx);
            return r;
        }

      private:
        HorndeskiLagrangian lag;
        HorndeskiLagrangianStart st;
        std::vector<std::shared_ptr<const Species>> species;
        double x_ini{0.0}, pd_ini{0.0}, phi_start{0.0};
        bool back{false}; // the solution starts at a_back < a_ini
        std::vector<double> grid, xs_out, phi_out, pd_out, E_out;
        std::shared_ptr<HorndeskiTable> t;

        /// The initial phidot (H0 units)
        double initial_phidot() {
            const double x0 = x_ini;
            phi_start = st.phi_ini;
            if (st.rho_frac_ini < 0.0 and st.attractor) {
                // y = dphi/dlna with d2phi/dlna2 = y (phi' ~ a, the radiation-era particular solution of a field sourced
                // by the matter, as F(phi) R): Newton from y = dphi/dlna_ini. The field starts at phi_ini - y, so that
                // later it follows the solution that starts at rest at phi_ini (phi' = y (a/a_ini - a_ini/a) in the
                // radiation era: phi = phi_ini + y (a/a_ini + a_ini/a - 2) from rest, phi_ini - 2 y + y a/a_ini here)
                double fs = st.phi_ini;
                auto g = [&](double y) {
                    const double H = H_of(x0, fs, 0.0);
                    double Hc = H;
                    for (int it = 0; it < 100 and std::isfinite(Hc); it++) {
                        const double Hn = H_of(x0, fs, Hc * y);
                        if (std::abs(Hn / Hc - 1.0) < 1e-15) {
                            Hc = Hn;
                            break;
                        }
                        Hc = Hn;
                    }
                    double pdd, Hd;
                    if (not std::isfinite(Hc) or not accelerations(x0, fs, Hc * y, Hc, pdd, Hd))
                        return std::make_pair(std::numeric_limits<double>::quiet_NaN(), Hc);
                    return std::make_pair(pdd / (Hc * Hc) - y * Hd / (Hc * Hc) - y, Hc);
                };
                double y = st.dphidlna_ini;
                for (int pass = 0; pass < 3; pass++) {
                    for (int it = 0; it < 50; it++) {
                        const double dy = 1e-6 * std::max(std::abs(y), 1e-8);
                        const double g0 = g(y).first, g1 = g(y + dy).first;
                        if (not std::isfinite(g0) or not std::isfinite(g1) or g1 == g0)
                            throw std::runtime_error("[horndeski_lagrangian] no attractor initial velocity");
                        const double yn = y - g0 * dy / (g1 - g0);
                        const bool done = std::abs(yn - y) <= 1e-13 * std::max(std::abs(yn), 1e-300);
                        y = yn;
                        if (done)
                            break;
                    }
                    fs = st.phi_ini - y;
                }
                phi_start = fs;
                return g(y).second * y;
            }
            if (st.rho_frac_ini < 0.0) {
                if (st.dphidlna_ini == 0.0)
                    return 0.0;
                // fixed point of H(phidot = H dphi/dlna), from the expansion of the other species (not from phidot = 0,
                // where K_X diverges for K ~ X^n with n < 1, as in the kinetic braiding scan)
                double rm0, pm0;
                matter(x0, rm0, pm0);
                double H = std::sqrt(rm0 / 3.0);
                if (not(H > 0.0) or not std::isfinite(H))
                    H = H_of(x0, st.phi_ini, 0.0);
                for (int it = 0; it < 200 and std::isfinite(H); it++) {
                    const double Hn = H_of(x0, st.phi_ini, H * st.dphidlna_ini);
                    if (std::abs(Hn / H - 1.0) < 1e-14) {
                        H = Hn;
                        break;
                    }
                    H = Hn;
                }
                if (not std::isfinite(H))
                    throw std::runtime_error("[horndeski_lagrangian] no expansion rate for the initial dphi/dlna");
                return H * st.dphidlna_ini;
            }
            // density: rho_phi(phi_ini, phidot, H_GR) = rho_frac_ini 3 (1 - sum of the species today)
            double today = 0.0;
            for (const auto & s : species)
                today += s->rho(0.0);
            const double Lguess = 3.0 * (1.0 - today), target = st.rho_frac_ini * Lguess;
            if (not(target > 0.0))
                return 0.0;
            double rm, pm;
            matter(x0, rm, pm);
            const double H = std::sqrt((rm + target + Lguess) / 3.0);
            HorndeskiLagrangian L0 = lag;
            L0.params[size_t(lag.shoot)] = 0.0;
            const double sgn = st.phidot_sign < 0.0 ? -1.0 : 1.0;
            auto rho_phi = [&](double apd) {
                const double pd = sgn * apd;
                const double X = 0.5 * pd * pd;
                const auto d = L0.at(st.phi_ini, X);
                return 2.0 * X * d.Kx - d.K + 6.0 * H * pd * X * d.G3x - 2.0 * X * d.G3p - 6.0 * H * pd * d.G4p -
                       6.0 * H * H * (d.G4 - 0.5);
            };
            double sprev = -30.0, gprev = rho_phi(std::pow(10.0, sprev)) - target;
            for (double s = -29.9; s <= 6.0 + 1e-9; s += 0.1) {
                const double g = rho_phi(std::pow(10.0, s)) - target;
                if (std::isfinite(g) and std::isfinite(gprev) and gprev < 0.0 and g >= 0.0) {
                    double lo = sprev, hi = s;
                    for (int k = 0; k < 60; k++) {
                        const double m = 0.5 * (lo + hi);
                        if (rho_phi(std::pow(10.0, m)) - target < 0.0)
                            lo = m;
                        else
                            hi = m;
                    }
                    return sgn * std::pow(10.0, 0.5 * (lo + hi));
                }
                sprev = s;
                gprev = g;
            }
            throw std::runtime_error("[horndeski_lagrangian] no initial phidot gives the initial density fraction");
        }

        /// Integrates from x_ini; returns E(0) - 1 (NaN if the solution does not reach x = 0.0025). Keeps the solution
        double integrate() {
            xs_out.clear();
            phi_out.clear();
            pd_out.clear();
            E_out.clear();
            double pd0;
            try {
                pd0 = initial_phidot();
            } catch (const std::exception &) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            pd_ini = pd0;
            bool bad = false;
            double x_bad = 10.0, x_last = x_ini;
            FML::SOLVERS::ODESOLVER::ODEFunction rhs = [&](double x, const double * y, double * dydx) {
                x_last = x;
                const double H = H_of(x, y[0], y[1]);
                double pdd, Hd;
                if (not std::isfinite(H) or not accelerations(x, y[0], y[1], H, pdd, Hd) or
                    not(std::abs(y[0]) < 1e3)) {
                    if (not bad)
                        x_bad = x;
                    bad = true;
                    dydx[0] = dydx[1] = 0.0;
                    return GSL_SUCCESS;
                }
                dydx[0] = y[1] / H;
                dydx[1] = pdd / H;
                return GSL_SUCCESS;
            };
            auto run = [&](const std::vector<double> & xs, std::vector<double> & f, std::vector<double> & fd) {
                FML::SOLVERS::ODESOLVER::ODESolver ode(1e-4, st.rtol, st.atol);
                // a solution running into a singular point takes ever smaller steps: fail after 20000 steps between
                // two grid points (a breakdown there)
                ode.set_max_steps(20000);
                try {
                    ode.solve(rhs, xs, {phi_start, pd0}, gsl_odeiv2_step_rk8pd);
                } catch (const std::exception &) {
                    if (not bad)
                        x_bad = x_last;
                    bad = true;
                    return false;
                }
                f = ode.get_data_by_component(0);
                fd = ode.get_data_by_component(1);
                return true;
            };
            if (back) {
                // backward from a_ini to a_back (the state at a_ini fixed by the initial conditions above): any breakdown
                // on the way back rejects the point
                const double xb = std::log(st.a_back);
                const int nb = std::max(2, int(std::ceil((x_ini - xb) * st.points_per_efold)));
                std::vector<double> xsb(size_t(nb) + 1), fb, fdb;
                for (int i = 0; i <= nb; i++)
                    xsb[size_t(i)] = x_ini + (xb - x_ini) * double(i) / nb;
                if (not run(xsb, fb, fdb) or bad or not std::isfinite(fb.back()) or not std::isfinite(fdb.back()))
                    return std::numeric_limits<double>::quiet_NaN();
                phi_start = fb.back();
                pd0 = fdb.back();
            }
            std::vector<double> xs = grid, f, fd;
            bool ok = run(xs, f, fd);
            if (not ok or bad) {
                if (st.require_x_end or not(x_bad > 0.0035))
                    return std::numeric_limits<double>::quiet_NaN();
                // ends shortly before the breakdown after today (at least at the grid point x = 0.0025)
                const double x_cut = std::max(x_bad - 0.02, 0.0026);
                xs.clear();
                for (double v : grid)
                    if (v <= x_cut)
                        xs.push_back(v);
                bad = false;
                if (not run(xs, f, fd) or bad)
                    return std::numeric_limits<double>::quiet_NaN();
            }
            double E0 = std::numeric_limits<double>::quiet_NaN();
            for (size_t i = 0; i < xs.size(); i++) {
                const double H = H_of(xs[i], f[i], fd[i]);
                if (not std::isfinite(H))
                    return std::numeric_limits<double>::quiet_NaN();
                xs_out.push_back(xs[i]);
                phi_out.push_back(f[i]);
                pd_out.push_back(fd[i]);
                E_out.push_back(H);
                if (xs[i] == 0.0)
                    E0 = H;
            }
            return E0 - 1.0;
        }

        void shoot() {
            const std::string msg = "[horndeski_lagrangian] ";
            double & v = lag.params[size_t(lag.shoot)];
            const double guess = v;
            auto F = [&](double val) {
                v = val;
                return integrate();
            };
            // a small first step: the guess is usually close (a previous solution), and a step of a few per cent can carry
            // the solution across a breakdown that the root itself avoids
            double v0 = guess, v1 = guess == 0.0 ? 1e-4 : guess * (1.0 + 1e-4), F0 = F(v0), F1 = F(v1);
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
            // with require_x_end the guess is a nearby solution's (a fit): a failed secant means a breakdown before x_end
            // near the guess, so the point is rejected at once (a bracket would cost ~60 integrations per rejection, and a
            // fit whose optimum lies at the edge of the regular solutions probes beyond it often)
            if (not ok and st.require_x_end)
                throw std::runtime_error(msg + "no solution regular to hl_x_end near the shot parameter's guess");
            if (not ok) { // bracket around the guess
                const double scale = std::max(std::abs(guess), 1.0);
                std::vector<double> g;
                for (double s = -4.0; s <= 2.0 + 1e-9; s += 0.05) {
                    g.push_back(guess - scale * std::pow(10.0, s));
                    g.push_back(guess + scale * std::pow(10.0, s));
                }
                g.push_back(guess);
                std::sort(g.begin(), g.end());
                double best = std::numeric_limits<double>::infinity(), lo = 0, hi = 0, flo = 0;
                double fprev = F(g[0]);
                for (size_t i = 1; i < g.size(); i++) {
                    const double fi = F(g[i]);
                    if (std::isfinite(fprev) and std::isfinite(fi) and fprev * fi <= 0.0 and
                        std::abs(0.5 * (g[i - 1] + g[i]) - guess) < best) {
                        best = std::abs(0.5 * (g[i - 1] + g[i]) - guess);
                        lo = g[i - 1];
                        hi = g[i];
                        flo = fprev;
                    }
                    fprev = fi;
                }
                if (not std::isfinite(best))
                    throw std::runtime_error(msg + "no value of the shot parameter gives E(0) = 1");
                for (int it = 0; it < 200; it++) {
                    const double m = 0.5 * (lo + hi), fm = F(m);
                    if (not std::isfinite(fm))
                        throw std::runtime_error(msg + "the background fails inside the bracket of the shot parameter");
                    if ((fm < 0.0) == (flo < 0.0)) {
                        lo = m;
                        flo = fm;
                    } else
                        hi = m;
                    if (std::abs(fm) < 1e-11 or std::abs(hi - lo) < 1e-15 * std::max(1.0, std::abs(m)))
                        break;
                }
                v1 = 0.5 * (lo + hi);
            }
            const double r = F(v1);
            if (not(std::abs(r) < 1e-8))
                throw std::runtime_error(msg + "the shooting for E(0) = 1 did not converge");
        }

        void build_table() {
            auto tab = std::make_shared<HorndeskiTable>();
            tab->filename = "(horndeski_lagrangian)";
            double today = 0.0;
            for (const auto & s : species)
                today += s->rho(0.0);
            tab->header["Omega_m"] = today;
            // before an attractor start's table the field is on the radiation-era solution phi' ~ a: the perturbations
            // may continue the alphas to zero as a (TabulatedHorndeskiAlphas::set_attractor_extrapolation)
            tab->header["attractor_start"] = (st.attractor and st.rho_frac_ini < 0.0 and not back) ? 1.0 : 0.0;
            const double dl = 1e-4;
            for (size_t i = 0; i < xs_out.size(); i++) {
                const double x = xs_out[i], f = phi_out[i], pd = pd_out[i];
                const auto al = alphas(x, f, pd);
                if (not al.ok)
                    throw std::runtime_error("[horndeski_lagrangian] the alphas fail at a = " + std::to_string(std::exp(x)));
                // d/dlna along the solution: (phi, phidot) moved by +- dl (dphi/dx, dphidot/dx)
                double pdd, Hd;
                accelerations(x, f, pd, al.H, pdd, Hd);
                const double fx = pd / al.H, pdx = pdd / al.H;
                const auto ap = alphas(x + dl, f + dl * fx, pd + dl * pdx), am = alphas(x - dl, f - dl * fx, pd - dl * pdx);
                const double daK = (ap.ok and am.ok) ? (ap.aK - am.aK) / (2.0 * dl) : 0.0;
                const double daB = (ap.ok and am.ok) ? (ap.aB - am.aB) / (2.0 * dl) : 0.0;
                const double GG4 = 1.0 / al.M2;
                const double row[HorndeskiTable::ncols] = {std::exp(x), al.H,  al.Hd / (al.H * al.H), GG4, GG4, GG4,
                                                           0.0,         0.0,   f,                     fx,  al.M2,
                                                           al.dM2,      al.aK, al.aB,                 al.aM, daK,
                                                           daB,         al.Rx};
                for (int c = 0; c < HorndeskiTable::ncols; c++)
                    tab->col[c].push_back(row[c]);
            }
            t = tab;
        }
    };

    /// horndeski_lagrangian: the background of the Lagrangian (the expressions lagrangian_K, lagrangian_G3 (default
    /// 0), lagrangian_G4 (default 1/2) and the shot parameter lagrangian_shoot of p.model_functions; parameters p0 ... p9)
    inline ComponentBackgroundPtr make_horndeski_lagrangian(const BackgroundParameters & p,
                                                            const std::vector<double> & params,
                                                            HorndeskiLagrangianStart start,
                                                            BackgroundRange r = {}) {
        std::vector<std::string> names;
        for (int i = 0; i < 10; i++)
            names.push_back("p" + std::to_string(i));
        HorndeskiLagrangian L;
        L.K = Expression(p.model_function("lagrangian_K"), names);
        L.G3 = Expression(p.model_function("lagrangian_G3", "0"), names);
        L.G4 = Expression(p.model_function("lagrangian_G4", "1/2"), names);
        L.params = params;
        const std::string shoot = p.model_function("lagrangian_shoot", "none");
        for (int i = 0; i < 10; i++)
            if (names[size_t(i)] == shoot)
                L.shoot = i;
        HorndeskiLagrangianBackground sol(p, L, start);
        std::vector<double> x = sol.x(), E = sol.E();
        auto s = standard_species(p);
        auto tab = TabulatedDarkEnergySpecies::from_E(x, E, s, 0.0);
        std::ostringstream d;
        d << "horndeski_lagrangian: K = " << L.K.text() << ", G3 = " << L.G3.text() << ", G4 = " << L.G4.text() << "; "
          << shoot << " = " << sol.shot_value() << " (E(0) = 1); the solution to a = " << std::exp(sol.x_end());
        auto solved = std::make_shared<HorndeskiLagrangian>(L);
        if (L.shoot >= 0)
            solved->params[size_t(L.shoot)] = sol.shot_value();
        s.push_back(std::make_shared<LagrangianDarkEnergySpecies>(tab, sol.table(), d.str(), solved));
        return std::make_shared<const ComponentBackground>(
            "horndeski_lagrangian", p, s, std::make_shared<GeneralRelativity>(), r);
    }

} // namespace FML::COSMOLOGY::BACKGROUND

#endif
