#ifndef FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_HORNDESKITABLE_H
#define FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_HORNDESKITABLE_H

// =====================================================================================================================
// A reduced Horndeski theory (K(phi, X), G3(phi, X), G4(phi)) from the table of
// SimulationCode/scripts/horndeski_frontend.py (the model horndeski_table; BackgroundParameters::model_file): the
// background of BackgroundModel_HorndeskiTable.h and the perturbations of the alpha parameterization
// (PerturbedFieldEquation_HorndeskiAlpha.h, alpha_T = 0, no quasi-static approximation; stability checked) with the
// alphas the frontend derives from the Lagrangian (Bellini & Sawicki 2014, arXiv:1404.3713):
//   M*^2 = 2 G4,  alpha_M = dln M*^2/dlna,  H M*^2 alpha_B = 2 dphi/dt (X G3_X - G4_phi),
//   H^2 M*^2 alpha_K = 2 X (K_X + 2 X K_XX - 2 G3_phi - 2 X G3_phiX) + 12 dphi/dt X H (G3_X + X G3_XX)
// and Rx (the matter terms, computed symbolically by the frontend: exact where the scalar is negligible). After the
// table: the values at its end. Before it there are no alphas: the table must start before the perturbations
// (pert_x_start) and the stability check, or the evaluation stops with an error (it used to extrapolate the alphas as
// a, which gave a wrong CMB for some theories). The same table gives SimulationCode's force (gravity_model =
// Horndeski, QuasiStaticGravity_Horndeski.h) and, with this model, the initial conditions of its runs.
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundModel_HorndeskiTable.h>
#include <FML/Cosmology/Perturbations/PerturbationModel_Horndeski.h>
#include <FML/Spline/Spline.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace FML::COSMOLOGY::PERTURBATIONS {

    /// The alphas of a horndeski_frontend.py table
    class TabulatedHorndeskiAlphas : public AlphaFunctions {
      public:
        explicit TabulatedHorndeskiAlphas(const BACKGROUND::HorndeskiTable & t) : filename(t.filename) {
            if (not t.has_alphas())
                throw std::invalid_argument("[horndeski_table] [" + t.filename +
                                            "] has no alphas (made by an older horndeski_frontend.py: run it again)");
            std::vector<double> x;
            for (double a : t.a())
                x.push_back(std::log(a));
            x_lo = x.front();
            x_hi = x.back();
            const char * names[8] = {"M2", "dM2", "aK", "aB", "aM", "daKdx", "daBdx", "Rx"};
            for (int i = 0; i < 8; i++)
                splines[i].create(x, t.col[10 + i], std::string("horndeski_table ") + names[i]);
        }
        std::string info() const override { return "tabulated (" + filename + ")"; }
        double stability_x_max() const override { return x_check; }
        /// The stability check (and the scan for alpha_K = alpha_B = 0 with alpha_M != 0) runs from here: the value set,
        /// which must be in the table (there are no alphas before it), or by default -15 or the table's start if later
        double stability_x_min() const override {
            if (x_check_min_set and x_check_min < x_lo - 1e-10 and not attractor_extrapolation) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "the stability check is to start at a = %.3g, before the table's first point "
                              "a = %.3g", std::exp(x_check_min), std::exp(x_lo));
                throw std::runtime_error("[" + filename + "] " + buf + ": " + range_hint);
            }
            return (x_check_min_set or attractor_extrapolation) ? x_check_min : std::max(x_check_min, x_lo);
        }
        /// The stability check from x = ln a (default -15 or the table's start)
        void set_stability_x_min(double x) {
            x_check_min = x;
            x_check_min_set = true;
        }
        /// The stability check up to x = ln a (default 1: a = e)
        void set_stability_x_max(double x) { x_check = x; }
        /// What to change when the alphas are asked for before the table (the text of the error; the owner of the table
        /// knows: horndeski_lagrangian's hl_a_back, horndeski_table's model_file)
        void set_range_hint(std::string hint) { range_hint = std::move(hint); }
        /// The alphas at x = ln a. Before the table's first point there are none: an error, not an extrapolation (the
        /// alphas faded as a, which is no description of the theory and gave a wrong CMB for some theories: a chi^2 of
        /// 1e6 for a published kinetic-braiding model). After its end: the values at its end.
        /// Before the table, continue the alphas to zero as a, with M*^2 - 1 and Rx too (the GR limit with D c_s^2 / D
        /// finite): only for a table that starts on the radiation-era attractor phi' ~ a (horndeski_lagrangian with
        /// hl_attractor_ini), where the alphas do vanish as powers of a. Otherwise asking before the table is an error
        void set_attractor_extrapolation(bool on) { attractor_extrapolation = on; }
        /// The alphas at x = ln a. Before the table's first point there are none: an error, not an extrapolation (the
        /// alphas faded as a, which is no description of the theory and gave a wrong CMB for some theories: a chi^2 of
        /// 1e6 for a published kinetic-braiding model), except on an attractor (set_attractor_extrapolation). After its
        /// end: the values at its end.
        Alphas operator()(double x, const BACKGROUND::ComponentBackground & /*bg*/) const override {
            if (x < x_lo - 1e-10 and not attractor_extrapolation) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "the alphas are needed at a = %.3g (ln a = %.3f), before the table's first "
                              "point a = %.3g", std::exp(x), x, std::exp(x_lo));
                throw std::runtime_error("[" + filename + "] " + buf + ": " + range_hint);
            }
            Alphas al;
            const double xc = std::min(std::max(x, x_lo), x_hi);
            const double f = x < x_lo ? std::exp(x - x_lo) : 1.0; // < 1 only on the attractor before the table
            al.dM2 = f * splines[1](xc);
            al.M2 = x < x_lo ? 1.0 + f * (splines[0](xc) - 1.0) : splines[0](xc);
            al.aK = f * splines[2](xc);
            al.aB = f * splines[3](xc);
            al.aM = f * splines[4](xc);
            al.daKdx = x < x_lo ? al.aK : (x > x_hi ? 0.0 : splines[5](xc));
            al.daBdx = x < x_lo ? al.aB : (x > x_hi ? 0.0 : splines[6](xc));
            al.Rx = f * splines[7](xc);
            return al;
        }

      private:
        std::string filename;
        double x_lo{0.0}, x_hi{0.0}, x_check{1.0}, x_check_min{-15.0};
        bool x_check_min_set{false}, attractor_extrapolation{false};
        std::string range_hint{"make the table (model_file, SimulationCode/scripts/horndeski_frontend.py) start earlier "
                               "than the perturbations (pert_x_start) and the stability check (a = 3e-7)"};
        FML::INTERPOLATION::SPLINE::GSLSpline splines[8];
    };

    /// The model of the Einstein-Boltzmann solver: the table of p.model_file (background and alphas)
    inline std::shared_ptr<const PerturbationModel_Horndeski>
    make_horndeski_table_perturbations(BACKGROUND::ComponentBackgroundPtr bg, bool check_stability = true) {
        const auto t = BACKGROUND::read_horndeski_table(bg->parameters().model_file);
        return std::make_shared<const PerturbationModel_Horndeski>(std::move(bg),
                                                                   std::make_shared<TabulatedHorndeskiAlphas>(t),
                                                                   check_stability);
    }

} // namespace FML::COSMOLOGY::PERTURBATIONS

#endif
