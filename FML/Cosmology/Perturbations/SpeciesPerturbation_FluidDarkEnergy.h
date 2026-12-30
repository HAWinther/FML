#ifndef FML_COSMOLOGY_PERTURBATIONS_SPECIESPERTURBATION_FLUIDDARKENERGY_H
#define FML_COSMOLOGY_PERTURBATIONS_SPECIESPERTURBATION_FLUIDDARKENERGY_H

// =====================================================================================================================
// An uncoupled dark-energy fluid with any w(a) that does not cross -1, and rest-frame sound speed cs2. Newtonian gauge,
// x = ln a, variables delta and u = theta/(ck) (= -v for the velocity v as of CDM), c_a^2 = w - w'/(3 (1 + w)):
//   delta p / rho = cs2 delta + 3 (1 + w)(cs2 - c_a^2) u/(ck/Hp)
//   delta' = -(1 + w)((ck/Hp) u + 3 Phi') + 3 w delta - 3 delta p / rho
//   u'     = -(1 - 3 cs2) u + (ck/Hp)[cs2 delta/(1 + w) + Psi]
// Adiabatic initial conditions delta = (1 + w) delta_c, u = -v_c. (Constant w, evolved with the CDM and with their
// interactions: SpeciesPerturbation_DarkEnergyFluid.h. Any w(a): PerturbedFieldEquation_PPFDarkEnergy.h.)
// =====================================================================================================================

#include <FML/Cosmology/Background/Species.h>
#include <FML/Cosmology/Perturbations/PerturbationTypes.h>
#include <FML/Cosmology/Perturbations/SpeciesPerturbation.h>

#include <string>
#include <vector>

namespace FML::COSMOLOGY::PERTURBATIONS {

    class SpeciesPerturbation_FluidDarkEnergy : public SpeciesPerturbation {
      public:
        SpeciesPerturbation_FluidDarkEnergy(const BACKGROUND::Species & dark_energy, double cs2)
            : de(dark_energy), cs2(cs2) {}
        std::string name() const override { return "dark energy fluid"; }
        int n_vars(int) const override { return 2; }

        enum { RHO, W, CA2, N_CACHE }; // H0^2 a^2 rho, w, c_a^2 = p'/rho'
        int cache_size() const override { return N_CACHE; }
        void update_cache(const ModeAtX & b, double * c) const override {
            const double rho = de.rho(b.x), p = de.p(b.x);
            c[RHO] = b.H0a2 * rho;
            c[W] = p / rho;
            // rho' = -3 (rho + p)  =>  p' = -rho''/3 - rho'
            c[CA2] = -1.0 + de.d2rhodx2(b.x) / (9.0 * (rho + p));
        }
        void initial_conditions(const ModeAtX & b, const InitialData & ic, double * y) const override {
            y[0] = -1.5 * (1.0 + de.w(b.x)) * ic.Psi;
            y[1] = 0.5 * b.ckH * ic.Psi;
        }
        Moments moments(const ModeAtX & b, const double * c, int, const double * y) const override {
            Moments m;
            m.drho = c[RHO] * y[0];
            m.dp = c[RHO] * dp_over_rho(b, c, y);
            m.flux = (1.0 + c[W]) * c[RHO] * y[1];
            return m;
        }
        void rhs(const ModeAtX & b, const double * c, int, const MetricAtX & m, const double * y, double * dydx)
            const override {
            const double w = c[W];
            dydx[0] = -(1.0 + w) * (b.ckH * y[1] + 3.0 * m.dPhi) + 3.0 * w * y[0] - 3.0 * dp_over_rho(b, c, y);
            dydx[1] = -(1.0 - 3.0 * cs2) * y[1] + b.ckH * (cs2 * y[0] / (1.0 + w) + m.Psi);
        }
        std::vector<std::string> output_names() const override { return {"delta_de", "v_de"}; }
        void outputs(const ModeAtX &, const double *, int, const double * y, double * out) const override {
            out[0] = y[0];
            out[1] = -y[1];
        }

      private:
        const BACKGROUND::Species & de;
        double cs2;
        double dp_over_rho(const ModeAtX & b, const double * c, const double * y) const {
            return cs2 * y[0] + 3.0 * (1.0 + c[W]) * (cs2 - c[CA2]) * y[1] / b.ckH;
        }
    };

} // namespace FML::COSMOLOGY::PERTURBATIONS

#endif
