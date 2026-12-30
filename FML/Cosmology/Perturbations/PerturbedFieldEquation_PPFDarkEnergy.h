#ifndef FML_COSMOLOGY_PERTURBATIONS_PERTURBEDFIELDEQUATION_PPFDARKENERGY_H
#define FML_COSMOLOGY_PERTURBATIONS_PERTURBEDFIELDEQUATION_PPFDARKENERGY_H

// =====================================================================================================================
// General relativity with dark energy in the parameterized post-Friedmann (PPF) description (Hu 2008, arXiv:0801.2433;
// Fang, Hu & Lewis 2008, arXiv:0808.3125, with f_zeta = 0 as CAMB): regular for any w(a), also when it crosses -1, where
// a fluid with one sound speed is singular. The dark energy is not a species here: its density and momentum follow from
// those of all other species (T) and one variable Gamma, so it lives in the field equations, which see the sum of the
// species. Variables Phi, Gamma. With ' = d/dx, X = H0^2 a^2 (rho + p)/rho_c0, c_K = 1 - 3K/k^2, v_T = flux_T / X_T:
//   Gamma = -(4 pi G a^2 / (c_K k^2)) rho_DE delta_DE (rest frame of the dark energy)
//   S     = (3/2) (X_DE / Hp^2) v_T / (ck/Hp),   beta = (c_Gamma ck/Hp)^2,   c_Gamma = 0.4 sqrt(cs2)
//   Gamma' = S / (1 + beta) - (1 + beta) Gamma
//   flux_DE = X_DE v_T - (2/3) ck Hp (S - Gamma' - Gamma) / (1 + (9/2) X_T / (c_K c^2 k^2))
//   drho_DE = -(2/3) c^2 k^2 c_K Gamma - 3 flux_DE / (ck/Hp)
// and no anisotropic stress. These are the density and momentum for which both the energy and the momentum constraint
// hold. For beta > beta_max, where Gamma ~ S / beta^2 is negligible and its equation stiff, Gamma is its quasi-static
// value. Gamma = 0 initially (it is driven by S, and the start is forgotten as 1/a).
// w = -1: S = 0, exactly GR with a smooth Lambda.
// Outputs: delta_de = drho_DE / rho_DE and q_de = flux_DE / rho_DE (= -(1 + w) v_de, finite where w = -1), both in the
// Newtonian gauge, from the metric: the momentum constraint gives the total flux, Phi' - Psi = -(3/2) flux/(ckH Hp^2)
// =====================================================================================================================

#include <FML/Cosmology/Background/Species.h>
#include <FML/Cosmology/Perturbations/PerturbationTypes.h>
#include <FML/Cosmology/Perturbations/PerturbedFieldEquation.h>
#include <FML/Units/Units.h>

#include <string>
#include <vector>

namespace FML::COSMOLOGY::PERTURBATIONS {

    class PerturbedFieldEquation_PPFDarkEnergy : public PerturbedFieldEquation {
      public:
        /// dark_energy: the species of ctx.background with the PPF perturbations; cs2: its rest-frame sound speed squared
        PerturbedFieldEquation_PPFDarkEnergy(const PerturbationContext & ctx,
                                             const BACKGROUND::Species & dark_energy,
                                             double cs2 = 1.0)
            : PerturbedFieldEquation(ctx), de(dark_energy), c_Gamma2(0.4 * 0.4 * cs2) {}
        // (the gravity is GR: the solver allows the options that need it)
        std::string name() const override { return "GR"; }
        std::string info() const override { return "GR, dark energy with PPF perturbations"; }

        int n_vars() const override { return 2; }
        enum { XT, XDE, N_CACHE }; // H0^2 a^2 (rho + p) of the other species and of the dark energy
        int cache_size() const override { return N_CACHE; }
        void update_cache(const ModeAtX & b, double * cache) const override {
            const double xde = de.rho(b.x) + de.p(b.x);
            cache[XDE] = b.H0a2 * xde;
            cache[XT] = b.H0a2 * (ctx.background.rho_total(b.x) + ctx.background.p_total(b.x) - xde);
        }
        void initial_conditions(const ModeAtX &, const InitialData & ic, double * y) const override {
            y[0] = ic.Phi;
            y[1] = 0.0;
        }
        MetricAtX metric(const ModeAtX & b,
                         const double * cache,
                         const double * y,
                         const Moments & others,
                         double * dydx) const override {
            const double ck = FML::UTILS::SI::c * b.k, c2k2 = ck * ck, ckH = b.ckH, Hp = b.Hp;
            const double vT = others.flux / cache[XT];
            const auto d = dark_energy(b, cache, y[1], vT);
            dydx[1] = d.quasi_static ? beta_max * (d.Gamma - y[1]) : d.dGamma;
            // General relativity (PerturbedFieldEquation_GeneralRelativity.h)
            MetricAtX m;
            m.Phi = y[0];
            m.Psi = -m.Phi - 3.0 * others.shear / (c2k2 * b.s2);
            m.dPhi = m.Psi - ckH * ckH * b.curv * m.Phi / 3.0 + (others.drho + d.drho) / (2.0 * Hp * Hp);
            dydx[0] = m.dPhi;
            return m;
        }

        std::vector<std::string> output_names() const override { return {"delta_de", "q_de"}; }
        void outputs(const ModeAtX & b, const double * cache, const double * y, const MetricAtX & m, double * out)
            const override {
            // The total flux is linear in v_T: flux = X_T v_T + flux_DE(v_T, Gamma)
            const double flux = -2.0 / 3.0 * b.ckH * b.Hp * b.Hp * (m.dPhi - m.Psi);
            const double f0 = dark_energy(b, cache, y[1], 0.0).flux, f1 = dark_energy(b, cache, y[1], 1.0).flux - f0;
            const auto d = dark_energy(b, cache, y[1], (flux - f0) / (cache[XT] + f1));
            const double rho = b.H0a2 * de.rho(b.x);
            out[0] = d.drho / rho;
            out[1] = d.flux / rho;
        }

      private:
        struct DarkEnergyAtX {
            double Gamma, dGamma, drho, flux;
            bool quasi_static;
        };
        DarkEnergyAtX dark_energy(const ModeAtX & b, const double * cache, double Gamma, double vT) const {
            const double ck = FML::UTILS::SI::c * b.k, c2k2 = ck * ck;
            const double S = 1.5 * cache[XDE] / (b.Hp * b.Hp) * vT / b.ckH;
            const double beta = c_Gamma2 * b.ckH * b.ckH;
            DarkEnergyAtX d;
            d.quasi_static = beta > beta_max;
            d.Gamma = d.quasi_static ? S / ((1.0 + beta) * (1.0 + beta)) : Gamma;
            d.dGamma = d.quasi_static ? 0.0 : S / (1.0 + beta) - (1.0 + beta) * d.Gamma;
            d.flux = cache[XDE] * vT - 2.0 / 3.0 * ck * b.Hp * (S - d.dGamma - d.Gamma) /
                                           (1.0 + 4.5 * cache[XT] / (b.curv * c2k2));
            d.drho = -2.0 / 3.0 * c2k2 * b.curv * d.Gamma - 3.0 * d.flux / b.ckH;
            return d;
        }
        const BACKGROUND::Species & de;
        double c_Gamma2;
        static constexpr double beta_max = 1000.0;
    };

} // namespace FML::COSMOLOGY::PERTURBATIONS

#endif
