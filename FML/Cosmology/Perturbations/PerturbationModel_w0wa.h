#ifndef FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_W0WA_H
#define FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_W0WA_H

// =====================================================================================================================
// w0wa: the standard species (StandardSpeciesPerturbations) and w0wa dark energy in general relativity (the background:
// Background/BackgroundModel_w0wa.h). The perturbations of the dark energy (w0wa_perturbations), with the rest-frame
// sound speed cs2 (w0wa_cs2):
//   PPF (1, default)   parameterized post-Friedmann, for any w(a), also crossing -1 (PerturbedFieldEquation_PPFDarkEnergy.h)
//   Fluid (2)          the equations of a fluid; w(a) must not cross -1 between the start of the integration and today
//                      (SpeciesPerturbation_FluidDarkEnergy.h)
//   None (0)           smooth, which is gauge-inconsistent for w != -1 (~2e-3 in P(k) on large scales; a warning is
//                      printed once per process)
// w0 = -1, wa = 0 is LCDM in all cases.
//   make_w0wa_perturbations(p, w0, wa, perturbations, cs2, r)
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundModel_w0wa.h>
#include <FML/Cosmology/Background/ComponentBackground.h>
#include <FML/Cosmology/Background/FieldEquation_GeneralRelativity.h>
#include <FML/Cosmology/Perturbations/PerturbationModel.h>
#include <FML/Cosmology/Perturbations/PerturbedFieldEquation_GeneralRelativity.h>
#include <FML/Cosmology/Perturbations/PerturbedFieldEquation_PPFDarkEnergy.h>
#include <FML/Cosmology/Perturbations/SpeciesPerturbation_FluidDarkEnergy.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace FML::COSMOLOGY::PERTURBATIONS {

    /// The perturbations of the dark energy (the values of the parameter w0wa_perturbations)
    enum class DarkEnergyPerturbations { None = 0, PPF = 1, Fluid = 2 };

    class PerturbationModel_w0wa : public PerturbationModel {
      public:
        explicit PerturbationModel_w0wa(BACKGROUND::ComponentBackgroundPtr background,
                                        DarkEnergyPerturbations kind = DarkEnergyPerturbations::PPF,
                                        double cs2 = 1.0)
            : PerturbationModel(std::move(background)), standard(*bg), kind(kind), cs2(cs2) {
            if (not bg->field_equations_as<BACKGROUND::GeneralRelativity>())
                throw std::invalid_argument("[PerturbationModel_w0wa] The background is not general relativity");
            for (const auto & s : bg->species())
                if (const auto * d = dynamic_cast<const BACKGROUND::CPLDarkEnergy *>(s.get()))
                    de = d;
            if (not de)
                throw std::invalid_argument("[PerturbationModel_w0wa] The background has no w0wa dark energy");
            if (not(cs2 > 0.0))
                throw std::invalid_argument("w0wa: need w0wa_cs2 > 0");
            // w0 = -1, wa = 0: no perturbations
            if (de->get_w0() == -1.0 and de->get_wa() == 0.0)
                this->kind = DarkEnergyPerturbations::None;
            static std::atomic<bool> warned{false}; // once per process (parameter fits build many models)
            if (kind == DarkEnergyPerturbations::None and this->kind == kind and
                (de->get_w0() != -1.0 or de->get_wa() != 0.0) and not warned.exchange(true))
                std::cerr << "Warning: w0wa: the dark energy has no perturbations (gauge-inconsistent for w != -1, "
                             "~2e-3 in P(k) on large scales); w0wa_perturbations = 1 (PPF) has them\n";
        }
        /// From the parameter w0wa_perturbations
        static DarkEnergyPerturbations perturbations_from_parameter(double value) {
            if (value != 0.0 and value != 1.0 and value != 2.0)
                throw std::invalid_argument("w0wa: w0wa_perturbations must be 0 (none), 1 (PPF) or 2 (fluid)");
            return static_cast<DarkEnergyPerturbations>(int(value));
        }
        std::string name() const override { return "w0wa"; }

        SpeciesPerturbationList species_perturbations(const PerturbationContext & ctx) const override {
            check(ctx);
            SpeciesPerturbationList list;
            standard.add_to(ctx, list);
            if (kind == DarkEnergyPerturbations::Fluid) {
                // w is monotonic in a
                const double w_start = 1.0 + de->w_of_x(ctx.settings.x_start), w_end = 1.0 + de->w_of_x(ctx.settings.x_end);
                if (w_start * w_end <= 0.0 or std::min(std::abs(w_start), std::abs(w_end)) < 1e-6)
                    throw std::invalid_argument("w0wa: w(a) reaches -1, where the fluid equations are singular: use "
                                                "w0wa_perturbations = 1 (PPF)");
                list.push_back(std::make_unique<SpeciesPerturbation_FluidDarkEnergy>(*de, cs2));
            }
            return list;
        }
        std::unique_ptr<PerturbedFieldEquation>
        field_equation_perturbations(const PerturbationContext & ctx) const override {
            check(ctx);
            if (kind == DarkEnergyPerturbations::PPF)
                return std::make_unique<PerturbedFieldEquation_PPFDarkEnergy>(ctx, *de, cs2);
            return std::make_unique<PerturbedFieldEquation_GeneralRelativity>(ctx);
        }

      private:
        StandardSpeciesPerturbations standard;
        const BACKGROUND::CPLDarkEnergy * de = nullptr;
        DarkEnergyPerturbations kind;
        double cs2;
    };

    inline std::shared_ptr<const PerturbationModel_w0wa>
    make_w0wa_perturbations(const BACKGROUND::BackgroundParameters & p,
                            double w0,
                            double wa,
                            DarkEnergyPerturbations perturbations = DarkEnergyPerturbations::PPF,
                            double cs2 = 1.0,
                            BACKGROUND::BackgroundRange r = {}) {
        return std::make_shared<const PerturbationModel_w0wa>(BACKGROUND::make_w0wa(p, w0, wa, r), perturbations, cs2);
    }

} // namespace FML::COSMOLOGY::PERTURBATIONS

#endif
