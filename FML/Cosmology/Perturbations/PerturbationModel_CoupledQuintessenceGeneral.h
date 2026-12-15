#ifndef FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_COUPLEDQUINTESSENCEGENERAL_H
#define FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_COUPLEDQUINTESSENCEGENERAL_H

// =====================================================================================================================
// Coupled quintessence with a general potential and coupling (Background/BackgroundModel_CoupledQuintessenceGeneral.h):
// the standard species except the CDM (StandardSpeciesPerturbations), and the coupled CDM and field in one block
// (SpeciesPerturbation_CoupledQuintessenceGeneral.h, on the background's GeneralCoupledDarkSector), in general
// relativity. A separate copy of PerturbationModel_CoupledQuintessence.h (the exponential case) for its own classes.
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundModel_CoupledQuintessenceGeneral.h>
#include <FML/Cosmology/Background/ComponentBackground.h>
#include <FML/Cosmology/Background/FieldEquation_GeneralRelativity.h>
#include <FML/Cosmology/Perturbations/PerturbationModel.h>
#include <FML/Cosmology/Perturbations/PerturbedFieldEquation_GeneralRelativity.h>
#include <FML/Cosmology/Perturbations/SpeciesPerturbation_CoupledQuintessenceGeneral.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace FML::COSMOLOGY::PERTURBATIONS {

    class PerturbationModel_CoupledQuintessenceGeneral : public PerturbationModel {
      public:
        explicit PerturbationModel_CoupledQuintessenceGeneral(BACKGROUND::ComponentBackgroundPtr background)
            : PerturbationModel(std::move(background)), field(find_field(*bg)),
              standard(*bg, {find_species<BACKGROUND::GeneralCoupledCDMSpecies>(*bg)}) {
            if (not bg->field_equations_as<BACKGROUND::GeneralRelativity>())
                throw std::invalid_argument(
                    "[PerturbationModel_CoupledQuintessenceGeneral] The background is not general relativity");
        }
        std::string name() const override { return "coupled_quintessence_general"; }
        const BACKGROUND::GeneralCoupledDarkSector & sector() const { return field->sector(); }

        SpeciesPerturbationList species_perturbations(const PerturbationContext & ctx) const override {
            check(ctx);
            SpeciesPerturbationList list;
            standard.add_to(ctx, list);
            list.push_back(std::make_unique<SpeciesPerturbation_CoupledQuintessenceGeneral>(field->sector(), ctx));
            return list;
        }
        std::unique_ptr<PerturbedFieldEquation>
        field_equation_perturbations(const PerturbationContext & ctx) const override {
            check(ctx);
            return std::make_unique<PerturbedFieldEquation_GeneralRelativity>(ctx);
        }

      private:
        const BACKGROUND::GeneralCoupledFieldSpecies * field;
        StandardSpeciesPerturbations standard;

        template <class T>
        static const T * find_species(const BACKGROUND::ComponentBackground & bg) {
            for (const auto & s : bg.species())
                if (const auto * t = dynamic_cast<const T *>(s.get()))
                    return t;
            throw std::invalid_argument("[PerturbationModel_CoupledQuintessenceGeneral] The background is not coupled "
                                        "quintessence");
        }
        static const BACKGROUND::GeneralCoupledFieldSpecies * find_field(const BACKGROUND::ComponentBackground & bg) {
            return find_species<BACKGROUND::GeneralCoupledFieldSpecies>(bg);
        }
    };


} // namespace FML::COSMOLOGY::PERTURBATIONS

#endif
