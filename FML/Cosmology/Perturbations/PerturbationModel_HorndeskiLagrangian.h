#ifndef FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_HORNDESKILAGRANGIAN_H
#define FML_COSMOLOGY_PERTURBATIONS_PERTURBATIONMODEL_HORNDESKILAGRANGIAN_H

// =====================================================================================================================
// horndeski_lagrangian (Background/BackgroundModel_HorndeskiLagrangian.h: K(phi, X), G3(phi, X), G4(phi) given as
// expressions, the background solved for each parameter point on the standard species, massive neutrinos included):
// the perturbations of the alpha parameterization (PerturbedFieldEquation_HorndeskiAlpha.h, alpha_T = 0, no
// quasi-static approximation) with the alphas and Rx of the solved theory (the in-memory table of its
// LagrangianDarkEnergySpecies, as horndeski_table's). The stability check (no ghost, c_s^2 > 0, M*^2 > 0) runs up to
// a = stability_a_max (default 1: today; the solution may end shortly after today). There are no alphas before the
// solution's first point (hl_a_back, default 1e-9): the perturbations (pert_x_start) and the stability check must start
// after it, or the evaluation stops with an error.
// dphi_perturbations (hl_dphi_perturbations = 1; G3 = 0 only): the perturbations written for delta phi instead
// (PerturbedFieldEquation_ScalarTensor.h), regular where the background field turns round (phi' = 0), where the alpha
// parameterization is singular.
// =====================================================================================================================

#include <FML/Cosmology/Background/BackgroundModel_HorndeskiLagrangian.h>
#include <FML/Cosmology/Perturbations/PerturbationModel_Horndeski.h>
#include <FML/Cosmology/Perturbations/PerturbationModel_HorndeskiTable.h>
#include <FML/Cosmology/Perturbations/PerturbedFieldEquation_ScalarTensor.h>

#include <cmath>
#include <memory>
#include <stdexcept>

namespace FML::COSMOLOGY::PERTURBATIONS {

    inline std::shared_ptr<const PerturbationModel>
    make_horndeski_lagrangian_perturbations(BACKGROUND::ComponentBackgroundPtr bg,
                                            bool check_stability = true,
                                            double stability_a_max = 1.0,
                                            double stability_a_min = 0.0,
                                            bool dphi_perturbations = false) {
        const BACKGROUND::LagrangianDarkEnergySpecies * de = nullptr;
        for (const auto & s : bg->species())
            if (const auto * d = dynamic_cast<const BACKGROUND::LagrangianDarkEnergySpecies *>(s.get()))
                de = d;
        if (not de)
            throw std::invalid_argument("[horndeski_lagrangian] the background is not a horndeski_lagrangian one");
        if (not(stability_a_max > 0.0 and stability_a_max <= std::exp(1.0) + 1e-12))
            throw std::invalid_argument("[horndeski_lagrangian] need 0 < hl_stability_a_max <= e");
        if (dphi_perturbations)
            return std::make_shared<const PerturbationModel_ScalarTensor>(
                std::move(bg), check_stability, stability_a_max, stability_a_min);
        auto alphas = std::make_shared<TabulatedHorndeskiAlphas>(de->table());
        const auto it = de->table().header.find("attractor_start");
        alphas->set_attractor_extrapolation(it != de->table().header.end() and it->second == 1.0);
        alphas->set_stability_x_max(std::log(stability_a_max));
        if (stability_a_min > 0.0)
            alphas->set_stability_x_min(std::log(stability_a_min));
        alphas->set_range_hint("the table starts at hl_a_back (default 1e-9; 0 or >= hl_a_ini: at hl_a_ini, as for a start "
                               "from rest): set hl_a_back below exp(pert_x_start) and hl_stability_a_min, or for a start "
                               "from rest hl_attractor_ini = 1");
        return std::make_shared<const PerturbationModel_Horndeski>(std::move(bg), alphas, check_stability);
    }

} // namespace FML::COSMOLOGY::PERTURBATIONS

#endif
