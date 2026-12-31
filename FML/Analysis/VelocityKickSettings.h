#ifndef FML_ANALYSIS_VELOCITYKICKSETTINGS_H
#define FML_ANALYSIS_VELOCITYKICKSETTINGS_H

#include <FML/Analysis/AnalysisContext.h> // redshift_label

#include <stdexcept>
#include <string>
#include <vector>

// The parameters of the velocity correction of PM halos (VelocityKick.h)

namespace FML {
    namespace ANALYSIS {

        /// Keys velocity_kick_<name>
        struct VelocityKickSettings {
            static constexpr const char * prefix = "velocity_kick_";
            std::string mode, table;
            std::vector<double> nparticle_edges;
            int min_halos;
            double max_sigma_ratio, correlation_length;
            bool field;
            int field_nmesh, thin, seed;
            double sigma8;

            VelocityKickSettings() {
                parameters([](const char *, auto & value, const auto & default_value, const char *) {
                    value = default_value;
                });
            }

            template <class F>
            void parameters(F && f) {
                f("mode",
                  mode,
                  std::string("apply"),
                  "apply: change the velocities with the table; measure: write the table of this (converged) simulation");
                f("table", table, std::string(""), "The table to use (mode = apply), from mode = measure; <z> in the name is replaced by the redshift, "
                  "e.g. velocity_kick_table_z<z>.txt");
                f("nparticle_edges",
                  nparticle_edges,
                  std::vector<double>{20, 50, 100, 300, 1000, 2000, 4000, 8000, 16000, 32000, 64000},
                  "mode = measure: edges of the bins in the number of particles of the halo; the last bin is open");
                f("min_halos",
                  min_halos,
                  10,
                  "Bins of the table with fewer halos use the next smaller bin (mode = apply)");
                f("max_sigma_ratio",
                  max_sigma_ratio,
                  2.0,
                  "Leave halos with a larger dispersion than this times the expected one (unbound groups) out of the "
                  "mean profiles; 0: use all");
                f("correlation_length",
                  correlation_length,
                  0.1,
                  "Correlation length of the random velocities in a halo in units of R200m; 0: independent particles");
                f("field", field, true, "Also change the velocities of the particles outside halos");
                f("field_nmesh",
                  field_nmesh,
                  0,
                  "Grid for the local density and mean velocity of the field; 0: one cell per particle");
                f("thin",
                  thin,
                  1,
                  "mode = measure: use only every thin-th particle of the initial lattice in each direction (from the "
                  "IDs), to get the table for a simulation with thin times the mean particle separation");
                f("seed", seed, 1234, "Seed of the random velocities");
                f("sigma8",
                  sigma8,
                  0.0,
                  "sigma8 at z = 0 of this simulation: stored in the table, and used to scale the table to this "
                  "cosmology. 0: the field part of the table is not scaled (SimulationCode: from the initial power spectrum)");
            }

            bool measure() const { return mode == "measure"; }

            /// The table for a redshift: <z> in the name is replaced by it (three decimals, as in the output files)
            std::string table_at(double redshift) const {
                std::string name = table;
                const std::string z = redshift_label(redshift);
                for (auto at = name.find("<z>"); at != std::string::npos; at = name.find("<z>", at + z.size()))
                    name.replace(at, 3, z);
                return name;
            }

            void validate() const {
                if (mode != "apply" and mode != "measure")
                    throw std::runtime_error("velocity_kick_mode must be apply or measure");
                if (not measure() and table.empty())
                    throw std::runtime_error("velocity_kick_mode = apply needs velocity_kick_table");
                if (nparticle_edges.empty() or not(nparticle_edges[0] >= 1.0))
                    throw std::runtime_error("velocity_kick_nparticle_edges must be >= 1");
                for (size_t i = 1; i < nparticle_edges.size(); i++)
                    if (not(nparticle_edges[i] > nparticle_edges[i - 1]))
                        throw std::runtime_error("velocity_kick_nparticle_edges must increase");
                if (min_halos < 1)
                    throw std::runtime_error("velocity_kick_min_halos must be at least 1");
                if (not(max_sigma_ratio >= 0.0) or not(correlation_length >= 0.0) or not(sigma8 >= 0.0))
                    throw std::runtime_error(
                        "velocity_kick_max_sigma_ratio, correlation_length and sigma8 must be >= 0");
                if (field_nmesh < 0 or thin < 1)
                    throw std::runtime_error("velocity_kick_field_nmesh must be >= 0 and velocity_kick_thin >= 1");
                if (not measure() and thin != 1)
                    throw std::runtime_error("velocity_kick_thin is only for velocity_kick_mode = measure");
            }
        };
    } // namespace ANALYSIS
} // namespace FML
#endif
