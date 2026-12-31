#ifndef FML_SNAPSHOTANALYZER_SNAPSHOTANALYZER_H
#define FML_SNAPSHOTANALYZER_SNAPSHOTANALYZER_H

// The standalone front end: read a snapshot (Gadget binary or HDF5), select the particles, build the
// AnalysisContext from the snapshot header (and options), then run the analyses. All the analyses are the shared
// code in FML/Analysis (no dependence on this executable or on the input format), so the same code can be called
// from a simulation.

#include <FML/Analysis/AnalysisContext.h>
#include <FML/Analysis/Baryonification.h>
#include <FML/Analysis/Comparison.h>
#include <FML/Analysis/CosmicWeb.h>
#include <FML/Analysis/DTFE.h>
#include <FML/Analysis/BulkVelocities.h>
#include <FML/Analysis/PGDCorrection.h>
#include <FML/Analysis/VelocityKick.h>
#include <FML/Analysis/GalaxyMocks.h>
#include <FML/Analysis/HaloMatching.h>
#include <FML/Analysis/HaloStatistics.h>
#include <FML/Analysis/Halos.h>
#include <FML/Analysis/LatticeNoise.h>
#include <FML/Analysis/HybridBias.h>
#include <FML/Analysis/Images.h>
#include <FML/Analysis/Minkowski.h>
#include <FML/Analysis/NewtonianGauge.h>
#include <FML/Analysis/Output.h>
#include <FML/Analysis/ParticleUtils.h>
#include <FML/Analysis/PhasePairs.h>
#include <FML/Analysis/PowerSpectrum.h>
#include <FML/Analysis/Voids.h>
#include <FML/GadgetUtils/GadgetUtils.h>
#ifdef USE_HDF5
#include <FML/GadgetUtils/GadgetUtilsHDF5.h>
#endif
#include <FML/Global/MPICounts.h>
#include <FML/LuaFileParser/LuaFileParser.h>
#include <FML/MPIParticles/MPIParticles.h>
#include <FML/ParticleTypes/ReflectOnParticleMethods.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace FML {
    namespace SNAPSHOTANALYZER {

        namespace ANALYSIS = FML::ANALYSIS;

        /// Minimal particle representation owned by the standalone analyzer.
        struct SnapshotParticle {
            std::array<double, 3> pos{{0.0, 0.0, 0.0}};
            std::array<double, 3> vel{{0.0, 0.0, 0.0}};
            double mass{0.0};
            long long id{0};
            int family{0};

            double * get_pos() { return pos.data(); }
            const double * get_pos() const { return pos.data(); }
            double * get_vel() { return vel.data(); }
            const double * get_vel() const { return vel.data(); }
            double get_mass() const { return mass; }
            void set_mass(double value) { mass = value; }
            long long get_id() const { return id; }
            void set_id(long long value) { id = value; }
            int get_family() const { return family; }
            void set_family(int value) { family = value; }
            int get_ndim() const { return 3; }
        };

        //=============================================================================
        /// Reads Lua parameters and remembers the names it read, so that names in the file that are not parameters
        /// can be reported. Settings structs from FML/Analysis are read with their prefix (the same keys as in
        /// SimulationCode)
        //=============================================================================
        class LuaReader {
          public:
            explicit LuaReader(FML::FILEUTILS::LuaFileParser & lua) : lua(lua) {}

            template <class T>
            T get(const std::string & name, const T & default_value) {
                known.insert(name);
                if constexpr (std::is_same_v<T, bool>)
                    return lua.read_bool(name, default_value);
                else if constexpr (std::is_integral_v<T>)
                    return T(lua.read_int(name, int(default_value)));
                else if constexpr (std::is_floating_point_v<T>)
                    return T(lua.read_double(name, double(default_value)));
                else if constexpr (std::is_same_v<T, std::string>)
                    return lua.read_string(name, default_value);
                else if constexpr (std::is_same_v<T, std::vector<std::string>>)
                    return lua.read_string_array(name, default_value, false);
                else if constexpr (std::is_same_v<T, std::vector<int>>)
                    return lua.read_number_array<int>(name, default_value, false);
                else if constexpr (std::is_same_v<T, std::vector<double>>)
                    return lua.read_number_array<double>(name, default_value, false);
                else
                    static_assert(sizeof(T) == 0, "LuaReader: unsupported parameter type");
            }

            template <class Settings>
            void read(Settings & settings) {
                settings.parameters([&](const char * name, auto & value, const auto & default_value, const char *) {
                    using T = std::decay_t<decltype(value)>;
                    value = get<T>(std::string(Settings::prefix) + name, T(default_value));
                });
            }

            /// Names that were parameters in earlier versions: an error with what to use instead (silently ignoring
            /// them would change the result). Other unknown names: a warning
            void check_names() const {
                static const std::map<std::string, std::string> renamed{
                    {"output_file", "output_folder (the files are named as in SimulationCode, e.g. pofk_z<z>.txt)"},
                    {"fof_nmin", "fof_nmin_per_halo"},
                    {"fof_output_file", "output_folder (halos_z<z>.txt)"},
                    {"so", "fof_so_definitions, e.g. {\"200m\", \"200c\"}"},
                    {"so_overdensity", "fof_so_definitions, e.g. {\"200m\", \"500c\", \"vir\"}"},
                    {"so_initial_overdensity", "nothing (the first sphere uses 200 times the mean density)"},
                    {"so_search_radius_mpch", "fof_buffer_length_mpch"},
                    {"so_nmin_center", "fof_so_nmin_center"},
                    {"pofk_multipole_velocity_to_displacement",
                     "nothing (computed from the snapshot cosmology, see cosmology_*)"},
                    {"baryonification_output_prefix",
                     "baryonification_output_particles = true (writes output_folder/gadget_baryonified_z<z>.*)"},
                    {"baryonification_host_catalogue", "output_folder (baryonification_z<z>.txt)"},
                    {"baryonification_overdensity_mean", "nothing (200c from the snapshot cosmology, see cosmology_*)"},
                    {"baryonification_search_buffer_mpch", "baryonification_fof_buffer_mpch"},
                    {"void_output_file", "output_folder (voids_z<z>.txt)"},
                    {"spherical_void_output_file", "output_folder (voids_spherical_z<z>.txt)"},
                    {"zobov_void_output_file", "output_folder (voids_zobov_z<z>.txt)"},
                    {"dtfe_spectra_file", "output_folder (dtfe_spectra_z<z>.txt)"},
                    {"dtfe_fields_prefix", "output_folder (dtfe_fields_z<z>.rank<NNNNN>.txt)"},
                };
                std::string errors;
                std::vector<std::string> unknown;
                for (auto & name : lua.get_global_variable_names()) {
                    if (known.count(name))
                        continue;
                    auto it = renamed.find(name);
                    if (it != renamed.end())
                        errors += "  " + name + " -> " + it->second + "\n";
                    else
                        unknown.push_back(name);
                }
                if (not errors.empty())
                    throw std::runtime_error("Parameters that are no longer used (use instead):\n" + errors);
                if (FML::ThisTask == 0)
                    for (auto & name : unknown)
                        std::cout << "Warning: [" << name << "] in the parameter file is not a parameter (typo?)\n";
            }

          private:
            FML::FILEUTILS::LuaFileParser & lua;
            std::set<std::string> known;
        };

        struct AnalyzerOptions {
            // Input
            std::string snapshot_input;
            std::string snapshot_format{"gadget"};
            std::string snapshot_read_mode{"files_per_task"};
            std::vector<int> particle_types;
            double snapshot_length_unit_mpch{1.0};
            double snapshot_mass_unit_msunh{1e10};
            double particle_allocation_factor{1.25};
            // The expansion history (for 200c/vir and redshift-space distortions). Default: LCDM from the snapshot
            // header (Omega0, OmegaLambda) without radiation
            double cosmology_Omega_r{0.0};
            std::string cosmology_hubble_table;
            // Output
            std::string output_folder{"."};
            // The analyses in FML/Analysis (keys as in SimulationCode where it has them)
            bool pofk{true};
            FML::ANALYSIS::PowerSpectrumSettings pofk_settings;
            bool pofk_multipole{false};
            bool pgd{false};           // Changes the particles before all analyses
            FML::ANALYSIS::PGDSettings pgd_settings;
            bool velocity_kick{false}; // Uses the settings of fof. mode = apply: changes the velocities before all analyses
            FML::ANALYSIS::VelocityKickSettings velocity_kick_settings;
            bool bulkvelocity{false}; // Uses the settings of pofk_multipole and fof
            FML::ANALYSIS::BulkVelocitySettings bulkvelocity_settings;
            FML::ANALYSIS::PowerSpectrumMultipoleSettings pofk_multipole_settings;
            bool bispectrum{false};
            FML::ANALYSIS::BispectrumSettings bispectrum_settings;
            bool compare{false};
            FML::ANALYSIS::ComparisonSettings compare_settings;
            bool hybridbias{false};
            FML::ANALYSIS::HybridBiasSettings hybridbias_settings;
            bool cosmicweb{false};
            FML::ANALYSIS::CosmicWebSettings cosmicweb_settings;
            bool minkowski{false};
            FML::ANALYSIS::MinkowskiSettings minkowski_settings;
            bool fof{false};
            FML::ANALYSIS::HaloSettings fof_settings;
            std::vector<int> fof_count_npart;
            // The halos for halopofk and haloprofile: a catalogue halos_z<z>.txt, or (empty) those of fof
            std::string halo_catalogue;
            // Their SO mass: the definition (empty: the first), times the ratio in a table so_mass_ratio_<def>_z<z>.txt
            std::string halo_so_definition;
            std::string halo_mass_ratio_table;
            bool needs_halos() const { return halopofk or haloprofile or halomatch or hod; }
            bool halopofk{false};
            FML::ANALYSIS::HaloPowerSpectrumSettings halopofk_settings;
            bool haloprofile{false};
            FML::ANALYSIS::HaloProfileSettings haloprofile_settings;
            // The halos against those of a reference simulation with the same phases (FML/Analysis/HaloMatching.h)
            bool halomatch{false};
            FML::ANALYSIS::HaloMatchingSettings halomatch_settings;
            // Galaxies in the halos and their spectra (FML/Analysis/GalaxyMocks.h)
            bool hod{false};
            FML::ANALYSIS::GalaxyMockSettings hod_settings;
            // First and second order of the motion from simulations with opposite phases (FML/Analysis/PhasePairs.h)
            bool phasepair{false};
            FML::ANALYSIS::PhasePairSettings phasepair_settings;
            bool shotnoise{false};
            FML::ANALYSIS::LatticeNoiseSettings shotnoise_settings;
            bool newtonian_gauge{false};
            FML::ANALYSIS::NewtonianGaugeSettings newtonian_gauge_settings;
            bool baryonification{false};
            FML::ANALYSIS::BaryonificationSettings baryonification_settings;
            double baryonification_baryon_fraction{0.157};
            bool voids{false};
            bool spherical_voids{false};
            bool zobov_voids{false};
            FML::ANALYSIS::VoidSettings void_settings;
            FML::ANALYSIS::SphericalVoidSettings spherical_void_settings;
            FML::ANALYSIS::ZobovSettings zobov_settings;
            bool dtfe{false};
            FML::ANALYSIS::DTFESettings dtfe_settings;
            bool images{false};
            FML::ANALYSIS::ImageSettings image_settings;

            explicit AnalyzerOptions(FML::FILEUTILS::LuaFileParser & lua) {
                LuaReader r(lua);
                auto get = [&](const char * name, auto & value) { value = r.get(name, value); };
                get("snapshot_input", snapshot_input);
                get("snapshot_format", snapshot_format);
                get("snapshot_read_mode", snapshot_read_mode);
                get("particle_types", particle_types);
                get("snapshot_length_unit_mpch", snapshot_length_unit_mpch);
                get("snapshot_mass_unit_msunh", snapshot_mass_unit_msunh);
                get("particle_allocation_factor", particle_allocation_factor);
                get("cosmology_Omega_r", cosmology_Omega_r);
                get("cosmology_hubble_table", cosmology_hubble_table);
                get("output_folder", output_folder);
                get("pofk", pofk);
                r.read(pofk_settings);
                get("pofk_multipole", pofk_multipole);
                r.read(pofk_multipole_settings);
                get("pgd", pgd);
                r.read(pgd_settings);
                get("velocity_kick", velocity_kick);
                r.read(velocity_kick_settings);
                get("bulkvelocity", bulkvelocity);
                r.read(bulkvelocity_settings);
                get("bispectrum", bispectrum);
                r.read(bispectrum_settings);
                get("compare", compare);
                r.read(compare_settings);
                get("hybridbias", hybridbias);
                r.read(hybridbias_settings);
                get("cosmicweb", cosmicweb);
                r.read(cosmicweb_settings);
                get("minkowski", minkowski);
                r.read(minkowski_settings);
                get("fof", fof);
                r.read(fof_settings);
                get("fof_count_npart", fof_count_npart);
                get("halo_catalogue", halo_catalogue);
                get("halo_so_definition", halo_so_definition);
                get("halo_mass_ratio_table", halo_mass_ratio_table);
                get("halopofk", halopofk);
                r.read(halopofk_settings);
                get("haloprofile", haloprofile);
                r.read(haloprofile_settings);
                get("halomatch", halomatch);
                r.read(halomatch_settings);
                get("hod", hod);
                r.read(hod_settings);
                get("phasepair", phasepair);
                r.read(phasepair_settings);
                get("shotnoise", shotnoise);
                r.read(shotnoise_settings);
                get("newtonian_gauge", newtonian_gauge);
                r.read(newtonian_gauge_settings);
                get("baryonification", baryonification);
                r.read(baryonification_settings);
                get("baryonification_baryon_fraction", baryonification_baryon_fraction);
                get("voids", voids);
                get("spherical_voids", spherical_voids);
                get("zobov_voids", zobov_voids);
                r.read(void_settings);
                r.read(spherical_void_settings);
                r.read(zobov_settings);
                get("dtfe", dtfe);
                r.read(dtfe_settings);
                get("images", images);
                r.read(image_settings);
                r.check_names();
                validate();
            }

            void validate() const {
                if (snapshot_input.empty())
                    throw std::runtime_error("Required Lua option 'snapshot_input' (snapshot file prefix) is empty");
                if (snapshot_format != "gadget" and snapshot_format != "gadget_hdf5")
                    throw std::runtime_error("snapshot_format must be gadget or gadget_hdf5");
#ifndef USE_HDF5
                if (snapshot_format == "gadget_hdf5")
                    throw std::runtime_error("snapshot_format = gadget_hdf5 needs a USE_HDF5=true build");
                if (compare and compare_settings.reference_format == "gadget_hdf5")
                    throw std::runtime_error("compare_reference_format = gadget_hdf5 needs a USE_HDF5=true build");
#endif
                if (snapshot_read_mode != "files_per_task" and snapshot_read_mode != "all_tasks")
                    throw std::runtime_error("snapshot_read_mode must be files_per_task or all_tasks");
                if (output_folder.empty())
                    throw std::runtime_error("output_folder is empty");
                for (int type : particle_types)
                    if (type < 0 or type > 5)
                        throw std::runtime_error("particle_types must be Gadget types 0-5");
                if (not(snapshot_length_unit_mpch > 0.0) or not(snapshot_mass_unit_msunh > 0.0))
                    throw std::runtime_error("snapshot_length_unit_mpch and snapshot_mass_unit_msunh must be positive");
                if (not(particle_allocation_factor >= 1.0))
                    throw std::runtime_error("particle_allocation_factor must be >= 1");
                if (not(cosmology_Omega_r >= 0.0))
                    throw std::runtime_error("cosmology_Omega_r must be >= 0");
                if (not velocity_kick and not pofk and not pofk_multipole and not bulkvelocity and not bispectrum and not compare and not hybridbias and
                    not cosmicweb and not minkowski and not fof and not voids and not spherical_voids and not zobov_voids and not dtfe and
                    not baryonification and not images and not halopofk and not haloprofile and not shotnoise and
                    not newtonian_gauge and not halomatch and not hod and not phasepair)
                    throw std::runtime_error("Enable at least one analysis: velocity_kick, pofk, pofk_multipole, bulkvelocity, bispectrum, compare, "
                                             "hybridbias, cosmicweb, minkowski, fof, baryonification, voids, "
                                             "spherical_voids, zobov_voids, dtfe, images, halopofk, haloprofile, "
                                             "halomatch, hod, phasepair, shotnoise or newtonian_gauge");
                if (pofk or baryonification)
                    pofk_settings.validate();
                if (pofk_multipole or bulkvelocity)
                    pofk_multipole_settings.validate();
                if (pgd)
                    pgd_settings.validate();
                if (velocity_kick) {
                    velocity_kick_settings.validate();
                    fof_settings.validate();
                }
                if (bulkvelocity) {
                    bulkvelocity_settings.validate();
                    fof_settings.validate();
                }
                if (bispectrum)
                    bispectrum_settings.validate();
                if (compare)
                    compare_settings.validate();
                if (hybridbias) {
                    hybridbias_settings.validate();
                    if (hybridbias_settings.rsd_bulkvelocity) {
                        if (not hybridbias_settings.rsd)
                            throw std::runtime_error("hybridbias_rsd_bulkvelocity needs hybridbias_rsd");
                        bulkvelocity_settings.validate();
                        fof_settings.validate();
                    }
                }
                if (cosmicweb)
                    cosmicweb_settings.validate();
                if (minkowski)
                    minkowski_settings.validate();
                if (fof)
                    fof_settings.validate();
                if (needs_halos() and not fof and halo_catalogue.empty())
                    throw std::runtime_error(
                        "halopofk, haloprofile, halomatch and hod need fof = true or a halo_catalogue");
                if (halomatch)
                    halomatch_settings.validate();
                if (hod)
                    hod_settings.validate();
                if (phasepair)
                    phasepair_settings.validate();
                if (halopofk)
                    halopofk_settings.validate();
                if (haloprofile)
                    haloprofile_settings.validate();
                if (shotnoise)
                    shotnoise_settings.validate();
                if (newtonian_gauge)
                    newtonian_gauge_settings.validate();
                if (newtonian_gauge and baryonification)
                    throw std::runtime_error("newtonian_gauge and baryonification both move the particles: use one");
                if (baryonification) {
                    baryonification_settings.validate();
                    if (not(baryonification_baryon_fraction > 0.0 and baryonification_baryon_fraction < 1.0))
                        throw std::runtime_error("baryonification_baryon_fraction must be in (0, 1)");
                }
                if (voids or spherical_voids or zobov_voids)
                    void_settings.validate();
                if (spherical_voids)
                    spherical_void_settings.validate();
                if (zobov_voids)
                    zobov_settings.validate();
                if (dtfe)
                    dtfe_settings.validate();
                if (images) {
                    image_settings.validate();
                    image_settings.check_fields({"density", "velocity_divergence"},
                                                " (the other fields need a simulation: SimulationCode)");
                }
            }
        };

        class SnapshotAnalyzer {
          public:
            explicit SnapshotAnalyzer(AnalyzerOptions options) : options(std::move(options)) {}

            void run() {
                read_snapshot();
                make_context();
                prepare_output_folder();
                if (options.baryonification)
                    validate_baryonification_output_paths();

                if (options.compare and options.compare_settings.use_reference_velocities)
                    take_reference_velocities();
                if (options.pgd)
                    ANALYSIS::apply_pgd(mpiparticles, options.pgd_settings, context);
                if (options.velocity_kick)
                    velocity_kick();
                if (options.newtonian_gauge and options.newtonian_gauge_settings.first)
                    convert_to_newtonian_gauge();
                if (options.pofk)
                    measure_pofk();
                if (options.pofk_multipole)
                    measure_multipoles();
                if (options.bulkvelocity)
                    measure_bulk_velocities();
                if (options.bispectrum)
                    measure_bispectrum();
                if (options.compare)
                    compare_with_reference();
                if (options.phasepair)
                    compare_phase_pairs();
                if (options.hybridbias)
                    measure_hybrid_bias();
                if (options.cosmicweb)
                    classify_cosmic_web();
                if (options.minkowski)
                    measure_minkowski_functionals();
                if (options.shotnoise)
                    measure_shotnoise();
                if (options.fof)
                    find_halos();
                if (options.needs_halos() and not options.halo_catalogue.empty())
                    measure_halo_statistics(ANALYSIS::read_halo_points(options.halo_catalogue, context, halo_mass_choice()),
                                            options.halo_catalogue);
                if (options.voids)
                    find_voids();
                if (options.spherical_voids)
                    find_spherical_voids();
                if (options.zobov_voids)
                    find_zobov_voids();
                if (options.dtfe)
                    analyze_dtfe();
                if (options.images)
                    make_images();
                // Last: they move the particles
                if (options.newtonian_gauge and not options.newtonian_gauge_settings.first)
                    convert_to_newtonian_gauge();
                if (options.baryonification)
                    baryonify_snapshot();
            }

          private:
            AnalyzerOptions options;
            FML::PARTICLE::MPIParticles<SnapshotParticle> mpiparticles;
            FML::FILEUTILS::GADGET::GadgetHeader header{};
            ANALYSIS::AnalysisContext context;
            std::array<long long, 6> family_count{};
            std::vector<std::string> input_files;

            std::string output_path(const std::string & name) const { return options.output_folder + "/" + name; }
            std::string redshift_label() const { return ANALYSIS::redshift_label(context.redshift()); }

            /// The files of a snapshot (prefix) and its header. Every task reads the header of the first file
            std::vector<std::string> snapshot_files(const std::string & prefix,
                                                    FML::FILEUTILS::GADGET::GadgetHeader & header,
                                                    const std::string & format) {
                namespace G = FML::FILEUTILS::GADGET;
                std::vector<std::string> files;
                if (format == "gadget_hdf5") {
#ifdef USE_HDF5
                    G::GadgetHDF5Reader reader(3);
                    files = reader.get_filenames(prefix);
                    reader.read_header(files.front());
                    header = reader.get_header();
#endif
                } else {
                    // prefix.0, prefix.1, ... or a single file called prefix
                    const bool numbered = std::ifstream(prefix + ".0", std::ios::binary).good();
                    const std::string first = numbered ? prefix + ".0" : prefix;
                    std::ifstream fp(first, std::ios::binary);
                    if (not fp)
                        throw std::runtime_error("Cannot open the Gadget file " + prefix + ".0 (or " + prefix + ")");
                    G::GadgetReader reader(3);
                    reader.read_header(fp);
                    header = reader.get_header();
                    if (not numbered)
                        files = {prefix};
                    else
                        for (int i = 0; i < std::max(1, header.num_files); i++)
                            files.push_back(prefix + "." + std::to_string(i));
                }
                if (files.empty())
                    throw std::runtime_error("No snapshot files for " + prefix);
                return files;
            }

            /// Read one file and add its particles to the back of particles
            void read_file(const std::string & filename,
                           const std::string & format,
                           std::vector<SnapshotParticle> & particles,
                           bool only_keep_part_in_domain,
                           bool verbose) {
                namespace G = FML::FILEUTILS::GADGET;
                if (format == "gadget_hdf5") {
#ifdef USE_HDF5
                    G::GadgetHDF5Reader reader(3);
                    reader.set_read_masses(true);
                    reader.read_gadget_single(filename, particles, only_keep_part_in_domain, verbose);
#endif
                } else {
                    G::GadgetReader reader(3);
                    reader.read_gadget_single(filename, particles, only_keep_part_in_domain, verbose);
                }
            }

            /// files_per_task: each task reads every NTasks-th file and the particles are then sent to the task
            /// owning their position (each file is read once). all_tasks: every task reads every file and keeps the
            /// particles in its domain
            void read_snapshot() {
                input_files = read_particles(options.snapshot_input, mpiparticles, header, options.snapshot_format);
                family_count.fill(0);
                for (const auto & p : mpiparticles)
                    family_count[size_t(p.get_family())]++;
                FML::SumArrayOverTasks(family_count.data(), family_count.size());
                if (mpiparticles.get_npart_total() == 0)
                    throw std::runtime_error("No particles selected (check particle_types)");
            }

            /// Read the particles of the selected types of a snapshot into mpiparticles (each task those in its
            /// domain). Returns the files
            std::vector<std::string> read_particles(const std::string & prefix,
                                                    FML::PARTICLE::MPIParticles<SnapshotParticle> & mpiparticles,
                                                    FML::FILEUTILS::GADGET::GadgetHeader & header,
                                                    const std::string & format) {
                const auto files = snapshot_files(prefix, header, format);
                if (not std::isfinite(header.BoxSize) or header.BoxSize <= 0.0)
                    throw std::runtime_error("The snapshot " + prefix + " has an invalid BoxSize");
                const bool per_task = options.snapshot_read_mode == "files_per_task";

                std::vector<SnapshotParticle> particles;
                std::string error;
                try {
                    for (size_t i = 0; i < files.size(); i++) {
                        if (per_task and int(i % size_t(FML::NTasks)) != FML::ThisTask)
                            continue;
                        if (FML::ThisTask == 0)
                            std::cout << "Reading " << files[i] << "\n";
                        read_file(files[i], format, particles, not per_task, i == 0);
                    }
                } catch (const std::exception & e) {
                    error = "Reading the snapshot: " + std::string(e.what());
                }
                ANALYSIS::throw_if_any_task_failed(error, "Reading the snapshot");

                // Constant-mass Gadget species are represented by the header table; variable-mass
                // species were populated from the MASS block (Masses dataset) by the reader.
                for (auto & p : particles)
                    if (header.mass[p.get_family()] > 0.0)
                        p.set_mass(header.mass[p.get_family()]);

                // The selected types, with room for particles moving between tasks; then free the read buffer
                const auto & types = options.particle_types;
                auto selected = [&](SnapshotParticle & p) {
                    return types.empty() or std::find(types.begin(), types.end(), p.get_family()) != types.end();
                };
                size_t nselected = 0;
                for (auto & p : particles)
                    nselected += selected(p);
                const size_t nallocate = size_t(double(nselected) * options.particle_allocation_factor) + 16;
                mpiparticles.create(particles, nallocate, FML::PARTICLE::Input::Local, selected);
                std::vector<SnapshotParticle>().swap(particles);
                if (per_task) {
                    ANALYSIS::redistribute_particles(mpiparticles);
                    auto & storage = mpiparticles.get_particles();
                    const size_t want =
                        size_t(double(mpiparticles.get_npart()) * options.particle_allocation_factor) + 16;
                    if (storage.size() < want)
                        storage.resize(want);
                }
                return files;
            }

            void make_context() {
                context.boxsize = header.BoxSize * options.snapshot_length_unit_mpch;
                context.scale_factor = header.time;
                context.mass_to_msunh = options.snapshot_mass_unit_msunh;
                context.velocity_to_kms = 1.0; // GadgetReader returns peculiar km/s (sqrt(a) times the stored value)
                if (not options.cosmology_hubble_table.empty())
                    context.background =
                        ANALYSIS::Background::from_table(options.cosmology_hubble_table, header.Omega0);
                else
                    context.background =
                        ANALYSIS::Background::LCDM(header.Omega0, header.OmegaLambda, options.cosmology_Omega_r);
                context.validate();

                double total_mass = 0.0;
                for (const auto & p : mpiparticles)
                    total_mass += p.get_mass();
                FML::SumOverTasks(&total_mass);
                if (FML::ThisTask == 0) {
                    std::cout << "Snapshot scale factor: " << header.time << " (z = " << context.redshift() << ")\n"
                              << "Box size [Mpc/h]: " << context.boxsize << "\n"
                              << "Particles selected: " << mpiparticles.get_npart_total() << " (Gadget types";
                    for (int i = 0; i < 6; i++)
                        if (family_count[i] > 0)
                            std::cout << " " << i << ": " << family_count[i];
                    std::cout << ")\n"
                              << "Header Omega0 = " << header.Omega0 << ", OmegaLambda = " << header.OmegaLambda
                              << "; Omega of the selected particles (from their mass) = "
                              << context.Omega_of_particles(total_mass) << "\n";
                }
            }

            void prepare_output_folder() {
                int failed = 0;
                if (FML::ThisTask == 0) {
                    std::error_code ec;
                    std::filesystem::create_directories(options.output_folder, ec);
                    failed = not std::filesystem::is_directory(options.output_folder);
                }
                FML::MaxOverTasks(&failed);
                if (failed)
                    throw std::runtime_error("Cannot create output_folder " + options.output_folder);
            }

            void measure_pofk() {
                const auto pofk = ANALYSIS::measure_power_spectrum<3>(mpiparticles.get_particles_ptr(),
                                                                      mpiparticles.get_npart(),
                                                                      mpiparticles.get_npart_total(),
                                                                      options.pofk_settings,
                                                                      context);
                const auto filename = output_path("pofk_z" + redshift_label() + ".txt");
                ANALYSIS::write_power_spectrum<3>(filename,
                                                  pofk,
                                                  "# P(k) of " + options.snapshot_input + "\n",
                                                  {{"modes", [&](int i) { return pofk.count[i]; }}});
                if (FML::ThisTask == 0)
                    std::cout << "P(k) written: " << filename << "\n";
            }

            /// images = true: image_<field>_z<z>.png of the density and the velocity divergence (FML/Analysis/Images.h)
            void make_images() {
                const auto & s = options.image_settings;
                using Grid = ANALYSIS::AnalysisGrid<3>;
                auto * part = mpiparticles.get_particles_ptr();
                const size_t npart = mpiparticles.get_npart();
                if (s.wants("density")) {
                    auto delta = ANALYSIS::particle_density_contrast<Grid>(part, npart, s.nmesh,
                                                                           s.density_assignment_method);
                    auto image = ANALYSIS::project_image(delta, s);
                    for (auto & v : image.data)
                        v += 1.0;
                    ANALYSIS::write_field_image(options.output_folder, "density", context.redshift(), image, s);
                }
                if (s.wants("velocity_divergence")) {
                    auto theta = ANALYSIS::particle_velocity_divergence<Grid>(
                        part, npart, s.nmesh, s.density_assignment_method, context.velocity_to_displacement());
                    ANALYSIS::write_field_image(options.output_folder,
                                                "velocity_divergence",
                                                context.redshift(),
                                                ANALYSIS::project_image(theta, s),
                                                s);
                }
            }

            void measure_bispectrum() {
                const auto bofk = ANALYSIS::measure_bispectrum<3>(mpiparticles.get_particles_ptr(),
                                                                  mpiparticles.get_npart(),
                                                                  mpiparticles.get_npart_total(),
                                                                  options.bispectrum_settings,
                                                                  context);
                const auto filename = output_path("bispectrum_z" + redshift_label() + ".txt");
                ANALYSIS::write_bispectrum<3>(filename, bofk, "# Bispectrum of " + options.snapshot_input + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "Bispectrum written: " << filename << "\n";
            }

            /// Hybrid bias: the linear field from the initial-conditions snapshot or a file (see FML/Analysis/HybridBias.h)
            void measure_hybrid_bias() {
                const auto & s = options.hybridbias_settings;
                if (FML::ThisTask == 0 and s.growth_ratio == 0.0 and options.cosmology_hubble_table.empty() and
                    options.cosmology_Omega_r == 0.0)
                    std::cout << "Hybrid bias: note that the growth factor D(z)/D(z_L) is computed without radiation "
                                 "(set cosmology_Omega_r, e.g. 9.29e-5 for TCMB = 2.7255 K, Neff = 3.046 and h = "
                                 "0.671, to match a simulation with radiation: else ~0.4% too large from z_L = 20)\n";
                FML::PARTICLE::MPIParticles<SnapshotParticle> ic;
                double ic_redshift = 0.0;
                if (not s.ic_snapshot.empty()) {
                    FML::FILEUTILS::GADGET::GadgetHeader ic_header{};
                    if (FML::ThisTask == 0)
                        std::cout << "Hybrid bias: reading the initial-conditions snapshot " << s.ic_snapshot << "\n";
                    read_particles(s.ic_snapshot, ic, ic_header, options.snapshot_format);
                    if (std::abs(ic_header.BoxSize / header.BoxSize - 1.0) > 1e-6)
                        throw std::runtime_error("hybridbias_ic_snapshot has another BoxSize than the snapshot");
                    ic_redshift = 1.0 / ic_header.time - 1.0;
                }
                const auto r = ANALYSIS::measure_hybrid_bias(mpiparticles.get_particles_ptr(),
                                                             mpiparticles.get_npart(),
                                                             ic.get_particles_ptr(),
                                                             ic.get_npart(),
                                                             ic_redshift,
                                                             s,
                                                             context,
                                                             &options.bulkvelocity_settings,
                                                             &options.fof_settings,
                                                             options.particle_allocation_factor);
                const auto filename = output_path("hybridbias_z" + redshift_label() + ".txt");
                ANALYSIS::write_hybrid_bias(filename,
                                            r,
                                            s,
                                            context.redshift(),
                                            context.boxsize,
                                            "# Hybrid bias spectra of " + options.snapshot_input + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "Hybrid bias spectra written: " << filename << " (linear field: " << r.source
                              << " at z = " << r.linear_field_redshift << ", D(z)/D(z_L) = " << r.growth_ratio
                              << ")\n";
                if (r.has_multipoles) {
                    const auto rsd_filename = output_path("hybridbias_rsd_z" + redshift_label() + ".txt");
                    ANALYSIS::write_hybrid_bias_multipoles(rsd_filename,
                                                           r,
                                                           s,
                                                           context.redshift(),
                                                           context.boxsize,
                                                           "# Hybrid bias spectra in redshift space of " +
                                                               options.snapshot_input + "\n");
                    if (FML::ThisTask == 0)
                        std::cout << "Hybrid bias multipoles in redshift space written: " << rsd_filename << "\n";
                }
                for (const auto & m : r.bulk_multipoles) {
                    const auto bulk_filename = output_path("hybridbias_rsd_" + m.name + "_z" + redshift_label() + ".txt");
                    ANALYSIS::write_hybrid_bias_multipoles(bulk_filename,
                                                           r,
                                                           s,
                                                           context.redshift(),
                                                           context.boxsize,
                                                           "# Hybrid bias spectra in redshift space of " +
                                                               options.snapshot_input + "\n",
                                                           &m);
                    if (FML::ThisTask == 0)
                        std::cout << "Hybrid bias multipoles with bulk velocities written: " << bulk_filename << "\n";
                }
            }

            /// The reference snapshot of the comparison, checked against the box and the redshift of the snapshot
            void read_reference(FML::PARTICLE::MPIParticles<SnapshotParticle> & reference) {
                const auto & s = options.compare_settings;
                FML::FILEUTILS::GADGET::GadgetHeader ref_header{};
                if (FML::ThisTask == 0)
                    std::cout << "Comparison: reading the reference snapshot " << s.reference_snapshot << "\n";
                read_particles(s.reference_snapshot,
                               reference,
                               ref_header,
                               s.reference_format.empty() ? options.snapshot_format : s.reference_format);
                if (std::abs(ref_header.BoxSize * s.reference_length_unit_mpch / context.boxsize - 1.0) > 1e-6)
                    throw std::runtime_error("compare_reference_snapshot has another BoxSize than the snapshot");
                if (FML::ThisTask == 0 and std::abs(ref_header.time / header.time - 1.0) > 1e-3)
                    std::cout << "Warning: comparison of snapshots at different redshifts, z = " << context.redshift()
                              << " and " << 1.0 / ref_header.time - 1.0 << "\n";
            }

            /// The velocities of the matched particles of the reference instead of the own ones, in all that follows
            void take_reference_velocities() {
                FML::PARTICLE::MPIParticles<SnapshotParticle> reference;
                read_reference(reference);
                ANALYSIS::use_reference_velocities(mpiparticles.get_particles_ptr(),
                                                   mpiparticles.get_npart(),
                                                   reference.get_particles_ptr(),
                                                   reference.get_npart(),
                                                   options.compare_settings);
                if (FML::ThisTask == 0)
                    std::cout << "The particles have the velocities of the reference snapshot\n";
            }

            /// The spectra, the correlation and (compare_particles) the particles against a reference snapshot
            /// (FML/Analysis/Comparison.h)
            void compare_with_reference() {
                const auto & s = options.compare_settings;
                FML::PARTICLE::MPIParticles<SnapshotParticle> reference;
                read_reference(reference);
                const auto r = ANALYSIS::compare_particles(mpiparticles.get_particles_ptr(),
                                                           mpiparticles.get_npart(),
                                                           reference.get_particles_ptr(),
                                                           reference.get_npart(),
                                                           s,
                                                           context);
                const auto filename = output_path("compare_z" + redshift_label() + ".txt");
                ANALYSIS::write_comparison(filename,
                                           r,
                                           "# Comparison of " + options.snapshot_input + " with " +
                                               s.reference_snapshot + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "Comparison written: " << filename << "\n";
            }

            /// The first and second order of the motion from simulations with opposite initial fields
            /// (FML/Analysis/PhasePairs.h). The snapshots are read one at a time
            void compare_phase_pairs() {
                const auto & s = options.phasepair_settings;
                auto read = [&](const std::string & prefix) {
                    if (prefix.empty())
                        return ANALYSIS::LatticeMotion{};
                    FML::PARTICLE::MPIParticles<SnapshotParticle> other;
                    FML::FILEUTILS::GADGET::GadgetHeader other_header{};
                    if (FML::ThisTask == 0)
                        std::cout << "Phase pairs: reading " << prefix << "\n";
                    read_particles(prefix, other, other_header, options.snapshot_format);
                    if (std::abs(other_header.BoxSize / header.BoxSize - 1.0) > 1e-6 or
                        std::abs(other_header.time / header.time - 1.0) > 1e-3)
                        throw std::runtime_error("phasepair: " + prefix +
                                                 " has another BoxSize or redshift than the snapshot");
                    return ANALYSIS::lattice_motion(other.get_particles_ptr(), other.get_npart(), s.id_tile, prefix);
                };
                const auto plus = ANALYSIS::lattice_motion(
                    mpiparticles.get_particles_ptr(), mpiparticles.get_npart(), s.id_tile, "input");
                const auto minus = read(s.opposite_snapshot);
                const auto reference_plus = read(s.reference_snapshot);
                const auto reference_minus = read(s.reference_opposite_snapshot);
                const auto r = ANALYSIS::measure_phase_pairs(plus, minus, reference_plus, reference_minus, s, context);
                const auto filename = output_path("phasepair_z" + redshift_label() + ".txt");
                ANALYSIS::write_phase_pairs(filename,
                                            r,
                                            "# Opposite phases: " + options.snapshot_input + " and " +
                                                s.opposite_snapshot + "\n# Reference: " + s.reference_snapshot + " and " +
                                                s.reference_opposite_snapshot + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "Phase pairs written: " << filename << "\n";
            }

            /// fof_count_npart = {n1, ...}: the number of halos with at least n particles, halo_counts_z<z>.txt
            void write_halo_counts(const ANALYSIS::HaloCatalogue<3> & catalogue) {
                std::vector<long long> counts;
                for (int n : options.fof_count_npart) {
                    long long count = 0;
                    for (const auto & h : catalogue.halos)
                        count += h.np >= n;
                    FML::SumOverTasks(&count);
                    counts.push_back(count);
                }
                ANALYSIS::write_on_root(output_path("halo_counts_z" + redshift_label() + ".txt"), [&](std::ostream & fp) {
                    fp << "# Halos of " << options.snapshot_input << " (fof_nmin_per_halo = "
                       << options.fof_settings.nmin_per_halo << ")\n#  np_min   M_min (Msun/h)   N(>= np_min)\n";
                    for (size_t i = 0; i < counts.size(); i++)
                        fp << std::setw(9) << options.fof_count_npart[i] << " " << std::setw(16)
                           << options.fof_count_npart[i] * catalogue.particle_mass_msunh << " " << std::setw(12)
                           << counts[i] << "\n";
                });
            }

            void classify_cosmic_web() {
                const auto web = ANALYSIS::measure_cosmic_web(mpiparticles.get_particles_ptr(),
                                                              mpiparticles.get_npart(),
                                                              options.cosmicweb_settings,
                                                              context);
                const auto filename = output_path("cosmicweb_z" + redshift_label() + ".txt");
                ANALYSIS::write_cosmic_web(filename, web, "# Cosmic web (T-web) of " + options.snapshot_input + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "Cosmic-web fractions written: " << filename << "\n";
            }

            void measure_minkowski_functionals() {
                const auto mf = ANALYSIS::measure_minkowski_functionals(mpiparticles.get_particles_ptr(),
                                                                        mpiparticles.get_npart(),
                                                                        options.minkowski_settings,
                                                                        context);
                const auto filename = output_path("minkowski_z" + redshift_label() + ".txt");
                ANALYSIS::write_minkowski_functionals(filename,
                                                      mf,
                                                      "# Minkowski functionals of " + options.snapshot_input + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "Minkowski functionals written: " << filename << "\n";
            }

            /// The velocity correction of PM simulations, or its table (FML/Analysis/VelocityKick.h)
            void velocity_kick() {
                const auto & s = options.velocity_kick_settings;
                auto * part = mpiparticles.get_particles_ptr();
                const size_t npart = mpiparticles.get_npart();
                auto id_of = [&](size_t i) { return part[i].get_id(); };
                const std::string source = "# " + options.snapshot_input + (options.pgd ? " (with PGD)" : "");
                if (s.measure()) {
                    const auto table = ANALYSIS::measure_velocity_kick_table(part, npart, id_of, s, options.fof_settings,
                                                                             context, options.particle_allocation_factor);
                    const auto filename = output_path("velocity_kick_table_z" + redshift_label() + ".txt");
                    table.write(filename, source + "\n");
                    if (FML::ThisTask == 0)
                        std::cout << "Velocity dispersions for velocity_kick written: " << filename << "\n";
                    return;
                }
                const auto r = ANALYSIS::apply_velocity_kick(part, npart, id_of, s, options.fof_settings, context,
                                                             options.particle_allocation_factor);
                r.before.write(output_path("velocity_kick_before_z" + redshift_label() + ".txt"),
                               source + ", before the velocity kick\n");
                r.after.write(output_path("velocity_kick_after_z" + redshift_label() + ".txt"),
                              source + ", after the velocity kick with " + s.table + "\n");
                if (FML::ThisTask == 0) {
                    std::cout << "Velocity kick: " << r.nhalo << " halos with " << 100.0 * r.fraction_in_halos
                              << "% of the particles; factors on the dispersion^2 of the table for the cosmology: halos "
                              << r.halo_scaling << ", field " << r.field_scaling << "\n";
                    for (const auto & w : r.warnings)
                        std::cout << "WARNING: velocity_kick: " << w << "\n";
                }
            }

            /// P_ell with the velocities of the halos or a smoothed velocity field (FML/Analysis/BulkVelocities.h)
            void measure_bulk_velocities() {
                const auto results = ANALYSIS::measure_bulk_velocity_multipoles(mpiparticles.get_particles_ptr(),
                                                                                mpiparticles.get_npart(),
                                                                                options.bulkvelocity_settings,
                                                                                options.fof_settings,
                                                                                options.pofk_multipole_settings,
                                                                                context,
                                                                                options.particle_allocation_factor);
                for (const auto & r : results) {
                    const auto filename = output_path("pofk_multipole_" + r.name + "_z" + redshift_label() + ".txt");
                    ANALYSIS::write_power_spectrum_multipoles<3>(
                        filename, r.pell, "# Redshift-space multipoles of " + options.snapshot_input + "\n" + r.description);
                    if (FML::ThisTask == 0)
                        std::cout << "P_ell(k) with bulk velocities written: " << filename << "\n";
                }
            }

            void measure_multipoles() {
                const auto pell =
                    ANALYSIS::measure_power_spectrum_multipoles<3>(mpiparticles, options.pofk_multipole_settings, context);
                const auto filename = output_path("pofk_multipole_z" + redshift_label() + ".txt");
                std::ostringstream header_lines;
                header_lines << "# Redshift-space multipoles of " << options.snapshot_input
                             << " (mean over the three axes), velocity_to_displacement = "
                             << context.velocity_to_displacement() << " (box units per km/s)\n";
                ANALYSIS::write_power_spectrum_multipoles<3>(filename, pell, header_lines.str());
                if (FML::ThisTask == 0)
                    std::cout << "P_ell(k) written: " << filename << "\n";
            }

            ANALYSIS::HaloMassChoice halo_mass_choice() const {
                return ANALYSIS::read_halo_mass_choice(options.halo_so_definition, options.halo_mass_ratio_table);
            }

            /// Halo spectra and profiles (FML/Analysis/HaloStatistics.h)
            void measure_halo_statistics(const ANALYSIS::HaloPoints & points, const std::string & source) {
                std::string mass;
                if (not options.halo_so_definition.empty())
                    mass += ", SO mass " + options.halo_so_definition;
                if (not options.halo_mass_ratio_table.empty())
                    mass += " times the ratio in " + options.halo_mass_ratio_table;
                const std::string from = " of " + options.snapshot_input + ", halos: " + source + mass + "\n";
                if (options.halopofk) {
                    const auto r = ANALYSIS::measure_halo_power_spectra(mpiparticles.get_particles_ptr(),
                                                                        mpiparticles.get_npart(),
                                                                        points,
                                                                        options.halopofk_settings,
                                                                        context);
                    const auto filename = output_path("halopofk_z" + redshift_label() + ".txt");
                    ANALYSIS::write_halo_power_spectra(filename, r, "# Halo power spectra" + from);
                    if (FML::ThisTask == 0)
                        std::cout << "Halo power spectra written: " << filename << "\n";
                }
                if (options.haloprofile) {
                    const auto r = ANALYSIS::measure_halo_profiles(mpiparticles.get_particles_ptr(),
                                                                   mpiparticles.get_npart(),
                                                                   points,
                                                                   options.haloprofile_settings,
                                                                   context);
                    const auto filename = output_path("haloprofile_z" + redshift_label() + ".txt");
                    ANALYSIS::write_halo_profiles(filename, r, "# Halo profiles" + from);
                    if (FML::ThisTask == 0)
                        std::cout << "Halo profiles written: " << filename << "\n";
                }
                if (options.halomatch) {
                    const auto & s = options.halomatch_settings;
                    const auto r = ANALYSIS::match_halos(
                        points, ANALYSIS::read_halo_points(s.reference_catalogue, context), s, context);
                    const std::string text = "# Halos " + source + " of " + options.snapshot_input + " against " +
                                             s.reference_catalogue + ", mass: " + s.mass_definition + mass + "\n";
                    const auto filename = output_path("halomatch_z" + redshift_label() + ".txt");
                    ANALYSIS::write_halo_matching(filename, r, text);
                    ANALYSIS::write_abundance_matching(
                        output_path("halomatch_abundance_z" + redshift_label() + ".txt"), r, text);
                    if (FML::ThisTask == 0)
                        std::cout << "Halo matching written: " << filename << "\n";
                }
                if (options.hod) {
                    const auto & s = options.hod_settings;
                    const auto r = ANALYSIS::make_galaxy_mock(
                        mpiparticles.get_particles_ptr(), mpiparticles.get_npart(), points, s, context);
                    std::string text = "# Galaxies in the halos " + source + " of " + options.snapshot_input +
                                       ", mass: " + s.mass_definition + mass + "\n";
                    if (not s.reference_catalogue.empty())
                        text += "# Abundance matching: ranked by this mass, with the masses of " + s.reference_catalogue + "\n";
                    const auto filename = output_path("galaxypofk_z" + redshift_label() + ".txt");
                    ANALYSIS::write_galaxy_power_spectra(filename, r, s, text);
                    if (s.output_galaxies)
                        ANALYSIS::write_galaxies(output_path("galaxies_z" + redshift_label() + ".txt"), r, context, text);
                    if (FML::ThisTask == 0)
                        std::cout << "Galaxy power spectra written: " << filename << "\n";
                }
            }

            /// The shot noise of particles from a lattice (FML/Analysis/LatticeNoise.h)
            void measure_shotnoise() {
                const auto r = ANALYSIS::measure_lattice_noise(mpiparticles.get_particles_ptr(),
                                                               mpiparticles.get_npart(),
                                                               options.shotnoise_settings,
                                                               context);
                const auto filename = output_path("shotnoise_z" + redshift_label() + ".txt");
                ANALYSIS::write_lattice_noise(filename, r, "# Shot noise of " + options.snapshot_input + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "Shot noise written: " << filename << "\n";
            }

            void convert_to_newtonian_gauge() {
                const auto r = ANALYSIS::to_newtonian_gauge(mpiparticles, options.newtonian_gauge_settings, context);
                const auto filename = output_path("pofk_newtonian_gauge_z" + redshift_label() + ".txt");
                ANALYSIS::write_newtonian_gauge(filename, r, "# Newtonian gauge: " + options.snapshot_input + "\n");
                if (FML::ThisTask == 0)
                    std::cout << "P(k) in the Newtonian gauge written: " << filename << "\n";
            }

            // Friends-of-Friends grouping follows Davis et al. (1985), doi:10.1086/163168.
            void find_halos() {
                const auto catalogue = ANALYSIS::find_halos<3>(mpiparticles.get_particles_ptr(),
                                                               mpiparticles.get_npart(),
                                                               options.fof_settings,
                                                               context);
                ANALYSIS::write_halo_outputs<3>(options.output_folder, catalogue, options.fof_settings, context);
                if (not options.fof_count_npart.empty())
                    write_halo_counts(catalogue);
                if (options.needs_halos() and options.halo_catalogue.empty())
                    measure_halo_statistics(ANALYSIS::halo_points(catalogue, context, halo_mass_choice()),
                                            "the FoF halos");
                long long nhalos = (long long)catalogue.halos.size();
                FML::SumOverTasks(&nhalos);
                if (FML::ThisTask == 0)
                    std::cout << "FoF: " << nhalos << " halos written to " << options.output_folder << "/halos_z"
                              << redshift_label() << ".*\n";
            }

            void find_voids() {
                const auto catalogue =
                    ANALYSIS::find_voxel_voids(mpiparticles.get_particles_ptr(), mpiparticles.get_npart(), options.void_settings);
                const auto filename = output_path("voids_z" + redshift_label() + ".txt");
                ANALYSIS::write_void_catalogue(filename, catalogue, context, "# Voxel watershed voids (Revolver)\n");
                if (FML::ThisTask == 0)
                    std::cout << "Voxel void catalogue written: " << filename << " (" << catalogue.size() << " voids)\n";
            }

            void find_spherical_voids() {
                const auto catalogue = ANALYSIS::find_spherical_voids(mpiparticles.get_particles_ptr(),
                                                                      mpiparticles.get_npart(),
                                                                      options.spherical_void_settings,
                                                                      options.void_settings);
                const auto filename = output_path("voids_spherical_z" + redshift_label() + ".txt");
                ANALYSIS::write_void_catalogue(filename, catalogue, context, "# Spherical underdensity voids\n");
                if (FML::ThisTask == 0)
                    std::cout << "Spherical void catalogue written: " << filename << " (" << catalogue.size()
                              << " voids)\n";
            }

            void find_zobov_voids() {
                const auto catalogue = ANALYSIS::find_zobov_voids(mpiparticles.get_particles_ptr(),
                                                                  mpiparticles.get_npart(),
                                                                  options.zobov_settings,
                                                                  options.void_settings);
                const auto filename = output_path("voids_zobov_z" + redshift_label() + ".txt");
                ANALYSIS::write_void_catalogue(filename, catalogue, context, "# ZOBOV voids\n");
                if (FML::ThisTask == 0)
                    std::cout << "ZOBOV void catalogue written: " << filename << " (" << catalogue.size()
                              << " voids)\n";
            }

            std::string baryonified_gadget_prefix() const {
                return output_path("gadget_baryonified_z" + redshift_label());
            }

            /// File i of the baryonified snapshot (the same format as the input)
            std::string baryonified_gadget_file(int i) const {
                return baryonified_gadget_prefix() + "." + std::to_string(i) +
                       (options.snapshot_format == "gadget_hdf5" ? ".hdf5" : "");
            }

            /// The baryonified Gadget files must not be (or overwrite) the input or an existing snapshot. Collective
            void validate_baryonification_output_paths() {
                if (not options.baryonification_settings.output_particles)
                    return;
                const auto norm = [](const std::string & s) { return std::filesystem::absolute(s).lexically_normal(); };
                int failed = 0;
                if (FML::ThisTask == 0) {
                    for (int i = 0; i < FML::NTasks; i++) {
                        const auto out = norm(baryonified_gadget_file(i));
                        failed |= std::filesystem::exists(out);
                        for (const auto & input : input_files)
                            failed |= out == norm(input);
                    }
                }
                FML::MaxOverTasks(&failed);
                if (failed)
                    throw std::runtime_error("Baryonification refuses to overwrite existing Gadget files " +
                                             baryonified_gadget_prefix() + ".* (or the input snapshot)");
            }

            void baryonify_snapshot() {
                int occupied_families = 0;
                for (auto n : family_count)
                    occupied_families += n > 0;
                if (occupied_families != 1)
                    throw std::runtime_error("Baryonification needs one Gadget particle type representing the total "
                                             "CDM+baryon matter field (select it with particle_types)");

                const auto original = ANALYSIS::measure_power_spectrum<3>(mpiparticles.get_particles_ptr(),
                                                                          mpiparticles.get_npart(),
                                                                          mpiparticles.get_npart_total(),
                                                                          options.pofk_settings,
                                                                          context);
                const auto result = ANALYSIS::baryonify(mpiparticles,
                                                        options.baryonification_settings,
                                                        context,
                                                        options.baryonification_baryon_fraction);
                const auto corrected = ANALYSIS::measure_power_spectrum<3>(mpiparticles.get_particles_ptr(),
                                                                           mpiparticles.get_npart(),
                                                                           mpiparticles.get_npart_total(),
                                                                           options.pofk_settings,
                                                                           context);
                const std::string z = redshift_label();
                ANALYSIS::write_baryonification_hosts(
                    output_path("baryonification_z" + z + ".txt"), result, options.baryonification_settings, context);
                std::ostringstream pofk_header;
                pofk_header << ANALYSIS::baryonification_provenance(result, options.baryonification_settings, context)
                            << "# pofk_nmesh = " << options.pofk_settings.nmesh
                            << "\n# pofk_density_assignment_method = " << options.pofk_settings.density_assignment_method
                            << "\n# pofk_interlacing = " << options.pofk_settings.interlacing
                            << "\n# pofk_subtract_shotnoise = " << options.pofk_settings.subtract_shotnoise << "\n";
                ANALYSIS::write_baryonified_power_spectrum<3>(
                    output_path("pofk_baryonified_z" + z + ".txt"), original, corrected, pofk_header.str());
                if (options.baryonification_settings.output_particles)
                    write_baryonified_gadget();
                if (FML::ThisTask == 0)
                    std::cout << "Baryonification: " << result.hosts.size() << " hosts; rejected " << result.truncated
                              << " truncated, " << result.nested << " nested, " << result.unresolved
                              << " unresolved, " << result.below_cut << " below the mass cut and " << result.too_large
                              << " whose support reaches half the box\n";
            }

            /// The baryonified particles as Gadget files (one per task), keeping types, IDs, velocities and masses
            /// (written in the Gadget unit 1e10 Msun/h)
            void write_baryonified_gadget() {
                using namespace FML::FILEUTILS::GADGET;
                const std::string filename = baryonified_gadget_file(FML::ThisTask);
                std::array<long long, 6> count{};
                std::array<double, 6> mass_sum{};
                std::array<double, 6> mass_max, mass_min_neg;
                mass_max.fill(-std::numeric_limits<double>::max());
                mass_min_neg.fill(-std::numeric_limits<double>::max());
                std::array<std::vector<size_t>, 6> local_index;
                for (size_t i = 0; i < mpiparticles.get_npart(); i++) {
                    const int family = mpiparticles[i].get_family();
                    local_index[size_t(family)].push_back(i);
                    count[size_t(family)]++;
                    mass_sum[size_t(family)] += mpiparticles[i].get_mass();
                    mass_max[size_t(family)] = std::max(mass_max[size_t(family)], mpiparticles[i].get_mass());
                    mass_min_neg[size_t(family)] = std::max(mass_min_neg[size_t(family)], -mpiparticles[i].get_mass());
                }
                FML::SumArrayOverTasks(count.data(), count.size());
                FML::SumArrayOverTasks(mass_sum.data(), mass_sum.size());
                FML::MaxArrayOverTasks(mass_max.data(), mass_max.size());
                FML::MaxArrayOverTasks(mass_min_neg.data(), mass_min_neg.size());

                std::vector<GadgetSpecies> species;
                auto * part = mpiparticles.get_particles_ptr();
                for (int family = 0; family < 6; family++) {
                    if (count[size_t(family)] == 0)
                        continue;
                    const double mean_mass = mass_sum[size_t(family)] / double(count[size_t(family)]);
                    // The writer's particle mass (Msun/h) for mass_fraction = 1 with the same header box size
                    const double unit_mass_msunh = 3.0 * header.Omega0 * MplMpl_over_H0Msunh *
                                                   std::pow(header.BoxSize / HubbleLengthInMpch, 3) /
                                                   double(count[size_t(family)]);
                    if (mean_mass <= 0.0 or unit_mass_msunh <= 0.0)
                        throw std::runtime_error("Cannot preserve Gadget particle masses in output snapshot");
                    GadgetSpecies sp;
                    sp.type = family;
                    sp.npart = local_index[size_t(family)].size();
                    sp.npart_total = size_t(count[size_t(family)]);
                    sp.mass_fraction = mean_mass * options.snapshot_mass_unit_msunh / unit_mass_msunh;
                    sp.get_pos = [part, &indices = local_index[size_t(family)]](size_t i, double * x) {
                        const auto * p = part[indices[i]].get_pos();
                        std::copy(p, p + 3, x);
                    };
                    sp.get_vel = [part, &indices = local_index[size_t(family)]](size_t i, double * v) {
                        const auto * p = part[indices[i]].get_vel();
                        std::copy(p, p + 3, v);
                    };
                    sp.get_id = [part, &indices = local_index[size_t(family)]](size_t i) {
                        return part[indices[i]].get_id();
                    };
                    // Per-particle masses only if they differ (otherwise the mass table, as in the input)
                    const bool equal_masses = mass_max[size_t(family)] + mass_min_neg[size_t(family)] <=
                                              1e-12 * mean_mass;
                    if (not equal_masses)
                        sp.get_mass = [part, &indices = local_index[size_t(family)], mean_mass](size_t i) {
                            return part[indices[i]].get_mass() / mean_mass;
                        };
                    species.push_back(std::move(sp));
                }

                std::string error;
                try {
                    auto write = [&](auto && writer) {
                        writer.write_gadget_species(filename,
                                                    std::move(species),
                                                    FML::NTasks,
                                                    header.time,
                                                    header.BoxSize,
                                                    header.Omega0,
                                                    header.OmegaLambda,
                                                    header.HubbleParam,
                                                    header.BoxSize,
                                                    1.0 / std::sqrt(header.time));
                    };
                    if (options.snapshot_format == "gadget_hdf5") {
#ifdef USE_HDF5
                        write(GadgetHDF5Writer(3));
#endif
                    } else {
                        write(GadgetWriter(3));
                    }
                } catch (const std::exception & e) {
                    error = "Could not write the baryonified Gadget file " + filename + ": " + e.what();
                }
                ANALYSIS::throw_if_any_task_failed(error, "Writing the baryonified Gadget files");
                if (FML::ThisTask == 0)
                    std::cout << "Baryonified snapshot written to " << baryonified_gadget_prefix() << ".*\n";
            }

            void analyze_dtfe() {
                const auto fields = ANALYSIS::compute_dtfe_fields(
                    mpiparticles.get_particles_ptr(), mpiparticles.get_npart(), options.dtfe_settings, context);
                const std::string z = redshift_label();
                if (options.dtfe_settings.write_fields)
                    ANALYSIS::write_dtfe_fields(output_path("dtfe_fields_z" + z), fields);
                const auto spectra = ANALYSIS::dtfe_spectra(fields, options.dtfe_settings, context);
                const auto filename = output_path("dtfe_spectra_z" + z + ".txt");
                ANALYSIS::write_dtfe_spectra(filename, spectra, context);
                if (FML::ThisTask == 0)
                    std::cout << "DTFE spectra written: " << filename << "\n";
            }
        };
    } // namespace SNAPSHOTANALYZER
} // namespace FML

#endif
