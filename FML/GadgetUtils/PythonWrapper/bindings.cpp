// Python bindings (pybind11) for FML's GADGET reader and writer: the module libGadgetUtils.
//
// Formats: binary GADGET files (format 1 and 2) with GadgetReader / GadgetWriter, and, if FML is compiled with
// USE_HDF5, GADGET HDF5 snapshots with GadgetHDF5Reader / GadgetHDF5Writer (same methods and arguments).
// has_hdf5 tells if the module has the HDF5 classes; is_hdf5_snapshot(fileprefix) is always there.
//
// Dark matter only: the particles have no type (family), so only PartType1 is read and everything is written as
// PartType1. The binary reader stops with an error if a file has other particle types; the HDF5 reader skips them.
// Other particle types are a straightforward extension left for later: add a type with get_family/set_family to
// Particle, return a types array from read_gadget, take one in write_gadget_single and pass OmegaFamilyOverOmegaM.
//
// The particles cross the interface as NumPy arrays: ids (N,), pos (N,3) and vel (N,3). Types follow the FML build
// (see GadgetUtils.h and FFTWGlobal.h): IDs gadget_particle_id_type (int32, or int64 with -DGADGET_LONG_INT_IDS),
// positions and velocities FloatType (float64, or float32 with -DSINGLE_PRECISION_FFTW).
//
// Units and conventions:
//   Positions:  in units of the box, in [0,1). Reading divides the file positions by BoxSize; writing multiplies
//               pos by pos_norm (pos_norm = Boxsize for positions in [0,1)).
//   Velocities: GADGET files store u = sqrt(a) dx/dt in km/s (x comoving, t cosmic time). Reading returns the
//               peculiar velocity v = a dx/dt = sqrt(a) * u in km/s. Writing stores u = vel * vel_norm, so for
//               peculiar velocities in km/s use vel_norm = 1/sqrt(aexp): then writing and reading gives back vel.
//               (vel_norm = 1 means vel is already u, as in the file.)
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <FML/FFTWGrid/FFTWGlobal.h>
#include <FML/GadgetUtils/GadgetUtils.h>
#include <FML/GadgetUtils/GadgetUtilsHDF5.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using FML::FILEUTILS::GADGET::GadgetHeader;
using IDType = FML::FILEUTILS::GADGET::gadget_particle_id_type;

namespace {

    // The particle passed to FML's readers and writers (3D, FML's FloatType and GADGET ID type, no family: DM only).
    // For other particle types add e.g. int type with get_family() / set_family(int) (see the comment at the top)
    struct Particle {
        FloatType pos[3];
        FloatType vel[3];
        IDType id;

        constexpr int get_ndim() const { return 3; }
        FloatType * get_pos() { return pos; }
        FloatType * get_vel() { return vel; }
        IDType get_id() const { return id; }
        void set_id(IDType _id) { id = _id; }
    };

    // A reader that knows if it has a header (FML's get_header returns an empty header otherwise)
    template <class Base>
    struct WithHeader : Base {
        bool has_header{false};
        WithHeader(int ndim) : Base(ndim) {}
        GadgetHeader checked_header() {
            if (not has_header)
                throw std::runtime_error("no header yet: read a snapshot first (or call get_num_files(filename))");
            return Base::get_header();
        }
    };

    py::dict header_to_dict(const GadgetHeader & h) {
        py::dict d;
        d["npart"] = std::vector<unsigned int>(h.npart, h.npart + 6);
        d["mass"] = std::vector<double>(h.mass, h.mass + 6);
        d["time"] = h.time;
        d["redshift"] = h.redshift;
        d["npartTotal"] = std::vector<unsigned int>(h.npartTotal, h.npartTotal + 6);
        d["npartTotalHighWord"] = std::vector<unsigned int>(h.npartTotalHighWord, h.npartTotalHighWord + 6);
        d["num_files"] = h.num_files;
        d["BoxSize"] = h.BoxSize;
        d["Omega0"] = h.Omega0;
        d["OmegaLambda"] = h.OmegaLambda;
        d["HubbleParam"] = h.HubbleParam;
        return d;
    }

    void check_ndim(int ndim) {
        if (ndim != 3)
            throw std::invalid_argument("libGadgetUtils supports ndim = 3 only");
    }

    using Array3 = py::array_t<FloatType, py::array::c_style | py::array::forcecast>;
    using ArrayID = py::array_t<IDType, py::array::c_style>;
    // IDs given by the user are taken as int64 and checked to fit in IDType before they are converted
    using ArrayIDIn = py::array_t<long long int, py::array::c_style | py::array::forcecast>;

    const char * read_doc =
        "Read a snapshot (all its files). Binary: filename is the file, or the prefix of filename.0, filename.1, "
        "... HDF5: filename is the prefix of filename.hdf5 or filename.0.hdf5, filename.1.hdf5, ... "
        "Only dark matter (PartType1) is read. Returns a dict with ids (N,) (int32, or int64 if id_bytes = 8), "
        "pos (N,3) in [0,1) (units of the box), vel (N,3) the peculiar velocity a dx/dt in km/s (sqrt(a) times the "
        "velocity in the file) (float64, or float32 if float_bytes = 4), and the header (dict)";

    const char * write_doc =
        "Write one file of a snapshot (dark matter, PartType1). The file stores positions pos * pos_norm, in "
        "[0, Boxsize) (pos_norm = Boxsize for pos in [0,1)), and velocities vel * vel_norm, which must be "
        "sqrt(a) dx/dt in km/s (the GADGET convention): for peculiar velocities a dx/dt in km/s (what read_gadget "
        "returns) use vel_norm = 1/sqrt(aexp). HDF5: name the file prefix.hdf5 (one file) or prefix.<i>.hdf5";

    template <class Reader>
    void bind_reader(py::module_ & m, const char * name) {
        using R = WithHeader<Reader>;
        py::class_<R>(m, name)
            .def(py::init([](int ndim) {
                     check_ndim(ndim);
                     return new R(ndim);
                 }),
                 py::arg("ndim") = 3)
            .def(
                "read_gadget",
                [](R & reader,
                   const std::string & filename,
                   double buffer_factor,
                   bool only_keep_part_in_domain,
                   bool verbose) {
                    std::vector<Particle> part;
                    reader.read_gadget(filename, part, buffer_factor, only_keep_part_in_domain, verbose);
                    reader.has_header = true;
                    const py::ssize_t n = py::ssize_t(part.size());
                    ArrayID ids(n);
                    Array3 pos({n, py::ssize_t(3)});
                    Array3 vel({n, py::ssize_t(3)});
                    auto i_ = ids.template mutable_unchecked<1>();
                    auto p_ = pos.template mutable_unchecked<2>();
                    auto v_ = vel.template mutable_unchecked<2>();
                    for (py::ssize_t i = 0; i < n; i++) {
                        i_(i) = part[i].id;
                        for (int d = 0; d < 3; d++) {
                            p_(i, d) = part[i].pos[d];
                            v_(i, d) = part[i].vel[d];
                        }
                    }
                    py::dict out;
                    out["ids"] = ids;
                    out["pos"] = pos;
                    out["vel"] = vel;
                    out["header"] = header_to_dict(reader.get_header());
                    return out;
                },
                py::arg("filename"),
                py::arg("buffer_factor") = 1.0,
                py::arg("only_keep_part_in_domain") = false,
                py::arg("verbose") = false,
                read_doc)
            .def(
                "get_header",
                [](R & reader) { return header_to_dict(reader.checked_header()); },
                "The header of the last file read (an error if no file has been read)")
            .def(
                "get_num_files",
                [](R & reader, const std::string & filename) {
                    if (filename.empty() and not reader.has_header)
                        throw std::runtime_error("no header yet: give a filename");
                    const int n = reader.get_num_files(filename);
                    reader.has_header = true;
                    return n;
                },
                py::arg("filename") = "",
                "The number of files in the snapshot, from the header of filename (a file) if given, otherwise "
                "from the last header read");
    }

    template <class Writer>
    void bind_writer(py::module_ & m, const char * name) {
        using W = Writer;
        py::class_<W>(m, name)
            .def(py::init([](int ndim) {
                     check_ndim(ndim);
                     return new W(ndim);
                 }),
                 py::arg("ndim") = 3)
            .def(
                "write_gadget_single",
                [](W & writer,
                   const std::string & filename,
                   Array3 pos,
                   Array3 vel,
                   ArrayIDIn ids,
                   size_t NumPartTot,
                   int NumberOfFilesToWrite,
                   double aexp,
                   double Boxsize,
                   double OmegaM,
                   double OmegaLambda,
                   double HubbleParam,
                   double pos_norm,
                   double vel_norm) {
                    if (pos.ndim() != 2 or pos.shape(1) != 3 or vel.ndim() != 2 or vel.shape(1) != 3 or
                        ids.ndim() != 1)
                        throw std::invalid_argument("pos and vel must have shape (N,3) and ids shape (N,)");
                    const py::ssize_t n = pos.shape(0);
                    if (vel.shape(0) != n or ids.shape(0) != n)
                        throw std::invalid_argument("pos, vel and ids must have the same number of particles");
                    auto i_ = ids.template unchecked<1>();
                    auto p_ = pos.template unchecked<2>();
                    auto v_ = vel.template unchecked<2>();
                    std::vector<Particle> part(n);
                    for (py::ssize_t i = 0; i < n; i++) {
                        if (i_(i) > (long long int)std::numeric_limits<IDType>::max() or
                            i_(i) < (long long int)std::numeric_limits<IDType>::min())
                            throw std::invalid_argument("ID " + std::to_string(i_(i)) +
                                                        " does not fit in the GADGET ID "
                                                        "type of this build (compile FML with -DGADGET_LONG_INT_IDS)");
                        part[i].id = IDType(i_(i));
                        for (int d = 0; d < 3; d++) {
                            part[i].pos[d] = p_(i, d);
                            part[i].vel[d] = v_(i, d);
                        }
                    }
                    // Dark matter only: all particles are PartType1
                    writer.write_gadget_single(filename,
                                               part.data(),
                                               size_t(n),
                                               NumPartTot,
                                               NumberOfFilesToWrite,
                                               aexp,
                                               Boxsize,
                                               OmegaM,
                                               OmegaLambda,
                                               HubbleParam,
                                               pos_norm,
                                               vel_norm);
                },
                py::arg("filename"),
                py::arg("pos"),
                py::arg("vel"),
                py::arg("ids"),
                py::arg("NumPartTot"),
                py::arg("NumberOfFilesToWrite"),
                py::arg("aexp"),
                py::arg("Boxsize"),
                py::arg("OmegaM"),
                py::arg("OmegaLambda"),
                py::arg("HubbleParam"),
                py::arg("pos_norm"),
                py::arg("vel_norm"),
                write_doc);
    }

} // namespace

PYBIND11_MODULE(libGadgetUtils, m) {
    m.doc() = "Read and write GADGET snapshots (binary, and HDF5 if has_hdf5) with FML. Dark matter only. "
              "Positions in units of the box, in [0,1). Velocities: read_gadget returns the peculiar velocity a dx/dt "
              "in km/s; write_gadget_single stores vel * vel_norm as sqrt(a) dx/dt in km/s (use vel_norm = "
              "1/sqrt(aexp) for peculiar velocities)";
    m.attr("id_bytes") = int(sizeof(IDType));
    m.attr("float_bytes") = int(sizeof(FloatType));

    bind_reader<FML::FILEUTILS::GADGET::GadgetReader>(m, "GadgetReader");
    bind_writer<FML::FILEUTILS::GADGET::GadgetWriter>(m, "GadgetWriter");

    m.def("is_hdf5_snapshot",
          &FML::FILEUTILS::GADGET::is_hdf5_snapshot,
          py::arg("fileprefix"),
          "Does fileprefix.hdf5 or fileprefix.0.hdf5 exist?");

#ifdef USE_HDF5
    m.attr("has_hdf5") = true;
    bind_reader<FML::FILEUTILS::GADGET::GadgetHDF5Reader>(m, "GadgetHDF5Reader");
    bind_writer<FML::FILEUTILS::GADGET::GadgetHDF5Writer>(m, "GadgetHDF5Writer");
#else
    m.attr("has_hdf5") = false;
#endif
}
