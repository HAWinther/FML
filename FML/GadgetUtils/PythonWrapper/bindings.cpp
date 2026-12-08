// Python bindings (pybind11) for FML's GADGET reader and writer: the module libGadgetUtils.
// The particles cross the interface as NumPy arrays: ids (N,), pos (N,3) and vel (N,3).
// Conventions are FML's (see GadgetUtils.h and FFTWGlobal.h): IDs of type gadget_particle_id_type (int32,
// or int64 with -DGADGET_LONG_INT_IDS); positions and velocities of type FloatType (float64, or float32
// with -DSINGLE_PRECISION_FFTW); positions in units of the box, in [0,1); velocities as stored in the
// file times sqrt(a) when reading, and multiplied by vel_norm when writing.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <FML/FFTWGrid/FFTWGlobal.h>
#include <FML/GadgetUtils/GadgetUtils.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using FML::FILEUTILS::GADGET::GadgetHeader;
using FML::FILEUTILS::GADGET::GadgetReader;
using FML::FILEUTILS::GADGET::GadgetWriter;
using IDType = FML::FILEUTILS::GADGET::gadget_particle_id_type;

namespace {

    // The particle passed to FML's reader and writer (3D, FML's FloatType and GADGET ID type)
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

} // namespace

PYBIND11_MODULE(libGadgetUtils, m) {
    m.doc() = "Read and write GADGET snapshots with FML (positions in units of the box, in [0,1))";
    m.attr("id_bytes") = int(sizeof(IDType));
    m.attr("float_bytes") = int(sizeof(FloatType));

    py::class_<GadgetReader>(m, "GadgetReader")
        .def(py::init([](int ndim) {
                 check_ndim(ndim);
                 return GadgetReader(ndim);
             }),
             py::arg("ndim") = 3)
        .def(
            "read_gadget",
            [](GadgetReader & reader,
               const std::string & filename,
               double buffer_factor,
               bool only_keep_part_in_domain,
               bool verbose) {
                std::vector<Particle> part;
                reader.read_gadget(filename, part, buffer_factor, only_keep_part_in_domain, verbose);
                const py::ssize_t n = py::ssize_t(part.size());
                ArrayID ids(n);
                Array3 pos({n, py::ssize_t(3)});
                Array3 vel({n, py::ssize_t(3)});
                auto i_ = ids.mutable_unchecked<1>();
                auto p_ = pos.mutable_unchecked<2>();
                auto v_ = vel.mutable_unchecked<2>();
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
            "Read all the files filename.0, filename.1, ... Returns a dict with ids (N,) (int32, or int64 if "
            "id_bytes = 8), pos (N,3) in [0,1) (units of the box) and vel (N,3) (float64, or float32 if "
            "float_bytes = 4), and the header (dict)")
        .def("set_fields_in_file", &GadgetReader::set_fields_in_file, py::arg("fields"))
        .def("get_header", [](GadgetReader & reader) { return header_to_dict(reader.get_header()); })
        .def("get_num_files", &GadgetReader::get_num_files, py::arg("filename") = "");

    py::class_<GadgetWriter>(m, "GadgetWriter")
        .def(py::init([](int ndim) {
                 check_ndim(ndim);
                 return GadgetWriter(ndim);
             }),
             py::arg("ndim") = 3)
        .def(
            "write_gadget_single",
            [](GadgetWriter & writer,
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
               double vel_norm,
               std::vector<double> OmegaFamilyOverOmegaM) {
                if (pos.ndim() != 2 or pos.shape(1) != 3 or vel.ndim() != 2 or vel.shape(1) != 3 or ids.ndim() != 1)
                    throw std::invalid_argument("pos and vel must have shape (N,3) and ids shape (N,)");
                const py::ssize_t n = pos.shape(0);
                if (vel.shape(0) != n or ids.shape(0) != n)
                    throw std::invalid_argument("pos, vel and ids must have the same number of particles");
                auto i_ = ids.unchecked<1>();
                auto p_ = pos.unchecked<2>();
                auto v_ = vel.unchecked<2>();
                std::vector<Particle> part(n);
                for (py::ssize_t i = 0; i < n; i++) {
                    if (i_(i) > (long long int)std::numeric_limits<IDType>::max() or
                        i_(i) < (long long int)std::numeric_limits<IDType>::min())
                        throw std::invalid_argument("ID " + std::to_string(i_(i)) + " does not fit in the GADGET ID "
                                                    "type of this build (compile FML with -DGADGET_LONG_INT_IDS)");
                    part[i].id = IDType(i_(i));
                    for (int d = 0; d < 3; d++) {
                        part[i].pos[d] = p_(i, d);
                        part[i].vel[d] = v_(i, d);
                    }
                }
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
                                           vel_norm,
                                           OmegaFamilyOverOmegaM);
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
            py::arg("OmegaFamilyOverOmegaM") = std::vector<double>{0., 1., 0., 0., 0., 0.},
            "Write one file of a snapshot. pos_norm converts pos to [0, Boxsize) and vel_norm converts vel to "
            "sqrt(a) dx/dt in km/s, as in FML's write_gadget_single");
}
