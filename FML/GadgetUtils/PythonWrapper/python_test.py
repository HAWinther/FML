"""Round trip test of the libGadgetUtils python module: write particles as a GADGET file, read the file
back and compare. Binary files always, HDF5 files too if the module is built with USE_HDF5 = true.
The ID and float types follow the FML build (id_bytes, float_bytes).
Run from this folder after make (make test).

Units (see README):
  pos: in units of the box, in [0,1). Written as pos * pos_norm (pos_norm = boxsize), read back / BoxSize.
  vel: GADGET files store u = sqrt(a) dx/dt in km/s. read_gadget returns the peculiar velocity
       v = a dx/dt = sqrt(a) * u in km/s. write_gadget_single stores u = vel * vel_norm, so to write
       peculiar velocities v (in km/s) use vel_norm = 1/sqrt(a): then reading gives back v."""
import numpy as np
import libGadgetUtils

npart = 1000
boxsize = 100.0
aexp = 0.5
id_dtype = np.int64 if libGadgetUtils.id_bytes == 8 else np.int32
float_dtype = np.float32 if libGadgetUtils.float_bytes == 4 else np.float64
print(f"build: {libGadgetUtils.id_bytes} byte IDs, {libGadgetUtils.float_bytes} byte floats, "
      f"HDF5: {libGadgetUtils.has_hdf5}")

rng = np.random.default_rng(42)
pos = rng.uniform(0.0, 1.0, size=(npart, 3))  # in units of the box, as in FML
vel = rng.normal(0.0, 100.0, size=(npart, 3))  # peculiar velocities a dx/dt in km/s

# The formats to test: (name, reader, writer, filename of the single file written for a prefix)
formats = [("binary", libGadgetUtils.GadgetReader(3), libGadgetUtils.GadgetWriter(3), lambda p: p + ".0")]
if libGadgetUtils.has_hdf5:
    formats.append(("hdf5", libGadgetUtils.GadgetHDF5Reader(3), libGadgetUtils.GadgetHDF5Writer(3),
                    lambda p: p + ".hdf5"))

# No header before a snapshot has been read
try:
    libGadgetUtils.GadgetReader(3).get_header()
    raise AssertionError("get_header before reading returned a header")
except RuntimeError as e:
    print(f"get_header before reading refused: {e}")

first_ids = [1, 3_000_000_000] if libGadgetUtils.id_bytes == 8 else [1]
for name, reader, writer, file_of in formats:
    for first_id in first_ids:
        ids = np.arange(first_id, first_id + npart, dtype=np.int64)
        prefix = f"test_output_gadget_{name}_{first_id}"
        # vel_norm = 1/sqrt(a): the file gets u = sqrt(a) dx/dt = vel / sqrt(a), and reading gives back vel
        writer.write_gadget_single(file_of(prefix), pos, vel, ids, npart, 1, aexp, boxsize, 0.3, 0.7, 0.7,
                                   pos_norm=boxsize, vel_norm=1.0 / np.sqrt(aexp))
        out = reader.read_gadget(prefix)

        assert out["ids"].dtype == id_dtype and out["pos"].dtype == float_dtype and out["vel"].dtype == float_dtype
        assert out["pos"].shape == (npart, 3) and out["vel"].shape == (npart, 3)
        order = np.argsort(out["ids"])
        ids_back, pos_back, vel_back = out["ids"][order], out["pos"][order], out["vel"][order]
        assert np.array_equal(ids_back, ids), f"{name}: IDs differ (first ID {first_id})"
        dpos = np.max(np.abs(pos_back - pos))
        dvel = np.max(np.abs(vel_back - vel) / np.maximum(np.abs(vel), 1.0))
        header = out["header"]
        print(f"{name}, first ID {first_id}: read back {len(ids_back)} particles, max |dx| = {dpos:.3g} (box units), "
              f"max rel dv = {dvel:.3g}, BoxSize = {header['BoxSize']}, a = {header['time']}")
        assert dpos < 1e-6 and dvel < 1e-6, f"{name}: positions or velocities differ (GADGET stores floats)"
        assert header["BoxSize"] == boxsize and abs(header["time"] - aexp) < 1e-12
        assert reader.get_header()["BoxSize"] == boxsize

    if libGadgetUtils.id_bytes == 4:
        # An ID that does not fit in the build's ID type must be refused, not wrapped
        try:
            writer.write_gadget_single(file_of(f"test_output_gadget_{name}_toolarge"), pos[:1], vel[:1],
                                       np.array([3_000_000_000]), 1, 1, aexp, boxsize, 0.3, 0.7, 0.7, boxsize, 1.0)
            raise AssertionError(f"{name}: an ID above 2^31 was accepted by a 4 byte ID build")
        except ValueError as e:
            print(f"{name}: ID above 2^31 refused: {e}")

if libGadgetUtils.has_hdf5:
    assert libGadgetUtils.is_hdf5_snapshot("test_output_gadget_hdf5_1")
assert not libGadgetUtils.is_hdf5_snapshot("test_output_gadget_binary_1")

print("PASS")
