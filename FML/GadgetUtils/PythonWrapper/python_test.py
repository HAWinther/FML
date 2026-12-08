"""Round trip test of the libGadgetUtils python module: write particles as a GADGET file, read the file
back and compare. The ID and float types follow the FML build (id_bytes, float_bytes).
Run from this folder after make (make test)."""
import numpy as np
import libGadgetUtils

npart = 1000
boxsize = 100.0
aexp = 0.5
id_dtype = np.int64 if libGadgetUtils.id_bytes == 8 else np.int32
float_dtype = np.float32 if libGadgetUtils.float_bytes == 4 else np.float64
print(f"build: {libGadgetUtils.id_bytes} byte IDs, {libGadgetUtils.float_bytes} byte floats")

rng = np.random.default_rng(42)
pos = rng.uniform(0.0, 1.0, size=(npart, 3))  # in units of the box, as in FML
vel = rng.normal(0.0, 100.0, size=(npart, 3))

writer = libGadgetUtils.GadgetWriter(3)
reader = libGadgetUtils.GadgetReader(3)

first_ids = [1, 3_000_000_000] if libGadgetUtils.id_bytes == 8 else [1]
for first_id in first_ids:
    ids = np.arange(first_id, first_id + npart, dtype=np.int64)
    filename = f"test_output_gadget_{first_id}"
    writer.write_gadget_single(filename + ".0", pos, vel, ids, npart, 1, aexp, boxsize, 0.3, 0.7, 0.7,
                               boxsize, 1.0)
    out = reader.read_gadget(filename)

    assert out["ids"].dtype == id_dtype and out["pos"].dtype == float_dtype and out["vel"].dtype == float_dtype
    assert out["pos"].shape == (npart, 3) and out["vel"].shape == (npart, 3)
    order = np.argsort(out["ids"])
    ids_back, pos_back, vel_back = out["ids"][order], out["pos"][order], out["vel"][order]
    assert np.array_equal(ids_back, ids), f"IDs differ (first ID {first_id})"
    dpos = np.max(np.abs(pos_back - pos))
    # The file stores vel * vel_norm; reading multiplies by sqrt(a)
    dvel = np.max(np.abs(vel_back - vel * np.sqrt(aexp)) / np.maximum(np.abs(vel), 1.0))
    header = out["header"]
    print(f"first ID {first_id}: read back {len(ids_back)} particles, max |dx| = {dpos:.3g} (box units), "
          f"max rel dv = {dvel:.3g}, BoxSize = {header['BoxSize']}, a = {header['time']}")
    assert dpos < 1e-6 and dvel < 1e-6, "positions or velocities differ (GADGET stores floats)"
    assert header["BoxSize"] == boxsize and abs(header["time"] - aexp) < 1e-12

if libGadgetUtils.id_bytes == 4:
    # An ID that does not fit in the build's ID type must be refused, not wrapped
    try:
        writer.write_gadget_single("test_output_gadget_toolarge.0", pos[:1], vel[:1],
                                   np.array([3_000_000_000]), 1, 1, aexp, boxsize, 0.3, 0.7, 0.7, boxsize, 1.0)
        raise AssertionError("an ID above 2^31 was accepted by a 4 byte ID build")
    except ValueError as e:
        print(f"ID above 2^31 refused: {e}")

print("PASS")
