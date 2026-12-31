#!/usr/bin/env python3
#==========================================================================
# Two routes to positions in the Newtonian gauge (ic_newtonian_gauge, force_newtonian_gauge)
#
# The displacement from the N-body gauge to the Newtonian gauge is constant in time. A run with the
# displaced initial particles and the screened force must therefore differ from the standard run by the
# same displacement of every particle at all times. With only one of the two parameters it must not
# (8000 Mpc/h, 32^3 particles, no radiation, z = 19 -> 0). Only the modes k <= 1.5 kf, which have
# almost all of the displacement: closer to the scale of the mesh the PM force is not exact.
#
# Usage: python3 check_newtonian_gauge.py <path/to/nbody> <outdir>
#   MPIRUN : how to launch (default "mpirun -np 2"; MPIRUN="" for a serial build). Needs numpy
#==========================================================================
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "regression"))
import cases  # noqa: E402

sys.path.insert(0, here)

exe, outdir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
mpirun = os.environ.get("MPIRUN", "mpirun -np 2").split()
BOX, N = 8000.0, 32
common = dict(cases.BASE)
common.update(all_parameters_must_be_in_file=False, simulation_name="g", simulation_boxsize=BOX,
              simulation_use_cola=False, particle_Npart_1D=N, ic_nmesh=N,
              force_nmesh=2 * N, ic_LPT_order=2, ic_initial_redshift=19.0, ic_input_redshift=0.0, ic_random_seed=3,
              cosmology_TCMB_kelvin=0.0, cosmology_Neffective=0.0, ic_type_of_input="powerspectrum",
              ic_sigma8_normalization=True, ic_sigma8=0.8, output_redshifts=[19.0, 3.0, 0.0], output_particles=True,
              pofk=False, fof=False, timestep_method="BullFrog", timestep_nsteps=[0, 5, 15], output_folder="output",
              force_linear_massive_neutrinos=False)


def read(prefix):
    """Positions sorted by id"""
    pos, ids = [], []
    for name in sorted(prefix.parent.glob(prefix.name + ".*")):
        raw, blocks, at = name.read_bytes(), [], 0
        while at < len(raw):
            size = int(np.frombuffer(raw, "<u4", 1, at)[0])
            blocks.append(raw[at + 4:at + 4 + size])
            at += size + 8
        n = int(np.frombuffer(blocks[0], "<u4", 6)[1])
        pos.append(np.frombuffer(blocks[1], "<f4").reshape(n, 3).astype(float))
        ids.append(np.frombuffer(blocks[3], "<i8" if len(blocks[3]) == 8 * n else "<i4"))
    return np.concatenate(pos)[np.argsort(np.concatenate(ids))]


res = {}
for name, ic, force in (("standard", False, False), ("both", True, True), ("ic", True, False), ("force", False, True)):
    d = Path(outdir) / name
    d.mkdir(parents=True, exist_ok=True)
    p = dict(common, ic_newtonian_gauge=ic, force_newtonian_gauge=force)
    (d / "parameterfile.lua").write_text("".join(f"{k} = {cases.lua_value(v)}\n" for k, v in p.items()))
    with open(d / "log.txt", "w") as log:
        if subprocess.run(mpirun + [exe, "parameterfile.lua"], cwd=d, stdout=log, stderr=log,
                          env=dict(os.environ, OMP_NUM_THREADS="1")).returncode != 0:
            sys.exit(f"Run '{name}' failed, see {d}/log.txt")
    res[name] = [read(next((d / "output").glob(f"snapshot*z{z}")) / f"gadget_z{z}") for z in ("3.000", "0.000")]

ok = True


def check(good, text):
    global ok
    ok = ok and bool(good)
    print(("PASS: " if good else "FAIL: ") + text)


def shift(name, i):
    """The large-scale modes of the displacement relative to the standard run, on the Lagrangian lattice"""
    d = res[name][i] - res["standard"][i]
    d = (d - BOX * np.round(d / BOX)).reshape(N, N, N, 3)
    f = np.fft.fftfreq(N) * N
    k2 = f[:, None, None]**2 + f[None, :, None]**2 + f[None, None, :]**2
    return np.fft.ifftn(np.fft.fftn(d, axes=(0, 1, 2)) * (k2 < 2.3)[..., None], axes=(0, 1, 2)).real


rms = lambda x: np.sqrt(np.mean(x**2))  # noqa: E731
print("rms shift at z = 3 and 0 (Mpc/h): " + ", ".join(f"{n} {rms(shift(n, 0)):.4f} {rms(shift(n, 1)):.4f}"
                                                        for n in ("both", "ic", "force")))
change = {n: rms(shift(n, 1) - shift(n, 0)) / rms(shift("both", 0)) for n in ("both", "ic", "force")}
check(rms(shift("both", 0)) > 0.02, "the particles are displaced")
check(change["both"] < 0.02,
      f"both parameters: the displacement is constant in time (change {change['both']:.4f} of it)")
for n in ("ic", "force"):
    check(change[n] > 0.1, f"only {n}_newtonian_gauge: it is not ({change[n]:.2f})")
sys.exit(0 if ok else 1)
