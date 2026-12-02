#!/usr/bin/env python3
"""Inputs of the field-level fit (fl_fixed_ic) from a SimulationCode run and a galaxy catalogue of it.

  prepare.py SIMDIR GALAXIES.txt Z OUTDIR [KMAX_MODES=0.3]

SIMDIR is the run folder (parameterfile.lua, output/ with hybridbias_linear_field_run.dat and
gravitymodel_run_k0.001.txt; simulation_name = "run", hybridbias = true and
hybridbias_output_linear_field = true so that the linear field is written). GALAXIES.txt: x y z first
(Mpc/h, as positioned by SimulationCode).

OUTDIR/ic_modes.txt   nx ny nz Re Im: the Fourier-series coefficients delta_k = N^-3 sum_x delta_L(x) e^{-ik.x} of
                      the linear field of the ICs (hybridbias_linear_field_run.dat, lattice point i at x = i L / N),
                      scaled to Z with the growth factor D1 of the run, for |k| <= KMAX_MODES (rfft half: nz >= 0).
OUTDIR/pk_fid.txt     k P(k): the input spectrum of the run (pk_lin_z0.txt from its parameter file) times
                      (D1(Z)/D1(0))^2: the fiducial spectrum at Z, so the true amplitude is alpha = 1.
OUTDIR/galaxies.txt   x y z (Mpc/h) in the frame of the lattice: SimulationCode moves all particles by the lattice
                      offset after making the ICs (ic_lattice_offset = fiducial: half a force cell in every direction),
                      so that offset is subtracted here.
OUTDIR/info.txt       box, N_gal, the offset and the files used.
"""
import re
import sys
from pathlib import Path

import numpy as np

simdir, galfile, z, outdir = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
kmax_modes = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
outdir.mkdir(parents=True, exist_ok=True)

par = (simdir / "parameterfile.lua").read_text()
def lua(key):
    m = re.findall(rf"^\s*{key}\s*=\s*(.+?)\s*(?:--.*)?$", par, re.M)
    return m[-1].strip('"')
box = float(lua("simulation_boxsize"))
nforce = int(lua("force_nmesh"))
npart = int(lua("particle_Npart_1D"))
assert lua("ic_lattice_offset") == "fiducial" if "ic_lattice_offset" in par else True
shift = 0.5 * box / nforce if nforce > npart else 0.0
assert float(lua("ic_input_redshift")) == 0.0 and lua("ic_sigma8_normalization") == "false"

g = np.loadtxt(simdir / "output/gravitymodel_run_k0.001.txt")
D = lambda zz: np.interp(1 / (1 + zz), g[:, 0], g[:, 2])

with open(simdir / "output/hybridbias_linear_field_run.dat", "rb") as f:
    assert f.read(8) == b"FMLDLIN1"
    n, ndim = np.fromfile(f, "<i8", 2)
    boxf, zlin = np.fromfile(f, "<f8", 2)
    dlin = np.fromfile(f, "<f8", n**3).reshape(n, n, n)
assert ndim == 3 and abs(boxf - box) < 1e-9 and n == npart
dk = np.fft.rfftn(dlin) / n**3 * (D(z) / D(zlin))
del dlin
k1 = np.fft.fftfreq(n, 1 / n).astype(int)
nmax = int(kmax_modes * box / (2 * np.pi)) + 1
idx = np.r_[0:nmax + 1, n - nmax:n]
sub = dk[np.ix_(idx, idx, np.arange(nmax + 1))]
NX, NY, NZ = np.meshgrid(k1[idx], k1[idx], np.arange(nmax + 1), indexing="ij")
kk = 2 * np.pi / box * np.sqrt(NX**2 + NY**2 + NZ**2)
sel = (kk <= kmax_modes) & (kk > 0)
np.savetxt(outdir / "ic_modes.txt", np.c_[NX[sel], NY[sel], NZ[sel], sub[sel].real, sub[sel].imag],
           fmt="%d %d %d %.12e %.12e",
           header=f"delta_L Fourier-series coefficients at z = {z} (scaled from z = {zlin} with D1), box {box}, "
                  f"lattice {n}^3, |k| <= {kmax_modes}")

pk = np.loadtxt(lua("ic_input_filename"))
np.savetxt(outdir / "pk_fid.txt", np.c_[pk[:, 0], pk[:, 1] * (D(z) / D(0.0)) ** 2],
           header=f"k (h/Mpc)  P_lin(k, z = {z}) (Mpc/h)^3 = input P(k, 0) (D1({z})/D1(0))^2 = x {(D(z)/D(0))**2:.8f}")

gal = np.loadtxt(galfile, usecols=(0, 1, 2))
gal = (gal - shift) % box
np.savetxt(outdir / "galaxies.txt", gal, fmt="%.7f", header=f"x y z (Mpc/h), lattice frame (offset {shift} removed)")

# Check: the cross power of delta_k and P_fid on the modes
kc = kk[sel]
ratio = np.abs(sub[sel]) ** 2 * box**3 / np.interp(kc, pk[:, 0], pk[:, 1] * (D(z) / D(0.0)) ** 2)
info = (f"box {box}\nNgal {len(gal)}\nlattice_offset {shift}\nz {z}\nmodes {sel.sum()} (|k| <= {kmax_modes})\n"
        f"mean |delta_k|^2 V / P_fid (k < 0.1) {ratio[kc < 0.1].mean():.4f} (expect 1 +- {1/np.sqrt((kc < 0.1).sum()):.3f})\n"
        f"sim {simdir}\ngalaxies {galfile}\n")
(outdir / "info.txt").write_text(info)
print(info)
