#!/usr/bin/env python3
"""End-to-end test of force_supereasy_massive_neutrinos (the SuperEasy linear response of Chen, Upadhye & Wong 2021,
arXiv:2011.12504): the same simulation (0.4 eV, the same initial conditions from the internal Einstein-Boltzmann
solver's tables) with
  linear     force_linear_massive_neutrinos: delta_nu from the transfer functions (the reference)
  supereasy  force_supereasy_massive_neutrinos: delta_nu from the SuperEasy response, also in the growth factors
  none       neither: the neutrinos cluster like the CDM in the force (the size of the neutrino effect)
P_cb(k, z = 0) of supereasy must agree with linear to < 1% and to < 10% of the neutrino effect (none / linear - 1: up
to ~10% for k < 0.2 h/Mpc), and P_m(k, z = 0) to < 1.5% (the paper finds an overshoot of P_m of up to ~1% near k ~ 0.1 h/Mpc at z = 0;
here 0.4% in P_cb and 1.0% in P_m at k ~ 0.1 h/Mpc).
Also: SuperEasy runs without transfer functions (ic_type_of_input = powerspectrum, which other massive neutrino options
refuse), and only one of the massive neutrino options can be on.
Usage: python3 check_supereasy_neutrinos.py /path/to/nbody /path/to/scratch-output
"""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "regression"))
import cases

exe = str(Path(sys.argv[1]).resolve())
root = Path(sys.argv[2]).resolve()
root.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="2", OMP_WAIT_POLICY="passive")
mpirun = os.environ.get("MPIRUN", "").split()
tables = str(root / "tables_mnu.txt")
zini = 19.0
# OmegaMNu = 0.0095 (h = 0.671): 3 x 0.133 eV, f_nu = 0.03
neutrinos = {"cosmology_OmegaMNu": 0.0095, "cosmology_OmegaCDM": 0.259}


def params(folder, overrides):
    values = dict(cases.BASE)
    values.update(neutrinos)
    values.update(all_parameters_must_be_in_file=False, particle_Npart_1D=64, ic_nmesh=64, force_nmesh=128,
                  pofk_nmesh=64, simulation_boxsize=500.0, simulation_use_cola=False, output_redshifts=[0.0],
                  timestep_nsteps=[30], ic_initial_redshift=zini, ic_input_redshift=zini, ic_type_of_input="tables",
                  ic_input_filename=tables, output_particles=False, output_folder=str(folder / "output"),
                  pofk=False, pofk_every_step=True, force_linear_massive_neutrinos=False)
    values.update(overrides)
    (folder / "params.lua").write_text("\n".join(f"{k} = {cases.lua_value(v)}" for k, v in values.items()))


def run(name, overrides, error=None, args=None):
    folder = root / name
    folder.mkdir(exist_ok=True)
    params(folder, overrides)
    with (folder / "log.txt").open("w") as log:
        result = subprocess.run(mpirun + [exe] + (args or ["params.lua"]), cwd=folder, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
    text = (folder / "log.txt").read_text()
    if error:
        assert result.returncode and error in text, f"{name}: expected {error}; see {folder}/log.txt"
    else:
        assert result.returncode == 0, f"{name}: see {folder}/log.txt"
    print(f"[PASS] {name} runs", flush=True)
    return folder


def pofk(folder, which):
    k, p = np.loadtxt(folder / "output" / f"pofk_Reg_{which}_z0.000.txt", usecols=(0, 1), unpack=True)
    return k, p


# The transfer tables of the internal solver (the same initial conditions for all runs)
(root / "write").mkdir(exist_ok=True)
params(root / "write", {"ic_type_of_input": "internal", "ic_input_filename": ""})
assert subprocess.run([exe, "--write-transfers", "params.lua", tables], cwd=root / "write", env=env,
                      stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode == 0, "--write-transfers failed"

linear = run("linear", {"force_linear_massive_neutrinos": True})
supereasy = run("supereasy", {"force_supereasy_massive_neutrinos": True})
none = run("none", {})

# P_cb and P_m at z = 0 for k up to half the particle Nyquist frequency
ok = True
for which, label in [("cb", "P_cb"), ("total", "P_m")]:
    k, p_lin = pofk(linear, which)
    k_ny = np.pi * 64 / 500.0
    sel = (k > 0) & (k < 0.5 * k_ny)
    p_se = pofk(supereasy, which)[1]
    err = np.abs(p_se[sel] / p_lin[sel] - 1)
    if which == "cb":
        effect = np.abs(pofk(none, "cb")[1][sel] / p_lin[sel] - 1)
        good = err.max() < 0.01 and err.max() < 0.1 * effect.max()
        print(f"[{'PASS' if good else 'FAIL'}] {label}(z = 0): supereasy / linear - 1 = {err.max():.2%} at most "
              f"(the neutrino effect: up to {effect.max():.2%}), k < {0.5 * k_ny:.2f} h/Mpc", flush=True)
    else:
        good = err.max() < 0.015
        print(f"[{'PASS' if good else 'FAIL'}] {label}(z = 0): supereasy / linear - 1 = {err.max():.2%} at most, "
              f"k < {0.5 * k_ny:.2f} h/Mpc", flush=True)
    ok = ok and good

# Without transfer functions: P_cb(z = 0) as input, back-scaled with the SuperEasy growth
run("supereasy_no_transfers", {"force_supereasy_massive_neutrinos": True, "ic_type_of_input": "powerspectrum",
                               "ic_input_filename": cases.INPUT + "/example_power_spectrum_cb_z0.000.txt",
                               "ic_input_redshift": 0.0, "timestep_nsteps": [5]})
run("no_transfers_refused", {"ic_type_of_input": "powerspectrum",
                             "ic_input_filename": cases.INPUT + "/example_power_spectrum_cb_z0.000.txt",
                             "ic_input_redshift": 0.0}, error="force_supereasy_massive_neutrinos = true")

# Only one of the massive neutrino options (without the tables, which force_nbody_gauge would refuse first)
for other in ["force_linear_massive_neutrinos", "particle_neutrinos", "force_nbody_gauge"]:
    run(f"supereasy_and_{other}", {"force_supereasy_massive_neutrinos": True, other: True,
                                   "ic_type_of_input": "powerspectrum",
                                   "ic_input_filename": cases.INPUT + "/example_power_spectrum_cb_z0.000.txt",
                                   "ic_input_redshift": 0.0},
        error=f"force_supereasy_massive_neutrinos and {other} cannot both be true")

sys.exit(0 if ok else 1)
