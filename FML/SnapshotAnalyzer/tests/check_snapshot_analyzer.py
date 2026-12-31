#!/usr/bin/env python3
"""End-to-end checks of the snapshot_analyzer executable on a synthetic Gadget snapshot.

Usage: check_snapshot_analyzer.py path/to/snapshot_analyzer [--mpirun "mpirun --oversubscribe"] [--np "1 2 4"]
                                  [--workdir DIR]

The snapshot (100 Mpc/h, Omega_m = 0.3, two Gadget files) is a uniform background with three dense blobs (halos) and
a spherical hole of radius 15 Mpc/h (a void). Checks:
  - every analysis writes its files (the bispectrum: nbins^3 rows, symmetric, B > 0 on large scales; the cosmic-web
    fractions sum to 1; the Minkowski functionals: the excursion sets of the blobs have Euler characteristic 3), and
    the results do not depend on the number of MPI tasks or on the read mode (files_per_task / all_tasks);
  - the three largest FoF halos are the blobs, with the right number of particles; the mass functions hold all halos;
  - relaxed FoF (fastpm and paper mode): the blobs, the rfof columns, independent of the number of tasks, and (with
    scipy) the same halos as the independent implementation in FriendsOfFriends/tests/make_rfof_reference.py;
  - baryonification: the hosts are blobs, the corrected snapshot has the same particles (IDs, velocities, masses)
    and only moved positions near the hosts;
  - the largest void (voxel, spherical and ZOBOV finders) is the hole; with CGAL, ZOBOV and the DTFE on CGAL's
    tessellation equal the native (default) ones;
  - with an HDF5 build (and h5py): the same snapshot in HDF5 with per-particle masses gives the same results;
  - the shot noise of a lattice, halo power spectra and halo profiles against numpy (halo_statistics_check)
  - the same with SO masses, radii and overlap flags (so_statistics_check)
  - the Newtonian-gauge positions and densities against linear theory (newtonian_gauge_check)
  - galaxies placed in halos (HOD): counts, masses, satellites and spectra (galaxy_mock_check)
  - multipoles with the velocity of the halo or a smoothed velocity field (bulk_velocity_check)
  - the velocity kick of PM halos: tables against numpy, dispersions, mean velocities (velocity_kick_check)
  - halos matched with those of a reference: counts, mass ratios and offset put in by hand (halo_matching_check)
  - the odd and even parts of the motion of two simulations with opposite phases, against numpy (phase_pair_check)
  - comparison with a reference snapshot (compare = true): spectra, 1 - r^2, lattice offsets and matched particles
    equal numpy's, for lattices of different size, offset and ID order;
  - the k-range of the bispectrum: bins, mean k and triangles against a direct count (bispectrum_range_check);
  - errors stop every task with a clear message (no hang): old parameter names, a missing snapshot.
Requires numpy (and h5py for the HDF5 check).
"""
import argparse
import os
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

BOX = 100.0
OMEGA_M = 0.3
RHO_CRIT = 2.77536627e11  # h^2 Msun / Mpc^3
BLOBS = [((20.0, 20.0, 20.0), 6000), ((75.0, 30.0, 80.0), 4000), ((30.0, 80.0, 70.0), 3000)]
BLOB_SIGMA = 0.25
HOLE_CENTER, HOLE_RADIUS = (55.0, 55.0, 40.0), 15.0
SUPPORT = 10.0  # baryonification support / R200c (below half the box for the blobs)
NBACKGROUND = 48**3

failures = []


def check(ok, what):
    print(("[PASS] " if ok else "[FAIL] ") + what, flush=True)
    if not ok:
        failures.append(what)
    return ok


def make_particles():
    rng = np.random.default_rng(1234)
    pos = rng.uniform(0, BOX, size=(NBACKGROUND, 3))
    d = pos - np.array(HOLE_CENTER)
    pos = pos[np.sum(d * d, axis=1) > HOLE_RADIUS**2]
    for center, n in BLOBS:
        pos = np.vstack([pos, (np.array(center) + BLOB_SIGMA * rng.standard_normal((n, 3))) % BOX])
    vel = 100.0 * rng.standard_normal(pos.shape)
    ids = np.arange(1, len(pos) + 1, dtype=np.uint32)
    mass = OMEGA_M * RHO_CRIT * BOX**3 / len(pos) / 1e10
    return pos.astype(np.float32), vel.astype(np.float32), ids, mass


def write_gadget(prefix, pos, vel, ids, mass, nfiles=2, a=1.0, omega_m=OMEGA_M, box=BOX):
    parts = np.array_split(np.arange(len(pos)), nfiles)
    for i, idx in enumerate(parts):
        npart = [0, len(idx), 0, 0, 0, 0]
        nall = [0, len(pos), 0, 0, 0, 0]
        header = struct.pack('<6I6dddii6Iiiddddii6Ii', *npart, 0.0, mass, 0, 0, 0, 0, a, 1.0 / a - 1.0, 0, 0, *nall,
                             0, nfiles, box, omega_m, 1.0 - omega_m, 0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        header += b'\0' * (256 - len(header))
        with open(f'{prefix}.{i}', 'wb') as f:
            for block in (header, pos[idx].tobytes(), vel[idx].tobytes(), ids[idx].tobytes()):
                f.write(struct.pack('<I', len(block)) + block + struct.pack('<I', len(block)))


def write_gadget_hdf5(prefix, pos, vel, ids, mass, nfiles=2):
    import h5py
    parts = np.array_split(np.arange(len(pos)), nfiles)
    for i, idx in enumerate(parts):
        with h5py.File(f'{prefix}.{i}.hdf5', 'w') as f:
            h = f.create_group('Header')
            h.attrs['NumPart_ThisFile'] = np.array([0, len(idx), 0, 0, 0, 0], dtype=np.uint32)
            h.attrs['NumPart_Total'] = np.array([0, len(pos), 0, 0, 0, 0], dtype=np.uint32)
            h.attrs['NumPart_Total_HighWord'] = np.zeros(6, dtype=np.uint32)
            h.attrs['MassTable'] = np.zeros(6)  # per-particle masses (PartType1/Masses)
            h.attrs['Time'], h.attrs['Redshift'], h.attrs['BoxSize'] = 1.0, 0.0, BOX
            h.attrs['NumFilesPerSnapshot'] = np.int32(nfiles)
            h.attrs['Omega0'], h.attrs['OmegaLambda'], h.attrs['HubbleParam'] = OMEGA_M, 1.0 - OMEGA_M, 0.7
            g = f.create_group('PartType1')
            g['Coordinates'], g['Velocities'], g['ParticleIDs'] = pos[idx], vel[idx], ids[idx]
            g['Masses'] = np.full(len(idx), mass)


def hybrid_bias_check(r, tasks):
    """Hybrid bias spectra from a linear field file (option C, lattice by ID) and from an IC snapshot (option A):
    Zel'dovich IC and final snapshots of a Gaussian field on a 32^3 lattice in EdS (D = a)"""
    N, box, a_ic = 32, 128.0, 1.0 / 21.0
    rng = np.random.default_rng(42)
    m = np.fft.fftfreq(N, 1.0 / N)
    mz = np.fft.rfftfreq(N, 1.0 / N)
    kx, ky, kz = np.meshgrid(2 * np.pi * m, 2 * np.pi * m, 2 * np.pi * mz, indexing='ij')  # 1/box
    k2 = kx**2 + ky**2 + kz**2
    k2[0, 0, 0] = 1.0
    dk = np.fft.rfftn(rng.standard_normal((N, N, N))) * (np.sqrt(k2) / (2 * np.pi))**-1.2
    dk[0, 0, 0] = 0.0
    dk[N // 2, :, :] = dk[:, N // 2, :] = dk[:, :, N // 2] = 0.0  # no Nyquist modes
    delta = np.fft.irfftn(dk, (N, N, N))
    delta *= 0.02 / delta.std()  # delta_L at z = 20
    dk = np.fft.rfftn(delta)
    psi = np.stack([np.fft.irfftn(1j * kk / k2 * dk, (N, N, N)) for kk in (kx, ky, kz)], axis=-1)  # -div psi = delta
    q = (np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1) + 0.5) / N
    lattice_ids = np.arange(N**3, dtype=np.uint32) + 7  # lattice index (ix N + iy) N + iz plus an offset
    mass = RHO_CRIT * box**3 / N**3 / 1e10
    workdir = r.workdir
    for name, a in (('hb_ic', a_ic), ('hb_final', 1.0)):
        pos = ((q + a / a_ic * psi) % 1.0).reshape(-1, 3) * box
        order = rng.permutation(N**3)  # the files are not in lattice order
        write_gadget(str(workdir / name), pos[order].astype(np.float32), np.zeros((N**3, 3), np.float32),
                     lattice_ids[order], mass, nfiles=3, a=a, omega_m=1.0, box=box)
    with open(workdir / 'hb_linear_field.dat', 'wb') as f:
        f.write(b'FMLDLIN1' + struct.pack('<qqdd', N, 3, box, 1.0 / a_ic - 1.0))
        f.write(delta.astype('<f8').tobytes())

    base = {'snapshot_input': 'hb_final', 'pofk': False, 'hybridbias': True, 'hybridbias_nmesh': 32,
            'hybridbias_id_offset': 7}
    runs = {'C': {'hybridbias_linear_field_source': 'file', 'hybridbias_linear_field_file': 'hb_linear_field.dat'},
            'A': {'hybridbias_ic_snapshot': 'hb_ic', 'hybridbias_ic_lpt_correction': 'none'},
            'A2lpt': {'hybridbias_ic_snapshot': 'hb_ic'}}
    res = {}
    for key, extra in runs.items():
        for n in tasks:
            name = f'hb_{key}_np{n}'
            code, out = r.run(name, {**base, **extra, 'output_folder': name}, n)
            if not check(code == 0, f'hybrid bias {key} on {n} task(s): runs'):
                print(out[-3000:])
                return
            res[(key, n)] = table(workdir / name / 'hybridbias_z0.000.txt')
    for key in runs:
        check(all(same(res[(key, tasks[0])], res[(key, n)], max(1e-5, ROUNDOFF)) for n in tasks),
              f'hybrid bias {key}: the same spectra on {tasks} tasks')
    c, a0, a2 = res[('C', tasks[0])], res[('A', tasks[0])], res[('A2lpt', tasks[0])]
    # Normalized differences |dP_ab| / sqrt(P_aa P_bb)
    pairs = [(i, j) for i in range(5) for j in range(i, 5)]
    diag = [pairs.index((i, i)) for i in range(5)]
    norm = np.stack([np.sqrt(np.abs(c[:, 2 + diag[i]] * c[:, 2 + diag[j]])) for i, j in pairs], axis=1)
    d0 = np.abs(a0[:, 2:17] - c[:, 2:17]) / norm
    check(d0.max() < 1e-3, f'hybrid bias: the IC snapshot (Zel\'dovich, no correction) gives the file\'s spectra '
                           f'(max {d0.max():.2e} of sqrt(P_aa P_bb))')
    d2 = np.abs(a2[:, 2:17] - c[:, 2:17]) / norm
    check(0 < d2.max() < 0.05, f'hybrid bias: the 2LPT correction of a Zel\'dovich IC is small ({d2.max():.2e})')
    # Plinear: (D / D_L)^2 box^3 |delta_k / N^3|^2 averaged over the modes of each bin (bin = round(|m| - 1) for the
    # wave number m in units of the fundamental mode; the Nyquist-free field has no modes cut below k_Ny)
    mm = np.sqrt(np.add.outer(np.add.outer(m**2, m**2), m**2)).ravel()
    pk = (np.abs(np.fft.fftn(delta) / N**3)**2).ravel() * box**3 / a_ic**2
    idx = np.floor(mm - 1 + 0.5).astype(int)
    expected = np.array([pk[(idx == b) & (mm > 0)].mean() for b in range(N // 2)])
    inner = np.arange(N // 2) < N // 2 - 2
    rel = np.abs(c[inner, 17] / expected[inner] - 1)
    check(len(c) == N // 2 and rel.max() < 1e-6,
          f'hybrid bias: Plinear is (D / D_L)^2 |delta_L(k)|^2 of the file in the same bins ({rel.max():.1e})')
    # The advected delta_L correlates with the matter (1) on large scales: r = P_1d / sqrt(P_11 P_dd) close to 1
    rcc = c[:, 3] / np.sqrt(c[:, 2] * c[:, 7])
    check(np.all(rcc[c[:, 0] < 0.2] > 0.9), f'hybrid bias: r(1, delta_L) > 0.9 for k < 0.2 h/Mpc ({rcc[:3].round(3)})')
    # Errors: a wrong ID offset; an IC snapshot of another box
    code, out = r.run('hb_bad_offset', {**base, **runs['C'], 'hybridbias_id_offset': 8, 'output_folder': 'hb_bad'})
    check(code not in (0, 'timeout') and 'outside' in out, 'hybrid bias: IDs outside the lattice are an error')


def hybrid_bias_bulk_velocity_check(r, tasks):
    """hybridbias_rsd_bulkvelocity (a random linear field on a lattice): with halo_mass_min above all halos
    nothing changes; with the smoothed velocities all the pairs are those of a snapshot whose velocities were replaced by
    those of a direct sum; the pair (1,1) is the bulkvelocity measurement"""
    N, box, R, nmesh = 16, 128.0, 8.0, 64
    rng = np.random.default_rng(11)
    q = np.stack(np.meshgrid(*[np.arange(16)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    k = 2 * np.pi / box
    psi = 1.5 * np.stack([np.sin(k * (q[:, 1] + 0.5) * box / N), np.cos(2 * k * (q[:, 2] + 0.5) * box / N),
                          np.sin(k * (q[:, 0] + q[:, 2] + 1) * box / N)], axis=1)
    x = ((q + 0.5) * box / N + psi + 0.5 * rng.standard_normal(psi.shape)) % box
    v = 300 * psi + 400 * rng.standard_normal(psi.shape)
    d = x[:, None] - x[None]
    d -= box * np.round(d / box)
    w = np.exp(-0.5 * (d**2).sum(2) / (R**2 + (box / nmesh)**2 / 3))
    smooth = (w @ v) / w.sum(1)[:, None]
    ids = np.arange(N**3, dtype=np.uint32)
    order = rng.permutation(N**3)
    x = x.astype(np.float32)
    x[x >= box] = 0
    for name, vel in (('hbv', v), ('hbv_smooth', smooth)):
        write_gadget(str(r.workdir / name), x[order], vel[order].astype(np.float32), ids[order], RHO_CRIT * box**3 / N**3 / 1e10,
                     omega_m=1.0, box=box)
    delta = rng.standard_normal((N, N, N)) * 0.5
    with open(r.workdir / 'hbv_linear_field.dat', 'wb') as f:
        f.write(b'FMLDLIN1' + struct.pack('<qqdd', N, 3, box, 0.0))
        f.write((delta - delta.mean()).astype('<f8').tobytes())
    keys = {'pofk': False, 'hybridbias': True, 'hybridbias_nmesh': 32, 'hybridbias_linear_field_source': 'file',
            'hybridbias_linear_field_file': 'hbv_linear_field.dat', 'hybridbias_growth_ratio': 1.0, 'hybridbias_rsd': True,
            'hybridbias_density_assignment_method': 'PCS'}
    bulk = {'hybridbias_rsd_bulkvelocity': True, 'bulkvelocity': True, 'bulkvelocity_halo_mass_min': [1e30],
            'bulkvelocity_smoothing_mpch': [R], 'bulkvelocity_smoothing_nmesh': nmesh, 'pofk_multipole_nmesh': 32,
            'pofk_multipole_interlacing': True, 'pofk_multipole_density_assignment_method': 'PCS',
            'pofk_multipole_subtract_shotnoise': False, 'fof_buffer_length_mpch': 6.0}
    res = {}
    for n in tasks:
        code, out = r.run(f'hbv{n}', {**keys, **bulk, 'snapshot_input': 'hbv', 'output_folder': f'hbv{n}'}, n)
        if not check(code == 0, f'hybrid bias with bulk velocities on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = {c: table(r.workdir / f'hbv{n}' / f'hybridbias_rsd{c}_z0.000.txt') for c in ('', '_halo0', '_smooth0')}
    first = res[tasks[0]]
    size = np.abs(first['']).max(0)
    check(all(np.abs(t[c] - first[c]).max(0).max() < 1e-4 * size.max() and (np.abs(t[c] - first[c]) <= 1e-3 * size).all()
              for t in res.values() for c in first), f'hybrid bias with bulk velocities: the same on {tasks} tasks')
    check((np.abs(first['_halo0'] - first['']) <= 1e-4 * size).all(),
          'hybrid bias with bulk velocities: no halo above the mass gives the multipoles with the own velocities')
    code, out = r.run('hbv_smooth', {**keys, 'snapshot_input': 'hbv_smooth', 'output_folder': 'hbv_smooth'}, 1)
    want = table(r.workdir / 'hbv_smooth' / 'hybridbias_rsd_z0.000.txt')
    change = np.abs(first[''] - want)[:, 2:].max(0)
    err = (np.abs(first['_smooth0'] - want)[:, 2:].max(0) / change).max()
    check(err < 3e-2, f'hybrid bias with smoothed velocities: all pairs with the velocities replaced by hand (error {err:.1e} of the change)')
    p = table(r.workdir / f'hbv{tasks[0]}' / 'pofk_multipole_smooth0_z0.000.txt')
    n = min(len(p), len(want))
    check(np.abs(p[:n, 1:4] - first['_smooth0'][:n, 2:5]).max() < 1e-3 * p[:, 1].max(),
          'hybrid bias with smoothed velocities: the pair (1,1) is the bulkvelocity measurement')


def bispectrum_range_check(r, tasks):
    """bispectrum_kmin and bispectrum_kmax: bins of equal width between the edges, with the mean k and the number of
    triangles of a direct count, on every number of tasks; edges that are not possible stop with an error"""
    nmesh, nbins, kmin, kmax = 32, 4, 0.1, 0.6  # h/Mpc; kmax < 2/3 of the Nyquist frequency (1.005)
    base = {'snapshot_input': 'snap', 'pofk': False, 'bispectrum': True, 'bispectrum_nmesh': nmesh,
            'bispectrum_nbins': nbins}
    res = {}
    for t in tasks:
        code, out = r.run(f'bk{t}', {**base, 'output_folder': f'bk{t}', 'bispectrum_kmin': kmin, 'bispectrum_kmax': kmax}, t)
        if not check(code == 0, f'bispectrum_kmin, bispectrum_kmax on {t} task(s): runs'):
            print(out[-2000:])
            return
        res[t] = table(r.workdir / f'bk{t}' / 'bispectrum_z0.000.txt')
    b = res[tasks[0]]
    check(all(same(b, res[t], 1e-6, 1e-6 * np.abs(b[:, 6]).max()) for t in tasks),
          f'bispectrum_kmin, bispectrum_kmax: the same on {tasks} tasks')
    n = np.fft.fftfreq(nmesh) * nmesh
    k = 2 * np.pi / BOX * np.sqrt(n[:, None, None]**2 + n[None, :, None]**2 + n[None, None, :]**2)
    edges = np.linspace(kmin, kmax, nbins + 1)
    shells = [(k >= lo) & (k < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    J = [np.fft.fftn(s.astype(float)).real for s in shells]
    # The library's count is the number of triangles / (2 pi)^3
    N = np.array([[[np.mean(x * y * z) for z in J] for y in J] for x in J]) / (2 * np.pi)**3
    check(np.allclose(b[:, 8], N.ravel(), rtol=1e-6, atol=1e-6) and N[0, 0, 0] > 0,
          f'bispectrum_kmin, bispectrum_kmax: the number of triangles / (2 pi)^3 of a direct count ({N[0, 0, 0]:.1f} in the first bin)')
    kmean = np.array([k[s].mean() for s in shells])
    index = b[:, 0].astype(int) - int(b[0, 0])
    check(np.allclose(b[:, 3], kmean[index], rtol=1e-5), 'bispectrum_kmin, bispectrum_kmax: the mean k of the bins')
    for lo, hi in ((0.5, 0.3), (0.0, 5.0), (2.0, 0.0)):
        code, out = r.run('bk_bad', {**base, 'output_folder': 'bk_bad', 'bispectrum_kmin': lo, 'bispectrum_kmax': hi},
                          max(tasks), timeout=120)
        check(code not in (0, 'timeout') and 'bispectrum_kmin < bispectrum_kmax' in out,
              f'bispectrum_kmin = {lo}, bispectrum_kmax = {hi}: stops with an error')


def comparison_check(r, tasks):
    """compare = true: a 32^3 and a 64^3 lattice displaced by the same smooth field, with different lattice offsets, ID
    orders (lattice and 2LPTic tiles) and first IDs, against the same measurement in numpy"""
    box, nmesh = 100.0, 64
    rng = np.random.default_rng(7)
    amplitude, phase = 0.004 * rng.standard_normal((12, 3)), 2 * np.pi * rng.uniform(size=12)
    waves = rng.integers(-3, 4, size=(12, 3))
    waves[0] = (1, 0, 0)

    def lattice(N, noise):
        i = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
        q = i / N
        psi = np.sin(2 * np.pi * (q @ waves.T) + phase) @ amplitude + noise * rng.standard_normal(q.shape)
        return i, q, psi - psi.mean(0)

    def tile_ids(i, N, T):
        M, b, l = N // T, i // T, i % T
        return ((b[:, 0] * M + b[:, 1]) * M + b[:, 2]) * T**3 + (l[:, 0] * T + l[:, 1]) * T + l[:, 2]

    sets = {}
    for name, N, offset, noise in (('cmp_a', 32, (0.25, 0.25, 0.25), 1e-3), ('cmp_b', 64, (0.5, 0.0, 0.4), 0.0)):
        i, q, psi = lattice(N, noise)
        ids = (i[:, 0] * N + i[:, 1]) * N + i[:, 2] if name == 'cmp_a' else tile_ids(i, N, 16) + 1
        vel = (1e4 * psi).astype(np.float32)
        pos = (((q + psi + np.array(offset) / N) % 1.0) * box).astype(np.float32)
        order = rng.permutation(N**3)
        write_gadget(str(r.workdir / name), pos[order], vel[order], ids[order].astype(np.uint32),
                     OMEGA_M * RHO_CRIT * box**3 / N**3 / 1e10, nfiles=3)
        sets[name] = (N, q, psi, offset)

    def density(q, psi):
        """CIC, two interlaced grids, deconvolved"""
        k = np.fft.fftfreq(nmesh) * nmesh
        kx, ky, kz = np.meshgrid(k, k, np.arange(nmesh // 2 + 1), indexing='ij')
        out = 0
        for shift in (0.0, 0.5):
            x = ((q + psi) % 1.0) * nmesh + shift
            i = np.floor(x).astype(int)
            w, grid = x - i, np.zeros((nmesh,) * 3)
            for c in np.ndindex(2, 2, 2):
                np.add.at(grid, tuple(((i + c) % nmesh).T), np.prod(np.where(c, w, 1 - w), axis=1))
            out = out + 0.5 * np.fft.rfftn(grid) * np.exp(2j * np.pi * shift * (kx + ky + kz) / nmesh)
        return out / len(q) / (np.sinc(kx / nmesh) * np.sinc(ky / nmesh) * np.sinc(kz / nmesh))**2, kx, ky, kz

    (da, kx, ky, kz), (db, *_) = density(*sets['cmp_a'][1:3]), density(*sets['cmp_b'][1:3])
    bins = np.floor(np.sqrt(kx**2 + ky**2 + kz**2) - 1 + 0.5).astype(int).ravel()
    weight = np.where((kz == 0) | (kz == nmesh // 2), 1, 2).ravel()
    use = (bins >= 0) & (bins < 20)  # below the k_x = -Nyquist planes

    def binned(x):
        return np.bincount(bins[use], (weight * x.ravel())[use]) / np.bincount(bins[use], weight[use]) * box**3

    paa, pbb, pab = binned(abs(da)**2), binned(abs(db)**2), binned((da * db.conj()).real)
    base = {'snapshot_input': 'cmp_a', 'pofk': False, 'compare': True, 'compare_reference_snapshot': 'cmp_b',
            'compare_nmesh': nmesh, 'compare_particles': True, 'compare_reference_id_tile': 16}
    res, text = {}, {}
    for n in tasks:
        code, out = r.run(f'cmp_np{n}', {**base, 'output_folder': f'cmp_np{n}'}, n)
        if not check(code == 0, f'comparison on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = table(r.workdir / f'cmp_np{n}' / 'compare_z0.000.txt')
        text[n] = (r.workdir / f'cmp_np{n}' / 'compare_z0.000.txt').read_text()
    t = res[tasks[0]]
    # (1 - r^2 is a small difference: absolute tolerance)
    check(all(same(t, res[n], max(1e-6, ROUNDOFF), max(1e-9, ROUNDOFF)) for n in tasks),
          f'comparison: the same on {tasks} tasks')
    err = max(np.abs(t[:20, c] / p - 1).max() for c, p in ((1, paa), (2, pbb), (3, pab)))
    r2 = 1 - pab**2 / (paa * pbb)
    check(err < 1e-3, f'comparison: P, P_ref and P_cross are those of numpy ({err:.1e})')
    check(np.abs(t[:20, 5] - r2).max() < 1e-3 * max(1.0, r2.max()) and np.abs(t[:20, 4] - (paa / pbb - 1)).max() < 1e-3,
          f'comparison: 1 - r^2 and P/P_ref - 1 are those of numpy')

    def values(key):
        line = next(l for l in text[tasks[0]].splitlines() if l.startswith('# ' + key))
        out = []
        for word in line.replace(',', ' ').split():
            try:
                out.append(float(word))
            except ValueError:
                pass
        return np.array(out)

    offsets = values('LatticeOffset')
    check(np.allclose(offsets, sets['cmp_a'][3] + sets['cmp_b'][3], atol=1e-4), f'comparison: the lattice offsets {offsets}')
    a, b = sets['cmp_a'][2], sets['cmp_b'][2].reshape(64, 64, 64, 3)[::2, ::2, ::2].reshape(-1, 3)
    rms = lambda x: np.sqrt((x**2).sum(1).mean())
    for key, unit in (('Displacement', box), ('Velocity', 1e4)):
        expected = np.array([rms(a), rms(b), rms(a - b), np.abs(a - b).max()]) * unit
        got = values(key)
        corr = (a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum())
        check(np.allclose(got[:4], expected, rtol=1e-3) and abs(got[4] - (1 - corr)) < 1e-5,
              f'comparison: {key.lower()} of matched particles (rms {got[0]:.4g}, {got[1]:.4g}, difference {got[2]:.4g})')
    # compare_use_reference_velocities: another 32^3 set in another ID order; the velocities become those of the partners
    # (difference 0), the positions stay; the number of particles must be the same
    i, q, psi = lattice(32, 2e-3)
    order = rng.permutation(32**3)
    write_gadget(str(r.workdir / 'cmp_c'), ((q + psi) % 1.0 * box).astype(np.float32)[order],
                 (-3e4 * psi).astype(np.float32)[order], (tile_ids(i, 32, 16) + 1)[order].astype(np.uint32),
                 OMEGA_M * RHO_CRIT * box**3 / 32**3 / 1e10, nfiles=2)
    swap = {**base, 'compare_reference_snapshot': 'cmp_c', 'compare_use_reference_velocities': True}
    for n in tasks:
        code, out = r.run(f'cmp_swap{n}', {**swap, 'output_folder': f'cmp_swap{n}'}, n)
        if not check(code == 0, f'comparison: reference velocities on {n} task(s): runs'):
            print(out[-3000:])
            continue
        text[tasks[0]] = (r.workdir / f'cmp_swap{n}' / 'compare_z0.000.txt').read_text()
        x, v, unit = values('Displacement'), values('Velocity'), 3e4 * rms(psi)
        check(np.allclose(v[:2], unit, rtol=1e-3) and v[2] < 1e-5 * unit and v[3] < 1e-5 * unit and
              np.allclose(x[:3], np.array([rms(a), rms(psi), rms(a - psi)]) * box, rtol=1e-3),
              f'comparison: reference velocities on {n} task(s): velocities replaced, positions not (rms {v[0]:.4g}, '
              f'difference {v[2]:.2g})')
    code, out = r.run('cmp_swapbad', {**swap, 'compare_reference_snapshot': 'cmp_b', 'output_folder': 'cmp_bad'}, tasks[-1])
    check(code not in (0, 'timeout') and 'different numbers of particles' in out,
          'comparison: reference velocities need the same number of particles')
    code, out = r.run('cmp_bad', {**base, 'compare_reference_id_tile': 0, 'output_folder': 'cmp_bad'}, tasks[-1])
    bad = (r.workdir / 'cmp_bad' / 'compare_z0.000.txt').read_text() if code == 0 else ''
    check(code == 0 and '1-correlation = 0.0' not in bad.split('Velocity')[0], 'comparison: a wrong ID order is visible')
    code, out = r.run('cmp_noref', {**base, 'compare_reference_snapshot': 'nothing', 'output_folder': 'cmp_bad'}, tasks[-1])
    check(code not in (0, 'timeout') and 'nothing' in out, 'comparison: a missing reference stops with an error')


def newtonian_gauge_check(r, tasks):
    """newtonian_gauge: a lattice with small random displacements in a box near the horizon size, against linear theory"""
    box, N, f = 8000.0, 32, 0.5
    rng = np.random.default_rng(5)
    i = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(N) * N] * 2, np.arange(N // 2 + 1), indexing='ij'))
    k2 = (k**2).sum(0)
    phi = np.fft.rfftn(rng.standard_normal((N,) * 3)) * ((k2 > 0) & (k2 < 40)) / np.maximum(k2, 1)
    psi = np.stack([np.fft.irfftn(1j * k[c] * phi, (N,) * 3).ravel() for c in range(3)], axis=1)
    pos = ((i + 0.5) / N + psi * 1e-3 / psi.std()) * box
    write_gadget(str(r.workdir / 'ng'), pos.astype(np.float32), np.zeros((N**3, 3), np.float32),
                 np.arange(N**3, dtype=np.uint32), OMEGA_M * RHO_CRIT * box**3 / N**3 / 1e10, box=box)
    base = {'snapshot_input': 'ng', 'pofk': False, 'newtonian_gauge': True, 'newtonian_gauge_nmesh': 2 * N,
            'newtonian_gauge_growth_rate': f}
    res = {}
    for n in tasks:
        code, out = r.run(f'ng_np{n}', {**base, 'output_folder': f'ng_np{n}'}, n)
        if not check(code == 0, f'newtonian_gauge on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = table(r.workdir / f'ng_np{n}' / 'pofk_newtonian_gauge_z0.000.txt')[:5]
    p = res[tasks[0]]
    check(all(np.allclose(res[n], p, rtol=max(1e-5, ROUNDOFF)) for n in tasks), f'newtonian_gauge: the same on {tasks} tasks')
    # The first bin holds |k| = 1, sqrt 2 (weights from the power of the modes)
    q2 = (2 * np.pi / box * 2997.92458)**2
    k2f, power = k2.ravel(), (np.abs(phi)**2 * k2**2 * np.where((k[2] == 0) | (k[2] == N // 2), 1, 2)).ravel()
    b = np.floor(np.sqrt(k2f) - 1 + 0.5).astype(int)
    for c, A, name in ((3, 4.5 * OMEGA_M + 3 * f, 'counts'), (4, 3 * f, 'density')):
        err = 0.0
        for j in range(5):
            m = (b == j) & (k2f > 0)
            err = max(err, abs(p[j, c] / p[j, 2] / ((power * (1 + A / q2 / np.maximum(k2f, 1))**2)[m].sum() / power[m].sum()) - 1))
        check(err < 5e-3, f'newtonian_gauge: the {name} change as in linear theory ({err:.1e}; the change is {p[0, c] / p[0, 2] - 1:.2f})')
    code, out = r.run('ng_both', {**base, 'baryonification': True, 'output_folder': 'ng_np1'}, 1)
    check(code not in (0, 'timeout') and 'use one' in out, 'newtonian_gauge: with baryonification stops with an error')


def galaxy_mock_check(r, tasks):
    """hod: counts, satellite fraction, masses by abundance matching, positions and velocities of the satellites, and the
    spectra against direct sums over the galaxies"""
    box, nh, z = 100.0, 1500, 0.0
    rng = np.random.default_rng(8)
    mass, ref = 10**rng.uniform(12.5, 14.5, nh), 10**rng.uniform(12.6, 14.8, nh + 100)
    pos, vel = rng.uniform(0, box, (nh, 3)), 300 * rng.standard_normal((nh, 3))
    cat = lambda m, x, v: np.column_stack([np.full(len(m), 100), m, x, v, v])
    np.savetxt(r.workdir / 'gm_halos.txt', cat(mass, pos, vel), fmt='%.14g', header='halos')
    np.savetxt(r.workdir / 'gm_ref.txt', cat(ref, rng.uniform(0, box, (nh + 100, 3)), np.zeros((nh + 100, 3))), fmt='%.14g', header='halos')
    N = 8
    i = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    write_gadget(str(r.workdir / 'gm'), ((i + 0.5) / N * box).astype(np.float32), np.zeros((N**3, 3), np.float32),
                 np.arange(N**3, dtype=np.uint32), OMEGA_M * RHO_CRIT * box**3 / N**3 / 1e10)
    lgmin, sig, lg0, lg1, alpha = 13.2, 0.3, 13.0, 14.0, 0.9
    base = {'snapshot_input': 'gm', 'pofk': False, 'halo_catalogue': 'gm_halos.txt', 'hod': True, 'hod_mass_definition': 'fof',
            'hod_log10_mmin': lgmin, 'hod_sigma_log10_mass': sig, 'hod_log10_m0': lg0, 'hod_log10_m1': lg1, 'hod_alpha': alpha,
            'hod_nmesh': 48, 'hod_output_galaxies': True}
    from math import erf
    rank = np.empty(nh, int)
    rank[np.argsort(-mass)] = np.arange(nh)
    for name, keys, m in (('fix', {}, mass), ('am', {'hod_reference_catalogue': 'gm_ref.txt'}, np.sort(ref)[::-1][rank])):
        res = {}
        for n in tasks:
            code, out = r.run(f'gm_{name}{n}', {**base, **keys, 'output_folder': f'gm_{name}{n}'}, n)
            if not check(code == 0, f'hod ({name}) on {n} task(s): runs'):
                print(out[-3000:])
                return
            res[n] = [table(r.workdir / f'gm_{name}{n}' / f) for f in ('galaxies_z0.000.txt', 'galaxypofk_z0.000.txt')]
        g, p = res[tasks[0]]
        check(all(x[0].shape == g.shape and np.allclose(x[0], g, rtol=1e-6, atol=1e-6) and
                  np.allclose(x[1], p, rtol=1e-5, atol=1e-5 * abs(p[:, 2]).max()) for x in res.values()),
              f'hod ({name}): the same galaxies and spectra on {tasks} tasks')
        # Every galaxy belongs to a halo with the right mass: centrals at its position with its velocity
        j = np.abs(m[None] / g[:, 6][:, None] - 1).argmin(1)
        c = g[:, 7] == 1
        ok = abs(m[j] / g[:, 6] - 1).max() < 1e-5 and abs(g[c, :3] - pos[j[c]]).max() < 1e-3 and abs(g[c, 3:6] - vel[j[c]]).max() < 1e-2
        check(ok and len(np.unique(j[c])) == c.sum(), f'hod ({name}): centrals are the halos, with the masses expected')
        d = g[~c, :3] - pos[j[~c]]
        d = np.linalg.norm(d - box * np.round(d / box), axis=1)
        R = (3 * m[j[~c]] / (4 * np.pi * 200 * OMEGA_M * RHO_CRIT))**(1 / 3)
        s = (g[~c, 3:6] - vel[j[~c]]) / np.sqrt(4.30091e-9 * m[j[~c]] / (2 * R))[:, None]
        cc = 10.14 * (m[j[~c]] / 2e12)**-0.081
        f = lambda x: np.log(1 + x) - x / (1 + x)
        u = np.sort(f(cc * d / R) / f(cc))  # Uniform for an NFW profile
        ns = len(u)
        check((d <= R * (1 + 1e-4)).all() and abs(u - (np.arange(ns) + 0.5) / ns).max() < 1.8 / np.sqrt(ns) and
              abs(s.std() - 1) < 4 / np.sqrt(6 * ns), f'hod ({name}): {ns} satellites follow NFW and Gaussian velocities')
        # Direct sums over the galaxies in the first bins, real space and P0, P2, P4 (z = 0: H = 100 h km/s/Mpc)
        q = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
        q2 = (q**2).sum(1)
        q = q[(q2 > 0) & (q2 <= 20)]
        V, kf = box**3, 2 * np.pi / box
        power = lambda x: abs(np.exp(-1j * kf * (x @ q.T)).mean(0))**2 * V
        lines = [np.where(q @ np.eye(3)[a] == 0, 0.0, q @ np.eye(3)[a])**2 / (q**2).sum(1) for a in range(3)]
        red = [power(g[:, :3] + g[:, 3 + a, None] / 100 * np.eye(3)[a]) for a in range(3)]
        L = [lambda x: 1 + 0 * x, lambda x: 2.5 * (3 * x - 1), lambda x: 9 / 8 * (35 * x**2 - 30 * x + 3)]
        want = [power(g[:, :3])] + [np.mean([l(lines[a]) * red[a] for a in range(3)], axis=0) for l in L]
        b, sn = np.round(np.sqrt((q**2).sum(1))).astype(int), V / len(g)
        err = max(abs(p[k - 1, 2 + a] + (sn if a < 2 else 0) - want[a][b == k].mean()) / want[0][b == k].mean() for k in (1, 2, 3) for a in range(4))
        check(err < 5e-3, f'hod ({name}): the spectra are those of direct sums over the galaxies ({err:.1e})')
        # Many realizations: number density and satellite fraction are the expected ones
        code, out = r.run(f'gm_{name}_many', {**base, **keys, 'hod_nrealizations': 40, 'hod_nmesh': 16, 'hod_output_galaxies': False,
                                              'output_folder': f'gm_{name}_many'}, max(tasks))
        text = (r.workdir / f'gm_{name}_many' / 'galaxypofk_z0.000.txt').read_text().splitlines() if code == 0 else []
        got = [float(x.split('=')[1]) for x in text if x.startswith(('# Number density', '# Satellite fraction'))]
        pc = np.array([0.5 * (1 + erf((np.log10(x) - lgmin) / sig)) for x in m])
        lam = np.clip((m - 10**lg0) / 10**lg1, 0, None)**alpha
        nc, nsat = pc.sum(), (pc * lam).sum()
        noise = np.sqrt((pc * (1 - pc) * (1 + lam)**2 + pc * lam).sum() / 40)
        check(len(got) == 2 and abs(got[0] * V - nc - nsat) < 4 * noise and abs(got[1] - nsat / (nc + nsat)) < 0.01,
              f'hod ({name}): number density and satellite fraction are the expected ones')
    # A given number density: the shift of the masses solves the expected number
    want = 0.7 * nh / box**3 * 0.4
    code, out = r.run('gm_n', {**base, 'hod_number_density': want, 'hod_nmesh': 16, 'output_folder': 'gm_n'}, max(tasks))
    text = (r.workdir / 'gm_n' / 'galaxypofk_z0.000.txt').read_text().splitlines() if code == 0 else []
    got = [float(x.split('=')[-1]) for x in text if x.startswith(('# Shift', '# Expected'))]
    if check(len(got) == 2, 'hod: runs with a given number density'):
        pc = np.array([0.5 * (1 + erf((np.log10(x) - lgmin - got[0]) / sig)) for x in mass])
        n = (pc * (1 + (np.clip(mass - 10**(lg0 + got[0]), 0, None) / 10**(lg1 + got[0]))**alpha)).sum() / box**3
        check(abs(got[0]) > 0.01 and abs(n / want - 1) < 1e-4 and abs(got[1] / want - 1) < 1e-4,
              f'hod: masses shifted by {got[0]:.3f} dex for this number density')
    # Satellites on particles: 40 halos with 300 particles inside the radius and 300 just outside, one of them at a corner
    nh, npart = 40, 300
    grid = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)[:nh]
    x, m, v = (grid * 25.0 + 0.1) % box, 10**rng.uniform(14.0, 15.0, nh), 300 * rng.standard_normal((nh, 3))
    R = (3 * m / (4 * np.pi * 200 * OMEGA_M * RHO_CRIT))**(1 / 3)
    np.savetxt(r.workdir / 'gm_halos2.txt', cat(m, x, v), fmt='%.14g', header='halos')
    u = rng.standard_normal((nh, 2 * npart, 3))
    u /= np.linalg.norm(u, axis=2)[..., None]
    s = np.concatenate([0.99 * rng.uniform(0, 1, (nh, npart)), rng.uniform(1.01, 1.5, (nh, npart))], axis=1)
    px = ((x[:, None] + u * (s * R[:, None])[..., None]) % box).reshape(-1, 3).astype(np.float32)
    pv = (v[:, None] + 500 * rng.standard_normal((nh, 2 * npart, 3))).reshape(-1, 3).astype(np.float32)
    px[px >= box] = 0
    inside = (np.arange(len(px)) % (2 * npart)) < npart
    write_gadget(str(r.workdir / 'gmp'), px, pv, np.arange(len(px), dtype=np.uint32), OMEGA_M * RHO_CRIT * box**3 / len(px) / 1e10)
    part = {**base, 'snapshot_input': 'gmp', 'halo_catalogue': 'gm_halos2.txt', 'hod_satellites': 'particles',
            'hod_log10_m1': 13.2, 'hod_satellite_velocity_bias': 0.5}
    res = {}
    for n in tasks:
        code, out = r.run(f'gm_part{n}', {**part, 'output_folder': f'gm_part{n}'}, n)
        if not check(code == 0, f'hod (particles) on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = table(r.workdir / f'gm_part{n}' / 'galaxies_z0.000.txt')
    g = res[tasks[0]]
    check(all(y.shape == g.shape and np.allclose(y, g, rtol=1e-6, atol=1e-5) for y in res.values()),
          f'hod (particles): the same galaxies on {tasks} tasks')
    sat = g[g[:, 7] == 0]
    d = sat[:, None, :3] - px[None].astype(float)
    d = (np.abs(d - box * np.round(d / box))).max(2)
    j, h = d.argmin(1), abs(m[None] / sat[:, 6][:, None] - 1).argmin(1)
    check(len(sat) > 300 and d.min(1).max() < 1e-4 and inside[j].all() and (j // (2 * npart) == h).all() and
          len(np.unique(j)) == len(j) and abs(sat[:, 3:6] - v[h] - 0.5 * (pv[j] - v[h])).max() < 1e-2,
          f'hod (particles): {len(sat)} satellites are different particles inside their halos, with their velocities')
    f = np.sort((j % (2 * npart) + 0.5) / npart)  # No preference among the particles of a halo, nor for a radius
    q = np.sort(s.reshape(-1)[j] / 0.99)
    e = (np.arange(len(j)) + 0.5) / len(j)
    check(max(abs(f - e).max(), abs(q - e).max()) < 1.8 / np.sqrt(len(j)), 'hod (particles): a fair sample of the particles')
    code, out = r.run('gm_empty', {**part, 'snapshot_input': 'gm', 'halo_catalogue': 'gm_halos.txt', 'output_folder': 'gm_fix1'}, 1)
    check(code not in (0, 'timeout') and 'halos have no particles' in out, 'hod (particles): halos without particles stop with an error')
    code, out = r.run('gm_so', {**base, 'hod_mass_definition': 'so', 'output_folder': 'gm_fix1'}, 1)
    check(code not in (0, 'timeout') and 'no SO masses' in out, 'hod: so without SO masses stops with an error')
    code, out = r.run('gm_none', {**base, 'hod_log10_mmin': 18.0, 'output_folder': 'gm_fix1'}, 1)
    check(code not in (0, 'timeout') and 'no galaxies' in out, 'hod: no galaxies stops with an error')


def bulk_velocity_check(r, tasks):
    """bulkvelocity: the multipoles are those of a snapshot whose velocities were replaced by hand: by the mean of the halo
    (all halos, or above a mass), or by the smoothed velocity field from a direct sum over the pairs of particles"""
    rng = np.random.default_rng(9)
    box = 100.0
    # Compact halos, one across a corner, and loose particles on a lattice (no links: distance 100/14, linking length 1.25)
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    center = (grid * 100 / 3 + 0.02) % box
    number = 30 + 2 * np.arange(27)
    halo = np.repeat(np.arange(27), number)
    loose = (np.stack(np.meshgrid(*[np.arange(14)] * 3, indexing='ij'), axis=-1).reshape(-1, 3) + 0.5) * 100 / 14 + 0.4
    d = loose[:, None] - center[None]
    loose = loose[np.linalg.norm(d - box * np.round(d / box), axis=2).min(1) > 3.0]
    x = np.concatenate([center[halo] + 0.3 * rng.uniform(-1, 1, (len(halo), 3)), loose]) % box
    halo = np.concatenate([halo, np.full(len(x) - len(halo), -1)])
    k = 2 * np.pi / box
    flow = 400 * np.stack([np.sin(k * x[:, 1]), np.cos(k * x[:, 2]), np.sin(k * (x[:, 0] + x[:, 1]))], axis=1)
    v = (flow + 300 * rng.standard_normal(x.shape)).astype(np.float32)
    x = x.astype(np.float32)
    x[x >= box] = 0
    m = OMEGA_M * RHO_CRIT * box**3 / len(x)
    write = lambda name, vel: write_gadget(str(r.workdir / name), x, vel.astype(np.float32), np.arange(len(x), dtype=np.uint32), m / 1e10)
    write('bv', v)
    mean = np.array([v[halo == h].astype(float).mean(0) for h in range(27)])
    replaced = lambda nmin: np.where((halo >= 0)[:, None] & (number[halo] >= nmin)[:, None], mean[halo], v)
    write('bv_halo0', replaced(0))
    write('bv_halo1', replaced(51))
    R, nmesh = 6.0, 64
    d = x[:, None].astype(float) - x[None]
    d -= box * np.round(d / box)
    # (deposit and interpolation with CIC add a variance of cell^2 / 6 each)
    w = np.exp(-0.5 * (d**2).sum(2) / (R**2 + (box / nmesh)**2 / 3))
    smooth = (w @ v) / w.sum(1)[:, None]
    write('bv_smooth0', smooth)
    pk = {'pofk': False, 'pofk_multipole_nmesh': 64, 'pofk_multipole_interlacing': True, 'pofk_multipole_density_assignment_method': 'PCS'}
    keys = {**pk, 'snapshot_input': 'bv', 'bulkvelocity': True, 'bulkvelocity_halo_mass_min': [0.0, 50.5 * m],
            'bulkvelocity_smoothing_mpch': [R], 'bulkvelocity_smoothing_nmesh': nmesh, 'fof_linking_length': 0.2,
            'fof_nmin_per_halo': 20, 'fof_buffer_length_mpch': 4.0}
    names = ('halo0', 'halo1', 'smooth0')
    res = {}
    for n in tasks:
        code, out = r.run(f'bv{n}', {**keys, 'pofk_multipole': n == tasks[0], 'output_folder': f'bv{n}'}, n)
        if not check(code == 0, f'bulkvelocity on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = {c: table(r.workdir / f'bv{n}' / f'pofk_multipole_{c}_z0.000.txt') for c in names}
    first = res[tasks[0]]
    check(all(np.allclose(t[c], first[c], rtol=1e-4, atol=1e-4 * first[c][:, 1].max()) for t in res.values() for c in names),
          f'bulkvelocity: the same on {tasks} tasks')
    own = table(r.workdir / f'bv{tasks[0]}' / 'pofk_multipole_z0.000.txt')
    for c, tolerance in zip(names, (1e-4, 1e-4, 1e-2)):
        code, out = r.run(f'bv_{c}', {**pk, 'snapshot_input': f'bv_{c}', 'pofk_multipole': True, 'output_folder': f'bv_{c}'}, 1)
        want = table(r.workdir / f'bv_{c}' / 'pofk_multipole_z0.000.txt')
        size = abs(own[:, 1:] - want[:, 1:]).max()
        err = abs(first[c][:, 1:] - want[:, 1:]).max() / size
        check(err < tolerance, f'bulkvelocity {c}: the multipoles with the velocities replaced by hand '
                               f'(error {err:.1e} of the change)')
    # Relaxed FoF with one linking length and no velocity cut is FoF
    code, out = r.run('bv_relaxed', {**keys, 'fof_relaxed': True, 'fof_relaxed_l1': 0.2, 'fof_relaxed_a1': 0.0, 'fof_relaxed_l6': 0.2,
                                     'fof_relaxed_a2': 0.0, 'fof_relaxed_linking_length_min': 0.1, 'fof_relaxed_nmin': 20,
                                     'fof_relaxed_velocity_rejection': False, 'bulkvelocity_smoothing_mpch': [], 'output_folder': 'bv_relaxed'},
                      max(tasks))
    check(code == 0 and all(np.allclose(table(r.workdir / 'bv_relaxed' / f'pofk_multipole_{c}_z0.000.txt'), first[c], rtol=1e-4,
                                        atol=1e-4 * first[c][:, 1].max()) for c in names[:2]),
          'bulkvelocity: relaxed FoF with one linking length gives the same as FoF')
    text = (r.workdir / f'bv{tasks[0]}' / 'pofk_multipole_halo1_z0.000.txt').read_text().splitlines()
    got = [float(l.split('=')[1].split()[0]) for l in text if l.startswith('# Fraction')]
    want = number[number >= 51].sum() / len(x)
    check(len(got) == 1 and abs(got[0] - want) < 1e-6, 'bulkvelocity: the fraction of particles in the halos above the mass')


def velocity_kick_check(r, tasks):
    """velocity_kick: the table of a 'converged' snapshot against numpy, and a 'PM' snapshot with colder halos and field
    that gets its dispersions back, with the mean velocities of the halos unchanged"""
    rng = np.random.default_rng(21)
    box, nmin = 100.0, 1000
    # Halos of 1000-1520 particles in a Gaussian of 0.3 Mpc/h (one across a corner), loose particles on a lattice
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    center = (grid * 100 / 3 + 0.02) % box
    number = 1000 + 20 * np.arange(27)
    halo = np.repeat(np.arange(27), number)
    r3 = 0.3 * rng.standard_normal((len(halo), 3))
    r3 *= np.minimum(1.0, 0.7 / np.linalg.norm(r3, axis=1))[:, None]
    loose = (np.stack(np.meshgrid(*[np.arange(20)] * 3, indexing='ij'), axis=-1).reshape(-1, 3) + 0.5) * 100 / 20 + 0.3
    d = loose[:, None] - center[None]
    loose = loose[np.linalg.norm(d - box * np.round(d / box), axis=2).min(1) > 4.0]
    x = np.concatenate([center[halo] + r3, loose]) % box
    n = len(x)
    halo = np.concatenate([halo, np.full(n - len(halo), -1)])
    m = OMEGA_M * RHO_CRIT * box**3 / n
    inside = halo >= 0
    expected = 1082.9 * (number * m / 1e15)**0.3361
    bulk = 400 * rng.standard_normal((27, 3))
    random = rng.standard_normal(x.shape)
    v = np.empty_like(x)
    rhat = r3 / np.linalg.norm(r3, axis=1)[:, None]
    # Radial and tangential dispersion 0.9 and 0.6 of the expected one, and half of it in the PM snapshot
    u = random[inside]
    ur = (u * rhat).sum(1)[:, None] * rhat
    u = (0.9 * ur + 0.6 * (u - ur)) * expected[halo[inside]][:, None]
    for h in range(27):
        u[halo[inside] == h] -= u[halo[inside] == h].mean(0)
    v_loose = 100 * random[~inside]
    x = x.astype(np.float32)
    x[x >= box] = 0
    order = rng.permutation(n)
    def write(name, factor):
        v[inside] = bulk[halo[inside]] + factor * u
        v[~inside] = factor * v_loose
        write_gadget(str(r.workdir / name), x[order], v[order].astype(np.float32), order.astype(np.uint32), m / 1e10)
    write('vk_ref', 1.0)
    write('vk_pm', 0.5)
    base = {'pofk': False, 'fof': True, 'fof_linking_length': 0.2, 'fof_nmin_per_halo': 100, 'fof_buffer_length_mpch': 4.0,
            'velocity_kick': True, 'velocity_kick_nparticle_edges': [100, 500], 'velocity_kick_sigma8': 0.8,
            'velocity_kick_field_nmesh': 8}
    def read(path):
        rows = [l.split() for l in path.read_text().splitlines()]
        return (np.array([l[1:] for l in rows if l[0] == 'H'], float), np.array([l[1:] for l in rows if l[0] == 'F'], float))
    halos = lambda name: (lambda h: h[np.argsort(h[:, 0])])(table(r.workdir / name / 'halos_z0.000.txt'))
    tables, after, cat = {}, {}, {}
    for t in tasks:
        code, out = r.run(f'vk_ref{t}', {**base, 'snapshot_input': 'vk_ref', 'velocity_kick_mode': 'measure',
                                         'output_folder': f'vk_ref{t}'}, t)
        if not check(code == 0, f'velocity_kick (measure) on {t} task(s): runs'):
            print(out[-3000:])
            return
        tables[t] = read(r.workdir / f'vk_ref{t}' / 'velocity_kick_table_z0.000.txt')
        code, out = r.run(f'vk_pm{t}', {**base, 'snapshot_input': 'vk_pm', 'output_folder': f'vk_pm{t}',
                                        'velocity_kick_table': f'vk_ref{t}/velocity_kick_table_z0.000.txt'}, t)
        if not check(code == 0, f'velocity_kick (apply) on {t} task(s): runs'):
            print(out[-3000:])
            return
        after[t] = read(r.workdir / f'vk_pm{t}' / 'velocity_kick_after_z0.000.txt')
        cat[t] = halos(f'vk_pm{t}')
    one = tasks[0]
    check(all(np.allclose(a, b, rtol=1e-4, atol=1e-5) for res in (tables, after) for t in tasks for a, b in zip(res[t], res[one])),
          f'velocity_kick: the same tables on {tasks} tasks')
    check(all(np.allclose(cat[t], cat[one], rtol=1e-3, atol=0.05) for t in tasks),
          f'velocity_kick: the same velocities on {tasks} tasks')
    H, F = tables[one]
    H = H[H[:, 0] == 500]
    # All members, in units of the expected dispersion: sum of v^2
    want = ((u / expected[halo[inside]][:, None])**2).sum()
    got = (H[:, 5] * (H[:, 7] + 2 * H[:, 8])).sum()
    check(np.all(H[:, 2] == 27) and H[:, 5].sum() == inside.sum() and abs(got / want - 1) < 1e-4,
          f'velocity_kick: the table has the energy of the halos ({got / want - 1:.1e})')
    mid = H[(H[:, 5] > 2000)]
    check(np.all(abs(np.sqrt(mid[:, 7]) - 0.9) < 0.03) and np.all(abs(np.sqrt(mid[:, 8]) - 0.6) < 0.03),
          'velocity_kick: the radial and tangential dispersions put in')
    # Independent velocities: every bin. Correlated ones have few independent patches in a bin: only the total
    code, out = r.run('vk_indep', {**base, 'snapshot_input': 'vk_pm', 'output_folder': 'vk_indep', 'velocity_kick_correlation_length': 0.0,
                                   'velocity_kick_table': f'vk_ref{one}/velocity_kick_table_z0.000.txt'}, max(tasks))
    big = H[:, 5] > 2000
    A = read(r.workdir / 'vk_indep' / 'velocity_kick_after_z0.000.txt')[0] if code == 0 else H * np.nan
    A = A[A[:, 0] == 500]
    got = np.sqrt(A[big][:, 7:9] / H[big][:, 7:9])
    check(np.all(abs(got - 1) < 0.03), f'velocity_kick: independent velocities give the dispersions of the table (ratios '
                                       f'{got.min():.3f}-{got.max():.3f}, 0.5 before)')
    A = after[one][0]
    A = A[A[:, 0] == 500]
    energy = lambda h: (h[:, 5] * (h[:, 7] + 2 * h[:, 8])).sum()
    got = np.sqrt(energy(A) / energy(H))
    check(abs(got - 1) < 0.03, f'velocity_kick: correlated velocities give the total dispersion ({got:.3f} of the table)')
    fb = F[:, 2] > 500
    got = np.sqrt(after[one][1][fb][:, 3] / F[fb][:, 3])
    check(fb.any() and np.all(abs(got - 1) < 0.05), 'velocity_kick: the particles outside halos get the dispersion of the table')
    ref = halos(f'vk_ref{one}')
    check(len(ref) == 27 and np.allclose(cat[one][:, 5:8], ref[:, 5:8], atol=0.05), 'velocity_kick: the mean velocities of the halos are unchanged')
    # Its own table: nothing is missing
    code, out = r.run('vk_self', {**base, 'snapshot_input': 'vk_ref', 'output_folder': 'vk_self',
                                  'velocity_kick_table': f'vk_ref{one}/velocity_kick_table_z0.000.txt'}, max(tasks))
    check(code == 0 and np.allclose(halos('vk_self'), ref, rtol=1e-3, atol=0.3), 'velocity_kick: nothing changes with the own table')
    code, out = r.run('vk_s8', {**base, 'snapshot_input': 'vk_pm', 'output_folder': 'vk_s8', 'velocity_kick_sigma8': 0.4,
                                'velocity_kick_table': f'vk_ref{one}/velocity_kick_table_z0.000.txt'}, 1)
    check(code == 0 and 'halos 1, field 0.25' in out, 'velocity_kick: the field part scales with sigma8^2')
    code, out = r.run('vk_fof', {**base, 'snapshot_input': 'vk_pm', 'output_folder': 'vk_fof', 'fof_linking_length': 0.19,
                                 'velocity_kick_table': f'vk_ref{one}/velocity_kick_table_z0.000.txt'}, max(tasks), timeout=120)
    check(code not in (0, 'timeout') and 'defined differently' in out, 'velocity_kick: a table with other halos stops with an error')
    # Thinning of a lattice: that of the snapshot with only these particles
    N = 24
    i = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    xl = ((i + 0.5 + 0.8 * rng.uniform(-1, 1, i.shape)) / N * box).astype(np.float32) % np.float32(box)
    vl = (300 * rng.standard_normal(xl.shape)).astype(np.float32)
    keep = np.flatnonzero((i % 3 == 0).all(1))
    ml = OMEGA_M * RHO_CRIT * box**3 / N**3 / 1e10
    write_gadget(str(r.workdir / 'vk_all'), xl, vl, np.arange(1, N**3 + 1, dtype=np.uint32), ml)
    write_gadget(str(r.workdir / 'vk_thin'), xl[keep], vl[keep], np.arange(len(keep), dtype=np.uint32), 27 * ml)
    res = []
    for name, thin in (('vk_all', 3), ('vk_thin', 1)):
        code, out = r.run(name + '_t', {**base, 'fof': False, 'fof_linking_length': 0.4, 'fof_nmin_per_halo': 2, 'snapshot_input': name, 'velocity_kick_thin': thin,
                                        'velocity_kick_mode': 'measure', 'output_folder': name + '_t'}, max(tasks))
        res.append(read(r.workdir / (name + '_t') / 'velocity_kick_table_z0.000.txt') if code == 0 else None)
    check(None not in res and all(np.allclose(a, b, rtol=1e-4, atol=1e-5) for a, b in zip(*res)), 'velocity_kick_thin: the table of the thinned snapshot')


def halo_matching_check(r, tasks):
    """halomatch: a catalogue made from the reference with known mass ratios, scatter in position, offset and extra halos"""
    box, nh = 100.0, 400
    rng = np.random.default_rng(3)
    # The reference halos at least 3 Mpc/h apart, so that the pairs are known
    pos = np.stack(np.meshgrid(*[np.arange(12)] * 3, indexing='ij'), axis=-1).reshape(-1, 3) * box / 12
    pos = (pos + rng.uniform(0, 4, size=pos.shape))[rng.permutation(12**3)]
    extra, pos = pos[nh:nh + 50], pos[:nh]
    mass = 10**rng.uniform(12.0, 14.0, nh)
    vel = 200 * rng.standard_normal((nh, 3))
    edges, factor = [12.0, 13.0, 14.0], np.array([0.8, 1.1])
    b = np.digitize(np.log10(mass), edges) - 1
    offset = np.array([0.6, -0.5, 0.3])
    pos2 = (pos + offset + 0.02 * rng.standard_normal(pos.shape)) % box
    mass2, vel2 = mass * factor[b], 1.05 * vel
    lost = 10  # The last halos of the reference have no partner, and 50 halos have none in the reference
    cat = lambda m, x, v: np.column_stack([np.full(len(m), 100), m, x, v, v])
    np.savetxt(r.workdir / 'hm_ref.txt', cat(mass, pos, vel), fmt='%.12g', header='halos')
    np.savetxt(r.workdir / 'hm_sim.txt', cat(np.r_[mass2[:-lost], np.full(50, 5e12)], np.r_[pos2[:-lost], extra],
                                             np.r_[vel2[:-lost], np.zeros((50, 3))]), fmt='%.12g', header='halos')
    N = 8
    i = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    write_gadget(str(r.workdir / 'hm'), ((i + 0.5) / N * box).astype(np.float32), np.zeros((N**3, 3), np.float32),
                 np.arange(N**3, dtype=np.uint32), OMEGA_M * RHO_CRIT * box**3 / N**3 / 1e10)
    base = {'snapshot_input': 'hm', 'pofk': False, 'halo_catalogue': 'hm_sim.txt', 'halomatch': True,
            'halomatch_reference_catalogue': 'hm_ref.txt', 'halomatch_log10mass_edges': edges}
    res = {}
    for n in tasks:
        code, out = r.run(f'hm_np{n}', {**base, 'output_folder': f'hm_np{n}'}, n)
        if not check(code == 0, f'halomatch on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = (r.workdir / f'hm_np{n}' / 'halomatch_z0.000.txt').read_text()
    check(all(x == res[tasks[0]] for x in res.values()), f'halomatch: the same on {tasks} tasks')
    p = table(r.workdir / f'hm_np{tasks[0]}' / 'halomatch_z0.000.txt')
    m2 = np.r_[mass2[:-lost], np.full(50, 5e12)]
    ok = True
    for j in range(2):
        lo, hi = 10**edges[j], 10**edges[j + 1]
        want = [((m2 >= lo) & (m2 < hi)).sum(), (b == j).sum(), (m2 >= lo).sum(), (mass >= lo).sum(),
                (b[:-lost] == j).sum()]
        ok &= list(p[j, 2:7]) == want and abs(p[j, 7] - factor[j]) < 1e-6 and p[j, 8] < 1e-6
        ok &= abs(p[j, 11] - 1.05) < 1e-6 and 0.025 < p[j, 9] < 0.05
        ok &= abs(p[j, 12] - 1.05) < 1e-6 and p[j, 13] < 1e-6  # (the dispersions of cat are the velocities)
    check(ok, 'halomatch: counts, pairs, ratios of mass and dispersion, distances and velocity bias are those put in')
    line = [x for x in res[tasks[0]].splitlines() if x.startswith('# Offset')][0]
    got = np.array(line.split('=')[1].split(), float)
    check(abs(got - offset).max() < 0.01, f'halomatch: the offset {got} is the one put in')
    q = table(r.workdir / f'hm_np{tasks[0]}' / 'halomatch_abundance_z0.000.txt')
    a, c = np.sort(m2)[::-1], np.sort(mass)[::-1]
    n = q[:, 0].astype(int) - 1
    check(np.allclose(q[:, 2], a[n], rtol=1e-6) and np.allclose(q[:, 3], c[n], rtol=1e-6),
          'halomatch: abundance matching pairs the masses of equal rank')
    code, out = r.run('hm_so', {**base, 'halomatch_mass_definition': 'so', 'output_folder': 'hm_np1'}, 1)
    check(code not in (0, 'timeout') and 'no SO masses' in out, 'halomatch: so without SO masses stops with an error')

    # halo_so_definition and halo_mass_ratio_table: M_100m = 1.25 M_200m x 10% scatter, ranked by it, times a ratio with
    # ln = -0.1 at 1e12 and -0.4 at 1e14 (linear in log10 M, constant outside)
    m100 = 1.25 * mass * np.exp(0.1 * rng.standard_normal(nh))
    so = lambda m1, m2: np.column_stack([cat(mass, pos, vel), pos, vel, vel, np.zeros((nh, 2)),
                                         *[c for m in (m1, m2) for c in (m, np.full(nh, 0.5), np.full(nh, 100))]])
    names = 'np SO: truncated  overlap' + ''.join(f'  M_{d} (Msun/h)  R_{d} (Mpc/h)  N_{d}' for d in ('200m', '100m'))
    np.savetxt(r.workdir / 'hm_so2.txt', so(mass, m100), fmt='%.12g', header='100m cleaned: of their M_200m\n' + names)
    # The FoF mass against another one in the reference (halomatch_reference_mass_definition)
    np.savetxt(r.workdir / 'hm_so3.txt', so(1.3 * mass, m100), fmt='%.12g', header=names)
    code, out = r.run('hm_mix', {**base, 'halo_catalogue': 'hm_so2.txt', 'halomatch_reference_catalogue': 'hm_so3.txt',
                                 'halomatch_reference_mass_definition': 'so', 'output_folder': 'hm_mix'}, 1)
    ok = code == 0
    if ok:
        p = table(r.workdir / 'hm_mix' / 'halomatch_z0.000.txt')
        lo = np.array(edges[:-1])[:, None]
        ok = np.allclose(p[:, 7], 1 / 1.3, rtol=1e-6) and (p[:, 5] == (np.log10(1.3 * mass) >= lo).sum(1)).all()
    check(ok, 'halomatch: FoF masses against the SO masses of the reference')

    np.savetxt(r.workdir / 'hm_ratio.txt', [[12.0, -0.1, 50], [14.0, -0.4, 50]], header='ratio')
    base = {**base, 'halo_catalogue': 'hm_so2.txt', 'halomatch_reference_catalogue': 'hm_so2.txt',
            'halomatch_mass_definition': 'so', 'halomatch_remove_offset': False, 'halopofk': True, 'halopofk_nmesh': 16,
            'halopofk_mass_definition': 'so', 'halopofk_number_density': [1e-4]}
    est = m100 * np.exp(np.interp(np.log10(m100), [12, 14], [-0.1, -0.4]))
    for name, keys, want in (('first', {}, mass), ('100m', {'halo_so_definition': '100m'}, m100),
                             ('ratio', {'halo_so_definition': '100m', 'halo_mass_ratio_table': 'hm_ratio.txt'}, est)):
        ok = True
        for n in tasks:
            code, out = r.run(f'hm_{name}', {**base, **keys, 'output_folder': f'hm_{name}'}, n)
            ok = ok and code == 0
            if ok:
                q = table(r.workdir / f'hm_{name}' / 'halomatch_abundance_z0.000.txt')
                p = table(r.workdir / f'hm_{name}' / 'halomatch_z0.000.txt')
                n = q[:, 0].astype(int) - 1
                ok = np.allclose(q[:, 2], np.sort(want)[::-1][n], rtol=1e-6) and np.allclose(q[:, 3], c[n], rtol=1e-6)
                ok = ok and list(p[:, 4]) == [(want >= 10**x).sum() for x in edges[:2]]
                # The sample of halopofk: its mass limit is the 100th mass
                text = [x for x in (r.workdir / f'hm_{name}' / 'halopofk_z0.000.txt').read_text().splitlines() if 'Sample 0' in x][0]
                ok = ok and abs(float(text.split('>=')[1].split()[0]) / np.sort(want)[-100] - 1) < 1e-5
        check(ok, f'halo_so_definition and halo_mass_ratio_table: the masses of halomatch and halopofk ({name}) on {tasks} tasks')
    code, out = r.run('hm_nodef', {**base, 'halo_so_definition': '500c', 'output_folder': 'hm_np1'}, 1)
    check(code not in (0, 'timeout') and 'no SO definition [500c]' in out, 'halo_so_definition: one that is not there stops with an error')
    code, out = r.run('hm_notab', {**base, 'halo_mass_ratio_table': 'none.txt', 'output_folder': 'hm_np1'}, 1)
    check(code not in (0, 'timeout') and 'table of mass ratios' in out, 'halo_mass_ratio_table: a missing file stops with an error')


def phase_pair_check(r, tasks):
    """phasepair: lattices moved by +-first + second order fields, against numpy"""
    box, N = 100.0, 16
    rng = np.random.default_rng(9)
    i = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    field = lambda amp: amp * rng.standard_normal((N**3, 3))
    first, second = field(1.0), field(0.05)
    dfirst, dsecond = field(0.01), field(0.002)
    vfirst, vsecond = field(100.0), field(5.0)
    dvfirst, dvsecond = field(1.0), field(0.2)
    ids = np.arange(N**3, dtype=np.uint32)
    for name, sign, d in (('pp_p', 1, 1), ('pp_m', -1, 1), ('pp_rp', 1, 0), ('pp_rm', -1, 0)):
        x = (i + 0.5) / N * box + sign * (first + d * dfirst) + second + d * dsecond
        v = sign * (vfirst + d * dvfirst) + vsecond + d * dvsecond
        order = rng.permutation(N**3)
        write_gadget(str(r.workdir / name), ((x % box).astype(np.float32) % np.float32(box))[order],
                     v.astype(np.float32)[order], ids[order], OMEGA_M * RHO_CRIT * box**3 / N**3 / 1e10)
    base = {'snapshot_input': 'pp_p', 'pofk': False, 'phasepair': True, 'phasepair_opposite_snapshot': 'pp_m',
            'phasepair_reference_snapshot': 'pp_rp', 'phasepair_reference_opposite_snapshot': 'pp_rm'}
    res = {}
    for n in tasks:
        code, out = r.run(f'pp_np{n}', {**base, 'output_folder': f'pp_np{n}'}, n)
        if not check(code == 0, f'phasepair on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = table(r.workdir / f'pp_np{n}' / 'phasepair_z0.000.txt')
    p = res[tasks[0]]
    check(all(np.allclose(res[n], p, rtol=max(1e-4, ROUNDOFF), atol=1e-7) for n in tasks),
          f'phasepair: the same on {tasks} tasks')
    k = np.fft.fftfreq(N) * N
    kx, ky, kz = np.meshgrid(k, k, np.arange(N // 2 + 1), indexing='ij')
    bins = np.floor(np.sqrt(kx**2 + ky**2 + kz**2) - 1 + 0.5).astype(int).ravel()
    weight = np.where((kz == 0) | (kz == N // 2), 1, 2).ravel()
    use = (bins >= 0) & (bins < N // 2 - 1)

    def power(f):
        q = sum(abs(np.fft.rfftn(f[:, c].reshape((N,) * 3)) / N**3)**2 for c in range(3)).ravel()
        return np.bincount(bins[use], (weight * q)[use]) / np.bincount(bins[use], weight[use]) * box**3

    err = 0.0
    n = N // 2 - 1
    for j, (ref, d) in enumerate(((first, dfirst), (second, dsecond), (vfirst, dvfirst), (vsecond, dvsecond))):
        a, b, e = power(ref + d), power(ref), power(d)
        c = 2 + 4 * j
        err = max(err, abs(p[:n, c] / a - 1).max(), abs(p[:n, c + 1] / b - 1).max(),
                  abs(p[:n, c + 2] - np.sqrt(a / b) + 1).max(), abs(p[:n, c + 3] / np.sqrt(e / b) - 1).max())
    check(err < 3e-3, f'phasepair: the four spectra, amplitudes and differences are those of numpy ({err:.1e})')
    code, out = r.run('pp_bad', {**base, 'phasepair_reference_opposite_snapshot': '', 'output_folder': 'pp_np1'}, 1)
    check(code not in (0, 'timeout') and 'both or none' in out, 'phasepair: half a reference stops with an error')


def halo_statistics_check(r, tasks):
    """shotnoise, halopofk and haloprofile: a perturbed 32^3 lattice and a catalogue of random halos, against numpy; the
    halos of fof = true against the catalogue it writes"""
    box, N, nmesh = 100.0, 32, 32
    rng = np.random.default_rng(11)
    i = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    # half of the particles in 40 clumps
    x = (i + 0.25) / N + 0.01 * rng.standard_normal((N**3, 3))
    centers, clump = rng.uniform(size=(40, 3)), rng.integers(0, 40, N**3)
    centers[0] = (0.001, 0.999, 0.5)  # across the edges of the box
    move = rng.uniform(size=N**3) < 0.5
    x[move] = centers[clump[move]] + 0.004 * rng.standard_normal((move.sum(), 3))
    pos = ((x % 1.0) * box).astype(np.float32) % np.float32(box)
    vel = (300 * rng.standard_normal((N**3, 3))).astype(np.float32)
    order = rng.permutation(N**3)
    write_gadget(str(r.workdir / 'hs'), pos[order], vel[order], order.astype(np.uint32),
                 OMEGA_M * RHO_CRIT * box**3 / N**3 / 1e10, nfiles=3)
    pos, vel = pos.astype(float), vel.astype(float)

    k = np.fft.fftfreq(nmesh) * nmesh
    kx, ky, kz = np.meshgrid(k, k, np.arange(nmesh // 2 + 1), indexing='ij')
    bins = np.floor(np.sqrt(kx**2 + ky**2 + kz**2) - 1 + 0.5).astype(int).ravel()
    weight = np.where((kz == 0) | (kz == nmesh // 2), 1, 2).ravel()
    nk = 12
    use = (bins >= 0) & (bins < nk)

    def density(p):
        out = 0
        for shift in (0.0, 0.5):
            y = p / box * nmesh + shift
            c = np.floor(y).astype(int)
            w, grid = y - c, np.zeros((nmesh,) * 3)
            for d in np.ndindex(2, 2, 2):
                np.add.at(grid, tuple(((c + d) % nmesh).T), np.prod(np.where(d, w, 1 - w), axis=1))
            out = out + 0.5 * np.fft.rfftn(grid) * np.exp(2j * np.pi * shift * (kx + ky + kz) / nmesh)
        return out / len(p) / (np.sinc(kx / nmesh) * np.sinc(ky / nmesh) * np.sinc(kz / nmesh))**2

    def power(a, b):
        return np.bincount(bins[use], (weight * (a * b.conj()).real.ravel())[use]) / np.bincount(
            bins[use], weight[use]) * box**3

    # A catalogue: np, M, pos, vel, vel_rms
    nh = 300
    hpos, hvel = rng.uniform(size=(nh, 3)) * box, 200 * rng.standard_normal((nh, 3))
    hpos[:40] = centers * box
    hnp = rng.permutation(np.arange(20, 20 + nh))
    hmass = hnp * 1e11
    np.savetxt(r.workdir / 'hs_halos.txt', np.column_stack([hnp, hmass, hpos, hvel, hvel]), fmt='%.12g', header='halos')

    edges = [12.0, 13.0, 14.0]
    base = {'snapshot_input': 'hs', 'pofk': False, 'shotnoise': True, 'shotnoise_nmesh': nmesh,
            'shotnoise_density_assignment_method': 'CIC', 'halo_catalogue': 'hs_halos.txt', 'halopofk': True,
            'halopofk_nmesh': nmesh, 'halopofk_density_assignment_method': 'CIC', 'halopofk_npart_min': [100],
            'halopofk_number_density': [1e-4], 'haloprofile': True, 'haloprofile_log10mass_edges': edges,
            'haloprofile_radius_unit': 'mpch', 'haloprofile_rmin': 0.3, 'haloprofile_rmax': 9.0, 'haloprofile_nbins': 6}
    res = {}
    for n in tasks:
        code, out = r.run(f'hs_np{n}', {**base, 'output_folder': f'hs_np{n}'}, n)
        if not check(code == 0, f'halo statistics on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = [table(r.workdir / f'hs_np{n}' / f'{name}_z0.000.txt') for name in ('shotnoise', 'halopofk', 'haloprofile')]
    noise, spectra, profiles = res[tasks[0]]
    scale = noise[:, 2].max()
    check(all(same(a, b, max(1e-6, ROUNDOFF), max(1e-9, ROUNDOFF) * scale) for n in tasks
              for a, b in zip(res[n], res[tasks[0]])), f'halo statistics: the same on {tasks} tasks')

    even = (i % 2 == 0).all(1)
    parity, half = i.sum(1) % 2, (i // 2).sum(1) % 2
    f, s = density(pos), density(pos[even])
    a, b = density(pos[parity == 0]), density(pos[parity == 1])
    sa, sb = density(pos[even & (half == 0)]), density(pos[even & (half == 1)])
    expected = [power(f, f), power(s, s), power(s - f, s - f), power(sa - sb, sa - sb) / 4, power(a - b, a - b) / 4]
    err = max(np.abs(noise[:nk, 2 + c] / e - 1).max() for c, e in enumerate(expected))
    check(err < 1e-3, f'shotnoise: the spectra, the noise and the checkerboards are those of numpy ({err:.1e})')

    err = 0.0
    for c, keep in enumerate((hnp >= 100, hnp >= np.sort(hnp)[::-1][99])):  # 1e-4 (100 Mpc/h)^3 = 100 halos
        h = density(hpos[keep])
        phh, phm = power(h, h), power(h, f)
        err = max(err, np.abs(spectra[:nk, 3 + 2 * c] + box**3 / keep.sum() - phh).max() / phh.max(),
                  np.abs(spectra[:nk, 4 + 2 * c] - phm).max() / np.abs(phm).max())
    check(err < 1e-3, f'halopofk: P_hh and P_hm of both samples are those of numpy ({err:.1e})')

    rbins = 0.3 * (9.0 / 0.3)**(np.arange(7) / 6)
    volume, err = 4 * np.pi / 3 * np.diff(rbins**3), 0.0
    for m in range(2):
        rows = profiles[profiles[:, 0] == m]
        chosen = np.flatnonzero((np.log10(hmass) >= edges[m]) & (np.log10(hmass) < edges[m + 1]))
        counts, vr, vt = np.zeros((len(chosen), 6)), [[] for _ in range(6)], [[] for _ in range(6)]
        for j, h in enumerate(chosen):
            d = (pos - hpos[h] + box / 2) % box - box / 2
            q = np.sqrt((d**2).sum(1))
            near = np.flatnonzero((q >= rbins[0]) & (q < rbins[-1]))
            u = vel[near] - hvel[h]
            ur = (u * d[near]).sum(1) / q[near]
            ib = np.digitize(q[near], rbins) - 1
            counts[j] = np.bincount(ib, minlength=6)
            for c in range(6):
                vr[c].append(ur[ib == c])
                vt[c].append(((u**2).sum(1) - ur**2)[ib == c])
        rho = counts / volume / (N**3 / box**3)
        vr, vt = [np.concatenate(v) for v in vr], [np.concatenate(v) for v in vt]
        for c, e, unit in ((3, rho.mean(0), rho.mean(0)), (4, rho.std(0) / np.sqrt(len(chosen) - 1), rho.mean(0)),
                           (5, [v.mean() for v in vr], 300), (6, [v.std() for v in vr], 300),
                           (7, [np.sqrt(v.mean() / 2) for v in vt], 300), (8, counts.sum(0), counts.sum(0))):
            err = max(err, np.abs((rows[:, c] - e) / unit).max())
    check(err < 2e-3, f'haloprofile: density, its error, velocities and counts are those of numpy ({err:.1e})')

    fof = {**base, 'shotnoise': False, 'fof': True, 'fof_so_definitions': ['200m'], 'fof_buffer_length_mpch': 5.0,
           'halopofk_mass_definition': 'so', 'haloprofile_mass_definition': 'so', 'haloprofile_radius_unit': 'r200m',
           'halopofk_number_density': [2e-5], 'haloprofile_rmin': 0.1, 'haloprofile_rmax': 3.0,
           'haloprofile_log10mass_edges': [13.0, 16.0]}
    del fof['halo_catalogue']
    n = tasks[-1]
    code1, out = r.run('hs_fof', {**fof, 'output_folder': 'hs_fof'}, n)
    code2, _ = r.run('hs_cat', {**fof, 'fof': False, 'halo_catalogue': 'hs_fof/halos_z0.000.txt', 'output_folder': 'hs_cat'}, n)
    ok = check(code1 == 0 and code2 == 0, 'halo statistics: with fof = true, and from the catalogue it wrote')
    if ok:
        pair = [[table(r.workdir / d / f'{name}_z0.000.txt') for name in ('halopofk', 'haloprofile')] for d in ('hs_fof', 'hs_cat')]
        # (the catalogue has 10 digits)
        check(all(np.allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(a).max()) for a, b in zip(*pair)) and
              pair[0][1][:, 3].max() > 200, 'halo statistics: the halos of fof and of its catalogue give the same')
    # Two definitions, cleaned, M_100m from fof and from its catalogue, and the table of ratios
    two = {**fof, 'fof_so_definitions': ['200m', '100m'], 'fof_so_clean_definitions': ['100m'], 'fof_so_mass_ratio': True,
           'halo_so_definition': '100m'}
    code1, out = r.run('hs_two', {**two, 'output_folder': 'hs_two'}, n)
    code2, _ = r.run('hs_two_cat', {**two, 'fof': False, 'halo_catalogue': 'hs_two/halos_z0.000.txt', 'output_folder': 'hs_two_cat'}, n)
    if check(code1 == 0 and code2 == 0, 'halo_so_definition: with fof = true, and from the catalogue it wrote'):
        a, b = [table(r.workdir / d / 'halopofk_z0.000.txt') for d in ('hs_two', 'hs_two_cat')]
        check(np.allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(a).max()), 'halo_so_definition: both give the same halopofk')
        h = np.atleast_2d(np.loadtxt(r.workdir / 'hs_two' / 'halos_z0.000.txt'))
        h = h[(h[:, 21] == 0) & (h[:, 22] > 0) & (h[:, 25] > 0)]
        l, q = np.log10(h[:, 25]), np.log(h[:, 22] / h[:, 25])
        i = np.floor(l / 0.2)
        want = [(np.median(l[i == j]), np.median(q[i == j]), (i == j).sum()) for j in np.unique(i) if (i == j).sum() >= 20]
        text = (r.workdir / 'hs_two' / 'so_mass_ratio_100m_z0.000.txt').read_text().splitlines()
        got = [[float(x) for x in s.split()] for s in text if s[0] != '#']
        check(len(got) == len(want) and np.allclose(got, want, rtol=1e-6, atol=1e-6) and h.size > 0,
              f'fof_so_mass_ratio: the medians are those of the catalogue ({len(got)} bins)')
    code, out = r.run('hs_none', {**fof, 'fof': False, 'output_folder': 'hs_cat'}, n)
    check(code not in (0, 'timeout') and 'halo_catalogue' in out, 'halo statistics: without halos stops with an error')
    code, out = r.run('hs_dens', {**base, 'halopofk_number_density': [1.0], 'output_folder': 'hs_cat'}, n)
    check(code not in (0, 'timeout') and 'needs' in out, 'halopofk: more halos than there are stops with an error')


def so_statistics_check(r, tasks):
    """The SO masses in halopofk and haloprofile against numpy: compact clumps, some of them inside the radius of a more
    massive one (overlap). The catalogue: M, R, N, velocity and the overlap flag of the first definition from the
    particles around its centers. Then the samples (SO mass, no overlaps) and the profiles in units of the SO radius"""
    box, nmesh, npart = 100.0, 32, 32**3
    rng = np.random.default_rng(5)
    grid = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    main = (grid[:40] * 25.0 + 0.1 + rng.uniform(0, 5, (40, 3))) % box  # well separated, some at the edges of the box
    main[0] = (0.05, 99.95, 0.05)
    n_main = rng.permutation(np.arange(300, 700, 10))
    u = rng.standard_normal((12, 3))
    sub = (main[:12] + 1.7 * u / np.sqrt((u**2).sum(1))[:, None]) % box
    centers, number = np.concatenate([main, sub]), np.concatenate([n_main, np.arange(60, 180, 10)])
    bulk = 300 * rng.standard_normal((52, 3))
    clump = np.repeat(np.arange(52), number)
    pos = np.concatenate([centers[clump] + 0.15 * rng.standard_normal((len(clump), 3)),
                          rng.uniform(size=(npart - len(clump), 3)) * box])
    vel = 100 * rng.standard_normal((npart, 3))
    vel[:len(clump)] += bulk[clump]
    pos, vel = (pos % box).astype(np.float32) % np.float32(box), vel.astype(np.float32)
    mass = OMEGA_M * RHO_CRIT * box**3 / npart
    order = rng.permutation(npart)
    write_gadget(str(r.workdir / 'so'), pos[order], vel[order], order.astype(np.uint32), mass / 1e10, nfiles=3)
    pos, vel = pos.astype(float), vel.astype(float)
    # The first definition is not 200m: the radius unit and the mass have to be those of 500c
    edges, density = [14.0, 15.0, 15.1, 16.0], 3e-5
    options = {'snapshot_input': 'so', 'pofk': False, 'fof': True, 'fof_nmin_per_halo': 20,
               'fof_so_definitions': ['500c', '200m'], 'fof_buffer_length_mpch': 5.0, 'halopofk': True,
               'halopofk_nmesh': nmesh, 'halopofk_density_assignment_method': 'CIC', 'halopofk_interlacing': False,
               'halopofk_number_density': [density], 'halopofk_mass_definition': 'so', 'haloprofile': True,
               'haloprofile_mass_definition': 'so', 'haloprofile_log10mass_edges': edges, 'haloprofile_rmin': 0.2,
               'haloprofile_rmax': 4.0, 'haloprofile_nbins': 5}
    res = {}
    for n in tasks:
        code, out = r.run(f'so_np{n}', {**options, 'output_folder': f'so_np{n}'}, n)
        if not check(code == 0, f'SO statistics on {n} task(s): runs'):
            print(out[-3000:])
            return
        res[n] = [table(r.workdir / f'so_np{n}' / f'{name}_z0.000.txt') for name in ('halopofk', 'haloprofile')]
    check(all(same(a, b, max(1e-5, ROUNDOFF), max(1e-6, ROUNDOFF) * np.abs(b).max()) for n in tasks
              for a, b in zip(res[n], res[tasks[0]])), f'SO statistics: the same on {tasks} tasks')
    halos = table(r.workdir / f'so_np{tasks[0]}' / 'halos_z0.000.txt')
    fof_np, center, svel, overlap = halos[:, 0], halos[:, 11:14], halos[:, 14:17], halos[:, 21] > 0
    M, R, N = halos[:, 22:25].T

    def separation(a, b):
        return (a - b + box / 2) % box - box / 2

    # The catalogue. The mean enclosed density is Delta: M = N m, within the one particle that crosses R
    err, err_v, flag = 0.0, 0.0, np.zeros(len(halos), bool)
    for h in range(len(halos)):
        q = np.sqrt((separation(pos, center[h])**2).sum(1))
        inside = q < R[h] * (1 + 1e-6)
        delta = M[h] / (4 * np.pi / 3 * R[h]**3) / (500 * RHO_CRIT)
        err = max(err, abs(delta - 1), abs(inside.sum() * mass / M[h] - 1) - 1.5 / N[h], abs(N[h] - inside.sum()) / N[h] - 1.5 / N[h])
        err_v = max(err_v, np.abs(vel[inside].mean(0) - svel[h]).max() * np.sqrt(N[h]) / 100)
        d = np.sqrt((separation(center, center[h])**2).sum(1))
        # (two FoF halos can end on the same SO halo: equal masses, the one with more FoF particles is kept)
        flag[h] = np.any(((M > M[h]) | ((M == M[h]) & (fof_np > fof_np[h]))) & (d < R))
    check(err < 1e-2, f'SO: M and N inside R, with a mean density of 500 times the critical one ({err:.1e})')
    check(err_v < 0.3, f'SO: the velocity is the mean of the particles inside R ({err_v:.1e} of its error)')
    check(np.array_equal(flag, overlap) and overlap.sum() >= 5, f'SO: the overlap flags ({overlap.sum()} of {len(halos)} halos)')

    # The samples: the 30 largest SO masses without the overlapping halos
    spectra, profiles = res[tasks[0]]
    k = np.fft.fftfreq(nmesh) * nmesh
    kx, ky, kz = np.meshgrid(k, k, np.arange(nmesh // 2 + 1), indexing='ij')
    bins = np.floor(np.sqrt(kx**2 + ky**2 + kz**2) - 0.5).astype(int).ravel()
    weight, nk = np.where((kz == 0) | (kz == nmesh // 2), 1, 2).ravel(), 12
    use = (bins >= 0) & (bins < nk)

    def field(p):
        y = p / box * nmesh
        c = np.floor(y).astype(int)
        w, grid = y - c, np.zeros((nmesh,) * 3)
        for d in np.ndindex(2, 2, 2):
            np.add.at(grid, tuple(((c + d) % nmesh).T), np.prod(np.where(d, w, 1 - w), axis=1))
        return np.fft.rfftn(grid) / len(p) / (np.sinc(kx / nmesh) * np.sinc(ky / nmesh) * np.sinc(kz / nmesh))**2

    def power(a, b):
        return np.bincount(bins[use], (weight * (a * b.conj()).real.ravel())[use]) / np.bincount(
            bins[use], weight[use]) * box**3

    keep = np.where(overlap, 0.0, M)
    keep = keep >= np.sort(keep)[::-1][int(round(density * box**3)) - 1]
    h, f = field(center[keep]), field(pos)
    err = max(np.abs(spectra[:nk, 3] + box**3 / keep.sum() - power(h, h)).max() / power(h, h).max(),
              np.abs(spectra[:nk, 4] - power(h, f)).max() / np.abs(power(h, f)).max())
    check(err < 1e-3, f'halopofk: the sample by SO mass is that of numpy, {keep.sum()} halos ({err:.1e})')
    offset = np.sqrt((separation(halos[~overlap, 2:5], center[~overlap])**2).sum(1)).max()
    check(offset < 0.5, f'SO: the halos kept are the big ones, FoF and SO centers within {offset:.2f} Mpc/h')

    # The profiles around the SO centers in units of R, relative to the SO velocity
    x, err, total = 0.2 * (4.0 / 0.2)**(np.arange(6) / 5), 0.0, 0
    for m in range(3):
        rows = profiles[profiles[:, 0] == m]
        chosen = np.flatnonzero(~overlap & (np.log10(M) >= edges[m]) & (np.log10(M) < edges[m + 1]))
        total += len(chosen)
        if len(chosen) < 2:
            continue
        counts, rho, ur, ut = np.zeros((len(chosen), 5)), [], [[] for _ in range(5)], [[] for _ in range(5)]
        for j, h in enumerate(chosen):
            d = separation(pos, center[h])
            q = np.sqrt((d**2).sum(1))
            near = np.flatnonzero((q / R[h] >= x[0]) & (q / R[h] < x[-1]))
            v = vel[near] - svel[h]
            vr = (v * d[near]).sum(1) / q[near]
            ib = np.digitize(q[near] / R[h], x) - 1
            counts[j] = np.bincount(ib, minlength=5)
            rho.append(counts[j] / (4 * np.pi / 3 * np.diff(x**3) * R[h]**3) / (npart / box**3))
            for c in range(5):
                ur[c].append(vr[ib == c])
                ut[c].append(((v**2).sum(1) - vr**2)[ib == c])
        rho = np.array(rho)
        ur, ut = [np.concatenate(v) for v in ur], [np.concatenate(v) for v in ut]
        for c, e, unit in ((3, rho.mean(0), rho.mean(0)), (4, rho.std(0) / np.sqrt(len(chosen) - 1), rho.mean(0)),
                           (5, [v.mean() for v in ur], 300), (6, [v.std() for v in ur], 300),
                           (7, [np.sqrt(v.mean() / 2) for v in ut], 300), (8, counts.sum(0), counts.sum(0))):
            err = max(err, np.abs((rows[:, c] - e) / unit).max())
    check(err < 5e-3 and total > 30, f'haloprofile: bins of SO mass, radii in units of R, {total} halos ({err:.1e})')


def read_gadget(files):
    """Positions, velocities, ids and masses (header table) of a binary Gadget snapshot"""
    pos, vel, ids, masses = [], [], [], set()
    for filename in files:
        with open(filename, 'rb') as f:
            def block():
                size = struct.unpack('<I', f.read(4))[0]
                data = f.read(size)
                f.read(4)
                return data
            header = block()
            n = struct.unpack('<6I', header[:24])[1]
            table_mass = struct.unpack('<6d', header[24:72])[1]
            pos.append(np.frombuffer(block(), dtype='<f4').reshape(n, 3))
            vel.append(np.frombuffer(block(), dtype='<f4').reshape(n, 3))
            raw = block()
            ids.append(np.frombuffer(raw, dtype='<u8' if len(raw) == 8 * n else '<u4'))
            if table_mass > 0:
                masses.add(table_mass)
            else:
                raw = block()
                masses.update(np.frombuffer(raw, dtype='<f4' if len(raw) == 4 * n else '<f8').tolist())
    pos, vel, ids = np.concatenate(pos), np.concatenate(vel), np.concatenate(ids)
    order = np.argsort(ids)
    return pos[order], vel[order], ids[order], masses


def table(path):
    return np.loadtxt(path, ndmin=2)


# Relative tolerance of results that differ only by round-off (another number of tasks, read mode or input format):
# set by --precision (float: the analyzer was built with SINGLE_PRECISION_FFTW)
ROUNDOFF = 1e-6
# With float grids also an absolute tolerance of ROUNDOFF x the largest value for the images (pixels near zero), and
# no comparison of the watershed void catalogs (ties in the float density change the segmentation)
SINGLE_PRECISION = False
# The largest void must be centred within this distance (Mpc/h) of the hole (float grids move the watershed void a bit)
HOLE_OFFSET = 3.0


def same(a, b, rtol=1e-6, atol=1e-30):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.all(np.abs(a - b) <= rtol * (np.abs(a) + np.abs(b)) + atol)


def same_voids(a, b):
    """The same voids. The barycenters (sums over the particles in a different order with a different number of tasks,
    threads or the per-particle masses of HDF5 input) only to 0.01 Mpc/h, and not the density ratio column 8
    (min/max density: ill conditioned when the minimum is ~0)"""
    exact = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 15, 16, 17]
    return a.shape == b.shape and same(a[:, exact], b[:, exact], ROUNDOFF) and \
        np.all(np.abs(a[:, 12:15] - b[:, 12:15]) < 0.01)


class Runner:
    def __init__(self, exe, mpirun, workdir):
        self.exe, self.mpirun, self.workdir = exe, mpirun, workdir

    def run(self, name, params, np_tasks=1, timeout=600):
        lua = self.workdir / f'{name}.lua'
        lines = []
        for k, v in params.items():
            if isinstance(v, bool):
                v = 'true' if v else 'false'
            elif isinstance(v, str):
                v = f'"{v}"'
            elif isinstance(v, (list, tuple)):
                v = '{' + ', '.join(f'"{x}"' if isinstance(x, str) else str(x) for x in v) + '}'
            lines.append(f'{k} = {v}')
        lua.write_text('\n'.join(lines) + '\n')
        cmd = [self.exe, str(lua)]
        if self.mpirun:
            cmd = shlex.split(self.mpirun) + ['-np', str(np_tasks)] + cmd
        try:
            p = subprocess.run(cmd, cwd=self.workdir, capture_output=True, text=True, timeout=timeout)
            return p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            return 'timeout', str(e.stdout or '') + str(e.stderr or '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exe')
    ap.add_argument('--mpirun', default='mpirun')
    ap.add_argument('--np', default='1 2 4')
    ap.add_argument('--workdir', default='check_snapshot_analyzer_output')
    ap.add_argument('--precision', choices=['double', 'float'], default='double',
                    help='float if the analyzer was built with SINGLE_PRECISION_FFTW (looser round-off tolerances)')
    args = ap.parse_args()
    if args.precision == 'float':
        global ROUNDOFF, HOLE_OFFSET, SINGLE_PRECISION
        ROUNDOFF, HOLE_OFFSET, SINGLE_PRECISION = 1e-4, 4.0, True
    exe = str(Path(args.exe).resolve())
    workdir = Path(args.workdir).resolve()
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    tasks = [int(n) for n in args.np.split()] if args.mpirun else [1]
    r = Runner(exe, args.mpirun, workdir)

    pos, vel, ids, mass = make_particles()
    write_gadget(str(workdir / 'snap'), pos, vel, ids, mass)
    print(f'Synthetic snapshot: {len(pos)} particles, mass {mass:.6g} x 1e10 Msun/h', flush=True)

    # What the build supports
    probe = {'snapshot_input': 'snap', 'output_folder': 'probe', 'pofk': False}
    code, out = r.run('probe_cgal', {**probe, 'dtfe': True, 'dtfe_nmesh': 8, 'dtfe_tessellation': 'cgal'})
    have_cgal = 'USE_CGAL=true build' not in out
    code, out = r.run('probe_hdf5', {**probe, 'pofk': True, 'snapshot_format': 'gadget_hdf5'})
    have_hdf5 = 'USE_HDF5=true build' not in out
    print(f'Build: CGAL {have_cgal}, HDF5 {have_hdf5}', flush=True)

    base = {
        'snapshot_input': 'snap',
        'pofk_nmesh': 64, 'pofk_interlacing': True, 'pofk_density_assignment_method': 'PCS',
        'pofk_multipole': True, 'pofk_multipole_nmesh': 64,
        'bispectrum': True, 'bispectrum_nmesh': 32, 'bispectrum_nbins': 8,
        'cosmicweb': True, 'cosmicweb_nmesh': 64, 'cosmicweb_lambda_thresholds': [0.0, 0.2, 0.4],
        'minkowski': True, 'minkowski_nmesh': 64, 'minkowski_threshold_variable': 'delta',
        'minkowski_threshold_min': 0.0, 'minkowski_threshold_max': 11.0, 'minkowski_nthresholds': 12,
        'fof': True, 'fof_so_definitions': ['200m', '200c', 'vir'], 'fof_buffer_length_mpch': 5.0,
        'baryonification': True, 'baryonification_output_particles': True, 'baryonification_baryon_fraction': 0.16,
        'baryonification_fof_buffer_mpch': 5.0, 'baryonification_max_radius_over_r200': SUPPORT,
        'voids': True, 'spherical_voids': True, 'void_nmesh': 64, 'zobov_voids': True,
        'dtfe': True, 'dtfe_nmesh': 32, 'dtfe_buffer_fraction': 1.0,
        'images': True, 'images_fields': ['density', 'velocity_divergence'], 'images_nmesh': 32,
        'images_slab_thickness': 1.0, 'images_npy': True,
    }
    files = ['pofk_z0.000.txt', 'pofk_multipole_z0.000.txt', 'bispectrum_z0.000.txt', 'cosmicweb_z0.000.txt',
             'minkowski_z0.000.txt', 'halos_z0.000.txt', 'massfunc_z0.000.txt',
             'massfunc_so200m_z0.000.txt', 'massfunc_so200c_z0.000.txt', 'massfunc_sovir_z0.000.txt',
             'baryonification_z0.000.txt', 'pofk_baryonified_z0.000.txt', 'voids_z0.000.txt',
             'voids_spherical_z0.000.txt', 'image_density_z0.000.png', 'image_density_z0.000.npy',
             'image_velocity_divergence_z0.000.png', 'voids_zobov_z0.000.txt', 'dtfe_spectra_z0.000.txt']

    runs = [(n, 'files_per_task') for n in tasks] + [(max(tasks), 'all_tasks')]
    results = {}
    for n, mode in runs:
        name = f'np{n}_{mode}'
        code, out = r.run(name, {**base, 'output_folder': name, 'snapshot_read_mode': mode}, n)
        ok = check(code == 0, f'{name}: runs ({code})')
        if not ok:
            print(out[-3000:])
            continue
        missing = [f for f in files if not (workdir / name / f).exists()]
        check(not missing, f'{name}: writes every output file {missing if missing else ""}')
        results[name] = workdir / name

    if not results:
        print('No successful run')
        return 1
    ref_name = next(iter(results))
    ref = results[ref_name]

    # The same results for any number of tasks and read mode (halo order depends on the decomposition: sort)
    def sorted_rows(path):
        t = table(path)
        return t[np.lexsort(t.T[::-1])]
    for name, d in results.items():
        if name == ref_name:
            continue
        for f in ['pofk_z0.000.txt', 'pofk_multipole_z0.000.txt', 'bispectrum_z0.000.txt', 'cosmicweb_z0.000.txt',
                  'minkowski_z0.000.txt', 'pofk_baryonified_z0.000.txt', 'baryonification_z0.000.txt']:
            check(same(sorted_rows(ref / f), sorted_rows(d / f), ROUNDOFF), f'{name}: {f} as {ref_name}')
        for f in ['image_density_z0.000.npy', 'image_velocity_divergence_z0.000.npy']:
            a, b = np.load(ref / f), np.load(d / f)
            atol = ROUNDOFF * np.abs(a).max() if SINGLE_PRECISION else 1e-30
            check(same(a, b, ROUNDOFF, atol), f'{name}: {f} as {ref_name}')
        # Voids: the same voids (see same_voids)
        for f in ['voids_z0.000.txt', 'voids_spherical_z0.000.txt']:
            if SINGLE_PRECISION and f == 'voids_z0.000.txt':
                print(f'[SKIP] {name}: {f} as {ref_name} (the watershed segmentation changes with float round-off)')
                continue
            check(same_voids(table(ref / f), table(d / f)), f'{name}: {f} as {ref_name}')
        halos_a, halos_b = sorted_rows(ref / 'halos_z0.000.txt'), sorted_rows(d / 'halos_z0.000.txt')
        big_a, big_b = halos_a[halos_a[:, 0] > 1000], halos_b[halos_b[:, 0] > 1000]
        check(same(big_a, big_b, 1e-6), f'{name}: the large halos as {ref_name}')

    # Bispectrum: nbins^3 rows; the bins and triangle counts symmetric in (k1, k2, k3); B > 0 on large scales
    b = table(ref / 'bispectrum_z0.000.txt')
    nb = base['bispectrum_nbins']
    B = b[:, 6].reshape(nb, nb, nb)
    N = b[:, 8].reshape(nb, nb, nb)
    check(b.shape == (nb**3, 9) and np.all(np.isfinite(b)), f'bispectrum: {nb}^3 rows of 9 finite columns')
    check(same(N, N.transpose(1, 0, 2), 1e-12) and same(N, N.transpose(2, 1, 0), 1e-12) and
          np.allclose(B, B.transpose(1, 0, 2), rtol=1e-6, atol=1e-6 * np.abs(B).max()),
          'bispectrum: B and N symmetric under permutations of (k1, k2, k3)')
    check(B[1, 1, 1] > 0, f'bispectrum: positive equilateral B on large scales (clustered snapshot) ({B[1, 1, 1]:.4g})')

    # Images: valid PNGs; the density projected through the box is largest at a blob and low at the hole
    for f in ['image_density_z0.000.png', 'image_velocity_divergence_z0.000.png']:
        data = (ref / f).read_bytes()
        width, height = struct.unpack('>II', data[16:24])
        check(data[:8] == b'\x89PNG\r\n\x1a\n' and (width, height) == (32, 32), f'images: {f} is a 32x32 PNG')
    img = np.load(ref / 'image_density_z0.000.npy')  # (y, x), row 0 the bottom
    iy, ix = np.unravel_index(np.argmax(img), img.shape)
    at_blob = any(abs((ix + 0.5) * BOX / 32 - c[0]) < 4 and abs((iy + 0.5) * BOX / 32 - c[1]) < 4 for c, _ in BLOBS)
    hole = img[int(HOLE_CENTER[1] / BOX * 32), int(HOLE_CENTER[0] / BOX * 32)]
    check(at_blob and hole < np.median(img), f'images: the density is largest at a blob ({ix}, {iy}) and low at the '
                                            f'hole ({hole:.3f} < median {np.median(img):.3f})')

    # Cosmic web: the fractions sum to 1, more voids and fewer knots for a higher threshold
    w = table(ref / 'cosmicweb_z0.000.txt')
    check(w.shape == (3, 9) and np.allclose(w[:, 1:5].sum(1), 1) and np.allclose(w[:, 5:9].sum(1), 1) and
          np.all(np.diff(w[:, 1]) > 0) and np.all(np.diff(w[:, 4]) <= 0),
          'cosmic web: volume and mass fractions sum to 1; more voids, not more knots for a higher lambda_th')
    # For lambda_th >= 0.2 the knots are the cores of the blobs: their mass fraction is that of the blobs
    blob_fraction = sum(n for _, n in BLOBS) / len(pos)
    check(np.all(np.abs(w[1:, 8] - blob_fraction) < 0.01),
          f'cosmic web: knots = the blobs (mass fraction {w[1:, 8].round(4).tolist()} vs {blob_fraction:.4f})')
    # Minkowski functionals: for 3 <= delta_th <= 10 the excursion set is the three blobs (Euler characteristic 3,
    # V3 = 3 / Box^3); V0 decreases with the threshold
    m = table(ref / 'minkowski_z0.000.txt')
    blobs_only = (m[:, 1] >= 3) & (m[:, 1] <= 10)
    check(m.shape == (12, 13) and np.all(m[blobs_only, 10] == 3) and np.allclose(m[blobs_only, 5] * BOX**3, 3) and
          np.all(np.diff(m[:, 2]) <= 0),
          f'Minkowski functionals: Euler characteristic 3 (the blobs) for 3 <= delta_th <= 10 '
          f'({m[blobs_only, 10].astype(int).tolist()}); V0 decreasing')

    # Halos: the three largest are the blobs
    halos = table(ref / 'halos_z0.000.txt')
    halos = halos[np.argsort(-halos[:, 0])]
    for i, (center, n) in enumerate(BLOBS):
        h = halos[i]
        d = (h[2:5] - np.array(center) + BOX / 2) % BOX - BOX / 2
        check(np.linalg.norm(d) < 0.2 and 0.97 * n <= h[0] <= 1.05 * n,
              f'halo {i}: at the blob center ({np.linalg.norm(d):.3f} Mpc/h) with {int(h[0])} ~ {n} particles')
        check(abs(h[1] / (h[0] * mass * 1e10) - 1) < 1e-6, f'halo {i}: mass = particles x particle mass')
    mf = table(ref / 'massfunc_z0.000.txt')
    dlnM = np.log(mf[1, 0] / mf[0, 0])
    nhalos_in_range = np.sum((halos[:, 1] >= mf[0, 0] * np.exp(-dlnM / 2)) & (halos[:, 1] < mf[-1, 0] * np.exp(dlnM / 2)))
    check(abs(np.sum(mf[:, 2]) * dlnM * BOX**3 - nhalos_in_range) < 1e-6 * max(1, nhalos_in_range),
          'mass function: dn/dlnM holds every halo in its range')

    # Baryonification: hosts at the blobs; the corrected snapshot has the same particles, moved near the hosts
    hosts = table(ref / 'baryonification_z0.000.txt')
    near_blob = [min(np.linalg.norm((h[:3] - np.array(c) + BOX / 2) % BOX - BOX / 2) for c, _ in BLOBS) for h in hosts]
    check(len(hosts) == len(BLOBS) and max(near_blob) < 0.2, f'baryonification: {len(hosts)} hosts, at the blobs')
    out_files = sorted((ref).glob('gadget_baryonified_z0.000.*'))
    bpos, bvel, bids, bmass = read_gadget(out_files)
    check(np.array_equal(bids, ids), 'baryonified snapshot: the same particle IDs')
    check(np.array_equal(bvel, vel), 'baryonified snapshot: unchanged velocities')
    check(len(bmass) >= 1 and all(abs(m / mass - 1) < 1e-6 for m in bmass),
          f'baryonified snapshot: the same particle mass ({len(bmass)} distinct value(s))')
    moved = np.linalg.norm((bpos - pos + BOX / 2) % BOX - BOX / 2, axis=1) > 1e-4
    dist = np.min([np.linalg.norm((pos - np.array(c) + BOX / 2) % BOX - BOX / 2, axis=1) for c, _ in BLOBS], axis=0)
    rmax = SUPPORT * hosts[:, 4].max()
    check(moved.any() and dist[moved].max() < rmax * 1.01,
          f'baryonified snapshot: {moved.sum()} particles moved, all within the support of a host')

    # Voids: the largest is the hole
    for f, rtol in [('voids_z0.000.txt', 0.5), ('voids_spherical_z0.000.txt', 0.3), ('voids_zobov_z0.000.txt', 0.5)]:
        v = table(ref / f)
        v = v[np.argmax(v[:, 4])]
        d = np.linalg.norm((v[1:4] - np.array(HOLE_CENTER) + BOX / 2) % BOX - BOX / 2)
        check(d < HOLE_OFFSET and abs(v[4] / HOLE_RADIUS - 1) < rtol,
              f'{f}: the largest void is the hole (offset {d:.2f}, R = {v[4]:.2f} Mpc/h)')
    text = (ref / 'dtfe_spectra_z0.000.txt').read_text()
    check('nan' not in text.lower(), 'DTFE spectra are finite')

    # CGAL builds: ZOBOV and the DTFE on CGAL's tessellation give the same results as on the native one (the default)
    if have_cgal:
        n = max(tasks)
        # (CGAL's tessellation with MPI needs a wide enough buffer: with the default 0.5 on 4 tasks 190 cells are
        # unreliable and ZOBOV finds 2109 voids instead of 2107; the native tessellation needs no buffer)
        code, out = r.run('cgal', {**base, 'zobov_tessellation': 'cgal', 'dtfe_tessellation': 'cgal',
                                   'zobov_buffer_fraction': 1.0, 'output_folder': 'cgal'}, n)
        if check(code == 0, f'CGAL tessellation runs ({code})'):
            ref_n = results.get(f'np{n}_files_per_task', ref)
            check(same_voids(table(ref_n / 'voids_zobov_z0.000.txt'), table(workdir / 'cgal' / 'voids_zobov_z0.000.txt')),
                  'ZOBOV: the same voids on the CGAL and the native tessellation')
            check(same(table(ref_n / 'dtfe_spectra_z0.000.txt'), table(workdir / 'cgal' / 'dtfe_spectra_z0.000.txt'), 1e-6),
                  'DTFE: the same spectra on the CGAL and the native tessellation')

    # HDF5 input with per-particle masses: the same results as the binary snapshot
    if have_hdf5:
        try:
            import h5py  # noqa: F401
            write_gadget_hdf5(str(workdir / 'snaph5'), pos, vel, ids, mass)
            n = max(tasks)
            code, out = r.run('hdf5', {**base, 'snapshot_input': 'snaph5', 'snapshot_format': 'gadget_hdf5',
                                       'output_folder': 'hdf5'}, n)
            if check(code == 0, f'HDF5 input runs ({code})'):
                ref_n = results.get(f'np{n}_files_per_task', ref)
                for f in ['pofk_z0.000.txt', 'baryonification_z0.000.txt']:
                    check(same(table(ref_n / f), table(workdir / 'hdf5' / f), 1e-6), f'HDF5 input: {f} as binary')
                # (the voids as in the comparison between task counts: compared exactly they failed now and then)
                check(same_voids(table(ref_n / 'voids_z0.000.txt'), table(workdir / 'hdf5' / 'voids_z0.000.txt')),
                      'HDF5 input: voids_z0.000.txt as binary')
                check(len(list((workdir / 'hdf5').glob('gadget_baryonified_z0.000.*.hdf5'))) == n,
                      'HDF5 input: the baryonified snapshot is HDF5')
            else:
                print(out[-3000:])
        except ImportError:
            print('h5py not available: skipping the HDF5 input check')

    # Relaxed FoF (fof_relaxed): the blobs, the rfof columns, independent of the number of tasks, and (with scipy)
    # the same halos as the independent implementation in FriendsOfFriends/tests/make_rfof_reference.py
    rfof_base = {'snapshot_input': 'snap', 'pofk': False, 'fof': True, 'fof_relaxed': True,
                 'fof_buffer_length_mpch': 5.0}
    rfof_results = {}
    for mode in ['fastpm', 'paper']:
        for n in tasks:
            name = f'rfof_{mode}_np{n}'
            code, out = r.run(name, {**rfof_base, 'fof_relaxed_mode': mode, 'output_folder': name}, n)
            if check(code == 0, f'{name}: runs ({code})'):
                rfof_results[(mode, n)] = table(workdir / name / 'halos_z0.000.txt')
            else:
                print(out[-3000:])
    for (mode, n), h in rfof_results.items():
        check(h.shape[1] == 11 + 4, f'relaxed FoF {mode}, {n} tasks: the 4 rfof columns ({h.shape[1]} columns)')
        ref_h = rfof_results.get((mode, tasks[0]))
        if n != tasks[0] and ref_h is not None:
            a, b = ref_h[np.lexsort(ref_h.T[::-1])], h[np.lexsort(h.T[::-1])]
            check(a.shape == b.shape and np.array_equal(a[:, [0, 11, 12]], b[:, [0, 11, 12]]) and same(a, b, 1e-6),
                  f'relaxed FoF {mode}: {n} tasks give the catalogue of {tasks[0]} task(s)')
    for mode in ['fastpm', 'paper']:
        h = rfof_results.get((mode, tasks[0]))
        if h is None:
            continue
        h = h[np.argsort(-h[:, 0])]
        ok = True
        for i, (center, nb) in enumerate(BLOBS):
            d = (h[i, 2:5] - np.array(center) + BOX / 2) % BOX - BOX / 2
            ok = ok and np.linalg.norm(d) < 0.2 and 0.97 * nb <= h[i, 0] <= 1.05 * nb and h[i, 12] == 6
        check(ok, f'relaxed FoF {mode}: the three largest halos are the blobs (in the last bin)')
        check(np.all((h[:, 12] >= 0) & (h[:, 12] <= 6)) and np.all(h[:, 14] < 7.02),
              f'relaxed FoF {mode}: bins in 0-6 and sigma_v/V_std < r0 = 7.02')
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'FriendsOfFriends' / 'tests'))
        import make_rfof_reference as rfof_ref
        rfof_ref.MASS_UNIT = mass * 1e10
        p64, v64 = pos.astype(np.float64) / BOX, vel.astype(np.float64)
        for mode in ['fastpm', 'paper']:
            h = rfof_results.get((mode, tasks[0]))
            if h is None:
                continue
            try:
                expected = rfof_ref.relaxed_fof(p64 % 1.0, v64, mode, 0.0, 1.0)
            except rfof_ref.Tight:
                print(f'relaxed FoF {mode}: a pair or halo is within 1e-10 of a threshold; skipping the reference')
                continue
            ref_rows = sorted((len(m), p, b) for p, b, m in expected)
            got_rows = sorted((int(r[0]), int(r[11]), int(r[12])) for r in h)
            check(ref_rows == got_rows, f'relaxed FoF {mode}: the halos (size, pass, bin) of the independent '
                                        f'implementation ({len(got_rows)} vs {len(ref_rows)} halos)')
    except ImportError:
        print('scipy not available: skipping the comparison with the independent relaxed FoF')

    bispectrum_range_check(r, tasks)
    comparison_check(r, tasks)
    halo_statistics_check(r, tasks)
    so_statistics_check(r, tasks)
    newtonian_gauge_check(r, tasks)
    halo_matching_check(r, tasks)
    galaxy_mock_check(r, tasks)
    bulk_velocity_check(r, tasks)
    velocity_kick_check(r, tasks)
    phase_pair_check(r, tasks)
    hybrid_bias_check(r, tasks)
    hybrid_bias_bulk_velocity_check(r, tasks)

    # Errors stop every task with a clear message
    n = max(tasks)
    code, out = r.run('old_names', {'snapshot_input': 'snap', 'output_file': 'x.txt', 'so': True}, n, timeout=120)
    check(code not in (0, 'timeout') and 'no longer used' in out and 'output_folder' in out,
          'an old parameter name stops with the replacement')
    code, out = r.run('missing', {'snapshot_input': 'no_such_snapshot', 'output_folder': 'missing'}, n, timeout=120)
    check(code not in (0, 'timeout') and 'no_such_snapshot' in out, 'a missing snapshot stops with an error (no hang)')
    code, out = r.run('typo', {'snapshot_input': 'snap', 'output_folder': 'typo', 'pofk_nmseh': 32,
                               'pofk_nmesh': 32}, 1)
    check(code == 0 and '[pofk_nmseh]' in out, 'an unknown parameter name gives a warning')

    if failures:
        print(f'{len(failures)} SnapshotAnalyzer checks FAILED')
        return 1
    print('All SnapshotAnalyzer checks passed')
    shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
