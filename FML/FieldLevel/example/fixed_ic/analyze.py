#!/usr/bin/env python3
"""Plots and numbers of the field-level fits (fl_fixed_ic profile / chain / predict) in RUNDIR.

  analyze.py RUNDIR

RUNDIR/../info.txt (written by prepare.py) gives the box and N_gal for the residual spectra.

- prof_*.profile.csv: -2 ln L_max(alpha) (bias profiled, no priors); alpha_hat and sigma from a parabola fitted
  where Delta chi2 < 4. -> profiles.png
- chain_*.chain.csv (+ diagnose.csv): posterior mean / sd / 16-84% of every parameter (pooled, warmup already
  removed by the sampler). -> chains.png
- predict_*.modes.csv: data, model, residual power in k bins, against the Poisson power. -> residuals.png
"""
import glob
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rd = Path(sys.argv[1])
names = ["alpha", "b_delta", "b_delta2", "b_K2", "b_laplacian"]  # chains: extended by the cubic columns if present
lines = []

# Profiles
profs = sorted(glob.glob(str(rd / "prof_*.profile.csv")))
if profs:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    lines.append("Profile likelihood (bias at its best fit for each alpha, no priors):")
    for f in profs:
        d = np.genfromtxt(f, delimiter=",", names=True)
        a, c = d["alpha"], d["chi2"]
        i = np.argmin(c)
        sel = c - c[i] < 4
        q = np.polyfit(a[sel], c[sel], 2)
        ahat, sig = -q[1] / (2 * q[0]), np.sqrt(1 / q[0])
        lab = Path(f).name.replace(".profile.csv", "").replace("prof_", "")
        ax.plot(a, c - c.min(), label=f"{lab}: {ahat:.3f} ± {sig:.3f}")
        lines.append(f"  {lab:18s} alpha = {ahat:.4f} +- {sig:.4f}  chi2_min = {c[i]:.1f} / {d['ndof'][0]:.0f} dof  "
                     f"b(alpha_min) = {d['b_delta'][i]:.3f} {d['b_delta2'][i]:.3f} {d['b_K2'][i]:.3f} "
                     f"{d['b_laplacian'][i]:.2f}")
    ax.axvline(1, color="0.5", ls=":")
    ax.axhline(1, color="0.7", lw=0.5)
    ax.set_ylim(0, 12)
    ax.set_xlabel(r"$\alpha = \sigma_8/\sigma_{8,\rm true}$")
    ax.set_ylabel(r"$\Delta\chi^2$ (profiled over $b$)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rd / "profiles.png", dpi=120)

# Chains
for group in sorted({Path(f).name.rsplit("_", 1)[0] for f in glob.glob(str(rd / "chain_*.chain.csv"))}):
    files = sorted(glob.glob(str(rd / f"{group}_*.chain.csv")))
    ch = [np.genfromtxt(f, delimiter=",", names=True) for f in files]
    pooled = np.concatenate(ch)
    names = ["alpha"] + [n for n in pooled.dtype.names if n.startswith("b_")]
    lines.append(f"Posterior {group} ({len(files)} chains x {len(ch[0])} draws):")
    for n in names:
        x = pooled[n]
        lo, hi = np.percentile(x, [16, 84])
        lines.append(f"  {n:12s} mean {x.mean():9.4f} sd {x.std():8.4f}  16-84% [{lo:.4f}, {hi:.4f}]")
    diag = rd / f"{group}.diagnose.csv"
    if diag.exists():
        lines.append("  diagnostics: " + diag.read_text().strip().replace("\n", "\n               "))
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for c in ch:
        ax[0, 0].plot(c["alpha"], lw=0.4)
        ax[0, 1].plot(c["b_delta"], lw=0.4)
    ax[0, 0].set_ylabel(r"$\alpha$"); ax[0, 1].set_ylabel(r"$b_\delta$")
    ax[0, 0].set_xlabel("draw"); ax[0, 1].set_xlabel("draw")
    ax[0, 2].hist(pooled["alpha"], 50, density=True)
    ax[0, 2].axvline(1, color="k", ls=":")
    ax[0, 2].set_xlabel(r"$\alpha$ (truth 1)")
    ax[1, 0].plot(pooled["alpha"], pooled["b_delta"], ",", alpha=0.3)
    ax[1, 0].set_xlabel(r"$\alpha$"); ax[1, 0].set_ylabel(r"$b_\delta$")
    ax[1, 1].plot(pooled["alpha"], pooled["alpha"] * pooled["b_delta"], ",", alpha=0.3)
    ax[1, 1].set_xlabel(r"$\alpha$"); ax[1, 1].set_ylabel(r"$\alpha b_\delta$")
    for n in names[2:]:
        x = pooled[n]
        ax[1, 2].hist((x - x.mean()) / x.std(), 40, histtype="step", density=True,
                      label=f"{n}: {x.mean():.2f} ± {x.std():.2f}")
    ax[1, 2].set_xlabel("standardized"); ax[1, 2].legend(fontsize=7)
    fig.suptitle(group)
    fig.tight_layout()
    fig.savefig(rd / f"{group}.png", dpi=110)

# Residual spectra
nbar_power = None
for f in sorted(glob.glob(str(rd / "predict_*.modes.csv"))):
    d = np.genfromtxt(f, delimiter=",", names=True)
    data = d["data_re"] + 1j * d["data_im"]
    model = d["model_re"] + 1j * d["model_im"]
    res = data - model
    info = (rd.parent / "info.txt").read_text().split("\n")
    box = float(info[0].split()[1]); ngal = float(info[1].split()[1])
    V = box**3
    edges = np.linspace(0, d["k"].max() + 1e-9, 13)
    ib = np.digitize(d["k"], edges) - 1
    w = d["weight"]
    def binned(x):
        return np.bincount(ib, w * x, len(edges) - 1) / np.bincount(ib, w, len(edges) - 1)
    kb = binned(d["k"])
    Pd, Pm, Pr = V * binned(abs(data) ** 2), V * binned(abs(model) ** 2), V * binned(abs(res) ** 2)
    r = binned((data * np.conj(model)).real) / np.sqrt(binned(abs(data) ** 2) * binned(abs(model) ** 2))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(kb, Pd, "o-", label="data")
    ax[0].loglog(kb, Pm, "s-", label="model")
    ax[0].loglog(kb, Pr, "^-", label="residual")
    ax[0].axhline(V / ngal, color="0.5", ls=":", label=r"$1/\bar n$")
    ax[0].set_xlabel(r"$k$ [$h$/Mpc]"); ax[0].set_ylabel(r"$P$ [(Mpc/$h$)$^3$]"); ax[0].legend(fontsize=8)
    ax[1].plot(kb, Pr / (V / ngal), "^-", label=r"$P_{\rm res}\,\bar n$")
    ax[1].plot(kb, r, "o-", label=r"$r$(data, model)")
    ax[1].axhline(1, color="0.5", ls=":")
    ax[1].set_xlabel(r"$k$ [$h$/Mpc]"); ax[1].legend(fontsize=8)
    fig.suptitle(Path(f).name)
    fig.tight_layout()
    fig.savefig(str(f).replace(".modes.csv", ".png"), dpi=110)
    lines.append(f"{Path(f).name}: P_res nbar per k bin: " + " ".join(f"{x:.2f}" for x in Pr / (V / ngal)))
    lines.append(f"  r(data, model): " + " ".join(f"{x:.3f}" for x in r))

text = "\n".join(lines)
print(text)
(rd / "summary.txt").write_text(text + "\n")
