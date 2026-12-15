#!/usr/bin/env python3
"""Data of planck_camspec_lite_* (CosmologyFitting/PlanckLikelihoods.h): CamSpec-NPIPE-lite, the foreground-marginalized
(CMB-only) compression of CamSpec PR4 (NPIPE) by Jense, Vina Bertran et al. (arXiv:2510.09430; Cobaya likelihood
camspec_npipe_lite, https://github.com/HTJense/camspec_npipe-lite): D_ell of TT (30-2500), TE and EE (30-2000) in muK^2
at every multipole, 6413 values, with their covariance.

Usage:  python3 python/convert_camspec_npipe_lite.py [CamSpec_NPIPE_cmb_sacc.fits | CamSpec_NPIPE_cmb_sacc.tar.gz]
        (no argument: downloads the release tarball, ~320 MB, from GitHub)
Writes  external/planck_npipe_camspec_lite/camspec_npipe_lite_spectra.txt   (spectrum, ell, D_ell; in covariance order)
        external/planck_npipe_camspec_lite/camspec_npipe_lite_cov.bin       (6413 x 6413 float32, row-major)
Needs astropy (the SACC file is FITS; the sacc package is not needed). The windows of the file are deltas at each ell and
are not used, as in the Cobaya likelihood.
"""
import os, sys, tarfile, tempfile, urllib.request
import numpy as np

URL = "https://github.com/HTJense/camspec_npipe-lite/releases/download/v1.0/CamSpec_NPIPE_cmb_sacc.tar.gz"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "external", "planck_npipe_camspec_lite")


def fits_path(arg, tmp):
    if arg is None:
        arg = os.path.join(tmp, "CamSpec_NPIPE_cmb_sacc.tar.gz")
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, arg)
    if arg.endswith((".tar.gz", ".tgz")):
        with tarfile.open(arg) as t:
            m = [x for x in t.getmembers() if x.name.endswith(".fits") and x.isfile()]
            if len(m) != 1:
                sys.exit(f"{arg}: expected one .fits file in the archive")
            m[0].name = os.path.basename(m[0].name)
            t.extract(m[0], tmp)
            return os.path.join(tmp, m[0].name)
    return arg


def main():
    from astropy.io import fits
    with tempfile.TemporaryDirectory() as tmp:
        path = fits_path(sys.argv[1] if len(sys.argv) > 1 else None, tmp)
        h = fits.open(path, memmap=True)
        names = {x.name.upper(): x for x in h}
        blocks = [("TT", "DATA:CL_00"), ("TE", "DATA:CL_0E"), ("EE", "DATA:CL_EE")]
        rows = []
        for spec, ext in blocks:
            t = names[ext].data
            ell = np.asarray(t["ell"]).astype(int)
            if not np.all(np.diff(ell) == 1):
                sys.exit(f"{ext}: multipoles not consecutive")
            rows += [(spec, l, v) for l, v in zip(ell, np.asarray(t["value"], dtype=float))]
        C = np.asarray(names["COVARIANCE"].data, dtype=np.float64)
        if C.shape != (len(rows), len(rows)):
            sys.exit(f"covariance {C.shape} does not match {len(rows)} data")
        if not np.allclose(C, C.T, rtol=0, atol=1e-12 * np.abs(C).max()):
            sys.exit("covariance not symmetric")
        np.linalg.cholesky(C)  # positive definite
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "camspec_npipe_lite_spectra.txt"), "w") as f:
            f.write("# CamSpec-NPIPE-lite (arXiv:2510.09430): spectrum, ell, D_ell [muK^2], in the order of the covariance\n")
            for s, l, v in rows:
                f.write(f"{s} {l} {v:.12e}\n")
        C.astype("<f4").tofile(os.path.join(OUT, "camspec_npipe_lite_cov.bin"))
        print(f"wrote {len(rows)} multipoles (TT {sum(r[0] == 'TT' for r in rows)}, TE {sum(r[0] == 'TE' for r in rows)}, "
              f"EE {sum(r[0] == 'EE' for r in rows)}) and the covariance to {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
