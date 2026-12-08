# Citation audit, 8 December 2026

Scope: the 90 commits in `3d63d15..53433dd2` (since the [20 November audit](CITATION_AUDIT_2026-11-20.md)) and, for named
methods, the whole library. Two scans, both repeatable:

1. Every arXiv ID and DOI cited in `FML/` (headers, sources, module READMEs; test fixtures and data excluded) against
   `FML/REFERENCES.md` and the book (`references.bib`, chapters).
2. About 60 named methods (TreePM, Philox, k-d tree, Hu–Sawicki, FKP, NFW, interlacing, ...) against the module that
   implements each: does it cite the method's paper?

Every reference added was checked against its arXiv or DOI page; the Philox paper is cited without a DOI, which could
not be confirmed. Adding a citation does not change any implementation or validation claim.

## Results

| | Before | After |
|---|---|---|
| arXiv IDs / DOIs cited in the code that are in `REFERENCES.md` | 132 of 196 | 215 of 218 (the 3 left are in the development backlog only) |
| Named methods with no citation in the implementing module | 17 | 0 |

## Methods that had no citation in the code that implements them

| Method | Module | Added |
|---|---|---|
| Philox counter-based generator | `RandomGenerator/CounterBasedRandom.h` | Salmon, Moraes, Dror & Shaw (2011), SC '11; Random123 |
| k-d tree | `KDTree/KDTree.h` | Bentley (1975) |
| P3M, TreePM, octree | `ShortRangeGravity`, `TreePMCode` | Hockney & Eastwood (1988); Bagla (2002); Bode, Ostriker & Xu (2000); Barnes & Hut (1986); GADGET-2 (2005), GADGET-4 (2021) |
| GADGET file formats | `GadgetUtils` | GADGET-2, GADGET-4 |
| f(R) Hu–Sawicki, chameleon screening | `MultigridSolver/FofrSolver.h`, `SimulationCode/MODELS.md` | Hu & Sawicki (2007); Khoury & Weltman (2004) |
| DGP (both branches) | `MultigridSolver/DGPSolver.h`, `Cosmology/Background`, `MODELS.md` | Dvali, Gabadadze & Porrati (2000); Deffayet (2001) |
| Symmetron | `MultigridSolver/SymmetronSolver.h`, `MODELS.md` | Hinterbichler & Khoury (2010) |
| NFW profile | `HaloModel` | Navarro, Frenk & White (1997) |
| FKP weights, BAO reconstruction | `Survey` | Feldman, Kaiser & Peacock (1994); Eisenstein et al. (2007); Padmanabhan et al. (2012) |
| Interlacing | `Interpolation/ParticleGridInterpolation.h` | Hockney & Eastwood; Sefusatti et al. (2016) |
| Local and non-local f_NL | `RandomFields/NonLocalGaussianRandomField.h` | Komatsu & Spergel (2001); Scoccimarro et al. (2012) |
| HMC | `MCMC/HMC.h`, `FieldLevel` | Duane et al. (1987); Neal (2011) |
| Watershed voids | `Triangulation` | Platen, van de Weygaert & Jones (2007); Neyrinck (2008) |
| FastPM stepping | `StepFromBigBang` | Feng, Chu, Seljak & McDonald (2016) |
| HEALPix maps | `SimulationCode` | Górski et al. (2005) |
| Sod shock tube | `SPH` | Sod (1978) |
| Correlation estimators | `PairCounting` (DOI only) | named: Vargas-Magaña et al. (2013) |

## The index

`REFERENCES.md` had no rows for the modified-gravity models, the cosmological likelihoods, the MCMC samplers or the
infrastructure above. New rows: modified gravity and screening; Einstein–Boltzmann ingredients cited in the code;
TreePMCode; primordial non-Gaussianity; no-wiggle splits, IR resummation and kernels in time; glass loads,
reconstruction and StepFromBigBang; density split, marked correlations and HEALPix; MCMC samplers; cosmological
likelihoods (DESI DR1/DR2, BOSS, eBOSS, Planck 2018 and PR4, ACT DR6, Pantheon+, DES-SN5YR, DES-Dovekie); random
numbers, k-d trees and file formats. Existing rows extended: short-range forces, survey multipoles, tessellation,
baryonification/HOD. Further papers already cited in the code are listed under "Recent additions".

## The book

The bibliography already had most of these papers. Added and cited: Deffayet (2001, chapter 10), Komatsu & Spergel
(2001, chapter 20), Bagla (2002), Bode et al. (2000), Barnes & Hut (1986) and GADGET-4 (chapter 23), Sod (1978,
chapter 26), Platen et al. (2007) with Neyrinck (2008, chapter 30); Hockney & Eastwood (1988) is now also cited in
chapter 23. The book builds without undefined references.

## The website

The same references were added to the website pages that describe the methods (in the page's "Method references"
section where it has one, otherwise where the method is introduced): `other` (k-d tree), `shortrange` and `treepm`
(P3M, TreePM, octree, GADGET-2/4), `fileutils` (GADGET formats), `nbodycode`, `cosmology`, `multigridsolver` and `amr`
(the gravity models), `nbodycode` (HEALPix), `halomodel` (NFW), `survey` (FKP, reconstruction), `interpol` and
`corrfunc` (interlacing, pair-count estimators), `randomfield` (local f_NL), `watershed` (Platen; ZOBOV), `hydro`
(Sod). A check of all 29 references against code, book and website finds each in all three.

## Not changed

Modules that only mention a method implemented elsewhere (e.g. "COLA" in FieldLevel, "FoF" in HOD) point to the
implementing module and were left alone. Standard numerics (Runge–Kutta, Gauss–Legendre) get no citation.
