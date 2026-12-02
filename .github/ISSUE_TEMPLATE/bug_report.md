---
name: Bug report
about: Something crashes, fails to build or gives wrong results
labels: bug
---

**What happened**
<!-- What went wrong, and what you expected instead. For wrong results: how do you know they are wrong
(analytic result, reference code, a previous version, ...)? -->

**How to reproduce**
<!-- The smallest example that shows the problem: the program or test, and the parameterfile if there is one.
Paste the command you ran. -->

**Output**
<!-- The error message or the relevant part of the log -->

```
```

**Setup**
- FML branch and commit (`git rev-parse --short HEAD`):
- Operating system:
- Compiler and version:
- MPI implementation and number of MPI tasks / OpenMP threads:
- Options in `Makefile.local` (e.g. `USE_HDF5`, `SINGLE_PRECISION_FFTW`):

**Anything else**
<!-- Does it happen with 1 MPI task too? Did it work in an earlier version? -->
