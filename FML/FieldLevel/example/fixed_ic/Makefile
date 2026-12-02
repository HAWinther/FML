# Field-level fit with known initial conditions (README.md).
#   make                 serial
#   make USE_MPI=true    MPI (FFTW slabs; run with mpirun)
USE_MPI  ?= false
USE_OMP  ?= true
USE_FFTW ?= true

TARGETS := fl_fixed_ic
FML_MODULES := Global

include ../../../Makefile.config

fl_fixed_ic: FixedIC.o Global.o
	$(LINK_EXE)
