#===================================================================
# FML: GadgetUtils/PythonWrapper
#
# Builds the python module libGadgetUtils (pybind11): read and write
# GADGET snapshots from python (GadgetReader, GadgetWriter,
# set_particles_from_arrays). Needs pybind11 (pip install pybind11).
# Compiler, library paths and how the options below are used are set
# in ../../Makefile.config. Override for your machine in Makefile.local
# there, or on the command line, e.g. make PYTHON=python3.12
#===================================================================

USE_MPI             ?= false
USE_OMP             ?= false

TARGETS := gadgetutils

include ../../Makefile.config

PYBIND11_INCLUDE ?= $(shell $(PYTHON) -m pybind11 --includes 2>/dev/null)
PYTHON_SUFFIX    ?= $(shell $(PYTHON)-config --extension-suffix 2>/dev/null || echo .so)
PYTHONLIBNAME     = libGadgetUtils$(PYTHON_SUFFIX)

CXXFLAGS    += -fPIC
INC         += $(PYBIND11_INCLUDE)
FML_MODULES := Global GadgetUtils
EXTRA_CLEAN := libGadgetUtils*.so *.pyc __pycache__ test_output_gadget*

OBJS = bindings.o Global.o GadgetUtils.o

.PHONY: gadgetutils test
gadgetutils: $(OBJS)
	@if [ -z "$(PYBIND11_INCLUDE)" ]; then echo "pybind11 not found for $(PYTHON) (pip install pybind11)"; exit 1; fi
	$(CC) -shared $(OPTIONS) $(OBJS) -o $(PYTHONLIBNAME) $(LIB) $(LINK)

test: gadgetutils
	$(PYTHON) python_test.py
