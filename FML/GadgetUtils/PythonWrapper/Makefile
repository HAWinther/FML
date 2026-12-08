#===================================================================
# FML: GadgetUtils/PythonWrapper
#
# Builds the python module libGadgetUtils (pybind11): read and write
# GADGET snapshots from python (GadgetReader, GadgetWriter and, with
# USE_HDF5 = true, GadgetHDF5Reader, GadgetHDF5Writer). See README.
# Needs pybind11 (pip install pybind11) and, for HDF5, the HDF5 C
# library (HDF5_INCLUDE, HDF5_LIB in ../../Makefile.config).
# Compiler, library paths and how the options below are used are set
# in ../../Makefile.config. Override for your machine in Makefile.local
# there, or on the command line, e.g. make PYTHON=python3.12 USE_HDF5=true
#
# make        builds libGadgetUtils<suffix>.so
# make test   builds it and runs python_test.py with the same $(PYTHON)
#===================================================================

USE_MPI             ?= false
USE_OMP             ?= false
USE_HDF5            ?= false

TARGETS := gadgetutils

include ../../Makefile.config

PYBIND11_INCLUDE ?= $(shell $(PYTHON) -m pybind11 --includes 2>/dev/null)
PYTHON_SUFFIX    ?= $(shell $(PYTHON)-config --extension-suffix 2>/dev/null || echo .so)
PYTHONLIBNAME     = libGadgetUtils$(PYTHON_SUFFIX)

override CXXFLAGS += -fPIC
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
