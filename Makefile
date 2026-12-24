CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic
NVCC     ?= nvcc
NVCCFLAGS ?= -std=c++17 -O2
# Where SLEEF is installed, if the compiler does not already find it.
SLEEF_DIR ?=
BUILD    ?= build

SLEEF_FLAGS := $(if $(SLEEF_DIR),-I$(SLEEF_DIR)/include -L$(SLEEF_DIR)/lib)

.PHONY: all sequential parallel gpu clean
all: sequential parallel gpu
sequential parallel gpu: %: $(BUILD)/%

$(BUILD)/sequential: src/sequential.cpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/parallel: src/parallel.cpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -fopenmp -mavx2 $(SLEEF_FLAGS) $< -lsleef -lm -o $@

$(BUILD)/gpu: src/gpu.cu src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
