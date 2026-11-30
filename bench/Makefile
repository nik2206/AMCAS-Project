# B7a microbenchmark for the GB10 (compute capability 12.1).
NVCC ?= nvcc
ARCH ?= sm_121
aliasing: aliasing.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -lineinfo -o $@ $<
clean:
	rm -f aliasing
