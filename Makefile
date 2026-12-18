# GNU Make. The scout and its self-tests need only a C++17 toolchain.
CXX ?= g++
NVCC ?= nvcc
PKG_CONFIG ?= pkg-config
CUDA_ARCH ?= native
GPU ?= any
OPENCL_LIBS ?= -lOpenCL
CXXFLAGS ?= -O3 -march=native -ffp-contract=fast
SRC := sedonibruht-2.1.9.cpp

.PHONY: cpu cuda opencl scout test test-opencl clean
cpu: sedonibruht
cuda: sedonibruht-cuda
opencl: sedonibruht-opencl
scout: sedonibruht-scout

sedonibruht: $(SRC) Makefile
	@$(PKG_CONFIG) --print-errors --exists sdl2
	$(CXX) -std=c++17 -pthread $(CPPFLAGS) $(CXXFLAGS) $< -o $@ \
	    $(LDFLAGS) $$($(PKG_CONFIG) --cflags --libs sdl2) $(LDLIBS)

sedonibruht-cuda: $(SRC) Makefile
	@$(PKG_CONFIG) --print-errors --exists sdl2 MagickWand
	$(NVCC) -x cu -std=c++17 -O3 -arch=$(CUDA_ARCH) -DUSE_IMAGE \
	    --forward-unknown-to-host-compiler \
	    -Xcompiler=-O3,-march=native,-pthread,-ffp-contract=fast \
	    $(CPPFLAGS) $(NVCCFLAGS) $< -o $@ \
	    $(LDFLAGS) $$($(PKG_CONFIG) --cflags --libs sdl2 MagickWand) $(LDLIBS)

sedonibruht-opencl: $(SRC) Makefile
	@$(PKG_CONFIG) --print-errors --exists sdl2 MagickWand
	$(CXX) -std=c++17 -pthread -DUSE_OPENCL -DUSE_IMAGE $(CPPFLAGS) $(CXXFLAGS) \
	    $(OPENCL_CFLAGS) $< -o $@ $(LDFLAGS) \
	    $$($(PKG_CONFIG) --cflags --libs sdl2 MagickWand) $(OPENCL_LIBS) $(LDLIBS)

sedonibruht-scout: $(SRC) Makefile
	$(CXX) -std=c++17 -pthread -DSEDONIBRUHT_NO_SDL $(CPPFLAGS) $(CXXFLAGS) \
	    $< -o $@ $(LDFLAGS) $(LDLIBS)

test: sedonibruht-scout
	./sedonibruht-scout --self-test

# The integrated self-tests skip OpenCL. Request a device explicitly to
# make GPU discovery or kernel compilation failures fail the smoke test.
test-opencl: sedonibruht-opencl
	@case "$(GPU)" in any|amd|intel|nvidia) ;; *) echo "Use GPU=any, amd, intel or nvidia" >&2; exit 2 ;; esac
	./sedonibruht-opencl --self-test
	./sedonibruht-opencl --opencl --gpu "$(GPU)" --headless --disk-cache-mb 0 \
	    --seeds 65536 --active 8192 --frames 8

clean:
	$(RM) sedonibruht sedonibruht-cuda sedonibruht-opencl sedonibruht-scout
