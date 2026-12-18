# Native Spiral kernels

Use the C++17 header on 64-bit Linux. It loads only the selected driver at runtime. No Python, containers or SDK headers are needed by the executor itself.

* OpenCL uses the ICD loader and a vendor GPU runtime with an OpenCL C 1.2 compiler. Enumeration skips CPU devices.
* CUDA uses the NVIDIA driver and NVRTC with its matching builtins. The executor asks the compiler which virtual architectures it supports and chooses the highest compatible with the device. The driver must accept the compiler's PTX version.

Run the checks from the repository root. They use Bash, Node.js and a C++17 compiler. No npm modules are required.

```bash
bash native/check.sh opencl
bash native/check.sh cuda
```

Run either command independently. An optional last argument chooses the zero-based GPU index for that driver. A missing GPU, a compile failure or an incorrect result returns a nonzero exit code. Each check first exercises the driver on a small affine transform, then compares all five kernel outputs with the same vectors as the browser tests. Those fixture checks use absolute tolerances.

On machines without a GPU, run `bash native/check.sh mock`. Two simulated libraries check the host calls, resource lifetimes and caches. A separate CPU harness compiles the actual OpenCL and CUDA kernel bodies as C++ and runs their workgroups with one pthread per lane. This requires up to 256 threads. It tests formulas and indexing but cannot verify driver compilation, scheduling or hardware performance.

## Replay a capture

Pass a JSON file with `src`, `cfg`, `expected`, `groups`, `lanes` and `tolerance` in the format used by the matching app's `vector.json`. Use `opencl`, `cuda` or `mock` and one of `sedonibruht`, `sbsms`, `reelsort`, `galaxy` or `galaxy/m2l`. For example, after capturing a small Galaxy run, compare the GPU results by running

```bash
bash native/replay.sh opencl galaxy capture/near.json
bash native/replay.sh cuda galaxy/m2l capture/m2l.json
```

The script validates the packet before dispatch and prints the maximum absolute error. Galaxy capture comparisons allow `tolerance * max(1, abs(expected))` per output because forces and derivatives span multiple scales. Other comparisons use absolute error. The imported packet is data only. Kernel paths are fixed. Only use captures you trust for diagnostics. CLI imports are capped at 128 MiB of JSON and may be further limited by the application layout.

## Native use

Build your application with `g++ -std=c++17 -O3 -I./native ... -pthread -ldl`. Create one executor and keep it alive across launches. This example runs one 512-point SBSMS impulse transform with the current directory set to the repository root.

```cpp
#include "spiral_gpu.hpp"
#include <array>
#include <iostream>

int main() try {
    spiral::Executor gpu(spiral::Backend::OpenCL);
    std::array<float,1024> src{}, dst{};
    const std::uint32_t cfg[] = {1,512,0,512};
    src[0] = 1;
    gpu.run("apps/sbsms/kernel", src.data(), src.size(),
            dst.data(), dst.size(), cfg, 4, 1, 256);
    std::cout << gpu.name() << "  DC = " << dst[0] << '\n';
    return dst[0] == 1 ? 0 : 1;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
```

Choose `spiral::Backend::CUDA` to compile the corresponding CUDA source. Pass a trusted path stem without an extension. The executor appends `.cl` or `.cu` and caches the compiled program by stem. Recreate the executor when kernel code changes. The three buffer lengths count 32-bit elements. The last two parameters are the number of groups and lanes per group. The kernel must write the full result. Use the application packet adapters to enforce shape, offsets and launch geometry. The low-level executor cannot validate kernel-specific configuration words.

Host calls block until the result is available and reuse growing device allocations. Run them on a worker thread when input deadlines matter. An executor serializes its own launches. Separate executors have independent caches and allocations. Device errors are exceptions and never silently change backends.

## Device buffers

* OpenCL users can construct `spiral::Executor gpu(spiral::OpenCLBinding{context,device,queue})` with a borrowed in-order queue. Keep all three handles alive for its lifetime. For an owned context, `gpu.opencl_binding()` returns the borrowed handles. Call `gpu.run_opencl(stem, srcMem, dstMem, cfgMem, groups, lanes)` with three distinct `cl_mem` buffers in that context. The call finishes the queue before returning.
* CUDA users can call `gpu.run_cuda(stem, srcAddress, dstAddress, cfgAddress, groups, lanes, stream)` with 64-bit device addresses and an optional CUDA stream. The allocations and stream must belong to the selected device's primary context. The executor pushes and restores that context and synchronizes the supplied stream. It does not reset the GPU.

All device-buffer calls borrow existing allocations. The caller provides valid contiguous storage, synchronization with other queues, and correct configuration. Each API retains its own handles. Portable packets share layouts and numerical meaning across APIs. A browser cannot dereference a native GPU address.
