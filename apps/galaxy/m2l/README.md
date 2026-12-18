# Galaxy Plummer multipole-to-local translation

This stage converts **accepted far interactions** on one Galaxy 0.12.4 tree level into target local expansions. Each input target starts with the coefficients inherited from its parent. A source contributes only to the target rows that reference it. Empty rows retain their inherited values.

The kernel uses the 3D Cartesian terms of JZ-FMM at order 3, 4 or 5, with 20, 35 or 56 coefficients per cell. It performs the normalized Plummer radial derivatives, Tausch recurrence and triangular moment contraction. It follows the power-of-two normalization, factorial weights, target signs and normal-float underflow cutoff in `vendor/jzfmm/multipoles.cuh`. The summed order of contributions from multiple cells can differ from the warp implementation. See [LICENSE](LICENSE) for the upstream attribution.

## Use with a native level

Supply level geometry in kpc, gravitational mass moments already scaled to each source cell, and inherited local coefficients at the target scale. Call `spiral::m2l::fromBounds(lo, hi, coeff, order)` to derive the normalized cell from min/max arrays. Both `lo` and `hi` are `std::array<float,3>`. The coefficient pointer must contain at least the width for the requested order.

```cpp
#include "native/spiral_gpu.hpp"
#include "apps/galaxy/m2l/m2l.hpp"

std::vector<float> translate(spiral::Executor& gpu,
                             const spiral::m2l::Problem& level) {
    auto batch=spiral::m2l::pack(level);
    return batch.run(gpu);
}
```

Fill `level.order`, `level.epsilon`, `level.sources`, `level.targets`, `level.offsets` and `level.links`. The latter two arrays encode row boundaries and source-cell indices in CSR order. In the original traversal, these are the interactions selected by `interact_now`, distinct from the cells opened for further descent. The caller retains responsibility for the opening decisions, source moments, L2L translation and integration. Do not reapply this stage to a target that already received those same far interactions.

## Buffer layout

Launch up to 65,535 groups with 64 lanes each. Groups continue over further rows at a stride of the dispatch size. In a browser use `min(targetCount, device.limits.maxComputeWorkgroupsPerDimension)` and respect the device's storage-buffer limits. Pack each input once per change to its geometry, coefficients or connectivity.

- Binding 0 holds contiguous float records. Sources precede targets. Each record consists of center x, y, z, integer exponent represented as a float, then all coefficients in JZ order.
- Binding 1 receives one float record of local coefficients per target, without a geometry prefix. The coefficient index for powers x, y, z of total degree d is `d*(d+1)*(d+2)/6 + z*(2*d+3-z)/2 + y`.
- Binding 2 holds unsigned words. The first six are order, source count, target count, epsilon float bits, width and link count. The next arrays hold target-count-plus-one offsets, then the source indices. The host packer appends eight words per coefficient and the triangular derivative lookup. The eight words encode degree, reciprocal factorial-product float bits, two predecessor indices, axis, multiplicity minus one, number of admissible moments and absolute word offset of their derivative indices.

Use the packer for validation. The shader expects trusted packed data. For an independent numerical comparison, `reference(level)` evaluates the derivatives in double precision by enumerating like-axis pairings.

## Tests

Run in this directory.

```bash
g++ -O2 -std=c++17 -pthread test.cpp -o /tmp/spiral-m2l
/tmp/spiral-m2l
/tmp/spiral-m2l --vector > /tmp/m2l-vector.json
cmp /tmp/m2l-vector.json vector.json
```

The host test emulates the native CUDA kernel body using 64 synchronized CPU threads. It covers all orders, multiple and empty rows, nonzero inherited coefficients, repeated groups, a monopole gradient and malformed CSR input. The fixture tests order 5 with two far cells.

To run on a real GPU, compile once and choose an installed runtime.

```bash
g++ -O2 -std=c++17 -pthread -DTEST_SPIRAL_DEVICE test.cpp -ldl -o /tmp/spiral-m2l-device
/tmp/spiral-m2l-device --opencl
/tmp/spiral-m2l-device --cuda
```


## Browser input

Load `pack.js` as a classic script. Use `packGalaxyM2L(order, epsilon, sources, targets, offsets, links)` with the same cell data as C++. Each input cell has `center` (three floats), `exponent` (integer) and `coeff` (the normalized coefficients). The return object has `src`, `cfg`, `outputCount`, `groups` and `lanes` for the WebGPU executor. Register the shader source from this folder under your chosen kernel name.

Run `node test.cjs` to verify that the JavaScript packer matches the C++ fixture exactly, and to check the table bounds for all orders.
