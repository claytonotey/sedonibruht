# Galaxy gravity on WebGPU, OpenCL and CUDA

Two stages follow the adaptive JZ-FMM solver used by Galactic Dynamics 0.12.4. Both run on the interaction lists for the current tree.

| Kernel key | Operation | Lanes per workgroup |
| --- | --- | ---: |
| `galaxy/m2l` | [Translate accepted far cells into local expansions](m2l/README.md) at order 3, 4 or 5 | 64 |
| `galaxy` | Sum softened near pairs and add the inherited point potentials and gradients | 128 |

The host still builds and updates the tree, computes moments, selects cells by the opening criterion, translates local expansions down to the leaves and particles, integrates the forces and handles gas and rendering. The optional patch below records the inputs and native results of both stages. The original application continues to run its own CUDA kernels.

## Run the tests

Run these commands from the top of the kit. The first uses Linux, a C++17 compiler and Node.js. The other two also require their respective GPU runtimes.

```bash
bash apps/galaxy/check.sh
bash apps/galaxy/check.sh opencl
bash apps/galaxy/check.sh cuda
```

The host test compares synchronized C++ executions of the kernel bodies with double-precision sums and derivatives. It exercises uneven leaves of 1 to 32 bodies, masked padding, coincident bodies, zero masses, momentum balance, missing and duplicate indices, order restoration and all three expansion orders. It regenerates both smoke vectors, compares JavaScript and C++ packed inputs, then replays a synthetic capture with three monopoles through both native source bodies. That example checks the combined near and far result against direct gravity. The host test does not compile WGSL or measure device performance.

## Capture a real Galaxy step

Use the original CUDA machine, the dependencies of Galactic Dynamics 0.12.4 and a fresh build directory. Run from the kit root with `GALAXY_SRC` set to the path of the unpacked Galaxy source. The patch only touches the temporary copy.

```bash
galaxy_port="$PWD/apps/galaxy"
work=$(mktemp -d)
cp -R "${GALAXY_SRC:?Set GALAXY_SRC to the 0.12.4 source directory}/." "$work/"
(
  set -e
  cd "$work"
  patch -p1 < "$galaxy_port/capture.patch"
  make -B -j2 NVCCFLAGS="-I$galaxy_port"
  SPIRAL_CAPTURE="$work/captured" ./galaxy --model mw -n 8192 --gas 0 --seed 42 --order 5 --timing 2
)
printf '%s\n' "$work/captured"
```

When `SPIRAL_CAPTURE` is set, the hook synchronizes the stream during the first cold solve. Use a new directory for each run. This adds substantial overhead, so discard the timing. The hook requires a cold, complete list and limits the run to 16,384 bodies. Smaller fixtures work best for interactive replay.

- `m2l.json` holds the first level with accepted far pairs. For each target child, the hook takes all children of the parent's live source cells and removes the child's open row. The remainder is exactly the set accepted at that level, including any per-cell opening caps. No file is produced if all levels open every candidate.
- `near.json` holds all sorted particles, inherited point fields and live leaf rows. Its expected values come from the native leaf pass. Padded slots are zeroed before serialization.

Copy the JSON files to the machine under test. Run from the kit root, substituting the path to that capture directory if needed.

For WebGPU, open `web/index.html`, choose **System → Galaxy file** and select either JSON file. The page validates the input locally and accepts one file at a time up to 32 MiB.

```bash
bash native/replay.sh opencl galaxy "$work/captured/near.json"
bash native/replay.sh opencl galaxy/m2l "$work/captured/m2l.json"
```

Use `cuda` to run the portable CUDA source or `mock` to check both native source bodies on the CPU. Each file includes the stage name, buffers, launch shape, native expected results and a tolerance of 0.00005 scaled by `max(1, abs(expected))`. Different reduction orders, reciprocal square roots and self-term removal can change low bits. A failed comparison near a cancellation deserves inspection.

The importer checks finite inputs, shape, dispatch dimensions, live row bounds and the M2L recurrence and derivative tables. Diagnostic imports also limit each array to 4,194,304 words, near work to 67,108,864 ordered pairs and far work to 131,072 links with at most 4,096 per row. Reduce the capture size if a diagnostic limit is exceeded.

## Use the near pass in C++

Take the sorted `PM` and `Local` records immediately before `LeafLeafPairSummation` in `jz_gravity.cu`. Pass accessible host copies after any interaction list overflow has been resolved. Build with C++17 and `-ldl` on Linux. The default kernel path assumes the process starts at the kit root.

```cpp
#include "native/spiral_gpu.hpp"
#include "apps/galaxy/galaxy.hpp"

template<class PM, class Local>
void update(spiral::Executor& gpu, const spiral::galaxy::ListView& leaves,
            const PM* sorted, Local* field) {
    auto job = spiral::galaxy::pack(leaves, sorted, field);
    auto result = job.run(gpu);
    spiral::galaxy::store_local(result, field, leaves.n);
}
```

Initialize `ListView` with `{n, leafCount, capacity, split, offset, used, link, epsilon, abortStatus}`. The first two tables have `leafCount + 1` entries. Each row starts at `offset[i]` and has `used[i]` valid source-leaf indices. A row must include its own leaf exactly once. Each leaf holds 1 to 32 particles. Positions and the positive Plummer softening length are in kpc. Pass `G*m` as the mass field. Use `job.cpu()` for a scalar comparison.

The result retains sorted order. To obtain accelerations in original order, use `spiral::galaxy::scatter(result, index, rows, n)` with the native sort permutation and initialized `JzRow` records. It negates the gradient and preserves the existing gravitational masses.

## Use the near pass in JavaScript

Load `web/compute.js` and `apps/galaxy/pack.js` as classic scripts. Supply WGSL source from `apps/galaxy/kernel.wgsl` and the same sorted data as C++.

```js
const {device} = await SpiralGPU.connect()
const executor = new SpiralGPU.Executor(device, {galaxy: {code: nearWGSL}})
const job = packGalaxyNear(epsilon, sorted, inherited, split, offset, used, link)
const field = await executor.run('galaxy', job.src, job.outputCount, job.cfg, job.groups)
```

The particle and inherited arrays are flat float arrays with four components per body. Pass `null` as the inherited field to isolate the near contribution. To use a saved JSON file, first load `validate.js` and call `validateGalaxyVector(name, parsed)` before converting its arrays to typed buffers.

## Buffer contract

All three backends use the entry point `spiral_main` and one-dimensional dispatch. Launch up to 65,535 groups, normally one per leaf. Each group continues at a stride equal to the number of groups. Keep the buffers distinct and within device limits.

| Binding | Contents |
| --- | --- |
| 0, float32 input | Sorted `[x, y, z, G*m]` records followed by all inherited `[potential, gradX, gradY, gradZ]` records |
| 1, float32 output | One total `[potential, gradX, gradY, gradZ]` per sorted body |
| 2, uint32 input | `n, leafCount, epsilonBits, capacity` followed by `split, offset, used, link` |

For each listed source with a different particle index, let **d** be source position minus target position and let **r** be the square root of **d** squared plus epsilon squared. Add `-G*m/r` to the potential and `-G*m*d/r³` to the gradient. Distinct particles at identical coordinates still contribute to the potential. The portable kernels skip the self index directly, stripe each listed leaf across lanes, then combine partial sums with compensated addition. Galaxy's CUDA code groups several source leaves and subtracts the self potential after reduction.

Adapted from Jens Stücker's JZ-FMM. See [LICENSE-JZ-FMM](LICENSE-JZ-FMM).
