# Sedonibruht orbit step

The WebGPU renderer and the standalone GPU tests use the same 16-coordinate step from `kernel.wgsl`. This operation matches the canonical twist in Sedonibruht 2.1.8 and 2.1.9.

$$
q' = ((q u) q)\overline{u} + c
$$

Keep the parentheses as written. Both $q$ and $c$ may have all 16 components. The desktop twist uses a unit $u$ with nonzero entries only at indices 0, 1, 8, 9 and 10. The implementation reads those five entries and ignores the rest.

## Batch layout

Pass a batch of independent steps to `spiral_main` in OpenCL, CUDA or WebGPU. Use 64 lanes and round the number of groups up to cover the batch.

| Binding | Data | Length in words |
| --- | --- | --- |
| 0 | Input FP32 records, each containing 16 values of q, 16 of c and 16 of u | 48 × count |
| 1 | Output FP32 records, each containing the 16 values of the next q | 16 × count |
| 2 | Unsigned 32-bit count | 1 |

For repeated iteration in a shader, include the WGSL section before `// END_SED_MATH` and call `sedStep(q,c,u)` locally. The vectors `a`, `b`, `c` and `d` in `Sed` hold consecutive groups of four components starting with the real part. The JS worker can call `sedStep16(q,c,u)`, which overwrites q in place.

## Derivation and verification

The source generator expands the Cayley–Dickson basis products with integer signs. It subtracts the common expression $2\operatorname{Re}(qu)q-\lVert q\rVert^2\overline{u}$ from $(qu)q$ and factors the remaining correction into eleven shared quadratic forms. This keeps the nonassociative terms and removes dense product loops.

Run these checks from the project root.

```bash
node apps/sedonibruht/test.cjs --native sedonibruht-2.1.9.cpp
```

The test compares with direct recursive multiplication, checks the generated sources, and compiles the OpenCL and CUDA expressions as host C++ alongside the original CPU step. It evaluates the scalar WGSL expressions in JS. The separate device tests use `vector.json` for actual GPU dispatches. The tolerance applies to individual steps on the test inputs. Long chaotic trajectories can diverge due to rounding.

After an intentional algebra change, rebuild and verify the generated files.

```bash
node apps/sedonibruht/generate.cjs
node apps/sedonibruht/test.cjs --native sedonibruht-2.1.9.cpp
```
