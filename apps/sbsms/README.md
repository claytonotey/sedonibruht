# SBSMS Live 1.2.0 · native and browser FFTs

The three kernels compute the forward complex FFT for each windowed row of one SBSMS analysis tick. They preserve the three 512-sample short windows and the 512, 1024 or 2048-sample tracking window in each view. The 1.2.0 patch keeps the existing decimation, carrier rotation, windowing, mel projection, peak assignment, track fitting and synthesis on the CPU. The browser adapter covers the FFT stage only.

## Native integration on 64-bit Linux

Start at the Spiral compute root containing `native/` and `apps/`. Set `src` to a fresh copy of the 1.2.0 source. The patch updates three source files. Choose a separate build directory to keep the regular binary available for comparison.

```bash
root="$PWD"
src="$HOME/src/sbsms/sbsms-desktop-1.2.0"
git -C "$src" apply --check "$root/apps/sbsms/sbsms-1.2.0.patch" &&
git -C "$src" apply "$root/apps/sbsms/sbsms-1.2.0.patch" &&
cmake -S "$src" -B "$src/build-spiral" -DSPIRAL_COMPUTE_DIR="$root" -DCMAKE_BUILD_TYPE=Release &&
cmake --build "$src/build-spiral" --parallel
```

The SDL2 player uses the same analysis bank as file processing. Set `-DSBSMS_UI=OFF` for file-only CMake builds. For a direct C++17 build of that CLI, use these commands after applying the patch.

```bash
g++ -std=c++17 -O3 -march=native -pthread -DSPIRAL_SBSMS_FFT=1 -I"$root" "$src/main.cpp" -ldl -o "$src/sbsms-spiral"
export SPIRAL_KERNELS="$root/apps"
"$src/sbsms-spiral" "$SBSMS_INPUT" result.wav --stretch 2 --backend auto
```

| Selection | Behavior |
| --- | --- |
| `--backend cpu` | Original SIMD or scalar transforms, the default |
| `--backend opencl` | Require a working OpenCL GPU |
| `--backend cuda` | Require the NVIDIA driver and NVRTC |
| `--backend auto` | Try OpenCL, then CUDA, then the existing CPU path |

`SPIRAL_SBSMS` accepts the same lowercase values. The CLI option takes precedence. The CMake build remembers the original apps directory. Set `SPIRAL_KERNELS` to a trusted local apps directory if the kernels move. A selected GPU compiles the program and checks both impulse separation and phase in every row at initialization. In auto mode a later GPU error reprocesses the original packed packet on CPU and keeps the CPU path for subsequent ticks.

GPU execution is synchronous and sends one packet across the host boundary in each direction. At 360 ticks per second, queue latency can dominate. Compare end-to-end percentage of realtime and live underruns on the target machine before selecting a default. Processing a compressed .sbs file through the existing decoder bypasses spectral analysis.

## Shared data format

| Binding | Buffer |
| --- | --- |
| 0 | Packed source, interleaved real and imaginary float32 words |
| 1 | Separate destination of the same length, natural-order complex bins |
| 2 | uint32 words `[rows, complexCount, offset0, N0, offset1, N1, ...]` |

Offsets count complex samples. Use contiguous, disjoint, complete rows. Omit native trailing alignment padding. All three buffers must be distinct. Each workgroup uses 256 lanes and 16 KiB of shared storage. Submit one group per row. The forward transform uses the negative exponential without normalization. Each input row is already bit-reversed. The packet order within a view is base, moment, derivative and tracking, with all channels contiguous within each.

`packet.hpp` exposes `spiral::sbsms::Packet(channels,specs)` for an existing `WindowLayout`. Its `run` method stages the bank and commits only a completed readback. Callers already holding device buffers can use the shared executor directly with `packet.config()` and its first word as the group count.

## WebGPU

Load `web/compute.js` and `apps/sbsms/packet.js` as classic scripts. Use the following code in an async function on the same origin. Here `samples` contains one complex sinusoid. The dominant bin should be 7.

```js
const {device} = await SpiralGPU.connect();
const response = await fetch('apps/sbsms/kernel.wgsl');
if (!response.ok) throw Error('Missing SBSMS shader');
const gpu = new SpiralGPU.Executor(device, {sbsms:{code:await response.text()}});
const plan = new SBSMSPacket([512]);
const samples = new Float32Array(1024);
for (let t=0;t<512;t++) {
    const angle = 2*Math.PI*7*t/512;
    samples[2*t]=Math.cos(angle);
    samples[2*t+1]=Math.sin(angle);
}
const bins = await plan.run(gpu,plan.pack(samples));
console.log(bins[14],bins[15]); // approximately 512 and 0
```

To process the native layout, call `SBSMSPacket.fromViews(channels, longLengths)` with the ten actual tracking-window sizes. For data from `NativeView::pack`, call `plan.run(gpu,alreadyPacked)` directly. Use `gpu.encode` with resident buffers for repeated GPU stages.

## Tests

From the compute root, run

```bash
node apps/sbsms/test.cjs
g++ -std=c++17 -O2 -pthread apps/sbsms/test.cpp -o /tmp/sbsms-fft-test && /tmp/sbsms-fft-test
g++ -std=c++17 -O2 -pthread -DSBSMS_SOURCE_TEST -I"$src" apps/sbsms/test.cpp -o /tmp/sbsms-fft-source && /tmp/sbsms-fft-source
```

The first two tests cover web packing, a direct DFT fixture, scalar C++ emulation of the OpenCL and CUDA butterfly loops, mixed row sizes and recovery after a simulated readback failure. The source test compares all complex bins in 24 native banks across mappings A, E, F, G, 44.1, 48 and 96 kHz, and mono and stereo. GPU execution and workgroup synchronization require the actual backend. The fixture in `vector.json` is an independent 512-bin DFT of four complex impulses.
