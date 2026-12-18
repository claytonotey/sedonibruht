# ReelSort 2.2.6 translation compositor

The WebGPU, OpenCL and CUDA kernels implement the translation pass in `rs_time::Between::draw`. They interpolate confidence-weighted motion vectors within a cell, sample both source planes at sixteenth-pixel coordinates, clamp at image edges, then feather the aligned prediction against the ordinary temporal blend. Integer arithmetic preserves ReelSort's tie rounding. YUV420P, NV12 and BGRA use the same kernel.

The native patch keeps ReelSort's motion estimation, cut detection, adaptive fallback, rotation grid, subband synthesis and texture processing in place. The existing player still handles decode, depth inference, audio and display. The browser entry takes a prepared translation field and two frames.

## Enable the Linux adapter

Run from the Spiral compute root. Set the second path to a clean unpacked ReelSort 2.2.6 tree. The patch updates its motion header and build script. The normal ReelSort dependencies are still required.

```bash
export SPIRAL_ROOT="$PWD"
export SPIRAL_KERNELS="$SPIRAL_ROOT/apps"
cd ~/src/reelsort-2.2.6
git apply --check "$SPIRAL_KERNELS/reelsort/reelsort-2.2.6.patch" &&
git apply "$SPIRAL_KERNELS/reelsort/reelsort-2.2.6.patch" &&
./build.sh all
SPIRAL_REELSORT=opencl ./reelsort
```

For a headless test, build with `./build.sh export` and run `SPIRAL_REELSORT=cuda ./reelsort-retime mu-test`. Leave `SPIRAL_ROOT` set at build time and `SPIRAL_KERNELS` set at runtime. Change `SPIRAL_REELSORT` to `cpu` for the packet reference. Leave it unset for the original compositor. Motion interpolation must be active for the hook to run. The first successful dispatch prints its backend. Device, dispatch or validation failure prints a warning and uses the original compositor on that worker thread.

The adapter currently packs byte planes into floats and synchronously copies each result back to system memory. This preserves subsequent CPU passes. Measure the whole frame time including copies before enabling the adapter by default.

## Run in a browser

Use the compute root as the web server root. Load `web/compute.js` and `apps/reelsort/packet.js` as classic scripts, then run the following in an async function. Replace the sample data with your decoded planes and motion field to process video.

```js
const {device} = await SpiralGPU.connect();
const code = await (await fetch('apps/reelsort/kernel.wgsl')).text();
const gpu = new SpiralGPU.Executor(device, {reelsort: {code}});
const y = await composeReelSort(gpu,
  new Uint8Array([0,40,80,120,160,200,110,32,11,42,98,70]),
  new Uint8Array([100,200,90,150,240,60,25,2,21,152,213,199]),
  [43,-21,219,4, -7,11,108,1],
  {width:6, height:2, lanes:1, scale:2, cell:8, t:77, timeMix:53});
console.log(y);
```

The helper packs adjacent byte channels and splits channels into smaller batches when necessary to meet the device's storage binding limit. If a single channel exceeds that limit or the one-dimensional dispatch limit it rejects the frame.

## Packet layout

| Binding | Format |
|---|---|
| 0 | Float32 values containing two consecutive, tight, row-major planes of integer samples in 0 through 255, followed by the motion cells |
| 1 | Float32 output for one plane, with the same sample convention |
| 2 | Seven uint32 values in order, `[width,height,lanes,scale,cell,t,timeMix]` |

Use 256 lanes per group and ceil(width × height / 256) groups. Width and height measure this plane. Lanes count interleaved bytes per pixel and can be 1, 2 or 4. Scale is the number of luma pixels per plane pixel along an axis, either 1 or 2. Cell width is a power of two of at least 8 in luma pixels. The motion grid spans ceil(width × scale / cell) by ceil(height × scale / cell).

Each row-major cell is `[dx16,dy16,mix,slices]`. Convert the ReelSort MotionMap cell's x and y from pixels to sixteenths by multiplying by 16. The internal Shift values already use this unit. Components range from −65535 through 65535. Confidence runs from 0 through 256. Slices is 1 for fixed motion, 4 for subdivided 8-pixel luma cells, and 2 for larger subdivided cells.

For phase p, t is round(256p). The alternate temporal weight timeMix is round(128 × (1 − cos(πp))) with adaptive fallback enabled. Otherwise it equals t.

## Verify

From the Spiral compute root, the first command runs the CPU checks. The second compares every channel with the original source using a temporary copy of the header with its test members visible. The third also requires an actual OpenCL device. Replace `opencl` with `cuda` to check CUDA. The explicit device tests fail on a missing runtime. Node.js enables the browser packing tests.

```bash
bash apps/reelsort/check.sh
bash apps/reelsort/check.sh ~/src/reelsort-2.2.6
bash apps/reelsort/check.sh ~/src/reelsort-2.2.6 opencl
```

`pixel.inc` supplies the CPU reference and both native GPU entry points. Run `bash apps/reelsort/bake.sh` after editing it and keep the WGSL code in sync.
