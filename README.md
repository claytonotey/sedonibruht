# Sedonibruht

Explore the density of twisted sedenion orbits. The desktop viewer is one C++17 file. The browser edition runs locally from a self-contained HTML file, including when served from Spiral.

![A projection of the Veil preset](docs/veil.webp)

## Sedonibruht Web 2.0.0

Open [web/index.html](web/index.html) in a browser. The page contains the program, shader code, CPU worker and thumbnails. On Spiral the same file runs in your browser. HTTPS or localhost enables WebGPU and microphone permission in supported browsers. **System** shows which renderer is running and why it fell back to the CPU, if applicable.

Every device renders a **900 × 900** square. The page scales it to fit the available space. Resizing, fullscreen, zooming the page or changing pixel density leaves the grid and accumulated image intact. PNG export is always 900 × 900.

The target is **20 Hz**. The GPU adjusts the number of candidates per frame using measured completion time. The CPU worker budgets sampling time around the cost of drawing the image. A slower system can accumulate fewer candidates per second or present fewer frames per second. The readout under the image shows both rates. Scene settings and the orbit step limit stay the same across devices.

### First flight

Choose **Veil** and let the structure emerge. Press **Space** to freeze the candidate population. Turn the view with a right drag and try **Y** to change the palette. Press **Space** again to keep sampling. Press **?** for the full key list.

| Side panel | Controls | Shortcuts |
| --- | --- | --- |
| Scenes | Four web scenes, eight desktop presets, previous and next view, freeze, bookmark, PNG | F1–F8 select desktop presets. Shift+R resets the scene. |
| View | [Camera, flight, twist and symmetry](docs/flight.md) | Left drag pans, right drag turns, middle drag rolls, wheel zooms. W/S, A/D and Q/E fly. Hold Shift for fine motion. R changes to Twist. |
| Orbits | Parameter plane, source, horizon, initial point, slices, depth sweep, image and depth map | 3–8 cycle settings. K sets the initial point from the camera. End focuses on it. F9 sweeps depth. |
| Color | Twelve measures, ten palettes, five axes, shading, exposure, random recipes | T, Y and U cycle the measure, palette and axis. F selects a knob. Brackets turn it. |
| Audio | [Microphone or local file, pitch analysis, spectrogram and color response](docs/audio.md) | G toggles the spectrogram. B toggles note labels. N cycles the mapping. |
| Studio | [Bookmarks, links, import, export, path recording, replay and video](docs/journey.md) | Ctrl+D bookmarks a view. Ctrl+Shift+D records a path. Ctrl+S saves a PNG. |
| System | Renderer, work per frame, readouts and WebGPU checks | H and M toggle navigation and memory. I cycles navigation details. |

Use Alt+1 through Alt+6 to select the six control groups. Backslash hides or restores both panels. On smaller screens open **Scenes** or **Controls** from the top bar. Drag to pan and pinch to zoom. Buttons and selectors are available for shortcuts reserved by the browser.

### Differences from desktop

- The browser can trace 84, 128, 256 or 512 iterations. The density continues to build while the view is still. Freezing and editing reuses up to 262,144 recent candidates. Desktop can retain a much larger population on disk. Sampling, exposure and floating-point differences can change the appearance.
- Image sampling uses a 512 × 512 distribution. Supply a depth map to use depth weighting. Local images and audio stay on your machine and are omitted from shared links and saved views.
- Browser JSON preserves browser settings. Desktop exports map web palettes to their nearest native equivalents. Save image-based views in browser format and reopen the source images separately.
- Video uses the browser's encoder to capture the square without audio or overlays. Video and microphone access are opt-in.

## Desktop 2.1.9

The desktop application retains its own SDL display defaults. See [display sizing and overrides](docs/native-defaults.md) and [builds, controls and recording](docs/native.md). These examples disable automatic MKV capture.

```bash
make opencl && ./sedonibruht-opencl --opencl --record=false
make cuda && ./sedonibruht-cuda --cuda --record=false
make cpu && ./sedonibruht --cpu --record=false
```

## What runs on each backend

The browser traces the 16-coordinate recurrence, replays qualifying trajectories into atomic histograms, smooths the density, estimates exposure and draws the image on the GPU. One frame is submitted at a time. The CPU worker uses a reduced coordinate set when the chosen plane and twist stay inside it. Both paths render a finite-horizon estimate. Use System to test the shared kernels with reference vectors.

The following computational stages have WebGPU, OpenCL and CUDA implementations. The other applications keep their own controls and execution loops. Their optional patches target the versions shown and are included under `apps/`. Each linked guide includes integration commands.

| Project | Shared stage | Native integration |
| --- | --- | --- |
| [Sedonibruht 2.1.9](apps/sedonibruht/README.md) | Canonical twist in 16 coordinates | Original optimized desktop backends and a shared reference for the browser recurrence |
| [SBSMS Live 1.2.0](apps/sbsms/README.md) | Mixed 512, 1024 and 2048 point forward FFTs | Optional analysis bank patch. Tracking and synthesis stay on the CPU. |
| [ReelSort 2.2.6](apps/reelsort/README.md) | Confidence-weighted translation and frame interpolation | Optional compositor patch. Motion estimation, rotation and decode stay in ReelSort. |
| [Galaxy 0.12.4](apps/galaxy/README.md) | Softened near interactions and [orders 3–5 multipole-to-local translation](apps/galaxy/m2l/README.md) | Capture and replay on real interaction lists. The live tree and simulation still need CUDA. |

### Reuse a kernel

The three implementations of each stage agree on buffer layouts, workgroup size and numerical tolerances. Each uses separate input, output and configuration buffers. No native device handle crosses into browser code. Use the [native C++17 executor](native/README.md) for OpenCL or CUDA, or include these classic scripts from the repository root for WebGPU.

```html
<script src="web/compute.js"></script>
<script src="web/registry.js"></script>
<script type="module">
  const {device} = await SpiralGPU.connect();
  const gpu = new SpiralGPU.Executor(device, kernelRegistry);
  for (const name of Object.keys(kernelRegistry)) {
    console.log(name, await gpu.verify(name));
  }
</script>
```

Use `gpu.run(name, inputFloat32, outputCount, configUint32, groups)` with the per-application packet helpers for host arrays. Use `await gpu.encode(name, encoder, srcBuffer, dstBuffer, cfgBuffer, groups)` to keep data in device buffers across passes. The caller submits the command buffer. See [web/compute.js](web/compute.js).

## Build and test

From the repository root, use Node.js 20 or newer, Bash and a C++17 compiler. There are no npm dependencies.

```bash
node web/pack.mjs       # Regenerate index.html, engine.js and registry.js
bash test.sh            # Host references, simulated drivers and native self-tests
bash native/check.sh opencl
bash native/check.sh cuda
```

The last two commands require the selected GPU runtime. Run either independently. In the browser, choose **System → Test five kernels** to compare 1,212 output values against the same reference data. Appending `?checks` to the page URL runs the checks at startup. **Galaxy file** accepts a local JSON diagnostic from the Galaxy capture patch. The page never uploads the file.

Host tests include the generated orbit arithmetic, packed inputs, rendering controls, and CPU execution of both native kernel source bodies. They cannot verify GPU shader compilation or sustained performance. Tests in this release were run on the host and CPU browser fallback. Hardware checks are included for the target machine.

The Galaxy routines adapt Jens Stücker's JZ-FMM. See the [upstream MIT notice](apps/galaxy/LICENSE-JZ-FMM).
