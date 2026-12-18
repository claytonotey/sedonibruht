# Sedonibruht

Explore the density of twisted sedenion orbits. The desktop viewer is one C++17 file. The browser edition runs locally from a self-contained HTML file.

![A projection of the Veil preset](docs/veil.webp)

## Sedonibruht Web 2.0.1

Open [web/index.html](web/index.html) in a browser. The page contains the program, shader code, CPU worker and thumbnails. HTTPS or localhost enables WebGPU and microphone permission in supported browsers. **System** shows which renderer is running and why it fell back to the CPU, if applicable.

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

## Orbit calculation

The browser samples a 16-dimensional sedenion recurrence. Each visit to a point on the screen adds weight to a histogram. The renderer smooths this density estimate and adjusts exposure as more orbits arrive. For the exact multiplication order, see the [orbit equations and kernel tests](orbit/README.md).

At startup the WebGPU renderer compares six orbit steps with precomputed results. **System → Test orbit step** repeats the check on the current device and displays the maximum error across 96 coordinates. If WebGPU is unavailable or fails its startup check, a CPU worker renders the same view.

## Build and test

Run the following commands from the repository root with Bash, a C++17 compiler and Node.js 20 or newer. No npm packages are required.

```bash
node web/pack.mjs   # Rebuild web/index.html and the CPU worker
bash test.sh        # Check browser and desktop calculations, controls and saved views
```

The host tests check generated kernel arithmetic, simulated GPU commands and the desktop CPU implementation. To run on a GPU, follow the [OpenCL or CUDA instructions](docs/native.md) or open the browser's System panel.
