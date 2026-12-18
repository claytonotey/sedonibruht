# Sedonibruht 2.1.9 on Linux

Run these commands from the repository root. Each build uses the same C++17 source file and produces a separate executable.

## CPU scout

With GNU Make and a C++17 compiler, run the integrated self-tests and compare two views of the same 8,192 candidates.

```bash
make test
printf '%s\n' 'preview 8192' 'keep' 'u 20 1 0 0 1' 'preview' 'quit' | ./sedonibruht-scout --scout scout-run
```

The first preview uses the starting parameters. The second applies a 20° twist along the normalized sum of e₁ and e₁₀. Open the two BMPs in `scout-run/` to compare them. Each has a matching `.params` file. The directory also contains a replay and a TSV manifest.

For an interactive prompt, run `make scout && ./sedonibruht-scout --scout scout-run`. Type `help` for commands. Only `preview` and `refine` render images.

## Desktop

The [display settings](native-defaults.md) default to a 20 Hz target and a render grid no larger than 900 × 900. For example, `--render-size 1280x720 --fps 30` increases both limits.

Install SDL2 development files and pkg-config. Check that `pkg-config --modversion sdl2` prints a version. To run on the CPU without recording video, use

```bash
make cpu && ./sedonibruht --cpu --record=false
```

## OpenCL

Install SDL2, pkg-config, MagickWand development files, OpenCL headers, the OpenCL ICD loader and a GPU driver with an OpenCL runtime. The GPU must support OpenCL C 1.2, `cl_khr_int64_base_atomics` and workgroups of 256 for the color statistics kernels.

```bash
make opencl && make test-opencl
./sedonibruht-opencl --opencl --record=false
```

The test runs shared self-checks, then explicitly selects OpenCL, compiles the kernels and generates and replays orbits without opening a window. Check the device name and the eight-view timing report. The `--self-test` flag alone skips OpenCL. To check color and presentation in the viewer, press Y to switch palettes, freeze with Space and adjust Twist with R and the wheel.

On a multi-GPU computer, use `make test-opencl GPU=amd` and launch with `--opencl --gpu amd`. Choices are `any`, `intel`, `amd` and `nvidia`. Explicit `--opencl` makes device selection errors visible and prevents automatic CPU fallback.

The GPU handles candidate generation, retained orbit replay, visibility probes, five histogram channels and pixel shading. The host handles frame contrast, audio modulation and transfer to SDL. To sample an image, append `--seed-image FILE`. An optional `--depth-map FILE` uses white for near points.

## CUDA

The NVIDIA build also needs the CUDA toolkit, a compatible NVIDIA driver and ImageMagick's MagickWand development files. It targets the local GPU by default. Run the GPU checks before opening the viewer.

```bash
make cuda && ./sedonibruht-cuda --self-test --cuda
./sedonibruht-cuda --cuda --record=false
```

On hybrid graphics laptops, add `--host-display` to stage display frames through host memory while keeping CUDA computation. Use `--transfer-stats` to inspect transfers.

## First flight

| Action | Control |
| --- | --- |
| Show controls or return to the view | Tab |
| Pan, turn, roll and zoom in View mode | Left drag, right drag, middle drag and wheel |
| Fly forward or back, sideways, down or up | W/S, A/D, Q/E. Hold Shift for fine motion. |
| Keep the same candidate population while editing | Space |
| Switch between View and Twist | R |
| Adjust twist strength and direction in Twist mode | Wheel for strength, right drag and horizontal middle drag for direction |
| Cycle the measure, palette and color axis | T, Y and U |
| Save a screenshot or bookmark | F12 or Ctrl+D |

## Storage and playback

Desktop sessions record MKV video by default using FFmpeg. Navigation replays are independent. Pass `--record=false --session-replay=false` to turn off both automatic recordings. The navigation history still updates.

The working directory holds recordings, history and bookmarks by default. Use `--record-dir PATH` for video and `--cache-dir PATH` for the temporary orbit cache. The disk cache limit defaults to 8,192 MiB. Set `--disk-cache-mb 0` for RAM only.

Use `--restore sedonibruht-bookmarks.txt` to open the latest bookmark, or supply a scout `.params` file. If the restored state is frozen, press Space to resume sampling. Use `--replay FILE` to follow a recorded session. The renderer regenerates the density locally from the saved parameters.
