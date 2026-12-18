# Sedonibruht 2.1.9 desktop display

The CPU, CUDA and OpenCL viewers target **20 Hz** and fit the orbit histogram and image texture inside **900 × 900 pixels** by default. The window still opens fullscreen. SDL draws the image at the center of the output and renders the controls, cursor and text at the display's resolution.

| Physical output | Default render grid |
| --- | --- |
| 900 × 900 | 900 × 900 |
| 1920 × 1080 or 3840 × 2160 | 900 × 506 |
| 1080 × 1920 | 506 × 900 |
| 640 × 360 | 640 × 360 |

Auto reads the SDL drawable size in physical pixels and the renderer's reported texture limits. It preserves the aspect ratio to the nearest pixel, never renders above the drawable size and retries at half resolution if a grid allocation fails. It makes no estimate of GPU speed. Check the startup log or the display panel for the actual grid.

The view keeps its cache when a change in output size leaves the grid unchanged. A frozen image stays centered at its existing aspect ratio until sampling resumes. Mouse coordinates use the same image bounds.

## Launch options

Run these from the repository root after building the desktop viewer. The options also work with the CUDA and OpenCL binaries.

    ./sedonibruht --cpu --record=false
    ./sedonibruht --cpu --render-size 1280x720 --fps 30 --record=false
    ./sedonibruht --cpu --render-size native --fps 60 --record=false

The default is **--render-size auto --fps 20**. A custom size is a bounding box in pixels. Each side can be 1–16384 pixels. Native requests the full drawable within the same 16384-pixel storage limit and available texture and memory limits.

**--fps** accepts integers from 10 to 240. The lower bound matches the existing 100 ms movement time step limit. The viewer sleeps only for the unused portion of the frame budget. Compute work, display refresh, and recording can lower the actual rate. Audio acquisition runs separately.

F12 saves the clean image at render-grid resolution. Automatic MKV capture still reads the full SDL output with overlays at up to 20 Hz. Use **--record=false** to avoid that readback. The display settings stay local when restoring a bookmark or playing a tour, including files from 2.1.8. Headless benchmarks and CPU scout sizes keep their own settings.

## Verification

The integrated checks cover the sizing examples, renderer limits, frozen-view centering, frame deadlines, option parsing, rejected values and loading a 2.1.8 snapshot. They run without SDL or a GPU.

    g++ -std=c++17 -O2 -pthread -DSEDONIBRUHT_NO_SDL sedonibruht-2.1.9.cpp -o sedonibruht-scout
    ./sedonibruht-scout --self-test

To check an SDL build interactively, launch with the first command above and compare the reported grid with the table. Freeze with Space, change the window shape and verify that the image stays centered. Resume with Space and check that the grid follows the new aspect ratio.
