# Views and navigation paths

Use **Studio** to save a camera position, send a view to another machine, or record motion. The image is regenerated from its parameters when reopened. Preserve a particular rendered frame with **PNG**.

## Browser controls

- **Bookmark** or **Ctrl+D** saves the current view in this browser. There is room for 100 named views. Export important views before clearing browser data. If storage is unavailable, bookmarks last only until this page closes.
- **Copy link** stores the view in the URL fragment. When using a local HTML copy, share the fragment with someone who has the same browser edition. An exported JSON view is easier to move between machines.
- Previous and next view step through up to 128 positions from this session. A burst of edits becomes one history step.
- Start **Record path**, navigate, and stop. Pause, play, adjust speed or scrub the timeline. Editing the view during playback returns control to you. Export the path before starting a new recording or importing a different path.
- Video captures the square canvas as WebM or MP4, depending on the browser encoder. It has no audio, side panels or HUD. Stop recording to download. A renderer change, a change in canvas dimensions or roughly 192 MiB of video also ends the recording. Keep the page active until the download starts.

View files, replay files and shared links omit source media, microphone data, device choices and machine file paths. For an image-based view, choose the original seed image and depth map separately. Imported settings do not activate the microphone.

## Desktop compatibility

| Format | Behavior |
| --- | --- |
| Browser JSON | Saves browser settings, including browser palettes and hidden coordinates. A path also saves sample times. |
| Desktop `.params` | Opens the last bookmark in a 2.1.9-compatible journal, including CPU scout output. |
| Desktop `.replay` | Reads relative-time v1 and sealed v2 recordings. Native history v1 and v2 journals are also accepted. |
| Desktop export | Writes a 2.1.9 bookmark or v2 replay with byte lengths, checksums, and full snapshots at least every 64 states. |

For a native export, build the [desktop application](native.md). Substitute the downloaded filenames.

```bash
./sedonibruht --cpu --record=false --restore view.params
./sedonibruht --cpu --record=false --replay tour.replay
```

Desktop export includes the full 16-dimensional camera axes, position, initial point, twist direction and tangents, color settings, and supported controls. It requests FP32 processing in 16 dimensions and lets the desktop recompute the transverse navigation banks. The four original web palettes map to the closest desktop palettes. Image-based recordings need the browser JSON format because no local file paths are included.

The browser rounds imported desktop iteration limits up to 84, 128, 256 or 512, capped at 512. It samples navigation edits at up to 20 Hz plus final and explicit checkpoints. Playback displays the last due state on each animation frame. It does not interpolate camera bases. Native and browser orbit populations, colors and timing can differ.

Imports are limited to 32 MiB and 12,000 states. The maximum expanded size of a desktop recording is 64 MiB. Unsealed desktop streams and files that fail checksums are rejected. A checksum detects damage and provides no proof of origin.

## Checks

From the repository root, run `node tests/journey.cjs` for the browser-side tests. The optional scout argument adds native restore and import checks.

```bash
make scout
node tests/journey.cjs ./sedonibruht-scout
```

Video tests use a simulated recording API. Actual recording depends on browser support for canvas capture and video encoding.
