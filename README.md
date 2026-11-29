# webcam-fx

[![CI](https://github.com/Daggerabuse/webcam-fx/actions/workflows/ci.yml/badge.svg)](https://github.com/Daggerabuse/webcam-fx/actions/workflows/ci.yml)

Real-time, gesture-driven webcam effects. Make a peace sign and you vanish from your own video, leaving the room behind you. Give a thumbs up and you come back. There are twelve vanish effects, all drawn in code. It runs locally on the CPU and can feed Discord, Zoom, Teams or OBS through a virtual camera.

Inspired by VanishCam by Nicovic17; no code from it is used.

## What it does

- **Vanish effects:** twelve ways to disappear, each with a matching reverse when you return, from drifting particles and watercolour to lightning, paper cranes and a shadow pool. See [Effects](#effects).
- **Learned background:** by default the empty room is captured once as a clean plate; continuous learning, which learns it while you move, is the alternative.
- **Gesture control:** gestures are debounced, so ordinary hand movement should not trigger them.
- **Toggle effects:** an echo trail and a glitch can run on their own or on top of a vanish.
- **Measured performance:** every frame is timed per stage, and `--bench` prints FPS and latency.

## Download for Windows

No Python needed. The virtual camera is not built in; see [Virtual camera from the Windows app](#virtual-camera-from-the-windows-app).

1. From [Releases](https://github.com/Daggerabuse/webcam-fx/releases), download `webcam-fx-VERSION-windows-x64.zip` (about 125 MB; about 310 MB unpacked).
2. Right-click the zip, choose **Extract All**, and keep the whole folder together. Do not run the app from inside the zip.
3. Double-click `webcam-fx.exe`. The first run downloads the models (about 9 MB, needs internet) and checks their SHA-256. The window can take a few seconds to appear, so do not start it twice.
4. Two windows open: `webcam-fx`, the preview with stats and debug views, and `webcam-fx output`, the clean picture for OBS. Step out of frame during the countdown, then see [Keys and gestures](#keys-and-gestures). Keys work in either window. `q`, `Esc` or the X button of either window quits.

To choose the camera or vanish effect, double-click `webcam-fx settings.cmd`; the choice is remembered. For every other option, run `webcam-fx-cli.exe --help` from a terminal.

**How it is built:** the zip is built from the tagged source by the public [release workflow](.github/workflows/release.yml) on GitHub Actions, not on anyone's own computer. Each release links its workflow run.

**Check the download:** compare the output of `Get-FileHash webcam-fx-VERSION-windows-x64.zip` in PowerShell with the `.sha256` file next to the zip. This shows that the file arrived intact; it is not a code signature.

**SmartScreen:** the exe is not code-signed, so Windows may show "Windows protected your PC". If you downloaded it from this repository's Releases page, choose **More info**, then **Run anyway**. Windows 11 with Smart App Control turned on may block it with no override; use the [source install](#install) there. Some antivirus tools also flag unsigned PyInstaller apps.

**Files:** models, settings, the log (`webcam-fx.log`) and the stats log are in `%LOCALAPPDATA%\webcam-fx`. To uninstall, delete that folder and the unzipped one.

### Virtual camera from the Windows app

OBS can turn the `webcam-fx output` window into a camera:

1. Install [OBS Studio](https://obsproject.com/) 26 or newer and start webcam-fx.
2. In OBS, add a **Window Capture** source and pick the **`webcam-fx output`** window, not the `webcam-fx` preview. Fit it to the canvas.
3. In OBS press **Start Virtual Camera**, then select **OBS Virtual Camera** in your call app.

The output window gets what a virtual camera would: never the stats overlay, effect names or the `d` debug views, whatever you press. Don't minimise the webcam-fx output window while capturing: Window Capture usually shows nothing for a minimised window.

## Requirements

For running from source:

- Windows 10 or 11 for live camera use, because the camera is opened through DirectShow. The tests and synthetic mode also run on Ubuntu.
- Python 3.13 and [uv](https://docs.astral.sh/uv/). uv can install the right Python for you.
- A webcam.
- [OBS Studio](https://obsproject.com/) 26 or newer, only for virtual camera output.

## Install

Clone this repository, then from its folder:

```
uv sync --extra vcam                      # omit --extra vcam for preview only
uv run python scripts/fetch_models.py     # one-time model download, hash-checked
```

## Quick start

```
uv run webcam-fx                          # camera 0, preview window
uv run webcam-fx --vcam                   # also send to the virtual camera
```

1. Step out of frame during the 3-second countdown at start-up, and stay out while the overlay shows `clean plate: capturing` (at least 3 seconds). Make sure no mirror or window still shows you. If the room does not clear within 20 seconds, the overlay says the capture failed and the app learns the background continuously instead.
2. Hold a peace sign for a moment, or press `1`, to vanish.
3. Give a thumbs up, or press `1` again, to return.
4. Press `e` to choose a different vanish effect. The app starts on `disintegrate`; `--vanish NAME` picks another.

## Keys and gestures

The preview window must have focus for keys to work. Letter keys also work with Caps Lock on. A peace sign or thumbs up made while the opposite animation is still running takes effect when it finishes.

| Gesture | Key | Action |
|---|---|---|
| Peace sign | `1` | vanish and stay hidden |
| Thumbs up | `1` | reappear |
| Fist | `2` | toggle glitch |
| | `3` | toggle echo trail |
| | `e` | select the next vanish effect, in the order of the [Effects](#effects) table, wrapping round (applies once the current one is idle) |
| | `c` | capture a new clean plate (the old one stays if it fails) |
| | `r` | switch to continuous learning, starting from the current plate; without a plate, forget the background |
| | `d` | cycle view: output, mask, background |
| | `s` | toggle the stats overlay |
| | `l` | append current stats to the stats log |
| | `q` / `Esc` | quit |

## Effects

| Name | Type | What it looks like |
|---|---|---|
| `afterimage-dash` | vanish | a flash, speed lines and fading copies of you, as if you teleported |
| `disintegrate` | vanish | you break into drifting particles |
| `ink-bleed` | vanish | you dissolve from the edges inward, like watercolour |
| `lightning-strike` | vanish | the room darkens, a bolt strikes, and when the light returns you are gone |
| `manga-panel` | vanish | the picture turns into a black-and-white comic panel, and you are gone when the colour returns |
| `ninja-smoke` | vanish | a burst of white smoke covers you and clears to a paper talisman that fades |
| `paper-cranes` | vanish | you break into folded paper cranes that fly off |
| `petal-storm` | vanish | petals swirl in, cover you and scatter to show the empty room |
| `pixel-dissolve` | vanish | you turn into coarse blocks that flicker out |
| `power-up-aura` | vanish | golden flames rise around you and you vanish in a burst of light |
| `refraction` | vanish | you fade out and the room behind you ripples like heat haze, so movement shows faint edges |
| `shadow-sink` | vanish | a shadow pool spreads below you and pulls you down into it |
| `echo` | toggle | fading copies of you follow your movement |
| `glitch` | toggle | colour split and displaced bands on you |

The current effect name appears only in the local preview overlay, never on the virtual camera.

**Flashing light:** `lightning-strike`, `afterimage-dash` and `power-up-aura` flash once per vanish or return. No more than three flashes start in any one second, and a flash raises the average brightness of the picture by at most 40 of 255 levels. `manga-panel` crossfades the whole picture to black and white and back over 0.2 s, with the same brightness cap. If you or your viewers are sensitive to flashing light, use another effect.

## Useful options

Run `uv run webcam-fx --help` for the full list, including every tuning value and its range.

| Flag | Purpose |
|---|---|
| `--vcam` | also send to the virtual camera |
| `--output-window` | also show `webcam-fx output`, a window with only the clean picture, for OBS Window Capture (on by default in the Windows app) |
| `--vanish NAME` | vanish effect selected at start |
| `--echo` | start with the echo trail on |
| `--continuous` | skip the start-up clean plate and learn the background continuously |
| `--camera N` | choose another camera |
| `--width`, `--height`, `--fps` | requested capture mode |
| `--camera-format auto\|mjpg\|yuy2` | camera pixel format |
| `--segmenter general\|landscape` | person segmentation model |
| `--mask-refine` | experimental: steadier mask and cleaner edges, off by default |
| `--gesture-v-fallback` | also detect a peace sign from hand landmarks |
| `--gesture-mirror` | also try recognition on the mirrored frame |
| `--stats-log FILE.jsonl` | where the `l` key writes |
| `--source FILE\|synthetic`, `--bench N` | run on a file or generated scene, headless benchmark |
| `--effect NAME` | keep one effect running, for benchmarks and demos |

## Continuous learning and clean plate

**Clean plate** is the default and the recommended mode. At start-up, step out during the 3-second countdown, and the empty room is averaged for at least 3 seconds and then frozen. Frames with a person, dark frames and changed scenes are rejected. A frozen plate follows exposure but not a moved camera or a large lighting change, so press `c` to capture a new one. If a capture fails, the previous plate stays.

**Continuous learning** takes over when the start-up capture fails, with `--continuous`, or when you press `r`. It keeps learning every pixel that is safely away from you, so it follows gradual lighting changes. After `r` it starts from the current plate. Without a plate, areas the camera has never seen behind you are a blurred guess until you move, which shows as a blurry patch when you sit still.

**Mirrors and reflections:** a mirror, window or glossy surface shows your reflection, which stays visible after you vanish. If it shows you while the plate is captured, the reflection becomes part of the plate. Turn mirrors away or cover them before you start.

## Virtual camera with OBS

1. Install [OBS Studio](https://obsproject.com/) 26 or newer.
2. Run `uv sync --extra vcam`.
3. Run `uv run webcam-fx --vcam`. The console should print `virtual camera: OBS Virtual Camera`.
4. In Discord, Zoom, Teams or OBS, select **OBS Virtual Camera** as the camera.

OBS provides one virtual camera instance, so do not press **Start Virtual Camera** in OBS while webcam-fx is using it. The virtual camera receives clean video without the stats overlay unless you pass `--vcam-overlay`. The `d` debug views appear only in the local preview. If the virtual camera fails mid-session, the preview keeps running and the console says so.

## Troubleshooting

| If you see | Try |
|---|---|
| `no virtual camera backend` | install OBS 26 or newer and close its own virtual camera |
| `model ... not found` | `uv run python scripts/fetch_models.py`, or `webcam-fx-cli.exe --fetch-models` |
| The Windows app cannot download the models | check proxy and firewall, or put the files listed in [models.py](src/webcam_fx/models.py) in `%LOCALAPPDATA%\webcam-fx\models` |
| `camera stalled` or `camera stopped delivering frames` | check the USB connection and whether another app took the camera, then restart |
| About 10 FPS | add light, or use `--camera-format mjpg` |
| Dark patch right after startup | `--warmup-frames 30` |
| Blurry patch behind you when you sit still | capture a clean plate with `c` (the default at start-up) |
| Your silhouette forms in the background | `--dropout-max-frames 900`, or use a clean plate |
| Patch lingers after you leave | `--dropout-diff 30` or `--dropout-max-frames 150` |
| Patch brightness is off after an exposure change | `--gain-max 1.75` |
| Stuck on `paused` in a dim room | `--guard-relative 0.35` |
| Stutter with a high `background` max in the overlay | `--fill-every 30` |
| Stutter with a high `segment` max in the overlay | `--infer-width 480` |
| Gestures fire by accident | `--gesture-min-score 0.8` or `--gesture-hold-s 0.5` |
| Flickering mask edges | try `--mask-refine` |

## Privacy

- Frames are processed locally, in memory. webcam-fx never saves frames, masks or recordings, and never sends them over the network.
- With `--vcam`, the output video goes to the virtual camera on your computer. Any app you select that camera in receives it, and that app's own privacy terms apply.
- The stats log (`webcam-fx-stats.jsonl` by default) holds numbers and short state labels, never image data. It is written only when you press `l`.
- The only network access webcam-fx makes on purpose is the model download: `scripts/fetch_models.py`, `--fetch-models`, or the Windows app on first run.

## Performance

**Live**, measured on an Intel i7-14650HX laptop, CPU only, on 2026-11-24. A 1280x720 MJPG webcam ran at 30 FPS, with a person sitting in front of it. `disintegrate` was hidden, with no toggles, the overlay on and continuous learning. The stats log holds one line, covering 2,437 frames:

| Measure | Value |
|---|---|
| Output | 29.7 FPS (the camera delivered 29.6 FPS, so the camera sets the rate), 1 frame dropped |
| Latency, capture to output | p50 29.9 ms, p95 31.5 ms |
| Stages | segment 4.9 ms, background 10.2 ms, effects 8.6 ms, overlay 2.0 ms, output 2.7 ms |

Other effects and the heavier stacks have not been measured live yet. The live effects time matches a hide box that covers most of the frame, so live masks seem to be larger than the generated one below. The stats log now records this as `effect_box`.

**Generated scene, the six effects that predate the anime-style set**, on the same laptop at 1280x720. The input is a generated scene with a large person. The real models run for their cost, without camera pacing or overlay. At 30 FPS, the frame budget is 33.3 ms.

| Effect | Effect stage | Pipeline p50 | Pipeline p95 |
|---|---|---|---|
| none | 0 ms | 14.5 ms | 16.1 ms |
| `glitch` | 2.4 ms | 17.0 ms | 19.0 ms |
| `disintegrate` | 6.0 ms | 20.7 ms | 22.5 ms |
| `echo` | 2.9 ms | 17.5 ms | 18.7 ms |
| `pixel-dissolve` | 8.5 ms | 23.4 ms | 25.1 ms |
| `ink-bleed` | 8.3 ms | 23.1 ms | 24.7 ms |
| `refraction` | 8.8 ms | 23.9 ms | 25.5 ms |

`refraction` with echo and glitch all on, with the overlay drawn, takes about 31 ms (p95 34 ms), which is roughly 32 FPS. With `pixel-dissolve` it takes about 33 ms. `--mask-refine` adds about 2 ms. These numbers exclude the camera, USB, driver and display, and they have not been measured on a live camera.

**Generated scene, the other eight vanish effects**, on the same laptop at 1280x720 on 2026-11-29: `--bench 600 --vanish NAME --effect NAME`, the effect dissolving and restoring the whole time, and the median of three runs. No camera, overlay or virtual camera, so these are not live measurements. The rows were measured in several sessions and the machine's speed differed between them, so the last column gives the p95 with no effect from the same session, alone and with `--echo`. Compare each row with that column, not with other rows or the table above.

| Effect | Effect stage (mean) | Pipeline p50 / p95 | With `--echo` p50 / p95 | `none` p95, same session |
|---|---|---|---|---|
| `afterimage-dash` | 7.3 ms | 24.5 / 29.8 ms | 26.3 / 34.6 ms | 22.8 / 24.4 ms |
| `lightning-strike` | 7.0 ms | 24.1 / 31.5 ms | 26.5 / 33.8 ms | 22.8 / 24.4 ms |
| `manga-panel` | 7.2 ms | 22.9 / 25.6 ms | 25.0 / 29.2 ms | 16.8 / 19.5 ms |
| `ninja-smoke` | 8.1 ms | 26.1 / 33.9 ms | 28.2 / 37.5 ms | 22.8 / 24.4 ms |
| `paper-cranes` | 8.5 ms | 24.6 / 30.9 ms | 26.1 / 30.4 ms | 19.5 / 21.3 ms |
| `petal-storm` | 6.9 ms | 22.5 / 26.0 ms | 25.1 / 28.8 ms | 17.3 / 19.4 ms |
| `power-up-aura` | 9.6 ms | 25.6 / 29.0 ms | 29.0 / 32.7 ms | 17.3 / 19.4 ms |
| `shadow-sink` | 7.0 ms | 22.0 / 26.0 ms | 23.9 / 27.6 ms | 17.2 / 19.5 ms |

At 30 FPS some frames would be late where p95 is above 33.3 ms: `ninja-smoke`, and `afterimage-dash`, `lightning-strike` and `ninja-smoke` with `--echo`. Those three were measured in the slowest session.

The process ran on the CPU's performance cores. Run as a background process, Windows scheduled it on the efficiency cores, where every stage took about 1.4 times as long.

`--output-window` adds about 0.8 ms per frame for the extra window at 1280x720 (mean `output` stage, `--bench 600 --output-window`, three runs each on 2026-11-29, in a session where the whole pipeline ran slower than in the tables above). Run-to-run differences in the pipeline were larger than that.

## How it works

```
[capture thread] camera -> latest-frame slot (frames are dropped, never queued)
[main loop]      segmentation -> background model -> gesture events -> effects -> outputs
[worker thread]  gesture recognition (newest finished result is used)
```

To add an effect, create a module in `src/webcam_fx/effects/` that calls `register()`, and import it in `effects/__init__.py`.

## Known limits

- Your shadow and reflections in mirrors, windows or glossy surfaces stay visible after you vanish.
- `shadow-sink` does not detect the floor: its pool lies at the bottom of your outline, which is the frame edge when only your upper body is in view.
- Mask quality is limited by the segmentation model, especially on hair and fast motion.
- If the mask loses you completely for more than 300 frames (10 s at 30 FPS), continuous learning can absorb you into the background. It can happen sooner for a part of you the mask loses while it still sees the rest, or where you look like the room around you.
- After you step out, an area never seen before is learned at once if it resembles the room around it. Otherwise it can take up to 300 frames.
- While hidden, you stay hidden through a mask loss as long as the image shows you where the mask last had you. If you move during the loss, you can show after about half a second.
- MediaPipe's Python package runs on the CPU on Windows.

## Development

```
uv sync
uv run pytest          # no camera needed; tests that need model files skip
uv run ruff check
uv run ruff format --check
uv run mypy src
```

To build the Windows app into `dist/webcam-fx` and smoke check it (the check downloads the models):

```
uv sync --no-dev --group build
uv run --no-sync pyinstaller --noconfirm packaging/webcam-fx.spec
powershell -ExecutionPolicy Bypass -File packaging/smoke.ps1 dist/webcam-fx
```

Pushing a `v*` tag that matches the project version runs the release workflow, which creates a draft release.

## How I built this

Built with Claude Code as a coding assistant; I designed the features, tested everything live and made the decisions.

## License

Code: MIT, see [LICENSE](LICENSE). The models are not included. `scripts/fetch_models.py` downloads them from Google's MediaPipe storage, and they are covered by [Google's terms for those models](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter). The optional virtual camera dependency `pyvirtualcam` is GPL-2.0, so a distribution that bundles it must follow GPL-2.0 terms. The Windows app does not include it. The app does include Python, MediaPipe, OpenCV (with FFmpeg, LGPL), NumPy and other third-party software under their own licences, collected in its `licenses` folder.
