# webcam-fx

Real-time, gesture-driven webcam effects with measured latency. Python, MediaPipe and OpenCV; CPU only; everything runs locally and the app makes no network calls.

- **Vanish without a clean plate.** The background behind you is learned while you move, so there is no "step out of the frame" step. The overlay shows how much of it is known.
- **Gestures trigger effects.** Peace sign dissolves you into particles, thumbs up brings you back, a fist toggles a glitch. Gestures are debounced (hold time, release tolerance, cooldown) so they do not fire by accident.
- **Measured, not claimed.** Every frame is timed per stage; `--bench` prints FPS and latency percentiles.
- **Virtual camera output** for Discord, OBS, Zoom or Teams, without the debug overlay.

Status: MVP. The pipeline is verified on synthetic input and a generated clip; live camera and OBS checks are listed in `CHECKLIST.md`.

## Run

```
uv sync --extra vcam                      # omit --extra vcam for preview only
uv run python scripts/fetch_models.py     # one-time model download, hash-checked
uv run webcam-fx                          # camera 0, preview window
uv run webcam-fx --vcam                   # also send to the OBS virtual camera
```

| Gesture | Key | Action |
|---|---|---|
| Peace sign (Victory) | `1` | dissolve into particles and stay hidden |
| Thumbs up | `1` | reassemble |
| Fist | `2` | toggle glitch |
| | `d` | cycle debug view: output, mask, background |
| | `r` | forget the learned background |
| | `c` | capture a clean plate: step out during the countdown; press again to re-capture, `r` returns to continuous learning |
| | `s` | toggle stats overlay |
| | `l` | append current stats to `webcam-fx-stats.jsonl` (numbers only, git-ignored) |
| | `q` / `Esc` | quit |

Other options: `--camera N`, `--width/--height/--fps`, `--source FILE|synthetic`, `--bench N`, `--effect disintegrate|glitch`.

The virtual camera needs [OBS Studio](https://obsproject.com/) installed. If it is missing, the app says so and continues with the preview only.

## How it works

```
[capture thread] camera -> latest-frame slot (frames are dropped, never queued)
[main loop]      segmentation -> background model -> gesture events -> effects -> outputs
[worker thread]  gesture recognition (newest finished result is used)
```

- `sources.py`: camera, video file, synthetic scene, and the threaded latest-frame wrapper.
- `perception.py`: MediaPipe selfie segmentation (mask smoothed over time) and gesture recognition.
- `background.py`: running average of every pixel safely outside the person, a coverage map, and a blurred fill for pixels never seen.
- `gestures.py`: per-frame classifications to one-shot actions.
- `effects/`: `disintegrate` (model mask plus classical particles) and `glitch` (pure image processing).
- `sinks.py`: preview window, virtual camera, null sink for benchmarks.
- `stats.py`: per-stage timers, rolling percentiles, overlay.

## Performance

Measured on an Intel i7-14650HX laptop, CPU only, 1280x720, on 2026-11-13.

| Input | Effect | FPS (throughput) | Latency p50 | p95 | p99 |
|---|---|---|---|---|---|
| Synthetic scene | none | 81.2 | 11.6 ms | 13.5 ms | 14.2 ms |
| Synthetic scene | disintegrate, animating throughout | 51.9 | 18.5 ms | 20.9 ms | 22.2 ms |
| Synthetic scene | glitch | 57.8 | 16.5 ms | 18.6 ms | 20.7 ms |
| Clip of a real photo, person fills half the frame | disintegrate | 42.6 | 20.6 ms | 32.3 ms | 36.5 ms |
| Clip of a real photo | disintegrate + glitch | 38.8 | 22.3 ms | 33.3 ms | 39.6 ms |

Mean stage cost with disintegrate on the synthetic scene: segmentation 5.6 ms, background 3.8 ms, effect 6.5 ms, overlay 0.9 ms. Gesture recognition takes 9 to 17 ms but runs on a worker thread, off the frame's critical path.

What the numbers mean:

- **Latency** is pipeline latency: from the moment the capture call returns a frame to the moment the frame has been handed to the outputs. It excludes the camera sensor, USB, driver and the display. Glass-to-glass latency has not been measured yet.
- **FPS** here is throughput with no camera pacing, so it shows headroom above 30 FPS, not what a 30 FPS camera will deliver.
- The synthetic scene runs the real models for their cost, but takes the mask from ground truth, because no model sees a person in a drawn ellipse.
- No live-camera numbers yet.

Reproduce: `uv run webcam-fx --source synthetic --bench 600 --effect disintegrate`.

## Known limits

- Background pixels you never uncover are a blurred guess, not real inpainting. Move around for a few seconds first.
- Your shadow and reflections stay visible after you vanish.
- Mask quality is limited by the selfie segmentation model (hair, fast motion).
- MediaPipe's Python package runs on the CPU on Windows; the GPU is unused.
- Windows only so far (the camera is opened through DirectShow).

## Development

```
uv run pytest          # no camera needed; model tests skip if models are absent
uv run ruff check
uv run mypy src
```

## Licences

Code: MIT, see `LICENSE`. Models: Apache-2.0, downloaded from Google, see `MODELS.md`. The optional virtual camera dependency `pyvirtualcam` is GPL-2.0; a distribution that bundles it must follow GPL-2.0 terms.

All effects and assets are original and procedural. This project shares no code or assets with other webcam effect apps.
