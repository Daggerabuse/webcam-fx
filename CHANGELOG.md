# Changelog

All notable changes to this project are documented here.

## 0.3.0 - unreleased

### Added

- Windows app: a one-folder PyInstaller build that needs no Python, built by GitHub Actions from version tags and attached to a draft release with its SHA-256.
- First-run model download with retry, a settings window for camera and vanish effect, and `--fetch-models`.
- `--output-window`: a `webcam-fx output` window with only the clean picture, for OBS Window Capture. It never shows the overlay, effect names or debug views. On by default in the Windows app.

### Changed

- The Windows app has no built-in virtual camera, because `pyvirtualcam` is GPL-2.0; the README describes OBS Window Capture of the output window.

### Fixed

- The preview window's X button now quits instead of the window reopening. Closing the output window quits too.

## 0.2.0 - 2026-11-29

### Added

- `lightning-strike`, `afterimage-dash` and `ninja-smoke` vanish effects with matching reverses, drawn procedurally with no image or sound assets.
- `power-up-aura`, `manga-panel` and `petal-storm` vanish effects with matching reverses, also procedural. The manga panel's dot screen and speed lines are built once per resolution, and its cut is crossfaded and brightness-capped.
- `paper-cranes` and `shadow-sink` vanish effects, also procedural, whose reverses replay the vanish exactly.
- An overlay step for vanish effects, so they can draw outside the box around the person.
- Flash limits: one flash per animation, at most three in any second, and a cap on how much a flash brightens the picture.

### Changed

- The `e` key and `--vanish` now cover twelve vanish effects; the new ones sit among the four from 0.1.0 in alphabetical order.

## 0.1.0 - 2026-11-29

### Added

- MVP: threaded camera capture, MediaPipe person segmentation and gesture recognition.
- Online background model that needs no clean plate.
- Debounced gestures: peace sign, thumbs up and fist.
- `disintegrate` and `glitch` effects.
- OBS virtual camera output with a preview-only fallback.
- Per-stage timing, overlay and `--bench`.
- Effect registry: an effect is one module that calls `register()`.
- `e` key to cycle vanish effects, and `--vanish` to choose one at start. The current effect name appears only in the local preview.
- Three vanish effects with matching reverses: `refraction` (heat-haze cloak), `pixel-dissolve` (coarse flickering blocks) and `ink-bleed` (watercolour from the edges inward).
- `echo` trail as an independent toggle (`3` key, `--echo`).
- `--mask-refine`, off by default: motion-aware temporal smoothing and image-guided mask edges.
- Clean-plate mode (`c` key) with countdown, rejection of person, dark and changed frames, re-capture, and the old background kept on failure.
- `--segmenter landscape` for MediaPipe's landscape selfie segmenter.
- `--gesture-v-fallback` for landmark-based peace sign detection, and `--gesture-mirror` for recognition on the mirrored frame.
- CLI flags for the tuning values, listed in `--help` with defaults and ranges.
- `l` key: appends numeric stats to a git-ignored JSONL log. Never image data.
- Per-stage maximum timings, camera delivery statistics and `--camera-format`.
- Background guard against global changes such as a covered lens, with automatic re-learning of a new scene.
- Exposure matching for the background patch behind the person.
- GitHub Actions CI on Windows and Ubuntu running pytest, ruff and mypy.
- README sections for setup, effects, virtual camera, troubleshooting and privacy.

### Changed

- A clean plate is captured at start-up: a countdown, then the empty room. If it fails, continuous learning takes over and the preview says so. `--continuous` skips it; `--bench` skips it unless `--clean-plate` is given.
- `r` switches to continuous learning starting from the current plate, so nothing behind you turns into a blurred guess. Without a plate it still forgets the background.
- Mask dropouts are handled with image evidence: a pixel stays protected while the image shows the person is still there. `--dropout-mode legacy` keeps the old behaviour.
- The exposure gain limit is tightened from 2.0 to 1.5.
- The guard limit scales with room brightness.
- The stats overlay stays off the virtual camera unless `--vcam-overlay` is passed.
- `.gitignore` blocks all common video and image formats and any `recordings/` or `captures/` folder.
- LICENSE names Mete Cem Bulut as the copyright holder.

### Fixed

- Dark or black silhouette from a dark first camera frame, now handled by discarding warm-up frames and dropping a near-black model.
- Shadows around the person no longer darken the hidden patch.
- Dim rooms no longer learn black frames.
- Repeated mask dropouts no longer darken the background with the person's silhouette.
- The background fill no longer reruns every frame while learning is paused.
- MJPG negotiation on DirectShow, which limited 720p to about 10 FPS.
- Ghosted overlay text caused by the shadow pass.
- Guard resets while the person sat in frame during an exposure change.
- Exposure gain applied twice outside the person.
- Stair-stepped edges in the learned background and hide region.
- The virtual camera only ever receives the clean output. The `d` debug views stay in the local preview.
- Shutdown closes every resource even if one close fails or the preview never opened.
- A stalled camera ends the session with an error after 5 s, and the camera is never released during a read.
- A person who moves during a full mask loss is no longer learned into never-seen background after 15 frames.
- One gesture result can no longer count as a held gesture while the recognizer is busy.
- A gesture recognizer error pauses gestures instead of ending the stream.
- Brief camera read failures are retried, and a dead camera is reported with a non-zero exit code.
- Gestures work at low frame rates and with `--gesture-release-s 0`.
- A hidden person stays hidden through a mask dropout.
- A virtual camera failure mid-session no longer stops the preview.
- `refraction` no longer processes the whole frame on real masks.
- `--bench` no longer draws the overlay. README performance numbers are re-measured.
- `--echo --effect echo` starts with echo on instead of toggling it twice.
- `--bench` requires a positive frame count, so `--bench 0` no longer opens the camera.
- `--ring-px` and `--margin-px` are rejected when they round to the same kernel, which stopped exposure matching.
- A thumbs up during a dissolve, or a peace sign during a return, takes effect when the animation finishes.
- Letter keys, including `q`, work with Caps Lock on.
- `fetch_models.py` never rewrites a verified model, and an interrupted download leaves no partial file.
- Flags that have no effect in the chosen mode print a warning.

### Performance

- Effects and the hide region work only inside the box around the person, where a blend can change a pixel.
- Echo and glitch draw on the frame in place once an earlier effect has made its own copy.
- An effect with nothing to hide returns the frame without copying it, a box that covers the whole frame is blended without an extra copy, and `ink-bleed` processes only its box.
- Faster dropout evidence, scene gain and exposure matching in the background model, and one pass for the stage statistics.
- On the generated scene, the heaviest stack (a vanish effect, echo, glitch and the overlay) drops from about 43 ms to 31–33 ms at 720p. With real segmenter masks the boxes are larger and the gain is smaller.
- Re-rendered frames differ from the previous code by at most two 8-bit levels: two only in a few `refraction` pixels, whose warp amplifies a one-level difference, and one elsewhere.
- `effect_box` in the stats log: the part of the frame the vanish effect worked on.
