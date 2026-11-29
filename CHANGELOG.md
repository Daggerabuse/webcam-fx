# Changelog

All notable changes to this project are documented here.

## Unreleased

### Added

- Effect registry: an effect is one module that calls `register()`.
- `e` key to cycle vanish effects, and `--vanish` to choose one at start. The current effect name appears only in the local preview.
- Three vanish effects with matching reverses: `refraction` (heat-haze cloak), `pixel-dissolve` (coarse flickering blocks) and `ink-bleed` (watercolour from the edges inward).
- `echo` trail as an independent toggle (`3` key, `--echo`).
- `--mask-refine`, off by default: motion-aware temporal smoothing and image-guided mask edges.
- Optional clean-plate mode (`c` key, `--clean-plate`) with countdown, rejection of person, dark and changed frames, re-capture, and the old background kept on failure.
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

### Known issues

- `--echo --effect echo` toggles echo twice, so it starts off.
- `--bench 0` is treated as no benchmark and can open the real camera. A negative value crashes.
- `--ring-px` and `--margin-px` can pass validation yet round to the same kernel, which stops exposure matching.
- A thumbs up during a dissolve is ignored and must be repeated after the cooldown.
- Caps Lock disables the letter keys, including `q`. `Esc` still quits.
- An interrupted `fetch_models.py` rewrite can leave a truncated model file.
- Some flags silently do nothing in certain modes: `--vcam-overlay` without `--vcam`, `--refine-*` without `--mask-refine`, `--mask-ema` with it, `--gesture-v-score` without the fallback or below `--gesture-min-score`, and capture flags with `--source`.

## 0.1.0 - 2026-11-13

### Added

- MVP: threaded camera capture, MediaPipe person segmentation and gesture recognition.
- Online background model that needs no clean plate.
- Debounced gestures: peace sign, thumbs up and fist.
- `disintegrate` and `glitch` effects.
- OBS virtual camera output with a preview-only fallback.
- Per-stage timing, overlay and `--bench`.
