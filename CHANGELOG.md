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

## 0.1.0 - 2026-11-13

### Added

- MVP: threaded camera capture, MediaPipe person segmentation and gesture recognition.
- Online background model that needs no clean plate.
- Debounced gestures: peace sign, thumbs up and fist.
- `disintegrate` and `glitch` effects.
- OBS virtual camera output with a preview-only fallback.
- Per-stage timing, overlay and `--bench`.
