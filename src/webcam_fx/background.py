"""Online background model: learns the scene behind the person without a clean-plate step.

Every pixel that is safely outside the person mask updates a running average. Pixels the
person has never uncovered are "unknown" and get filled from the surrounding known colours.
"""

import time
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
from cv2.typing import MatLike

from webcam_fx.boxes import fit, low_box
from webcam_fx.config import BackgroundConfig
from webcam_fx.types import Image, Mask

_SMALL = 4  # mask morphology runs at 1/4 resolution
_FILL = 8  # the unknown-pixel fill is computed at 1/8 resolution
_GUARD = 8  # the global-change guard samples every 8th pixel
_GUARD_MIN = 0.05  # known non-person fraction below which the guard cannot judge
_GAIN_MIN = 50  # ring samples (at 1/4 resolution) needed to re-estimate the gain


def _channel_max(diff: MatLike) -> npt.NDArray[np.float32]:
    """Largest of the three channels per pixel; far faster than .max(axis=2) on small images."""
    d = np.asarray(diff)
    return cast(npt.NDArray[np.float32], np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]))


def scaled_radius(radius_px: int) -> int:
    """The radius in pixels at the 1/_SMALL scale the mask morphology works at."""
    return max(1, radius_px // _SMALL)


def _disc(radius_px: int) -> MatLike:
    """Elliptical structuring element for a full-resolution radius, at 1/_SMALL scale."""
    k = 2 * scaled_radius(radius_px) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


class BackgroundModel:
    def __init__(self, config: BackgroundConfig) -> None:
        self._config = config
        self._frames = 0
        self._bg: npt.NDArray[np.float32] | None = None
        self._known: npt.NDArray[np.uint8] | None = None  # 255 where the background was seen
        self._fill: Image | None = None
        self._changed_since: float | None = None  # start of the current global change
        self._delta = 0.0  # last global difference after gain correction (guard input)
        self._delta_raw = 0.0  # the same before correction, for the overlay
        self._person = False  # a person was in the mask within the last absent_frames
        self._absent = config.absent_frames  # consecutive frames without a person
        # Peak-hold of the 1/4-scale mask, decaying so a full-confidence pixel turns safe
        # on the absent_frames-th empty frame: a mask dropout cannot teach the model the
        # person (live: their silhouette darkened into the "d" view at alpha per frame).
        self._held: npt.NDArray[np.float32] | None = None
        self._decay = config.safe_threshold ** (1 / (config.absent_frames - 0.5))
        self._learned: MatLike | None = None  # pixels the last update learned from
        self._hold_left = 0.0  # seconds until a paused model accepts the new scene
        self._gain = np.ones(3, np.float32)  # per-channel live/stored, see _update_gain
        # 1/4-scale model from when the person arrived: how far the whole scene has moved.
        self._ref: npt.NDArray[np.float32] | None = None
        self._ref_known: npt.NDArray[np.bool_] | None = None
        # Dropout evidence, at 1/4 scale: frames since the mask covered each pixel, and what
        # the pixel looked like then.
        self._age: npt.NDArray[np.uint16] | None = None
        self._last_covered: Image | None = None
        self._protected = 0.0  # fraction of pixels held by image evidence alone
        self._limit = config.guard_threshold  # the guard limit used on the last frame
        # Clean plate: idle | countdown | capturing. A frozen model stays in use meanwhile.
        self._frozen = False
        self._plate = "idle"
        self._plate_request = False
        self._plate_note = ""  # why the last capture failed
        self._plate_t = 0.0  # end of the countdown, then start of the capture
        self._plate_left = 0.0
        self._plate_sum: npt.NDArray[np.float32] | None = None
        self._plate_seed: npt.NDArray[np.float32] | None = None  # first accepted frame, small
        self._plate_count = 0
        self._plate_rejected = 0
        self._plate_clear = 0  # consecutive frames without a person

    @property
    def metrics(self) -> dict[str, object]:
        """Numbers for the stats log. Never pixel data."""
        learning = "paused" if self.paused else "learning"
        return {
            "state": "frozen" if self._frozen else learning,
            "clean_plate": self._plate,
            "plate_frames": self._plate_count,
            "plate_rejected": self._plate_rejected,
            "d_raw": round(self._delta_raw, 2),
            "d_corrected": round(self._delta, 2),
            "guard_limit": round(self._limit, 2),
            "hold_left_s": round(self._hold_left, 2) if self.paused else 0.0,
            "gain": [round(float(g), 3) for g in self._gain],
            "coverage": round(self.coverage, 4),
            "person": self._person,
            "dropout_protected": round(self._protected, 4),
        }

    @property
    def status(self) -> str:
        """Guard state for the overlay; d is what guard_threshold is compared against."""
        d = f"d={self._delta_raw:.0f} raw / {self._delta:.0f} corrected"
        if self._frozen:
            return f"background: frozen clean plate ({d})"
        if not self.paused:
            return f"background: learning ({d})"
        if self._hold_left > 0:
            return f"background: paused ({d}), reset in {self._hold_left:.1f}s"
        return f"background: paused ({d}), resets when you step out"

    def reset(self) -> None:
        """Back to continuous learning: from the frozen plate if there is one, else from scratch."""
        if self._frozen and self._bg is not None:
            # The plate is the best starting point: nothing behind the person is unknown.
            self._frozen = self._plate_request = False
            self._plate, self._plate_note = "idle", ""
            self._plate_sum = self._plate_seed = None
            self._held = self._learned = self._ref = self._ref_known = None
            self._age = self._last_covered = self._changed_since = None
            return
        self._bg = self._known = self._fill = self._changed_since = None
        self._held = self._learned = self._ref = self._ref_known = None
        self._age = self._last_covered = None
        self._frames = 0
        self._gain = np.ones(3, np.float32)
        self._frozen = self._plate_request = False  # back to continuous learning
        self._plate, self._plate_note = "idle", ""
        self._plate_sum = self._plate_seed = None

    def request_clean_plate(self) -> None:
        """Start (or restart) a capture on the next frame; the current model stays in use."""
        self._plate_request = True

    @property
    def plate_status(self) -> str:
        """Overlay line for a running or failed capture; empty otherwise."""
        if self._plate == "countdown":
            return f"clean plate: step out, capturing in {self._plate_left:.1f}s"
        if self._plate == "capturing":
            return (
                f"clean plate: capturing, {self._plate_count} frames, "
                f"{self._plate_rejected} rejected"
            )
        return self._plate_note

    @property
    def coverage(self) -> float:
        """Fraction of pixels whose true background has been observed."""
        return 0.0 if self._known is None else cv2.countNonZero(self._known) / self._known.size

    @property
    def paused(self) -> bool:
        """True while a global change (covered lens, lights) keeps the model from learning."""
        return self._changed_since is not None

    def update(self, frame: Image, mask: Mask, t: float | None = None) -> None:
        """Learn from frame; t is its time in seconds (default: now), for the guard's hold."""
        h, w = mask.shape
        if self._bg is None or self._known is None or self._bg.shape[:2] != (h, w):
            self._bg = np.zeros((h, w, 3), np.float32)
            self._known = np.zeros((h, w), np.uint8)
            self._fill = self._held = self._ref = self._ref_known = None
            self._age = self._last_covered = None
            self._changed_since = None
            self._frozen = False  # a plate of another size is useless
            self._plate = "idle"
            self._plate_sum = self._plate_seed = None
        self._learned = None
        self._frames += 1  # counted while paused too, or a due fill would rerun every frame
        now = time.perf_counter() if t is None else t
        self._step_plate(frame, mask, now)
        if self._frozen:
            self._track_frozen(frame, mask)
            return

        # Grow the person region by a margin before deciding what is safe to learn from.
        small = cv2.resize(mask, (w // _SMALL, h // _SMALL), interpolation=cv2.INTER_LINEAR)
        held, still = self._hold_person(frame, small)
        grown = cv2.dilate(held, _disc(self._config.margin_px))
        # Threshold after a bilinear upsample: a nearest one left 4 px stair steps in the
        # boundary of what was learned when, visible as a stepped outline when hidden.
        up = cv2.resize(
            cv2.convertScaleAbs(grown, alpha=255), (w, h), interpolation=cv2.INTER_LINEAR
        )
        _, safe = cv2.threshold(up, 255 * self._config.safe_threshold, 255, cv2.THRESH_BINARY_INV)
        present = np.any(small >= 0.5) or np.count_nonzero(still) >= _GAIN_MIN
        self._absent = 0 if present else self._absent + 1
        self._person = self._absent < self._config.absent_frames
        self._update_gain(frame, held, grown)

        if self._globally_changed(frame, safe, now):
            return

        first_seen = cv2.bitwise_and(safe, cv2.bitwise_not(self._known))
        seen_before = cv2.bitwise_and(safe, self._known)
        # alpha=1 copies the frame into newly uncovered pixels; a slow average elsewhere
        # follows lighting changes without letting brief mask errors burn in.
        # alpha=1 is a plain copy, and newly uncovered pixels are few: only their box.
        x, y, bw, bh = cv2.boundingRect(first_seen)
        if bw:
            new = (slice(y, y + bh), slice(x, x + bw))
            np.copyto(self._bg[new], frame[new], where=first_seen[new][..., None] > 0)
        cv2.accumulateWeighted(frame, self._bg, self._config.alpha, mask=seen_before)
        cv2.bitwise_or(self._known, safe, dst=self._known)
        self._learned = safe

    def _hold_person(
        self, frame: Image, small: MatLike
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """Peak-hold the 1/4-scale mask and keep pixels the image says are still covered."""
        if self._held is None:
            self._held = small.astype(np.float32)
        else:
            np.maximum(small, self._held * self._decay, out=self._held)
        lh, lw = small.shape
        still = self._still_there(frame[: lh * _SMALL : _SMALL, : lw * _SMALL : _SMALL], small)
        self._held[still] = 1.0
        return self._held, still

    def hide_mask(self, mask: Mask) -> Mask:
        """The mask plus what the dropout hold still counts as person, for hiding them."""
        found = None if self._held is None else low_box(self._held)
        if self._held is None or found is None:
            return mask
        (ly0, ly1, lx0, lx1), (y0, y1, x0, x1) = fit(found, self._held.shape, mask.shape)
        held = cv2.resize(self._held[ly0:ly1, lx0:lx1], (x1 - x0, y1 - y0))
        out = mask.copy()
        np.maximum(mask[y0:y1, x0:x1], held, out=out[y0:y1, x0:x1])
        return out

    def _step_plate(self, frame: Image, mask: Mask, now: float) -> None:
        """Advance a clean-plate capture by one frame."""
        cfg = self._config
        if self._plate_request:
            self._plate_request = False
            self._plate, self._plate_note = "countdown", ""
            self._plate_t = now + cfg.plate_countdown_s
            self._plate_sum = self._plate_seed = None
            self._plate_count = self._plate_rejected = self._plate_clear = 0
        if self._plate == "idle":
            return
        self._plate_clear = 0 if float(mask.max()) >= 0.5 else self._plate_clear + 1
        if self._plate == "countdown":
            self._plate_left = self._plate_t - now
            if self._plate_left > 0:
                return
            self._plate, self._plate_t = "capturing", now
        if self._plate_clear >= cfg.plate_settle_frames and self._plate_usable(frame):
            if self._plate_sum is None:
                self._plate_sum = np.zeros(frame.shape, np.float32)
            cv2.accumulate(frame, self._plate_sum)
            self._plate_count += 1
        else:
            self._plate_rejected += 1
        elapsed = now - self._plate_t
        if elapsed >= cfg.plate_capture_s and self._plate_count >= cfg.plate_min_frames:
            self._commit_plate()
        elif elapsed >= cfg.plate_timeout_s:
            self._plate = "idle"
            self._plate_sum = self._plate_seed = None
            self._plate_note = (
                "clean plate failed: room not clear, kept the old background"
                if self._frozen
                else "clean plate failed: room not clear, using continuous learning"
            )

    def _plate_usable(self, frame: Image) -> bool:
        """Reject dark frames and frames that no longer show the scene the capture began on."""
        h, w = frame.shape[:2]
        size = (max(1, w // _GUARD), max(1, h // _GUARD))
        sample = cv2.resize(frame, size, interpolation=cv2.INTER_NEAREST).astype(np.float32)
        if float(sample.mean()) < self._config.black_level:
            return False
        if self._plate_seed is None:
            self._plate_seed = sample
            return True
        return float(np.abs(sample - self._plate_seed).mean()) <= self._config.guard_threshold

    def _commit_plate(self) -> None:
        assert self._bg is not None and self._known is not None and self._plate_sum is not None
        self._bg[:] = self._plate_sum / self._plate_count
        self._known[:] = 255
        self._fill = self._held = self._ref = self._ref_known = None
        self._age = self._last_covered = self._changed_since = None
        self._gain[:] = 1.0
        self._protected = 0.0
        self._frozen = True
        self._plate = "idle"
        self._plate_sum = self._plate_seed = None

    def _track_frozen(self, frame: Image, mask: Mask) -> None:
        """A frozen plate learns nothing; only its exposure follows the camera."""
        assert self._bg is not None
        h, w = mask.shape
        small = cv2.resize(mask, (w // _SMALL, h // _SMALL), interpolation=cv2.INTER_LINEAR)
        self._person = bool(np.any(small >= 0.5))
        self._hold_person(frame, small)
        lh, lw = small.shape
        step = (slice(0, lh * _SMALL, _SMALL), slice(0, lw * _SMALL, _SMALL))
        far = cv2.dilate(small, _disc(self._config.margin_px)) < self._config.safe_threshold
        if np.count_nonzero(far) < _GAIN_MIN:
            return  # the person fills the frame: hold the last gain
        live, stored = frame[step][far].astype(np.float32), self._bg[step][far]
        gain = self._median_gain(live[::4], stored[::4])
        self._delta_raw = float(np.abs(live - stored).mean())
        self._delta = float(np.abs(live - stored * gain).mean())
        self._gain += self._config.gain_ema * (gain - self._gain)

    def _still_there(self, live: MatLike, mask: MatLike) -> npt.NDArray[np.bool_]:
        """Pixels the mask lost but the image says the person still covers (1/4 scale).

        A known pixel is still covered while it differs from the stored room. A never-seen
        pixel has no room to compare with, so it is covered while it looks as it did when
        the mask last covered it. If the whole mask is gone, a changed pixel may just be the
        person moving, so it is released early only if it matches the known room around it.
        Protection ends after dropout_max_frames either way.
        """
        assert self._known is not None and self._bg is not None
        cfg = self._config
        if cfg.dropout_mode == "legacy":
            return np.zeros(mask.shape, np.bool_)
        # Solid core only: the mask's soft rim also covers room pixels, which look unchanged
        # after the person leaves and would stay protected for the whole maximum hold.
        solid = cv2.erode(
            (mask >= 0.5).astype(np.uint8),
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,  # the default border would keep a rim at the frame edge
        )
        covered = solid > 0
        if self._age is None or self._last_covered is None:
            self._age = np.full(mask.shape, cfg.dropout_max_frames + 1, np.uint16)
            self._last_covered = cast(Image, np.array(live))
        self._age = np.where(
            covered, np.uint16(0), np.minimum(self._age, cfg.dropout_max_frames) + 1
        ).astype(np.uint16)
        pixels = np.ascontiguousarray(live)
        np.copyto(self._last_covered, pixels, where=covered[..., None])
        lost = (self._age > 0) & (self._age <= cfg.dropout_max_frames)
        if self.paused or not lost.any():  # paused: the stored room is not comparable
            self._protected = 0.0
            return np.zeros(mask.shape, np.bool_)
        lh, lw = mask.shape
        known = self._known[: lh * _SMALL : _SMALL, : lw * _SMALL : _SMALL] > 0
        stored = self._bg[: lh * _SMALL : _SMALL, : lw * _SMALL : _SMALL] * self._gain
        now = pixels.astype(np.float32)
        differs = _channel_max(cv2.absdiff(now, stored)) > cfg.dropout_diff
        # Exact on 8-bit pixels: the difference of two integers needs no float.
        unchanged = _channel_max(cv2.absdiff(pixels, self._last_covered)) <= cfg.dropout_diff
        unseen = unchanged
        if not covered.any():
            if known.any():
                if self._fill is None:
                    self._fill = self._compute_fill(cast(Image, cv2.convertScaleAbs(self._bg)))
                fill = self._fill[: lh * _SMALL : _SMALL, : lw * _SMALL : _SMALL] * self._gain
                unseen = unchanged | (_channel_max(cv2.absdiff(now, fill)) > cfg.dropout_diff)
            else:
                unseen = np.ones(mask.shape, np.bool_)  # nothing known to compare with
        still = lost & ((known & differs) | (~known & unseen))
        self._protected = float(np.count_nonzero(still)) / still.size
        return still

    def _update_gain(self, frame: Image, small: MatLike, grown: MatLike) -> None:
        """Track auto-exposure / white balance: live vs stored in a ring around the person.

        The ring lies inside the learning margin, so its stored pixels are as old as the
        patch behind the person; outside the margin the model already follows the camera.
        """
        assert self._known is not None and self._bg is not None
        thr = self._config.safe_threshold
        if not self._person:
            target = np.ones(3, np.float32)  # no person: the whole model tracks live
            self._ref = self._ref_known = None
        else:
            inner = cv2.dilate(small, _disc(self._config.ring_px))
            lh, lw = small.shape
            step = (slice(0, lh * _SMALL, _SMALL), slice(0, lw * _SMALL, _SMALL))
            scene = self._scene_gain(frame[step], grown, step)
            ring = (grown >= thr) & (inner < thr) & (self._known[step] > 0)
            if np.count_nonzero(ring) < _GAIN_MIN:
                return  # too little to measure (person fills the frame): hold
            target = self._median_gain(frame[step][ring], self._bg[step][ring])
            if scene is not None:
                # A shadow only darkens the ring, so the ring may darken the patch no
                # further than the scene away from the person has darkened.
                target = np.maximum(target, np.minimum(scene, 1))
        self._gain += self._config.gain_ema * (target - self._gain)

    def _scene_gain(
        self, live: MatLike, grown: MatLike, step: tuple[slice, slice]
    ) -> npt.NDArray[np.float32] | None:
        """Live vs the model at the person's arrival, away from them; None if unmeasurable."""
        assert self._known is not None and self._bg is not None
        if self._ref is None or self._ref_known is None:
            self._ref, self._ref_known = self._bg[step].copy(), self._known[step] > 0
        far = (grown < self._config.safe_threshold) & self._ref_known
        if np.count_nonzero(far) < _GAIN_MIN:
            self._ref = self._ref_known = None  # retry once more of the scene is known
            return None
        # Every 4th far pixel, picked by index: the same samples as live[far][::4].
        pick = np.flatnonzero(far)[::4]
        return self._median_gain(
            np.asarray(live).reshape(-1, 3)[pick], self._ref.reshape(-1, 3)[pick]
        )

    def _median_gain(self, live: MatLike, stored: MatLike) -> npt.NDArray[np.float32]:
        """Robust per-channel live/stored ratio of Nx3 samples, clamped to gain_max."""
        ratio = (np.float32(1) + live) / (np.float32(1) + stored)
        g = self._config.gain_max
        return cast(npt.NDArray[np.float32], np.clip(np.median(ratio, axis=0), 1 / g, g))

    def _globally_changed(self, frame: Image, safe: MatLike, now: float) -> bool:
        """Whether to skip learning because the frame no longer shows the learned scene."""
        assert self._bg is not None and self._known is not None
        h, w = safe.shape
        size = (max(1, w // _GUARD), max(1, h // _GUARD))

        def sample(img: MatLike) -> MatLike:
            return cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)

        comparable = sample(cv2.bitwise_and(safe, self._known))
        # With too little to compare (start-up, person fills the frame) keep the last verdict.
        if cv2.countNonZero(comparable) >= _GUARD_MIN * comparable.size:
            live, stored = sample(frame).astype(np.float32), sample(self._bg)
            sel = comparable > 0
            # Corrected with a gain measured on these same pixels, not the ring gain: they
            # follow the camera while learning, the ring does not, so the ring gain would
            # over-correct them. A level change is absorbed; a moved camera or a covered
            # lens (gain clamped) is not.
            live, stored = live[sel], stored[sel]
            gain = self._median_gain(live[::4], stored[::4])  # a quarter is plenty
            self._delta_raw = float(np.abs(live - stored).mean())
            self._delta = float(np.abs(live - stored * gain).mean())
            level = float(stored.mean())
            # Relative in dim rooms: the clamped gain hides a black frame from a fixed limit.
            cfg = self._config
            self._limit = min(max(cfg.guard_relative * level, cfg.guard_floor), cfg.guard_threshold)
            if self._delta <= self._limit:
                self._changed_since = None
            elif level < cfg.black_level:
                # The model is a dark frame (camera warm-up, long-covered lens) and the
                # camera now sees a room. Nothing is worth keeping, even with a person here.
                self._forget()
                return False
            elif self._changed_since is None:
                self._changed_since = now
        if self._changed_since is None:
            return False
        self._hold_left = self._config.guard_hold_s - (now - self._changed_since)
        if self._hold_left > 0 or self._person:
            # Never reset with a person in frame: what they cover could not be re-learned
            # and would fall back to the blur. Once they step out, everything is safe and
            # the whole scene is re-learned from that one frame.
            return True
        # The change outlasted the hold, so it is the new scene: forget the old one.
        self._forget()
        return False

    def _forget(self) -> None:
        """Drop the learned scene; the current frame then re-learns every safe pixel."""
        assert self._bg is not None and self._known is not None
        self._bg[:] = 0
        self._known[:] = 0
        self._fill = self._ref = self._ref_known = None
        self._changed_since = None
        self._gain[:] = 1.0

    def estimate(self, match_exposure: bool = False) -> Image:
        """Current background as uint8; unknown pixels are filled from their surroundings.

        match_exposure scales it by the measured gain so it matches the live frame.
        """
        if self._bg is None or self._known is None:
            raise RuntimeError("estimate() called before the first update()")
        out = cast(Image, cv2.convertScaleAbs(self._bg))
        if cv2.countNonZero(self._known) != self._known.size:
            if self._fill is None or self._frames % self._config.fill_every == 0:
                self._fill = self._compute_fill(out)
            cv2.copyTo(self._fill, cv2.bitwise_not(self._known), out)
        if match_exposure:
            # Pixels learned this frame already follow the camera; only the stale ones
            # (behind the person, or all while paused) need the gain. Applied to all, the
            # "d" view showed the person's outline as a patch of different brightness.
            gain = np.diag(self._gain)
            if self._learned is None:
                return cast(Image, cv2.transform(out, gain))
            stale = cv2.bitwise_not(self._learned)
            x, y, bw, bh = cv2.boundingRect(stale)  # the gain is only needed in this box
            if bw:
                region = out[y : y + bh, x : x + bw]
                np.copyto(
                    region,
                    cv2.transform(region, gain),
                    where=stale[y : y + bh, x : x + bw, None] > 0,
                )
        return out

    def _compute_fill(self, bg: Image) -> Image:
        """Blurred extrapolation of known colours into unknown areas (normalised convolution).

        shortcut: a blur, not real inpainting, so large never-seen areas look smooth;
        upgrade to cv2.inpaint or a learned inpainter if that shows in practice.
        """
        assert self._known is not None
        h, w = self._known.shape
        size = (max(1, w // _FILL), max(1, h // _FILL))
        # Unknown pixels are zero in bg, so area-averaging already yields colour * weight.
        colour = cv2.resize(bg, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        weight = cv2.resize(self._known, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        weight /= 255.0
        # Each pass pulls colour one kernel further into the hole; stop once it is covered.
        for _ in range(64):
            if float(weight.min()) > 1e-3:
                break
            hole = weight <= 1e-3
            blurred_c = cv2.blur(colour, (9, 9))
            blurred_w = cv2.blur(weight, (9, 9))
            colour[hole] = blurred_c[hole]
            weight[hole] = blurred_w[hole]
        if float(weight.max()) <= 1e-3:
            return np.zeros_like(bg)  # nothing known yet
        filled = cv2.GaussianBlur(colour / np.maximum(weight, 1e-3)[..., None], (0, 0), 2)
        full = cv2.resize(cv2.convertScaleAbs(filled), (w, h), interpolation=cv2.INTER_LINEAR)
        return cast(Image, full)
