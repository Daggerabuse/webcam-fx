"""Refraction cloak: the person is gone, but the room behind them ripples like heat haze.

Only the learned background is warped once hidden, so no pixel of the person is shown.
The ripple is stronger where the mask has just moved, so motion reads as faint edges.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import Box
from webcam_fx.config import RefractionConfig
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # the displacement field is computed at 1/4 resolution
_TAU = 2 * np.pi
_MOTION_DECAY = 0.86  # per frame: how long a moved edge keeps rippling
_ROI_MIN = 0.01  # real masks are slightly above 0 everywhere; a ripple this weak is invisible
_Field = npt.NDArray[np.float32]


class Refraction(RevealEffect):
    name = "refraction"

    def __init__(self, config: RefractionConfig) -> None:
        super().__init__(config.duration_s)
        self._config = config
        self._clock = 0.0
        self._shape: tuple[int, int] | None = None
        self._grid_x: _Field = np.empty((0, 0), np.float32)
        self._grid_y: _Field = np.empty((0, 0), np.float32)
        self._low_x: _Field = np.empty((0, 0), np.float32)
        self._low_y: _Field = np.empty((0, 0), np.float32)
        self._last: Mask | None = None
        self._motion: Mask | None = None
        self._roi: tuple[int, int, int, int] | None = None  # y0, y1, x0, x1
        self._shift_x: _Field = np.empty((0, 0), np.float32)
        self._shift_y: _Field = np.empty((0, 0), np.float32)

    def _plan(self, ctx: FrameContext) -> None:
        self._last = self._motion = None

    def _ensure_grids(self, h: int, w: int) -> None:
        if self._shape == (h, w):
            return
        self._shape = (h, w)
        x, y = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        self._grid_x, self._grid_y = np.meshgrid(x, y)
        lx = (np.arange(max(1, w // _LOW), dtype=np.float32) + 0.5) * _LOW
        ly = (np.arange(max(1, h // _LOW), dtype=np.float32) + 0.5) * _LOW
        self._low_x, self._low_y = np.meshgrid(lx, ly)
        self._last = self._motion = None

    def _prepare(self, ctx: FrameContext, hide: Mask, box: Box | None, progress: float) -> None:
        cfg = self._config
        h, w = ctx.mask.shape
        self._ensure_grids(h, w)
        self._clock += ctx.dt
        lw, lh = max(1, w // _LOW), max(1, h // _LOW)
        small = cv2.resize(ctx.mask, (lw, lh), interpolation=cv2.INTER_AREA)
        last = small if self._last is None else self._last
        held = np.zeros_like(small) if self._motion is None else self._motion
        moved = cv2.GaussianBlur(np.abs(small - last), (9, 9), 0)
        motion = cast(Mask, np.maximum(np.clip(moved * 4, 0, 1), held * _MOTION_DECAY))
        self._last, self._motion = cast(Mask, small), motion

        if box is None:
            self._roi = None
            return
        # The 1/4-scale hide region; outside box it is too weak to ripple anything.
        by0, by1, bx0, bx1 = box
        cover = np.zeros((lh, lw), np.float32)
        cy, cx, ch, cw = by0 // _LOW, bx0 // _LOW, (by1 - by0) // _LOW, (bx1 - bx0) // _LOW
        cover[cy : cy + ch, cx : cx + cw] = cv2.resize(hide, (cw, ch), interpolation=cv2.INTER_AREA)
        columns = np.flatnonzero(cover.max(axis=0) > _ROI_MIN)
        rows = np.flatnonzero(cover.max(axis=1) > _ROI_MIN)
        if not columns.size:
            self._roi = None
            return
        ly0, ly1, lx0, lx1 = int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1
        crop = (slice(ly0, ly1), slice(lx0, lx1))
        y0, y1, x0, x1 = ly0 * _LOW, min(h, ly1 * _LOW), lx0 * _LOW, min(w, lx1 * _LOW)
        self._roi = (y0, y1, x0, x1)

        scale = h / 720
        amp = cfg.amplitude_px * scale * cover[crop] * (1 + cfg.edge_gain * motion[crop])
        wave, rate = cfg.wavelength_px * scale, cfg.speed_hz * self._clock
        gx, gy = self._low_x[crop], self._low_y[crop]
        u = np.sin(_TAU * (gy / wave + rate)) + 0.5 * np.sin(
            _TAU * (gx / (1.7 * wave) + gy / (0.8 * wave) - 1.3 * rate)
        )
        v = np.sin(_TAU * (gx / (1.3 * wave) - 0.8 * rate)) + 0.5 * np.sin(
            _TAU * (gy / (0.6 * wave) + 0.9 * rate)
        )
        size = (x1 - x0, y1 - y0)
        self._shift_x = cast(_Field, cv2.resize((amp * u).astype(np.float32), size))
        self._shift_y = cast(_Field, cv2.resize((amp * v).astype(np.float32), size))

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        return np.float32(1 - progress * progress * (3 - 2 * progress))  # the same everywhere

    def _finish(self, out: Image, progress: float) -> Image:
        # One warp of the composite: the person melts into the haze as the ripple grows.
        if self._roi is None or progress <= 0:
            return out
        y0, y1, x0, x1 = self._roi
        map_x = self._grid_x[y0:y1, x0:x1] + self._shift_x * progress
        map_y = self._grid_y[y0:y1, x0:x1] + self._shift_y * progress
        fixed, frac = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)  # about twice as fast to remap
        out[y0:y1, x0:x1] = cv2.remap(
            out, fixed, frac, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return out


register("refraction", "vanish", lambda config: Refraction(config.refraction))
