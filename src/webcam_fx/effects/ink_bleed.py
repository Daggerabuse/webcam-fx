"""Ink bleed: the person dissolves from the edges inward, like watercolour into paper.

The front follows the distance to the mask edge, roughened with soft noise. Along it the
image blurs and darkens slightly, the way pigment pools at the rim of a wet patch.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import Box
from webcam_fx.config import InkBleedConfig
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect, Visible
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # the front is computed at 1/4 resolution
_PIGMENT = 0.8  # brightness of the pooled pigment on the front


class InkBleed(RevealEffect):
    name = "ink-bleed"

    def __init__(self, config: InkBleedConfig) -> None:
        super().__init__(config.duration_s)
        self._config = config
        self._rng = np.random.default_rng(config.seed)
        self._noise: npt.NDArray[np.float32] | None = None
        self._band: Mask | None = None

    def _plan(self, ctx: FrameContext) -> None:
        h, w = ctx.mask.shape
        size = (max(1, w // _LOW), max(1, h // _LOW))
        broad = self._rng.random((size[1] // 16 + 2, size[0] // 16 + 2), dtype=np.float32)
        fine = self._rng.random((size[1] // 5 + 2, size[0] // 5 + 2), dtype=np.float32)
        noise = 0.7 * cv2.resize(broad, size, interpolation=cv2.INTER_CUBIC) + 0.3 * cv2.resize(
            fine, size, interpolation=cv2.INTER_CUBIC
        )
        self._noise = np.clip(noise, 0, 1).astype(np.float32)

    def _visible(self, ctx: FrameContext, progress: float) -> Mask:
        h, w = ctx.mask.shape
        size = (max(1, w // _LOW), max(1, h // _LOW))
        if self._noise is None or self._noise.shape != size[::-1]:
            self._plan(ctx)
        assert self._noise is not None
        small = cv2.resize(ctx.mask, size, interpolation=cv2.INTER_AREA)
        distance = cv2.distanceTransform((small >= 0.5).astype(np.uint8), cv2.DIST_L2, 3)
        depth = distance / max(float(distance.max()), 1.0)
        # Square root: the body's thin parts and rim go early, the core holds out longest.
        field = np.clip(
            np.sqrt(depth) + self._config.roughness * (self._noise - 0.5) * (depth > 0), 0, 1
        )
        soft = self._config.softness
        front = progress * (1 + 2 * soft) - soft
        ramp = np.clip((field - front) / (2 * soft) + 0.5, 0, 1)
        if progress <= 0:
            ramp = np.ones_like(ramp)
        elif progress >= 1:
            ramp = np.zeros_like(ramp)
        visible = ramp * ramp * (3 - 2 * ramp)
        self._band = cast(Mask, (4 * visible * (1 - visible) * (small > 0.1)).astype(np.float32))
        return cast(Mask, cv2.resize(visible.astype(np.float32), (w, h)))

    def _person(self, ctx: FrameContext, visible: Visible, progress: float, box: Box) -> Image:
        """The frame in box, with the pooled pigment drawn along the front."""
        by0, by1, bx0, bx1 = box
        person = ctx.frame[by0:by1, bx0:bx1]
        if self._band is None or not 0 < progress < 1:
            return person
        columns = np.flatnonzero(self._band.max(axis=0) > 0)
        rows = np.flatnonzero(self._band.max(axis=1) > 0)
        if not columns.size:
            return person
        # Only the box around the wet front is processed.
        ly0, ly1, lx0, lx1 = int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1
        h, w = ctx.mask.shape
        y0, y1, x0, x1 = ly0 * _LOW, min(h, ly1 * _LOW), lx0 * _LOW, min(w, lx1 * _LOW)
        # The part of the front inside box; the front lies within box unless the box fell back.
        iy0, iy1, ix0, ix1 = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
        if iy0 >= iy1 or ix0 >= ix1:
            return person
        size = (x1 - x0, y1 - y0)
        crop = ctx.frame[y0:y1, x0:x1]
        tiny = cv2.resize(crop, (lx1 - lx0, ly1 - ly0), interpolation=cv2.INTER_AREA)
        wet = cv2.convertScaleAbs(cv2.GaussianBlur(tiny, (0, 0), 2.0), alpha=_PIGMENT)
        wet = cv2.resize(wet, size, interpolation=cv2.INTER_LINEAR)
        band = cv2.resize(self._band[ly0:ly1, lx0:lx1], size)
        front = cv2.blendLinear(wet, crop, band, 1 - band)
        out = person.copy()
        out[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0] = front[
            iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0
        ]
        return out


register("ink-bleed", "vanish", lambda config: InkBleed(config.ink_bleed))
