"""Afterimage dash: a flash, speed lines and fading copies of you, as if you teleported.

The copies come from a snapshot taken when the animation starts. It is held only in
memory and dropped when the animation ends.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.config import AfterimageDashConfig
from webcam_fx.effects.flash import MAX_RISE, FlashingEffect
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import ramp, writable
from webcam_fx.types import FrameContext, Image, Mask

_COPIES = 3
_LINES = 28
_TINT = (255, 225, 200)  # pale blue, BGR, mixed into the copies


class AfterimageDash(FlashingEffect):
    name = "afterimage-dash"
    flash_at = 0.25

    def __init__(self, config: AfterimageDashConfig) -> None:
        super().__init__(config.duration_s)
        self._rng = np.random.default_rng(config.seed)
        self._snapshot: tuple[Image, Mask] | None = None  # the person, cropped to the anchor
        self._lines: npt.NDArray[np.float64] = np.zeros((0, 3))  # x, y, length, all 0..1
        self._side = 1  # 1 dashes right, -1 left

    def _plan(self, ctx: FrameContext) -> None:
        super()._plan(ctx)
        y0, y1, x0, x1 = self._anchor
        self._side = 1 if x0 + x1 < ctx.mask.shape[1] else -1  # towards the roomier side
        mask = ctx.mask[y0:y1, x0:x1]
        self._snapshot = None
        if float(mask.max()) >= 0.5:
            crop = ctx.frame[y0:y1, x0:x1]
            person = cv2.addWeighted(crop, 0.6, np.full_like(crop, _TINT), 0.4, 0)
            self._snapshot = cast(Image, person), mask.copy()
        self._lines = self._rng.random((_LINES, 3))

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        return np.float32(1 - ramp(progress, self.flash_at - 0.03, self.flash_at + 0.03))

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        if not 0 < progress < 1:
            self._snapshot = None
            return out
        pulse = self._pulse(ctx, progress)
        copies = ramp(progress, 0.1, 0.25) * (1 - ramp(progress, 0.45, 0.9))
        lines = ramp(progress, 0.15, 0.25) * (1 - ramp(progress, 0.4, 0.7))
        if copies <= 0 and lines <= 0 and pulse <= 0:
            return out
        out = writable(ctx, out)
        if copies > 0 and self._snapshot is not None:
            self._draw_copies(out, copies, ramp(progress, 0.15, 0.8))
        if lines > 0:
            self._draw_lines(out, lines, progress)
        if pulse > 0:
            out = cast(Image, cv2.convertScaleAbs(out, beta=MAX_RISE * pulse))
        return self._capped(out)

    def _draw_copies(self, out: Image, strength: float, travel: float) -> None:
        assert self._snapshot is not None
        image, mask = self._snapshot
        w = out.shape[1]
        y0, y1, x0, x1 = self._anchor
        reach = 0.3 * w * (1 - (1 - travel) ** 2)
        for k in range(_COPIES, 0, -1):  # the farthest copy is the faintest
            left = x0 + round(self._side * reach * k / _COPIES)
            a, b = max(left, 0), min(left + (x1 - x0), w)
            if a >= b:
                continue
            weight = mask[:, a - left : b - left] * np.float32(strength * 0.7 * (1.25 - 0.25 * k))
            region = out[y0:y1, a:b]
            region[:] = cv2.blendLinear(image[:, a - left : b - left], region, weight, 1 - weight)

    def _draw_lines(self, out: Image, strength: float, progress: float) -> None:
        h, w = out.shape[:2]
        y0, y1, x0, x1 = self._anchor
        centre = (x0 + x1) / 2
        thickness = max(1, round(3 * h / 720))
        layer = np.zeros((y1 - y0, w), np.uint8)
        for fx, fy, flen in self._lines:
            length = (0.08 + 0.22 * flen) * w
            # Lines trail behind the dash and stream along it.
            head = centre + self._side * ((fx - 0.6) * 0.5 * w + progress * 0.5 * w)
            y = int(fy * (y1 - y0 - 1))
            tail = int(head - self._side * length)
            cv2.line(layer, (tail, y), (int(head), y), round(255 * strength), thickness)
        region = out[y0:y1]
        region[:] = cv2.add(region, cv2.merge([layer, layer, layer]))


register("afterimage-dash", "vanish", lambda config: AfterimageDash(config.afterimage_dash))
