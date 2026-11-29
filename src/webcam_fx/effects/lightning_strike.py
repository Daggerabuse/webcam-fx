"""Lightning strike: the room darkens, a bolt hits, and when the light returns you are gone."""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.config import LightningStrikeConfig
from webcam_fx.effects.flash import MAX_RISE, FlashingEffect
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import ramp
from webcam_fx.types import FrameContext, Image

_LOW = 4  # the glow is drawn and blurred at 1/4 resolution
_DARK = 0.45  # share of the light taken away before the strike
_GLOW = (1.6, 1.2, 1.0)  # blue-violet, BGR


class LightningStrike(FlashingEffect):
    name = "lightning-strike"
    flash_at = 0.45

    def __init__(self, config: LightningStrikeConfig) -> None:
        super().__init__(config.duration_s)
        self._rng = np.random.default_rng(config.seed)
        self._bolts: list[npt.NDArray[np.int32]] = []

    def _plan(self, ctx: FrameContext) -> None:
        super()._plan(ctx)
        h, w = ctx.mask.shape
        y0, y1, x0, x1 = self._anchor
        end = np.array([(x0 + x1) / 2, max(y0 + 0.15 * (y1 - y0), 0.2 * h)])
        start = np.array([end[0] + self._rng.uniform(-0.15, 0.15) * w, 0.0])
        trunk = self._jagged(start, end, 0.09 * w)
        middle = trunk[len(trunk) // 2].astype(float)
        side = middle + [self._rng.choice([-1, 1]) * 0.12 * w, 0.18 * h]
        self._bolts = [trunk, self._jagged(middle, side, 0.04 * w)]

    def _jagged(
        self, start: npt.NDArray[np.float64], end: npt.NDArray[np.float64], spread: float
    ) -> npt.NDArray[np.int32]:
        """A polyline from start to end by repeated midpoint displacement."""
        points = np.array([start, end], float)
        for _ in range(6):
            middle = (points[:-1] + points[1:]) / 2
            middle[:, 0] += self._rng.uniform(-spread, spread, len(middle))
            joined = np.empty((len(points) + len(middle), 2))
            joined[0::2], joined[1::2] = points, middle
            points, spread = joined, spread / 2
        return points.astype(np.int32)

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        return np.float32(1 - ramp(progress, self.flash_at - 0.02, self.flash_at + 0.02))

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        dark = ramp(progress, 0.0, 0.3) * (1 - ramp(progress, 0.6, 1.0))
        if dark <= 0:
            return out
        # A new array, so drawing on it below cannot touch the camera's frame.
        out = cast(Image, cv2.convertScaleAbs(out, alpha=1 - _DARK * dark))
        pulse = self._pulse(ctx, progress)
        if pulse > 0:
            out = cast(Image, cv2.convertScaleAbs(out, beta=MAX_RISE * 0.75 * pulse))
            self._draw_bolt(out, pulse)
        return self._capped(out)

    def _draw_bolt(self, out: Image, pulse: float) -> None:
        h, w = out.shape[:2]
        scale = h / 720
        glow = np.zeros((h // _LOW, w // _LOW), np.uint8)
        low = [bolt // _LOW for bolt in self._bolts]
        cv2.polylines(glow, low, False, 255, max(1, round(4 * scale)))
        big = cv2.resize(cv2.GaussianBlur(glow, (0, 0), max(1.0, 4 * scale)), (w, h))
        x, y, bw, bh = cv2.boundingRect(big)
        if bw:
            part = big[y : y + bh, x : x + bw]
            colour = cv2.merge([cv2.convertScaleAbs(part, alpha=g * pulse) for g in _GLOW])
            out[y : y + bh, x : x + bw] = cv2.add(out[y : y + bh, x : x + bw], colour)
        core = max(1, round(4 * scale * pulse))
        cv2.polylines(out, self._bolts, False, (255, 245, 240), core, cv2.LINE_AA)


register("lightning-strike", "vanish", lambda config: LightningStrike(config.lightning_strike))
