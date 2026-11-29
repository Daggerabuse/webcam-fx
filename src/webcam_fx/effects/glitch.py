"""Digital glitch on the person only: red/blue channel split plus displaced horizontal bands.

Pure image processing; the mask is the only model output it uses.
"""

import cv2
import numpy as np

from webcam_fx.boxes import WEIGHT_MIN
from webcam_fx.config import GlitchConfig
from webcam_fx.effects.registry import register
from webcam_fx.types import FrameContext, Image


class Glitch:
    name = "glitch"

    def __init__(self, config: GlitchConfig) -> None:
        self._config = config
        self._rng = np.random.default_rng(config.seed)
        self._on = False
        self._frames = 0
        self._bands: list[tuple[int, int, int]] = []  # (top, bottom, shift)

    @property
    def active(self) -> bool:
        return self._on

    def trigger(self, action: str, ctx: FrameContext) -> None:
        if action == "glitch":
            self._on = not self._on

    def render(self, ctx: FrameContext) -> Image:
        if not self._on:
            return ctx.frame
        cfg = self._config
        h, w = ctx.mask.shape
        scale = h / 720
        if self._frames % cfg.hold_frames == 0:
            tops = self._rng.integers(0, h, cfg.bands)
            heights = self._rng.integers(8, 40, cfg.bands) * scale
            shifts = self._rng.integers(-cfg.max_shift_px, cfg.max_shift_px + 1, cfg.bands) * scale
            self._bands = [
                (int(t), int(t + max(1, hh)), int(s))
                for t, hh, s in zip(tops, heights, shifts, strict=True)
            ]
        self._frames += 1

        # Only rows with the person change, and only columns a shift can reach.
        strong = cv2.compare(ctx.mask, WEIGHT_MIN, cv2.CMP_GE)  # type: ignore[call-overload]
        x, y0, bw, bh = cv2.boundingRect(strong)
        if bw == 0:
            return ctx.frame
        split = max(1, round(cfg.split_px * scale))
        reach = 2 * max((abs(s) for *_, s in self._bands), default=0) + split
        x0, x1 = x - reach, x + bw + reach
        if x0 <= 0 or x1 >= w:  # a roll wraps around the frame, so it needs the full width
            x0, x1 = 0, w
        y1 = y0 + bh
        frame, mask = ctx.frame[y0:y1, x0:x1], ctx.mask[y0:y1, x0:x1]
        glitched = frame.copy()
        _roll_into(glitched[:, :, 0], frame[:, :, 0], -split)
        _roll_into(glitched[:, :, 2], frame[:, :, 2], split)
        moved_mask = mask.copy()
        for top, bottom, shift in self._bands:
            t, b = max(top, y0) - y0, min(bottom, y1) - y0
            if t < b:
                glitched[t:b] = np.roll(glitched[t:b], shift, axis=1)
                moved_mask[t:b] = np.roll(mask[t:b], shift, axis=1)
        # Show the glitched image where the person is and where displaced bands land.
        weight = np.maximum(mask, moved_mask)
        out = ctx.frame if ctx.owned else ctx.frame.copy()
        out[y0:y1, x0:x1] = cv2.blendLinear(glitched, frame, weight, 1 - weight)
        return out


def _roll_into(dst: np.ndarray, src: np.ndarray, shift: int) -> None:
    """dst = np.roll(src, shift, axis=1), without np.roll's temporary arrays."""
    s = shift % src.shape[1]
    if s == 0:
        dst[...] = src
        return
    dst[:, s:] = src[:, :-s]
    dst[:, :s] = src[:, -s:]


register("glitch", "toggle", lambda config: Glitch(config.glitch))
