"""Digital glitch on the person only: red/blue channel split plus displaced horizontal bands.

Pure image processing; the mask is the only model output it uses.
"""

from typing import cast

import cv2
import numpy as np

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
        h = ctx.mask.shape[0]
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

        split = max(1, round(cfg.split_px * scale))
        glitched = ctx.frame.copy()
        glitched[:, :, 0] = np.roll(ctx.frame[:, :, 0], -split, axis=1)
        glitched[:, :, 2] = np.roll(ctx.frame[:, :, 2], split, axis=1)
        moved_mask = ctx.mask.copy()
        for top, bottom, shift in self._bands:
            glitched[top:bottom] = np.roll(glitched[top:bottom], shift, axis=1)
            moved_mask[top:bottom] = np.roll(ctx.mask[top:bottom], shift, axis=1)
        # Show the glitched image where the person is and where displaced bands land.
        weight = np.maximum(ctx.mask, moved_mask)
        return cast(Image, cv2.blendLinear(glitched, ctx.frame, weight, 1 - weight))


register("glitch", "toggle", lambda config: Glitch(config.glitch))
