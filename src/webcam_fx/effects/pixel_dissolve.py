"""Pixel dissolve: the person turns into coarse blocks that flicker out one by one."""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.config import PixelDissolveConfig
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect
from webcam_fx.types import FrameContext, Image, Mask

_FLICKER_BAND = 0.18  # share of the animation a block spends flickering before it is gone
_MOSAIC_LEAD = 0.35  # a block turns coarse at this fraction of its time to disappear
_MIN_COVER = 0.35  # a block counts as person when the mask fills this much of it


class PixelDissolve(RevealEffect):
    name = "pixel-dissolve"

    def __init__(self, config: PixelDissolveConfig) -> None:
        super().__init__(config.duration_s)
        self._config = config
        self._rng = np.random.default_rng(config.seed)
        self._cells = (1, 1)  # columns, rows
        self._gone_at: npt.NDArray[np.float32] = np.ones((1, 1), np.float32)
        self._noise: npt.NDArray[np.float32] = np.zeros((1, 1), np.float32)
        self._flicker_clock = 0.0
        self._alive: npt.NDArray[np.bool_] = np.ones((1, 1), np.bool_)

    def _plan(self, ctx: FrameContext) -> None:
        h, w = ctx.mask.shape
        block = max(2, round(self._config.block_px * h / 720))
        self._cells = (max(1, round(w / block)), max(1, round(h / block)))
        columns, rows = self._cells
        self._gone_at = 0.25 + 0.75 * self._rng.random((rows, columns), dtype=np.float32)
        self._noise = self._rng.random((rows, columns), dtype=np.float32)
        self._flicker_clock = 0.0

    def _prepare(self, ctx: FrameContext, hide: Mask, progress: float) -> None:
        self._flicker_clock += ctx.dt
        if self._flicker_clock >= 1 / self._config.flicker_hz:
            self._flicker_clock = 0.0
            self._noise = self._rng.random(self._gone_at.shape, dtype=np.float32)
        # How far into its flicker band each block is: 0 steady, 1 gone.
        into = (progress - (self._gone_at - _FLICKER_BAND)) / _FLICKER_BAND
        self._alive = self._noise >= into
        if progress >= 1:
            self._alive = np.zeros_like(self._alive)
        elif progress <= 0:
            self._alive = np.ones_like(self._alive)

    def _visible(self, ctx: FrameContext, progress: float) -> Mask:
        h, w = ctx.mask.shape
        alive = self._alive.astype(np.float32)
        return cast(Mask, cv2.resize(alive, (w, h), interpolation=cv2.INTER_NEAREST))

    def _person(self, ctx: FrameContext, visible: Mask, progress: float) -> Image:
        if progress <= 0:
            return ctx.frame
        h, w = ctx.mask.shape
        cells = self._cells
        cover = cv2.resize(ctx.mask, cells, interpolation=cv2.INTER_AREA)
        coarse = (progress >= self._gone_at * _MOSAIC_LEAD) & self._alive & (cover >= _MIN_COVER)
        if not coarse.any():
            return ctx.frame
        tiny = cv2.resize(ctx.frame, cells, interpolation=cv2.INTER_AREA)
        blocks = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)
        where = cv2.resize(coarse.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        out = ctx.frame.copy()
        cv2.copyTo(blocks, where, out)
        return out


register("pixel-dissolve", "vanish", lambda config: PixelDissolve(config.pixel_dissolve))
