"""Photosensitivity limits, and the base for the vanish effects that flash.

An effect flashes at most once per animation, no more than MAX_FLASHES start in any one
second across all effects, and the frame mean rises by at most MAX_RISE levels.
"""

from collections import deque
from typing import cast

import cv2

from webcam_fx.boxes import Box
from webcam_fx.effects.reveal import RevealEffect
from webcam_fx.types import FrameContext, Image, Mask

MAX_RISE = 40.0  # 8-bit levels of frame mean, above both the input and the previous output
MAX_FLASHES = 3


class FlashLimiter:
    def __init__(self) -> None:
        self._starts: deque[float] = deque()

    def allow(self, t: float) -> bool:
        """Whether a flash may start at time t (seconds); a granted one is counted."""
        while self._starts and not 0 <= t - self._starts[0] < 1.0:
            self._starts.popleft()
        if len(self._starts) >= MAX_FLASHES:
            return False
        self._starts.append(t)
        return True


LIMITER = FlashLimiter()  # shared, so switching effects cannot get around the limit


def frame_mean(image: Image) -> float:
    return sum(cv2.mean(image)[:3]) / 3


def cap_rise(out: Image, reference: float) -> tuple[Image, float]:
    """out, dimmed if its mean is more than MAX_RISE above reference, and its mean."""
    mean = frame_mean(out)
    limit = reference + MAX_RISE
    if mean <= limit:
        return out, mean
    return cast(Image, cv2.convertScaleAbs(out, alpha=limit / mean)), limit


class FlashingEffect(RevealEffect):
    flash_at = 0.5  # progress at the peak of the flash
    flash_half = 0.08  # half its length, in progress

    def __init__(self, duration_s: float) -> None:
        super().__init__(duration_s)
        self._granted: bool | None = None  # None until this animation asks for its flash
        self._input_mean = 0.0
        self._last_mean: float | None = None

    def _plan(self, ctx: FrameContext) -> None:
        self._granted = self._last_mean = None

    def _prepare(self, ctx: FrameContext, hide: Mask, box: Box | None, progress: float) -> None:
        self._input_mean = frame_mean(ctx.frame)  # before anything draws on it

    def _pulse(self, ctx: FrameContext, progress: float) -> float:
        """0..1 strength of the flash now; 0 if the limiter refused it."""
        strength = max(0.0, 1 - abs(progress - self.flash_at) / self.flash_half)
        if strength <= 0:
            return 0.0
        if self._granted is None:
            self._granted = LIMITER.allow(ctx.t)
        return strength if self._granted else 0.0

    def _capped(self, out: Image) -> Image:
        """out within MAX_RISE of both this input and the previous output."""
        last = self._input_mean if self._last_mean is None else self._last_mean
        out, self._last_mean = cap_rise(out, min(self._input_mean, last))
        return out
