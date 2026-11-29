"""Manga panel: the picture turns into a black-and-white comic panel; you are gone after it.

The dot screen and the speed lines are built once per resolution. No lettering.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.config import MangaPanelConfig
from webcam_fx.effects.flash import cap_rise, frame_mean
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect, ramp
from webcam_fx.types import FrameContext, Image

_MIN_PITCH = 6  # finer dots shimmer and turn to mush after a call's video compression
_WEDGES = 110
_IN, _OUT = 0.1, 0.82  # progress at which the panel starts and ends
# Crossfade length in progress (0.2 s). A hard cut moves the frame mean by more than the
# flash limit in a strongly coloured room.
_FADE = 0.1
_SWAP = 0.5


class MangaPanel(RevealEffect):
    name = "manga-panel"

    def __init__(self, config: MangaPanelConfig) -> None:
        super().__init__(config.duration_s)
        self._config = config
        self._screen: npt.NDArray[np.uint8] = np.zeros((0, 0), np.uint8)
        self._lines: npt.NDArray[np.uint8] = np.zeros((0, 0), np.uint8)  # twice the frame

    def _pitch(self, height: int) -> int:
        return max(_MIN_PITCH, round(self._config.dot_pitch_px * height / 720))

    def _plan(self, ctx: FrameContext) -> None:
        h, w = ctx.mask.shape
        if self._screen.shape != (h, w):
            self._screen = self._dot_screen(h, w)
            self._lines = self._speed_lines(h, w)

    def _dot_screen(self, h: int, w: int) -> npt.NDArray[np.uint8]:
        """A threshold per pixel: grey above it prints white. Dots on a 45 degree grid."""
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        step = np.float32(np.sqrt(2) * np.pi / self._pitch(h))
        wave = np.cos((x + y) * step) + np.cos((x - y) * step)
        # Ranked into evenly spread thresholds, so a grey keeps its share of white pixels.
        order = np.argsort(wave, axis=None, kind="stable")
        ranks = np.empty(h * w, np.uint8)
        ranks[order] = (np.arange(h * w) * 255 // (h * w)).astype(np.uint8)
        return ranks.reshape(h, w)

    def _speed_lines(self, h: int, w: int) -> npt.NDArray[np.uint8]:
        """255 on thin wedges pointing at the centre, on a canvas that can be re-centred."""
        rng = np.random.default_rng(self._config.seed)
        canvas = np.zeros((2 * h, 2 * w), np.uint8)
        far = float(np.hypot(h, w)) * 1.2
        for angle in rng.uniform(0, 2 * np.pi, _WEDGES):
            near = h * rng.uniform(0.36, 0.62)
            half = rng.uniform(0.003, 0.011)
            ends = ((near, angle), (far, angle - half), (far, angle + half))
            points = [(w + r * np.cos(a), h + r * np.sin(a)) for r, a in ends]
            cv2.fillConvexPoly(canvas, np.array(points, np.int32), 255, cv2.LINE_AA)
        return canvas

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        return np.float32(1 - ramp(progress, _SWAP - 0.02, _SWAP + 0.02))

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        mix = ramp(progress, _IN, _IN + _FADE) * (1 - ramp(progress, _OUT - _FADE, _OUT))
        if mix <= 0 or self._screen.shape != out.shape[:2]:
            return out
        # Grey can be brighter than a coloured room's average: same cap as for the flashes.
        page, _ = cap_rise(self._panel(out), frame_mean(out))
        if mix >= 1:
            return page
        return cast(Image, cv2.addWeighted(page, mix, out, 1 - mix, 0))

    def _panel(self, image: Image) -> Image:
        h, w = image.shape[:2]
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        tone = cv2.convertScaleAbs(grey, alpha=1.25, beta=-32)  # a little more contrast
        ink = cv2.compare(tone, self._screen, cv2.CMP_GT)
        # Dots over the flat tone, softened so that video compression keeps them.
        page = cv2.addWeighted(ink, 0.65, tone, 0.35, 0)
        small = cv2.resize(grey, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(cv2.GaussianBlur(small, (3, 3), 0), 40, 110)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        page = cv2.subtract(page, cv2.resize(edges, (w, h)))
        y0, y1, x0, x1 = self._anchor
        cx = min(max((x0 + x1) // 2, 0), w)
        cy = min(max((y0 + y1) // 2, 0), h)
        page = cv2.subtract(page, self._lines[h - cy : 2 * h - cy, w - cx : 2 * w - cx])
        margin, rule = max(2, round(h * 0.022)), max(1, round(h * 0.008))
        cv2.rectangle(page, (0, 0), (w - 1, h - 1), 255, 2 * margin)
        cv2.rectangle(page, (margin, margin), (w - 1 - margin, h - 1 - margin), 0, rule)
        return cast(Image, cv2.cvtColor(page, cv2.COLOR_GRAY2BGR))


register("manga-panel", "vanish", lambda config: MangaPanel(config.manga_panel))
