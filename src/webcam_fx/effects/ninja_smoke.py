"""Ninja smoke: a burst of white smoke covers you; it clears to a paper talisman that fades."""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import fit, low_box
from webcam_fx.config import NinjaSmokeConfig
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect, hide_low, ramp, writable
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # the smoke is computed at 1/4 resolution
_PUFFS = 32
_SMOKE = (232, 228, 224)  # BGR
_PAPER = (226, 236, 240)  # off-white
_INK = (28, 24, 112)  # dark red
_FINE = 4  # the slip is drawn this much larger, then shrunk for smooth thin strokes
_SWAP = 0.3  # progress at which the person is removed, while the smoke covers them


class NinjaSmoke(RevealEffect):
    name = "ninja-smoke"

    def __init__(self, config: NinjaSmokeConfig) -> None:
        super().__init__(config.duration_s)
        self._rng = np.random.default_rng(config.seed)
        self._puffs: npt.NDArray[np.float64] = np.zeros((0, 5))
        self._noise: npt.NDArray[np.float32] = np.ones((1, 1), np.float32)
        self._paper: Image = np.zeros((1, 1, 3), np.uint8)
        self._paper_alpha: Mask = np.zeros((1, 1), np.float32)

    def _plan(self, ctx: FrameContext) -> None:
        h, w = ctx.mask.shape
        lw, lh = max(1, w // _LOW), max(1, h // _LOW)
        # x, y (0..1 of the anchor box), drift x, drift y, size
        self._puffs = self._rng.random((_PUFFS, 5))
        coarse = self._rng.random((lh // 12 + 2, lw // 12 + 2), dtype=np.float32)
        noise = cv2.GaussianBlur(
            cv2.resize(coarse, (lw, lh), interpolation=cv2.INTER_CUBIC), (0, 0), 3
        )
        self._noise = np.clip(0.75 + 0.35 * noise, 0, 1).astype(np.float32)
        self._make_talisman(h)

    def _make_talisman(self, frame_h: int) -> None:
        """A blank paper slip with a few curved brush strokes: no script, no symbols."""
        height = max(20, round(frame_h * 0.1))
        width = max(6, round(height * 0.3))
        fine = np.full((height * _FINE, width * _FINE, 3), _PAPER, np.uint8)
        for i in range(3):
            self._stroke(fine, 0.24 + 0.26 * i)
        slip = cv2.resize(fine, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Grain per pixel, and edges a little darker than the middle.
        rows, cols = np.arange(height), np.arange(width)
        edge = np.minimum(
            np.minimum(rows, rows[::-1])[:, None], np.minimum(cols, cols[::-1])[None, :]
        )
        slip *= (1 - 0.2 * np.exp(-edge / max(1.0, width * 0.09)))[:, :, None]
        slip += self._rng.normal(0, 5, (height, width))[:, :, None]
        side = int(np.hypot(height, width) + height * 0.5) + 4  # room to rotate and shade
        x0, y0 = (side - width) // 2, (side - height) // 2
        self._paper = np.full((side, side, 3), _PAPER, np.uint8)
        self._paper[y0 : y0 + height, x0 : x0 + width] = np.clip(slip, 0, 255).astype(np.uint8)
        self._paper_alpha = np.zeros((side, side), np.float32)
        self._paper_alpha[y0 : y0 + height, x0 : x0 + width] = 1

    def _stroke(self, slip: Image, at: float) -> None:
        """One slightly curved, tapering stroke across the slip at height share `at`."""
        h, w = slip.shape[:2]
        y = h * (at + self._rng.uniform(-0.04, 0.04))
        start = np.array([w * self._rng.uniform(0.1, 0.44), y + h * 0.04])
        end = np.array([w * self._rng.uniform(0.54, 0.9), y - h * 0.04])
        bend = (start + end) / 2 + [0, h * self._rng.uniform(0.025, 0.055)]
        t = np.linspace(0, 1, 13)[:, None]
        path = (1 - t) ** 2 * start + 2 * t * (1 - t) * bend + t**2 * end
        thick = w * self._rng.uniform(0.05, 0.15)
        for i in range(len(path) - 1):
            a, b = path[i].astype(int), path[i + 1].astype(int)
            taper = 1 - 0.65 * i / len(path)
            cv2.line(slip, a, b, _INK, max(1, round(thick * taper)), cv2.LINE_AA)

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        return np.float32(1 - ramp(progress, _SWAP - 0.02, _SWAP + 0.02))

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        if not 0 < progress < 1:
            return out
        smoke = ramp(progress, 0.0, 0.18) * (1 - ramp(progress, 0.4, 0.68))
        # Appears under the smoke, flutters down, settles, then fades over a quarter (0.6 s).
        paper = ramp(progress, 0.38, 0.44) * (1 - ramp(progress, 0.75, 1.0))
        if smoke <= 0 and paper <= 0:
            return out
        out = writable(ctx, out)
        if paper > 0:
            self._draw_talisman(out, paper, ramp(progress, 0.4, 0.72))
        if smoke > 0:  # on top: the talisman falls out of the clearing smoke
            self._draw_smoke(out, ctx.mask, smoke, progress)
        return out

    def _draw_smoke(self, out: Image, mask: Mask, strength: float, progress: float) -> None:
        h, w = out.shape[:2]
        y0, y1, x0, x1 = (v / _LOW for v in self._anchor)
        size = max(x1 - x0, y1 - y0)
        grown = 1 - (1 - ramp(progress, 0.0, 0.65)) ** 3  # fast burst, slow drift
        puffs = np.zeros(self._noise.shape, np.uint8)
        for px, py, dx, dy, r in self._puffs:
            x = x0 + px * (x1 - x0) + (dx - 0.5) * 0.7 * size * grown
            y = y0 + py * (y1 - y0) + (dy - 0.65) * 0.5 * size * grown  # mostly upwards
            radius = (0.08 + 0.1 * r) * size * (0.3 + grown)
            cv2.circle(puffs, (int(x), int(y)), max(1, int(radius)), 255, -1)
        soft = cv2.GaussianBlur(puffs, (0, 0), max(1.0, 0.05 * size))
        alpha = soft.astype(np.float32) * self._noise * np.float32(strength / 255)
        # Full cover over the person around the swap, so no gap shows it.
        core = ramp(progress, 0.12, 0.25) * (1 - ramp(progress, 0.36, 0.48))
        if core > 0:
            # Grown before blurring: soft outside, still opaque over the whole person.
            cover = cv2.dilate(hide_low(mask), np.ones((9, 9), np.uint8))
            alpha = np.maximum(alpha, cv2.GaussianBlur(cover, (0, 0), 2.0) * np.float32(core))
        found = low_box(alpha, threshold=1 / 255)
        if found is None:
            return
        (ly0, ly1, lx0, lx1), (by0, by1, bx0, bx1) = fit(found, alpha.shape, (h, w))
        size_px = (bx1 - bx0, by1 - by0)
        weight = cv2.resize(alpha[ly0:ly1, lx0:lx1], size_px)
        # Coloured at low resolution: one resize instead of a full-size pass per channel.
        shade = 0.75 + 0.25 * self._noise[ly0:ly1, lx0:lx1]
        low_colour = cv2.merge([cv2.convertScaleAbs(shade, alpha=c) for c in _SMOKE])
        colour = cv2.resize(low_colour, size_px)
        region = out[by0:by1, bx0:bx1]
        region[:] = cv2.blendLinear(cast(Image, colour), region, weight, 1 - weight)

    def _draw_talisman(self, out: Image, opacity: float, fall: float) -> None:
        h, w = out.shape[:2]
        y0, y1, x0, x1 = self._anchor
        side = self._paper.shape[0]
        length = h * 0.1
        air = 1 - fall  # 1 when let go, 0 once landed
        top_y = y0 + 0.2 * (y1 - y0)
        floor = min(y1, h) - 0.4 * length
        cy = top_y + (floor - top_y) * fall * (1.4 - 0.4 * fall)
        sway = np.sin(fall * 3.5 * np.pi) * air
        cx = (x0 + x1) / 2 + 0.6 * length * sway
        # Swings while falling, and comes to rest tipped over and foreshortened: lying down.
        angle = 68 * ramp(fall, 0.6, 1.0) + 8 + 28 * sway
        turn = cv2.getRotationMatrix2D((side / 2, side / 2), float(angle), 1.0)
        flat = 1 - 0.4 * ramp(fall, 0.75, 1.0)
        turn[1] *= flat
        turn[1, 2] += side / 2 * (1 - flat)
        image = cv2.warpAffine(self._paper, turn, (side, side), borderValue=_PAPER)
        alpha = cast(Mask, cv2.warpAffine(self._paper_alpha, turn, (side, side)))
        # The shadow lies farther from the slip, and is fainter, the higher it is.
        turn[:, 2] += length * (0.04 + 0.12 * air)
        shadow = cast(Mask, cv2.warpAffine(self._paper_alpha, turn, (side, side)))
        shadow = cast(
            Mask, cv2.GaussianBlur(shadow, (0, 0), max(0.8, length * (0.035 + 0.04 * air)))
        )
        shadow *= np.float32((0.45 - 0.2 * air) * opacity)
        alpha *= np.float32(opacity)

        left, top = round(cx - side / 2), round(cy - side / 2)
        a, b = max(left, 0), min(left + side, w)
        c, d = max(top, 0), min(top + side, h)
        if a >= b or c >= d:
            return
        crop = (slice(c - top, d - top), slice(a - left, b - left))
        region = out[c:d, a:b]
        dark = shadow[crop]
        region[:] = cv2.blendLinear(np.zeros_like(region), region, dark, 1 - dark)
        weight = alpha[crop]
        region[:] = cv2.blendLinear(image[crop], region, weight, 1 - weight)


register("ninja-smoke", "vanish", lambda config: NinjaSmoke(config.ninja_smoke))
