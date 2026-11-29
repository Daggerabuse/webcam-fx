"""Power-up aura: golden flames rise around you, then you vanish in a burst of light.

Until the burst the person is pasted back as captured: the room darkens and the aura,
sparks and streaks are drawn around them, never over them.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import Box, fit, low_box
from webcam_fx.config import PowerUpAuraConfig
from webcam_fx.effects.flash import MAX_RISE, FlashingEffect
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import ramp
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # the flames are computed at 1/4 resolution
_GOLD = (25, 180, 255)  # the outside of the aura, BGR
_PALE = (205, 246, 255)  # next to the body
_SPARK = (190, 240, 255)
_LIGHT = (0.75, 0.93, 1.0)  # the burst, a warm white, BGR
_DARKEN = 0.25  # share of the light taken from the rest of the frame while the aura builds
_SPARKS = 36
_STREAKS = 14
_BURST = 0.65  # progress at the peak of the burst


class PowerUpAura(FlashingEffect):
    name = "power-up-aura"
    flash_at = _BURST

    def __init__(self, config: PowerUpAuraConfig) -> None:
        super().__init__(config.duration_s)
        self._rng = np.random.default_rng(config.seed)
        self._noise: npt.NDArray[np.float32] = np.ones((2, 1), np.float32)
        self._sparks: npt.NDArray[np.float64] = np.zeros((0, 4))  # x, phase, speed, size, 0..1
        self._streaks: npt.NDArray[np.float64] = np.zeros((0, 3))  # x, phase, length, 0..1
        self._smooth: Mask | None = None  # the outline over recent frames, so it is steady

    def _plan(self, ctx: FrameContext) -> None:
        super()._plan(ctx)
        h, w = ctx.mask.shape
        lw, lh = max(1, w // _LOW), max(1, h // _LOW)
        # Narrow, tall cells: noise stretched vertically breaks the edge into tongues.
        coarse = self._rng.random((lh // 16 + 2, lw // 4 + 2), dtype=np.float32)
        noise = cv2.resize(coarse, (lw, lh), interpolation=cv2.INTER_CUBIC)
        noise = np.clip(noise, 0, 1).astype(np.float32)
        seam = max(1, lh // 6)  # blend the end into the start, so the scroll has no seam
        mix = np.linspace(0, 1, seam, dtype=np.float32)[:, None]
        noise[-seam:] = noise[-seam:] * (1 - mix) + noise[0] * mix
        # Stored twice over, so a scrolled window never runs out.
        self._noise = np.concatenate([noise, noise])
        self._sparks = self._rng.random((_SPARKS, 4))
        self._streaks = self._rng.random((_STREAKS, 3))
        self._smooth = None

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        return np.float32(1 - ramp(progress, _BURST - 0.02, _BURST + 0.02))

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        aura = ramp(progress, 0.0, 0.25) * (1 - ramp(progress, _BURST, 0.88))
        pulse = self._pulse(ctx, progress)
        if aura <= 0 and pulse <= 0:
            return out
        # Both steps start by making a new image, so the camera's frame is never drawn on.
        if aura > 0:
            out = self._draw_power(out, ctx.mask, aura, progress)
        if pulse > 0:
            out = cast(Image, cv2.convertScaleAbs(out, beta=MAX_RISE * 0.3 * pulse))
            self._draw_burst(out, pulse)
        return self._capped(out)

    def _draw_power(self, out: Image, mask: Mask, strength: float, progress: float) -> Image:
        """The darkened room with the aura around the person, who stays as captured."""
        # The person is still there until the swap: keep their pixels to paste back on top.
        shown = 1 - ramp(progress, _BURST - 0.02, _BURST + 0.02)
        found = low_box(mask, threshold=1 / 255, pad=0) if shown > 0 else None
        if found is not None:
            y0, y1, x0, x1 = found
            person = out[y0:y1, x0:x1].copy()
        out = cast(Image, cv2.convertScaleAbs(out, alpha=1 - _DARKEN * strength))
        self._draw_flames(out, mask, strength, progress)
        self._draw_sparks(out, strength, progress)
        self._draw_streaks(out, ramp(progress, 0.38, 0.5) * strength, progress)
        if found is not None:
            weight = mask[y0:y1, x0:x1] * np.float32(shown)
            region = out[y0:y1, x0:x1]
            region[:] = cv2.blendLinear(person, region, weight, 1 - weight)
        return out

    def _draw_flames(self, out: Image, mask: Mask, strength: float, progress: float) -> None:
        size = (max(1, mask.shape[1] // _LOW), max(1, mask.shape[0] // _LOW))
        low = cast(Mask, cv2.resize(mask, size, interpolation=cv2.INTER_AREA))
        if self._smooth is not None and self._smooth.shape == low.shape:
            low = cast(Mask, cv2.addWeighted(low, 0.25, self._smooth, 0.75, 0))
        self._smooth = low
        lh, lw = low.shape
        if self._noise.shape != (2 * lh, lw):
            return
        # A little all round, then smeared upwards and fading with height: tall above the
        # head and shoulders, short at the sides.
        near = cv2.dilate(low, np.ones((11, 11), np.uint8))  # a box: far cheaper than a disc
        rise = near.copy()
        height = lh * (0.12 + 0.16 * ramp(progress, 0.15, _BURST))
        steps = 9
        for k in range(1, steps + 1):
            shift = max(1, round(height * k / steps))
            fade = np.float32(1 - 0.7 * k / steps)
            np.maximum(rise[:-shift], near[shift:] * fade, out=rise[:-shift])
        rise = cv2.GaussianBlur(rise, (0, 0), 2.0)
        # Two layers scrolling at different speeds, so the tongues flicker as they climb.
        a = int(progress * 5.0 * lh) % lh
        b = int(progress * 8.5 * lh) % lh
        noise = 0.65 * self._noise[a : a + lh] + 0.35 * self._noise[b : b + lh, ::-1]
        # A steep threshold against the noise: sharp tongues rather than a soft halo.
        flame = np.clip((rise - 0.85 * noise) * 5, 0, 1)
        body = cv2.GaussianBlur(low, (0, 0), 3.0)
        flame = np.maximum(flame, np.clip(body * 2.5, 0, 1))
        flame *= 0.6 + 0.4 * np.clip(rise + 0.5 * (1 - noise), 0, 1)  # thinner towards the tips
        # Once you are gone, nothing is left inside your outline: no pale cut-out of you.
        half = cv2.resize(low, (lw // 2, lh // 2), interpolation=cv2.INTER_AREA)
        wide = cv2.resize(cv2.GaussianBlur(half, (0, 0), 3.0), (lw, lh))
        gone = ramp(progress, _BURST - 0.02, _BURST + 0.08)
        if gone > 0:
            flame *= 1 - gone * np.clip(wide * 1.5, 0, 1)
        flame = flame.astype(np.float32)
        area = low_box(flame, threshold=1 / 64)
        if area is None:
            return
        box: Box
        (ly0, ly1, lx0, lx1), box = fit(area, low.shape, mask.shape)
        by0, by1, bx0, bx1 = box
        # Pale next to the body, gold further out.
        heat = np.clip((wide[ly0:ly1, lx0:lx1] - 0.04) * 2.4, 0, 1)
        colour = cv2.merge(
            [
                cv2.convertScaleAbs(heat, alpha=pale - gold, beta=gold)
                for gold, pale in zip(_GOLD, _PALE, strict=True)
            ]
        )
        size_px = (bx1 - bx0, by1 - by0)
        weight = cv2.resize(flame[ly0:ly1, lx0:lx1] * np.float32(0.92 * strength), size_px)
        region = out[by0:by1, bx0:bx1]
        region[:] = cv2.blendLinear(cv2.resize(colour, size_px), region, weight, 1 - weight)

    def _draw_sparks(self, out: Image, strength: float, progress: float) -> None:
        h = out.shape[0]
        y0, y1, x0, x1 = self._anchor
        margin = 0.18 * (x1 - x0)
        for x, phase, speed, size in self._sparks:
            climb = (phase + progress * (1.2 + 1.6 * speed)) % 1
            px = x0 - margin + x * (x1 - x0 + 2 * margin) + 8 * np.sin(18 * progress + 9 * x)
            py = y1 - climb * (y1 - y0) * 1.25
            radius = (2.0 + 3.0 * size) * (h / 720) * strength * (1 - 0.6 * climb)
            if radius >= 0.5:
                centre = (int(px * 16), int(py * 16))
                cv2.circle(out, centre, int(radius * 16), _SPARK, -1, cv2.LINE_AA, 4)

    def _draw_streaks(self, out: Image, strength: float, progress: float) -> None:
        """Thin bright lines rising along the left and right edges near the peak."""
        if strength <= 0:
            return
        h, w = out.shape[:2]
        thickness = max(1, round(2 * h / 720))
        colour = tuple(int(c * (0.5 + 0.5 * strength)) for c in _SPARK)
        for i, (x, phase, length) in enumerate(self._streaks):
            inset = x * 0.12 * w
            px = int(inset if i % 2 else w - 1 - inset)
            head = int(h * (1.3 - ((phase + progress * 4.0) % 1) * 1.6))
            tail = head + int((0.08 + 0.14 * length) * h * strength)
            cv2.line(out, (px, head), (px, tail), colour, thickness, cv2.LINE_AA)

    def _draw_burst(self, out: Image, pulse: float) -> None:
        h, w = out.shape[:2]
        lw, lh = max(1, w // _LOW), max(1, h // _LOW)
        y0, y1, x0, x1 = self._anchor
        y, x = np.ogrid[0:lh, 0:lw]
        cx, cy = (x0 + x1) / 2 / _LOW, (y0 + y1) / 2 / _LOW
        # Kept small: the frame-mean cap would dim a bigger burst into a flat grey disc.
        radius = lh * (0.08 + 0.17 * pulse)
        fall = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / radius**2)).astype(np.float32)
        light = cv2.merge([cv2.convertScaleAbs(fall, alpha=215 * pulse * c) for c in _LIGHT])
        out[:] = cv2.add(out, cv2.resize(light, (w, h)))


register("power-up-aura", "vanish", lambda config: PowerUpAura(config.power_up_aura))
