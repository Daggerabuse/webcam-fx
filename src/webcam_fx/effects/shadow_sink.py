"""Shadow sink: a shadow pool spreads below you, pulls you down into it and shrinks away.

There is no floor detection: the pool lies at the bottom of your outline. With only your
upper body in view that is the frame edge, and the pool wells up out of it.
"""

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import Box, fit, low_box
from webcam_fx.config import ShadowSinkConfig
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect, ramp, writable
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # the pool is drawn at 1/4 resolution
_POOL = (36, 22, 30)  # soft dark plum, not black, BGR
_RIM = (104, 74, 92)  # a faint sheen on the surface
_OPACITY = 0.9
_SINK = (0.2, 0.75)  # progress at which you start and finish going under


class ShadowSink(RevealEffect):
    name = "shadow-sink"

    def __init__(self, config: ShadowSinkConfig) -> None:
        super().__init__(config.duration_s)
        self._person_now: tuple[Box, Image, Mask] | None = None  # this frame's, before hiding

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        # From the start of the sinking the real place is the clean background; what is
        # seen going down is a shifted copy.
        return np.float32(1.0 if progress < _SINK[0] else 0.0)

    def _prepare(self, ctx: FrameContext, hide: Mask, box: Box | None, progress: float) -> None:
        self._person_now = None
        if not _SINK[0] <= progress < _SINK[1]:
            return
        found = low_box(ctx.mask, threshold=1 / 255, pad=0)
        if found is not None:
            y0, y1, x0, x1 = found
            self._person_now = (
                found,
                ctx.frame[y0:y1, x0:x1].copy(),
                ctx.mask[y0:y1, x0:x1].copy(),
            )

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        if not 0 < progress < 1:
            return out
        h, w = out.shape[:2]
        y0, y1, x0, x1 = self._anchor
        at_edge = y1 >= 0.94 * h  # the floor is out of view
        floor = h if at_edge else y1
        grow = ramp(progress, 0.0, 0.22)
        grow = grow * (2 - grow)
        left = 1 - ramp(progress, 0.76, 1.0)  # after you are gone the pool drains away
        half = max(0.68 * (x1 - x0), 0.12 * w) * (0.35 + 0.65 * grow) * left
        depth = (0.17 * h if at_edge else 0.2 * half) * grow * left
        cx = (x0 + x1) / 2
        out = writable(ctx, out)
        columns = np.arange(w, dtype=np.float32)
        if at_edge:
            # A low, rounded swell rising out of the bottom edge, its surface rippling.
            swell = np.exp(-(((columns - cx) / max(half, 1.0)) ** 4))
            ripple = 1 + 0.08 * np.sin(columns * (40 / w) + progress * 17)
            surface = h - depth * swell * ripple
        else:
            surface = np.full(w, floor, np.float32)
        soft = max(2.0, (0.6 if at_edge else 0.3) * depth)  # stays within the pool
        self._draw_person(out, surface, soft, floor, progress)
        self._draw_pool(out, surface, cx, floor, half, depth, at_edge, min(1.0, 2 * grow * left))
        return out

    def _draw_person(
        self,
        out: Image,
        surface: npt.NDArray[np.float32],
        soft: float,
        floor: int,
        progress: float,
    ) -> None:
        """The person shifted down, fading out as they pass under the surface."""
        if self._person_now is None:
            return
        (y0, y1, x0, x1), image, mask = self._person_now
        self._person_now = None  # pixels of the person are not kept between frames
        h = out.shape[0]
        sunk = ramp(progress, *_SINK)
        sunk = sunk * sunk * (3 - 2 * sunk)
        shift = round(sunk * max(floor - y0, 0))
        top, bottom = y0 + shift, min(y1 + shift, h)
        if top >= bottom:
            return
        rows = np.arange(top, bottom, dtype=np.float32)[:, None]
        # Faded below the surface only, behind the pool: above it nothing shows through you.
        under = np.clip((surface[x0:x1][None, :] + 2 * soft - rows) / (2 * soft), 0, 1)
        weight = mask[: bottom - top] * under.astype(np.float32)
        darker = cv2.convertScaleAbs(image[: bottom - top], alpha=1 - 0.55 * sunk)
        region = out[top:bottom, x0:x1]
        region[:] = cv2.blendLinear(darker, region, weight, 1 - weight)

    def _draw_pool(
        self,
        out: Image,
        surface: npt.NDArray[np.float32],
        cx: float,
        floor: int,
        half: float,
        depth: float,
        at_edge: bool,
        strength: float,
    ) -> None:
        if strength <= 0 or half < 2 or depth < 1:
            return
        h, w = out.shape[:2]
        lw, lh = max(1, w // _LOW), max(1, h // _LOW)
        cover = np.zeros((lh, lw), np.uint8)
        colour = np.full((lh, lw, 3), _POOL, np.uint8)
        if at_edge:
            xs = np.flatnonzero(h - surface > 1.5)
            if not xs.size:
                return
            xs = xs[::_LOW]
            line = np.stack([xs, surface[xs]], axis=1) / _LOW
            floor_line = [[line[-1, 0], lh + 4], [line[0, 0], lh + 4]]
            cv2.fillPoly(cover, [np.concatenate([line, floor_line]).astype(np.int32)], 255)
            cv2.polylines(colour, [(line + [0, 2]).astype(np.int32)], False, _RIM, 3)
        else:
            centre = (int(cx / _LOW), int(floor / _LOW))
            axes = (max(1, int(half / _LOW)), max(1, int(depth / _LOW)))
            cv2.ellipse(cover, centre, axes, 0, 0, 360, 255, -1)
            cv2.ellipse(colour, centre, axes, 0, 190, 350, _RIM, 3)
        alpha = cv2.GaussianBlur(cover, (0, 0), 2.5).astype(np.float32)
        alpha *= np.float32(_OPACITY * strength / 255)
        found = low_box(alpha, threshold=1 / 255)
        if found is None:
            return
        (ly0, ly1, lx0, lx1), (by0, by1, bx0, bx1) = fit(found, alpha.shape, (h, w))
        size = (bx1 - bx0, by1 - by0)
        weight = cv2.resize(alpha[ly0:ly1, lx0:lx1], size)
        sheen = cv2.resize(cv2.GaussianBlur(colour, (0, 0), 1.5)[ly0:ly1, lx0:lx1], size)
        region = out[by0:by1, bx0:bx1]
        region[:] = cv2.blendLinear(sheen, region, weight, 1 - weight)


register("shadow-sink", "vanish", lambda config: ShadowSink(config.shadow_sink))
