"""Petal storm: petals swirl in, cover you, and scatter to show the empty room."""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import fit, low_box
from webcam_fx.config import PetalStormConfig
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect, ramp, writable
from webcam_fx.types import FrameContext, Image

_SHADES = ((203, 182, 255), (180, 150, 245), (225, 215, 255), (160, 120, 235))  # pinks, BGR
_SWAP = 0.5
_SOFT = 4  # the soft layer is drawn at 1/4 resolution
_SOFT_OPACITY = 0.8  # never solid: it only fills the gaps between the petals
_FOCUS_SHARE = 0.7  # of the petals, gathering over the person around the swap
# A petal along x, one unit long: narrow at the stem, round and notched at the tip.
_SHAPE = np.array(
    [
        (-0.5, 0.0),
        (-0.15, -0.26),
        (0.25, -0.3),
        (0.5, -0.12),
        (0.4, 0.0),
        (0.5, 0.12),
        (0.25, 0.3),
        (-0.15, 0.26),
    ],
    np.float32,
)
# The darker heart: the same outline, smaller and towards the stem.
_HEART = _SHAPE * np.float32(0.55) - np.array([0.16, 0.0], np.float32)

Points = npt.NDArray[np.int32]  # (petals, corners, 2), in 1/16 px


class PetalStorm(RevealEffect):
    name = "petal-storm"

    def __init__(self, config: PetalStormConfig) -> None:
        super().__init__(config.duration_s)
        self._config = config
        self._rng = np.random.default_rng(config.seed)
        self._petals: npt.NDArray[np.float32] = np.zeros((0, 7), np.float32)
        self._targets: npt.NDArray[np.float32] = np.zeros((0, 2), np.float32)  # x, y on you
        self._focused: npt.NDArray[np.bool_] = np.zeros(0, np.bool_)
        self._grow = 1.0  # how much the focused petals enlarge, so they can cover you
        self._colours: list[tuple[tuple[int, ...], tuple[int, ...]]] = []  # edge, heart

    def _plan(self, ctx: FrameContext) -> None:
        count = self._config.petals
        # angle, radius, height, size, spin, flip (all 0..1) and the shade
        petals = self._rng.random((count, 7), dtype=np.float32)
        petals[:, 6] = np.floor(petals[:, 6] * len(_SHADES))
        self._petals = petals
        self._colours = []
        for shade, tone in zip(petals[:, 6], self._rng.uniform(-14, 14, count), strict=True):
            edge = tuple(int(np.clip(c + tone, 0, 255)) for c in _SHADES[int(shade)])
            self._colours.append((edge, (int(edge[0] * 0.84), int(edge[1] * 0.76), edge[2])))
        # Where on the person the focused petals go: points spread over the mask itself.
        ys, xs = np.nonzero(ctx.mask[::4, ::4] > 0.5)
        if xs.size:
            pick = self._rng.integers(0, xs.size, count)
            self._targets = np.stack([xs[pick] * 4.0, ys[pick] * 4.0], axis=1).astype(np.float32)
            self._focused = self._rng.random(count) < _FOCUS_SHARE
            # A petal covers about 0.3 of its length squared; aim to cover the area 1.5 times.
            length = 33 * ctx.mask.shape[0] / 720
            wanted = 1.5 * xs.size * 16 / (0.3 * length**2 * max(1, int(self._focused.sum())))
            self._grow = float(np.clip(np.sqrt(wanted), 1.0, 1.9))
        else:
            self._targets = np.zeros((count, 2), np.float32)
            self._focused = np.zeros(count, np.bool_)

    def _visible(self, ctx: FrameContext, progress: float) -> np.float32:
        return np.float32(1 - ramp(progress, _SWAP - 0.02, _SWAP + 0.02))

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        if not 0 < progress < 1:
            return out
        out = writable(ctx, out)
        points, seen = self._place(out.shape[:2], progress)
        # About 0.3 s around the swap, fading in and out: petals alone leave gaps.
        soft = ramp(progress, 0.42, 0.48) * (1 - ramp(progress, 0.52, 0.58))
        if soft > 0:
            self._draw_soft(out, points, seen, soft)
        for i in np.flatnonzero(seen):  # one call each: a batched fill punches holes in overlaps
            edge, heart = self._colours[i]
            cv2.fillConvexPoly(out, points[0][i], edge, cv2.LINE_AA, 4)
            cv2.fillConvexPoly(out, points[1][i], heart, cv2.LINE_8, 4)
        return out

    def _place(
        self, shape: tuple[int, ...], progress: float
    ) -> tuple[tuple[Points, Points], npt.NDArray[np.bool_]]:
        """The outline and heart of every petal now, and which of them are worth drawing."""
        h, w = shape
        y0, y1, x0, x1 = self._anchor
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        angle, radius, height, size, spin, flip, _ = self._petals.T
        gather = 1 - (1 - ramp(progress, 0.0, 0.42)) ** 3
        scatter = ramp(progress, 0.55, 1.0) ** 2
        # Petals arrive from outside, circle the body while covering it, then fly apart.
        spread = np.sqrt(radius) * (1 + 2.2 * (1 - gather) + 3.5 * scatter)
        turn = 2 * np.pi * angle + progress * (5 + 4 * (1 - radius))
        across = np.cos(turn) * np.sqrt(radius)  # -1..1 across the body
        x = cx + np.cos(turn) * spread * (x1 - x0) * 0.62
        depth = np.sin(turn) * spread * (x1 - x0) * 0.1  # a tilted ring, not a flat line
        # Shorter columns towards the sides, so the cloud is rounded, not a rectangle.
        column = (height - 0.5) * np.sqrt(1 - 0.7 * across**2)
        y = cy + column * (y1 - y0) * 1.2 + depth + scatter * (column * 1.6 - 0.3) * h
        # Around the swap most petals leave the ring for a place on the person, still circling.
        focus = ramp(progress, 0.28, 0.47) * (1 - ramp(progress, 0.54, 0.74))
        pull = np.where(self._focused, focus, 0.0)
        x = x + pull * (self._targets[:, 0] + np.cos(turn) * 0.02 * w - x)
        y = y + pull * (self._targets[:, 1] + np.sin(turn) * 0.02 * w - y)
        grow = ramp(progress, 0.0, 0.15) * (1 - ramp(progress, 0.82, 1.0))
        length = (20 + 26 * size) * (h / 720) * grow * (1 + pull * (self._grow - 1))
        heading = 2 * np.pi * spin + progress * (4 + 8 * flip)
        squash = 0.3 + 0.7 * np.abs(np.cos(progress * 14 + 2 * np.pi * flip))  # tumbling
        cos, sin = np.cos(heading)[:, None], np.sin(heading)[:, None]
        outlines = []
        for template in (_SHAPE, _HEART):
            px = template[None, :, 0] * length[:, None]
            py = template[None, :, 1] * (length * squash)[:, None]
            corners = np.stack(
                [x[:, None] + px * cos - py * sin, y[:, None] + px * sin + py * cos], axis=2
            )
            outlines.append(cast(Points, (corners * 16).astype(np.int32)))
        seen = (x > -60) & (x < w + 60) & (y > -60) & (y < h + 60) & (length >= 2)
        return (outlines[0], outlines[1]), seen

    def _draw_soft(
        self,
        out: Image,
        points: tuple[Points, Points],
        seen: npt.NDArray[np.bool_],
        strength: float,
    ) -> None:
        """The focused petals again, larger, at low resolution and blurred.

        It keeps their colours and their swirling outline, not the person's silhouette.
        """
        h, w = out.shape[:2]
        lh, lw = max(1, h // _SOFT), max(1, w // _SOFT)
        layer = np.zeros((lh, lw, 4), np.uint8)
        outline = points[0]
        centres = outline.mean(axis=1, keepdims=True)
        small = cast(Points, ((centres + (outline - centres) * 1.7) / _SOFT).astype(np.int32))
        for i in np.flatnonzero(seen & self._focused):
            cv2.fillConvexPoly(layer, small[i], (*self._colours[i][0], 255), cv2.LINE_8, 4)
        layer = cv2.GaussianBlur(layer, (0, 0), max(1.0, lh * 0.035))  # a wide, feathered edge
        cover = layer[:, :, 3]
        found = low_box(cover, threshold=2, pad=1)
        if found is None:
            return
        (ly0, ly1, lx0, lx1), (by0, by1, bx0, bx1) = fit(found, cover.shape, (h, w))
        part = layer[ly0:ly1, lx0:lx1]
        alpha = part[:, :, 3]
        # The blur mixed the colours with black where nothing was drawn: divide that out.
        three = cv2.merge([alpha, alpha, alpha])
        colour = cv2.divide(part[:, :, :3], three, scale=255)
        weight = np.clip(alpha.astype(np.float32) * (1.6 / 255), 0, 1)
        weight *= np.float32(_SOFT_OPACITY * strength)
        size = (bx1 - bx0, by1 - by0)
        full = cv2.resize(weight, size)
        region = out[by0:by1, bx0:bx1]
        region[:] = cv2.blendLinear(cv2.resize(colour, size), region, full, 1 - full)


register("petal-storm", "vanish", lambda config: PetalStorm(config.petal_storm))
