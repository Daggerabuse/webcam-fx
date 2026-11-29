"""Paper cranes: you break into folded paper cranes that fly off.

Each crane owns the patch of you nearest to it and takes off from there. Everything is a
function of progress and the plan is reseeded every time, so the way back is the exact
reverse.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.config import PaperCranesConfig
from webcam_fx.effects.registry import register
from webcam_fx.effects.reveal import RevealEffect, ramp, writable
from webcam_fx.types import FrameContext, Image, Mask

_FIELD = 4  # the release field is computed at 1/4 resolution
_SOFT = 0.04  # softness of a patch's disappearance, in progress
# One pastel paper per crane: cream, soft red, soft blue, pale yellow, white (BGR).
_PAPERS = (
    (200, 234, 250),
    (174, 174, 244),
    (240, 214, 178),
    (170, 238, 252),
    (244, 246, 248),
)
_HEADING = 36.0  # degrees above level that the flock climbs
_SPREAD = 7.0  # each crane's own heading differs by up to this

# A crane in flight seen from the side, nose to the right, about one unit across; y points
# down. Neck and tail lie along the body, so turning it to the velocity keeps it a bird.
_TAIL = ((-0.10, -0.06), (-0.08, 0.10), (-0.64, -0.08))
_NECK = ((0.08, 0.11), (0.10, -0.07), (0.50, -0.14), (0.50, -0.05))
_HEAD = ((0.48, -0.14), (0.52, -0.04), (0.68, 0.04))  # the beak, folded down
_BODY = ((-0.25, 0.0), (0.0, -0.08), (0.25, 0.0), (0.0, 0.16))


class PaperCranes(RevealEffect):
    name = "paper-cranes"

    def __init__(self, config: PaperCranesConfig) -> None:
        super().__init__(config.duration_s)
        self._config = config
        self._field: npt.NDArray[np.float32] = np.ones((1, 1), np.float32)  # release per pixel
        # One row per crane: home x, y, release, velocity x, y, size, flap phase
        self._cranes: npt.NDArray[np.float64] = np.zeros((0, 7))
        self._colours: list[tuple[int, int, int]] = []

    def _plan(self, ctx: FrameContext) -> None:
        h, w = ctx.mask.shape
        rng = np.random.default_rng(self._config.seed)  # the same cranes both ways
        homes = self._homes(ctx.mask, rng)
        n = len(homes)
        y0, y1, x0, x1 = self._anchor
        # Higher patches tend to leave first.
        high = (homes[:, 1] - y0) / max(y1 - y0, 1)
        release = 0.06 + 0.4 * np.clip(0.8 * high + 0.2 * rng.random(n), 0, 1)
        # One flock: everyone climbs the same way, towards the side with more room.
        side = 1.0 if x0 + x1 < w else -1.0
        climb = np.radians(_HEADING + rng.uniform(-_SPREAD, _SPREAD, n))
        speed = rng.uniform(1.1, 1.5, n) * h
        vx, vy = side * np.cos(climb) * speed, -np.sin(climb) * speed
        size = rng.uniform(52, 72, n) * h / 720
        cranes = np.stack([homes[:, 0], homes[:, 1], release, vx, vy, size, rng.random(n)], axis=1)
        self._cranes = cranes[np.argsort(size)]  # small ones first, so large ones are in front
        self._colours = [_PAPERS[i] for i in rng.integers(0, len(_PAPERS), n)]
        self._field = self._release_field(h, w)

    def _release_field(self, h: int, w: int) -> npt.NDArray[np.float32]:
        """Every pixel goes when the crane nearest to it does: you break into flat facets."""
        lw, lh = max(1, w // _FIELD), max(1, h // _FIELD)
        seeds = np.full((lh, lw), 1, np.uint8)
        at = np.minimum(self._cranes[:, :2] / _FIELD, [lw - 1, lh - 1]).astype(int)
        seeds[at[:, 1], at[:, 0]] = 0
        _, labels = cv2.distanceTransformWithLabels(
            seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        release = np.zeros(int(labels.max()) + 1, np.float32)
        release[labels[at[:, 1], at[:, 0]]] = self._cranes[:, 2]
        return cast(npt.NDArray[np.float32], release[labels])

    def _homes(self, mask: Mask, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """At most config.cranes points spread evenly over the person (else the anchor box)."""
        limit = self._config.cranes
        y0, y1, x0, x1 = self._anchor
        area = max(float((mask > 0.5).sum()), (y1 - y0) * (x1 - x0) * 0.5, 1.0)
        step = max(4, int(np.sqrt(area / limit)))
        ys, xs = np.mgrid[y0 + step // 2 : y1 : step, x0 + step // 2 : x1 : step]
        points = np.stack([xs.ravel(), ys.ravel()], axis=1)
        # Off the grid, so the pieces you break into are irregular, not square.
        points += rng.integers(-(step // 2), step // 2 + 1, points.shape)
        points = np.clip(points, 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        if not len(points):
            points = np.array([[(x0 + x1) // 2, (y0 + y1) // 2]])
        on = mask[points[:, 1], points[:, 0]] > 0.5
        if on.any():
            points = points[on]
        return cast(npt.NDArray[np.float64], rng.permutation(points)[:limit].astype(np.float64))

    def _visible(self, ctx: FrameContext, progress: float) -> Mask:
        h, w = ctx.mask.shape
        low = np.clip((self._field - progress) / _SOFT + 0.5, 0, 1).astype(np.float32)
        return cast(Mask, cv2.resize(low, (w, h)))

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        if not 0 < progress < 1:
            return out
        h, w = out.shape[:2]
        leaving = 1 - ramp(progress, 0.86, 1.0)  # the last of them shrink away
        out = writable(ctx, out)
        for (x, y, release, vx, vy, size, phase), colour in zip(
            self._cranes, self._colours, strict=True
        ):
            age = progress - release
            grown = ramp(age, -0.02, 0.07) * leaving  # unfolds as its patch goes
            if grown <= 0:
                continue
            t = max(age, 0.0)
            # A straight path that speeds up: the velocity keeps the direction (vx, vy).
            flown = 0.25 * t + 1.4 * t * t
            px, py = x + vx * flown, y + vy * flown
            reach = size * grown
            if reach < 4 or not (-reach < px < w + reach and -reach < py < h + reach):
                continue
            beat = 0.3 + 0.7 * np.sin(2 * np.pi * (progress * 7.0 + phase))
            # Up and down past the body, but never edge-on, where a wing would vanish.
            flap = np.copysign(max(abs(beat), 0.22), beat)
            facing = 1.0 if vx >= 0 else -1.0
            tilt = float(np.arctan2(vy, abs(vx)))  # the body lies along the velocity
            self._draw_crane(out, (px, py), reach, float(flap), facing, tilt, colour)
        return out

    def _draw_crane(
        self,
        out: Image,
        at: tuple[float, float],
        size: float,
        flap: float,
        facing: float,
        tilt: float,
        colour: tuple[int, int, int],
    ) -> None:
        cos, sin = np.cos(tilt), np.sin(tilt)
        turn = np.array([[cos, -sin], [sin, cos]]) * size
        turn[0] *= facing

        def place(points: tuple[tuple[float, float], ...]) -> npt.NDArray[np.int32]:
            moved = np.array(points) @ turn.T + at
            return cast(npt.NDArray[np.int32], (moved * 16).astype(np.int32))  # 1/16 px

        def shade(level: float) -> tuple[int, int, int]:
            blue, green, red = (int(c * level) for c in colour)
            return blue, green, red

        def paper(points: tuple[tuple[float, float], ...], level: float) -> None:
            cv2.fillConvexPoly(out, place(points), shade(level), cv2.LINE_AA, 4)

        # Solid paper: the folds show only as slightly different shades of one colour.
        paper(((-0.06, 0.0), (0.20, 0.02), (0.08, -0.56 * flap)), 0.8)  # far wing
        paper(_TAIL, 0.92)
        paper(_NECK, 0.94)
        paper(_HEAD, 0.86)
        paper(_BODY, 0.88)
        tip = (-0.16, -0.68 * flap)
        paper(((-0.20, 0.01), (0.15, 0.01), tip), 1.0)  # near wing
        crease = place(((-0.03, 0.01), tip))
        cv2.line(out, crease[0], crease[1], shade(0.86), 1, cv2.LINE_AA, 4)


register("paper-cranes", "vanish", lambda config: PaperCranes(config.paper_cranes))
