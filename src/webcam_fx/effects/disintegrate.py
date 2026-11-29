"""Person dissolves into drifting particles, revealing the learned background; reversible.

A "release time" field sweeps across the person. A pixel shows the live person until its
release time passes; at that moment its grid cell emits a particle carrying the pixel's
colour. Particle motion is a closed-form function of age, so restoring is the same
animation with age running backwards: particles fly in and land as the pixel reappears.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import fit, low_box, paste, share
from webcam_fx.config import DisintegrateConfig
from webcam_fx.effects.registry import register
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # weight fields are computed at 1/4 resolution
_SOFT_S = 0.05  # softness of the dissolve front, in seconds of sweep


class Disintegrate:
    name = "disintegrate"
    box_share = 0.0  # part of the frame the last render worked on, for the stats log

    def __init__(self, config: DisintegrateConfig) -> None:
        self._config = config
        self._rng = np.random.default_rng(config.seed)
        self.state = "idle"  # idle | dissolving | hidden | restoring
        self._clock = 0.0
        self._release: npt.NDArray[np.float32] | None = None  # low-res release-time field
        self._cells_xy = np.empty((0, 2), np.intp)  # grid cell centres, sorted by release
        self._cells_r = np.empty(0, np.float32)
        self._block = 1
        self._scale = 1.0
        self._home = np.empty((0, 2), np.float32)
        self._v0 = np.empty((0, 2), np.float32)
        self._colour = np.empty((0, 3), np.uint8)
        self._age = np.empty(0, np.float32)

    @property
    def active(self) -> bool:
        return self.state != "idle"

    def trigger(self, action: str, ctx: FrameContext) -> None:
        if action == "disintegrate" and self.state == "idle":
            self._plan(ctx.mask)
            self.state, self._clock = "dissolving", 0.0
        elif action == "restore" and self.state == "hidden":
            self._plan(ctx.mask)
            self.state = "restoring"
            self._clock = self._config.sweep_s + self._config.life_s

    def _plan(self, mask: Mask) -> None:
        """Build the release-time field and the emitter grid for the person's position."""
        h, w = mask.shape
        lw, lh = max(1, w // _LOW), max(1, h // _LOW)
        self._scale = h / 720
        self._block = max(1, round(self._config.block_px * self._scale))
        small = cv2.resize(mask, (lw, lh), interpolation=cv2.INTER_AREA)
        columns = np.flatnonzero(small.max(axis=0) > 0.5)
        x0, x1 = (columns[0], columns[-1]) if columns.size else (0, lw - 1)
        # The front starts at the person's right edge and moves left, so particles
        # (which drift right) fly away from the part of the body that is still visible.
        across = np.clip((x1 - np.arange(lw, dtype=np.float32)) / max(x1 - x0, 1), 0, 1)
        coarse = self._rng.random((lh // 8 + 2, lw // 8 + 2), dtype=np.float32)
        blobs = cv2.resize(coarse, (lw, lh), interpolation=cv2.INTER_CUBIC)
        grain = self._rng.random((lh, lw), dtype=np.float32)
        field = np.clip(0.7 * across[None, :] + 0.2 * blobs + 0.1 * grain, 0, 1)
        self._release = (field * self._config.sweep_s).astype(np.float32)

        b = self._block
        gy, gx = np.mgrid[b // 2 : h - b : b, b // 2 : w - b : b]
        xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
        r = self._release[
            np.minimum(xy[:, 1] // _LOW, lh - 1), np.minimum(xy[:, 0] // _LOW, lw - 1)
        ]
        order = np.argsort(r)
        self._cells_xy, self._cells_r = xy[order], r[order]
        self._home = np.empty((0, 2), np.float32)
        self._v0 = np.empty((0, 2), np.float32)
        self._colour = np.empty((0, 3), np.uint8)
        self._age = np.empty(0, np.float32)

    def _emit(self, r_from: float, r_to: float, age: float, ctx: FrameContext) -> None:
        """Create particles for person cells whose release time lies in [r_from, r_to)."""
        lo, hi = np.searchsorted(self._cells_r, [r_from, r_to])
        xy = self._cells_xy[lo:hi]
        xy = xy[ctx.mask[xy[:, 1], xy[:, 0]] > 0.5]
        if not len(xy):
            return
        n = len(xy)
        drift = np.array([120.0, -40.0], np.float32) * self._scale
        v0 = drift + self._rng.normal(0, 60 * self._scale, (n, 2)).astype(np.float32)
        self._home = np.concatenate([self._home, xy.astype(np.float32)])
        self._v0 = np.concatenate([self._v0, v0])
        self._colour = np.concatenate([self._colour, ctx.frame[xy[:, 1], xy[:, 0]]])
        self._age = np.concatenate([self._age, np.full(n, age, np.float32)])

    def render(self, ctx: FrameContext) -> Image:
        if self.state == "idle" or self._release is None:
            return ctx.frame
        cfg = self._config
        total = cfg.sweep_s + cfg.life_s
        prev = self._clock
        if self.state == "dissolving":
            self._clock = min(prev + ctx.dt, total)
            self._emit(prev, self._clock, 0.0, ctx)
            self._age += ctx.dt
        elif self.state == "restoring":
            self._clock = max(prev - ctx.dt, 0.0)
            # A particle leaves life_s before its pixel reappears, so it lands on time.
            self._emit(self._clock - cfg.life_s, prev - cfg.life_s, cfg.life_s, ctx)
            self._age -= ctx.dt
        alive = (self._age >= 0) & (self._age <= cfg.life_s)
        if not alive.all():
            self._home, self._v0 = self._home[alive], self._v0[alive]
            self._colour, self._age = self._colour[alive], self._age[alive]

        h, w = ctx.mask.shape
        lh, lw = self._release.shape
        small = cv2.resize(ctx.mask, (lw, lh), interpolation=cv2.INTER_AREA)
        # Cover slightly more than the mask so no outline of the person is left behind.
        # ~12 px disc at full res (a square kernel left diagonal steps), then a feather.
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        hide = cv2.GaussianBlur(cv2.dilate(small, disc), (5, 5), 0)
        if self.state == "hidden":
            visible = np.zeros_like(small)
        else:
            visible = np.clip((self._release - self._clock) / _SOFT_S + 0.5, 0, 1)
        # Gain of 3: hide even weakly detected parts (fingers, hair). Hiding too much
        # only shows more background; hiding too little leaves body parts floating.
        low = np.clip(hide * 3, 0, 1) * (1 - visible)
        found = low_box(low)
        if found is None:  # nothing to hide: copy only if particles are drawn on top
            self.box_share = 0.0
            out = ctx.frame.copy() if len(self._age) else ctx.frame
        else:  # only the box around the person changes
            (ly0, ly1, lx0, lx1), box = fit(found, low.shape, (h, w))
            y0, y1, x0, x1 = box
            self.box_share = share(box, (h, w))
            to_bg = cv2.resize(low[ly0:ly1, lx0:lx1], (x1 - x0, y1 - y0))
            crop = (slice(y0, y1), slice(x0, x1))
            blended = cv2.blendLinear(ctx.background[crop], ctx.frame[crop], to_bg, 1 - to_bg)
            out = paste(ctx.frame, box, cast(Image, blended))
        ctx.mask = cast(Mask, cv2.multiply(ctx.mask, cv2.resize(visible, (w, h))))
        self._draw(out)

        if self.state == "dissolving" and self._clock >= total:
            self.state = "hidden"
        elif self.state == "restoring" and self._clock <= 0:
            self.state = "idle"
        return out

    def _draw(self, out: Image) -> None:
        if not len(self._age):
            return
        cfg = self._config
        age = self._age[:, None]
        accel = np.array([60.0, -80.0], np.float32) * self._scale
        pos = self._home + self._v0 * age + 0.5 * accel * age * age
        b = self._block
        size = np.ceil(b * (1 - self._age / cfg.life_s)).astype(np.intp)  # shrink to nothing
        x, y = pos[:, 0].astype(np.intp), pos[:, 1].astype(np.intp)
        h, w = out.shape[:2]
        ok = (x >= 0) & (y >= 0) & (x < w - b) & (y < h - b) & (size > 0)
        x, y, size, colour = x[ok], y[ok], size[ok], self._colour[ok]
        for dy in range(b):
            for dx in range(b):
                sel = size > max(dx, dy)
                out[y[sel] + dy, x[sel] + dx] = colour[sel]


register("disintegrate", "vanish", lambda config: Disintegrate(config.disintegrate))
