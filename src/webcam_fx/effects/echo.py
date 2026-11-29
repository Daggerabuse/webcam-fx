"""Echo trail: fading copies of the person follow their movement. An independent toggle."""

from collections import deque
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np

from webcam_fx.boxes import WEIGHT_MIN, Box, fit, low_box
from webcam_fx.config import EchoConfig
from webcam_fx.effects.registry import register
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 2  # copies are kept and composited at 1/2 resolution


@dataclass(slots=True)
class _Copy:
    image: Image
    mask: Mask
    box: Box | None  # where the copy is strong enough to show, at 1/2 resolution
    age: float = 0.0


class Echo:
    name = "echo"

    def __init__(self, config: EchoConfig) -> None:
        self._config = config
        self._on = False
        self._trail: deque[_Copy] = deque(maxlen=config.copies)
        self._since = 0.0

    @property
    def active(self) -> bool:
        return self._on

    def trigger(self, action: str, ctx: FrameContext) -> None:
        if action == "echo":
            self._on = not self._on
            self._trail.clear()
            self._since = self._config.interval_s  # the first copy is taken at once

    def render(self, ctx: FrameContext) -> Image:
        if not self._on:
            return ctx.frame
        cfg = self._config
        h, w = ctx.mask.shape
        size = (max(1, w // _LOW), max(1, h // _LOW))
        life = cfg.copies * cfg.interval_s
        for copy in self._trail:
            copy.age += ctx.dt
        while self._trail and (
            self._trail[0].age >= life or self._trail[0].image.shape[:2] != size[::-1]
        ):
            self._trail.popleft()

        # The next copy is of this effect's input, taken before drawing may overwrite it.
        self._since += ctx.dt
        snapshot = None
        if self._since >= cfg.interval_s and float(ctx.mask.max()) >= 0.5:
            self._since = 0.0
            mask = cast(Mask, cv2.resize(ctx.mask, size, interpolation=cv2.INTER_AREA))
            snapshot = _Copy(
                cast(Image, cv2.resize(ctx.frame, size, interpolation=cv2.INTER_AREA)),
                mask,
                low_box(mask, WEIGHT_MIN / cfg.opacity, pad=0),
            )

        out = ctx.frame
        boxes = [c.box for c in self._trail if c.box is not None]
        if boxes:
            # Copies only show where their masks are, so only their boxes are composited.
            lh, lw = size[1], size[0]
            found = (
                max(0, min(b[0] for b in boxes) - 1),
                min(lh, max(b[1] for b in boxes) + 1),
                max(0, min(b[2] for b in boxes) - 1),
                min(lw, max(b[3] for b in boxes) + 1),
            )
            (ly0, ly1, lx0, lx1), (y0, y1, x0, x1) = fit(found, (lh, lw), (h, w))
            crop = (slice(y0, y1), slice(x0, x1))
            frame = ctx.frame[crop]
            base = np.asarray(
                cv2.resize(frame, (lx1 - lx0, ly1 - ly0), interpolation=cv2.INTER_AREA)
            )
            clear = np.ones((ly1 - ly0, lx1 - lx0), np.float32)  # share of live frame left
            for copy in self._trail:  # oldest first, so newer copies land on top
                if copy.box is None:
                    continue
                cy0, cy1, cx0, cx1 = copy.box
                cy0, cy1 = max(cy0, ly0), min(cy1, ly1)
                cx0, cx1 = max(cx0, lx0), min(cx1, lx1)
                own = (slice(cy0, cy1), slice(cx0, cx1))
                at = (slice(cy0 - ly0, cy1 - ly0), slice(cx0 - lx0, cx1 - lx0))
                weight = copy.mask[own] * (cfg.opacity * (1 - copy.age / life))
                base[at] = cv2.blendLinear(copy.image[own], base[at], weight, 1 - weight)
                clear[at] *= 1 - weight
            # The live person always stays in front of their own echoes.
            amount = cv2.resize(1 - clear, (x1 - x0, y1 - y0)) * (1 - ctx.mask[crop])
            up = cv2.resize(base, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            out = ctx.frame if ctx.owned else ctx.frame.copy()
            out[crop] = cv2.blendLinear(up, frame, amount, 1 - amount)

        if snapshot is not None:
            self._trail.append(snapshot)
        return out


register("echo", "toggle", lambda config: Echo(config.echo))
