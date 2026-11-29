"""Echo trail: fading copies of the person follow their movement. An independent toggle."""

from collections import deque
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np

from webcam_fx.config import EchoConfig
from webcam_fx.effects.registry import register
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 2  # copies are kept and composited at 1/2 resolution


@dataclass(slots=True)
class _Copy:
    image: Image
    mask: Mask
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

        out = ctx.frame
        if self._trail:
            base = cv2.resize(ctx.frame, size, interpolation=cv2.INTER_AREA)
            clear = np.ones(size[::-1], np.float32)  # share of the live frame left per pixel
            for copy in self._trail:  # oldest first, so newer copies land on top
                weight = copy.mask * (cfg.opacity * (1 - copy.age / life))
                base = cv2.blendLinear(copy.image, base, weight, 1 - weight)
                clear *= 1 - weight
            # The live person always stays in front of their own echoes.
            amount = cv2.resize(1 - clear, (w, h)) * (1 - ctx.mask)
            up = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
            out = cast(Image, cv2.blendLinear(up, ctx.frame, amount, 1 - amount))

        self._since += ctx.dt
        if self._since >= cfg.interval_s and float(ctx.mask.max()) >= 0.5:
            self._since = 0.0
            self._trail.append(
                _Copy(
                    cast(Image, cv2.resize(ctx.frame, size, interpolation=cv2.INTER_AREA)),
                    cast(Mask, cv2.resize(ctx.mask, size, interpolation=cv2.INTER_AREA)),
                )
            )
        return out


register("echo", "toggle", lambda config: Echo(config.echo))
