"""Shared life cycle of the vanish effects: one progress value, played back to reappear."""

from typing import cast

import cv2
import numpy as np

from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # the hide region is computed at 1/4 resolution


def hide_weight(mask: Mask) -> Mask:
    """Full-resolution 0..1 region to hide: the mask, a ~12 px halo and a soft edge."""
    h, w = mask.shape
    small = cv2.resize(mask, (max(1, w // _LOW), max(1, h // _LOW)), interpolation=cv2.INTER_AREA)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    soft = cv2.GaussianBlur(cv2.dilate(small, disc), (5, 5), 0)
    return cast(Mask, cv2.resize(np.clip(soft * 3, 0, 1), (w, h)))


class RevealEffect:
    """Progress 0 shows the person, 1 hides them; restoring runs the same animation back."""

    name = ""

    def __init__(self, duration_s: float) -> None:
        self._duration = duration_s
        self.state = "idle"  # idle | dissolving | hidden | restoring
        self._progress = 0.0

    @property
    def active(self) -> bool:
        return self.state != "idle"

    def trigger(self, action: str, ctx: FrameContext) -> None:
        if action == "disintegrate" and self.state == "idle":
            self._plan(ctx)
            self.state, self._progress = "dissolving", 0.0
        elif action == "restore" and self.state == "hidden":
            self._plan(ctx)
            self.state, self._progress = "restoring", 1.0

    def render(self, ctx: FrameContext) -> Image:
        if self.state == "idle":
            return ctx.frame
        step = ctx.dt / self._duration
        if self.state == "dissolving":
            self._progress = min(self._progress + step, 1.0)
        elif self.state == "restoring":
            self._progress = max(self._progress - step, 0.0)
        hide = hide_weight(ctx.mask)
        self._prepare(ctx, hide, self._progress)
        visible = self._visible(ctx, self._progress)
        to_bg = hide * (1 - visible)
        person = self._person(ctx, visible, self._progress)
        backdrop = self._backdrop(ctx, hide)
        out = cast(Image, cv2.blendLinear(backdrop, person, to_bg, 1 - to_bg))
        out = self._finish(out, self._progress)
        ctx.mask = cast(Mask, cv2.multiply(ctx.mask, visible))
        if self.state == "dissolving" and self._progress >= 1.0:
            self.state = "hidden"
        elif self.state == "restoring" and self._progress <= 0.0:
            self.state = "idle"
        return out

    def _plan(self, ctx: FrameContext) -> None:
        """Called when an animation starts."""

    def _prepare(self, ctx: FrameContext, hide: Mask, progress: float) -> None:
        """Called once per frame before the hooks below."""

    def _visible(self, ctx: FrameContext, progress: float) -> Mask:
        """Full-resolution 0..1: how much of the person remains. 1 at progress 0, 0 at 1."""
        raise NotImplementedError

    def _person(self, ctx: FrameContext, visible: Mask, progress: float) -> Image:
        """The image of the person to show where visible."""
        return ctx.frame

    def _backdrop(self, ctx: FrameContext, hide: Mask) -> Image:
        """What replaces the person."""
        return ctx.background

    def _finish(self, out: Image, progress: float) -> Image:
        """Last step on the composite; out is a fresh image this effect may overwrite."""
        return out
