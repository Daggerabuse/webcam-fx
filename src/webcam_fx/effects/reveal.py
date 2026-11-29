"""Shared life cycle of the vanish effects: one progress value, played back to reappear."""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.boxes import Box, fit, low_box, paste, share
from webcam_fx.types import FrameContext, Image, Mask

_LOW = 4  # the hide region is computed at 1/4 resolution

# Per pixel (float, or uint8 holding only 0 and 1), or one value for the whole frame.
Visible = Mask | npt.NDArray[np.uint8] | np.float32


def hide_low(mask: Mask) -> Mask:
    """1/4-resolution 0..1 region to hide: the mask, a ~12 px halo and a soft edge."""
    h, w = mask.shape
    small = cv2.resize(mask, (max(1, w // _LOW), max(1, h // _LOW)), interpolation=cv2.INTER_AREA)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    soft = cv2.GaussianBlur(cv2.dilate(small, disc), (5, 5), 0)
    return cast(Mask, np.clip(soft * 3, 0, 1))


def person_box(mask: Mask) -> Box:
    """Where the person is, to anchor decorations; a central box when nobody is seen."""
    found = low_box(mask, threshold=0.5, pad=0)
    if found is not None:
        return found
    h, w = mask.shape
    return h // 4, h, w * 3 // 8, w * 5 // 8


def ramp(value: float, start: float, end: float) -> float:
    """0 up to start, 1 from end, linear between."""
    return min(max((value - start) / (end - start), 0.0), 1.0)


def writable(ctx: FrameContext, out: Image) -> Image:
    """out, or a copy when drawing on it would change a frame this effect does not own."""
    return out.copy() if out is ctx.frame and not ctx.owned else out


def hide_weight(mask: Mask) -> Mask:
    """Full-resolution 0..1 region to hide: the mask, a ~12 px halo and a soft edge."""
    h, w = mask.shape
    return cast(Mask, cv2.resize(hide_low(mask), (w, h)))


class RevealEffect:
    """Progress 0 shows the person, 1 hides them; restoring runs the same animation back."""

    name = ""
    box_share = 0.0  # part of the frame the last render worked on, for the stats log

    def __init__(self, duration_s: float) -> None:
        self._duration = duration_s
        self.state = "idle"  # idle | dissolving | hidden | restoring
        self._progress = 0.0
        self._anchor: Box = (0, 1, 0, 1)  # the person's box when the animation started

    @property
    def active(self) -> bool:
        return self.state != "idle"

    def trigger(self, action: str, ctx: FrameContext) -> None:
        if action == "disintegrate" and self.state == "idle":
            self._anchor = person_box(ctx.mask)
            self._plan(ctx)
            self.state, self._progress = "dissolving", 0.0
        elif action == "restore" and self.state == "hidden":
            self._anchor = person_box(ctx.mask)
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
        progress = self._progress
        low = hide_low(ctx.mask)
        found = low_box(low)
        box: Box | None = None
        hide: Mask = np.zeros((0, 0), np.float32)
        if found is not None:
            (ly0, ly1, lx0, lx1), box = fit(found, low.shape, ctx.mask.shape)
            y0, y1, x0, x1 = box
            hide = cast(Mask, cv2.resize(low[ly0:ly1, lx0:lx1], (x1 - x0, y1 - y0)))
        self._prepare(ctx, hide, box, progress)
        visible = self._visible(ctx, progress)
        self.box_share = share(box, ctx.mask.shape)
        if box is None:
            out = ctx.frame  # nothing to hide, so nothing to copy
        else:
            y0, y1, x0, x1 = box
            local = visible[y0:y1, x0:x1] if isinstance(visible, np.ndarray) else visible
            to_bg = hide * (1 - local)
            person = self._person(ctx, visible, progress, box)
            backdrop = self._backdrop(ctx, hide, box)
            blended = cast(Image, cv2.blendLinear(backdrop, person, to_bg, 1 - to_bg))
            out = self._finish(paste(ctx.frame, box, blended), progress)
        out = self._overlay(ctx, out, progress)
        if isinstance(visible, np.ndarray) and visible.dtype == np.uint8:
            # 0/1 per pixel: the mask where visible, else 0, the same as multiplying.
            ctx.mask = cast(Mask, cv2.copyTo(ctx.mask, visible, np.zeros_like(ctx.mask)))
        elif isinstance(visible, np.ndarray):
            ctx.mask = cast(Mask, cv2.multiply(ctx.mask, visible))
        else:
            ctx.mask = cast(Mask, ctx.mask * visible)
        if self.state == "dissolving" and progress >= 1.0:
            self.state = "hidden"
        elif self.state == "restoring" and progress <= 0.0:
            self.state = "idle"
        return out

    def _plan(self, ctx: FrameContext) -> None:
        """Called when an animation starts."""

    def _prepare(self, ctx: FrameContext, hide: Mask, box: Box | None, progress: float) -> None:
        """Called once per frame before the hooks below; hide covers box (None: nothing)."""

    def _visible(self, ctx: FrameContext, progress: float) -> Visible:
        """0..1: how much of the person remains, per pixel or for the whole frame.

        1 at progress 0, 0 at 1.
        """
        raise NotImplementedError

    def _person(self, ctx: FrameContext, visible: Visible, progress: float, box: Box) -> Image:
        """The image of the person to show where visible, cropped to box."""
        y0, y1, x0, x1 = box
        return ctx.frame[y0:y1, x0:x1]

    def _backdrop(self, ctx: FrameContext, hide: Mask, box: Box) -> Image:
        """What replaces the person, cropped to box."""
        y0, y1, x0, x1 = box
        return ctx.background[y0:y1, x0:x1]

    def _finish(self, out: Image, progress: float) -> Image:
        """Last step on the composite; out is a fresh image this effect may overwrite.

        Not called when nothing needs hiding.
        """
        return out

    def _overlay(self, ctx: FrameContext, out: Image, progress: float) -> Image:
        """Decorations anywhere in the frame, called every frame, with or without a person.

        ctx.mask still holds the whole person. Draw only on writable(ctx, out), and leave
        out unchanged at progress 0 and 1.
        """
        return out
