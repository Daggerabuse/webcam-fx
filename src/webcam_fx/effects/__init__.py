"""Effect interface. Effects are registered by listing them in Pipeline; no plugin system."""

from typing import Protocol

from webcam_fx.types import FrameContext, Image


class Effect(Protocol):
    name: str

    @property
    def active(self) -> bool: ...

    def trigger(self, action: str, ctx: FrameContext) -> None:
        """React to an action name; unknown or inapplicable actions are ignored."""
        ...

    def render(self, ctx: FrameContext) -> Image:
        """Advance by ctx.dt and return the output image.

        Reads ctx.frame (the image so far) and may narrow ctx.mask so that later
        effects only touch what is still visible of the person.
        """
        ...
