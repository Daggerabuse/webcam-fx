"""Effect interface and registry. A new effect is one module that calls register()."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from webcam_fx.config import Config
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

        Return ctx.frame itself, or a new array the effect keeps no reference to: the
        pipeline treats any other array as its own copy, which later effects draw on.
        Draw on ctx.frame in place only when ctx.owned is True; otherwise it may be the
        camera's frame, which the background model and the virtual camera also use.
        """
        ...


class VanishEffect(Effect, Protocol):
    """Hides the person on "disintegrate" and brings them back on "restore"."""

    state: str  # idle | dissolving | hidden | restoring


@dataclass(frozen=True, slots=True)
class EffectSpec:
    name: str
    kind: str  # vanish: one selected at a time | toggle: independent on/off
    build: Callable[[Config], Effect]


EFFECTS: dict[str, EffectSpec] = {}


def register(name: str, kind: str, build: Callable[[Config], Effect]) -> None:
    if name in EFFECTS:
        raise ValueError(f"effect {name} is already registered")
    if kind not in ("vanish", "toggle"):
        raise ValueError(f"unknown effect kind {kind}")
    EFFECTS[name] = EffectSpec(name, kind, build)
