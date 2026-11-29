"""Pluggable effects. Importing a module below registers its effect; the order is cycle order."""

from webcam_fx.effects import (
    afterimage_dash,  # noqa: F401
    disintegrate,  # noqa: F401
    echo,  # noqa: F401
    glitch,  # noqa: F401
    ink_bleed,  # noqa: F401
    lightning_strike,  # noqa: F401
    manga_panel,  # noqa: F401
    ninja_smoke,  # noqa: F401
    paper_cranes,  # noqa: F401
    petal_storm,  # noqa: F401
    pixel_dissolve,  # noqa: F401
    power_up_aura,  # noqa: F401
    refraction,  # noqa: F401
    shadow_sink,  # noqa: F401
)
from webcam_fx.effects.registry import EFFECTS, Effect, EffectSpec, VanishEffect, register

__all__ = ["EFFECTS", "Effect", "EffectSpec", "VanishEffect", "register"]
