"""Turns noisy per-frame hand gestures into clean one-shot action events."""

from collections.abc import Sequence
from dataclasses import dataclass

from webcam_fx.config import GestureConfig
from webcam_fx.types import Hand


@dataclass(slots=True)
class _Track:
    hold_start: float | None = None
    last_seen: float = 0.0
    last_fired: float | None = None
    armed: bool = False  # True until this hold has fired


class GestureDebouncer:
    def __init__(self, config: GestureConfig) -> None:
        self._config = config
        self._tracks = {name: _Track() for name in config.actions}

    def update(self, hands: Sequence[Hand], t: float) -> list[str]:
        cfg = self._config
        seen = {h.gesture for h in hands if h.score >= cfg.min_score}
        fired: list[str] = []
        for name, action in cfg.actions.items():
            tr = self._tracks[name]
            # Checked before presence so a long gap between frames also counts as a release.
            if tr.hold_start is not None and t - tr.last_seen >= cfg.release_s:
                tr.hold_start = None
            if name not in seen:
                continue
            if tr.hold_start is None:
                tr.hold_start = t
                tr.armed = True
            tr.last_seen = t
            if (
                tr.armed
                and t - tr.hold_start >= cfg.hold_s
                and (tr.last_fired is None or t - tr.last_fired >= cfg.cooldown_s)
            ):
                tr.armed = False
                tr.last_fired = t
                fired.append(action)
        return fired
