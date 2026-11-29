"""Turns noisy per-frame hand gestures into clean one-shot action events."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import median

import numpy as np
import numpy.typing as npt

from webcam_fx.config import GestureConfig
from webcam_fx.types import Hand

_FRAME_GAPS = 2.5  # a hold survives this many typical frame intervals without a result


def _ramp(value: float, low: float, high: float) -> float:
    return float(np.clip((value - low) / (high - low), 0, 1))


def v_sign_score(landmarks: npt.NDArray[np.float32], aspect: float) -> float:
    """0..1: index and middle extended and spread, ring and pinky curled.

    Uses distances from the wrist and one angle, so any hand rotation or side scores alike.
    aspect (width / height) undoes the normalised coordinates' stretch.
    """
    p = landmarks * np.array([aspect, 1.0], np.float32)
    palm = float(np.linalg.norm(p[9] - p[0]))
    if palm < 1e-6:
        return 0.0

    def reach(tip: int, pip: int) -> float:
        return float(np.linalg.norm(p[tip] - p[0]) - np.linalg.norm(p[pip] - p[0])) / palm

    a, b = p[8] - p[5], p[12] - p[9]
    norms = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norms < 1e-9:
        return 0.0
    angle = float(np.degrees(np.arccos(np.clip(np.dot(a, b) / norms, -1, 1))))
    return min(
        _ramp(reach(8, 6), 0.05, 0.3),
        _ramp(reach(12, 10), 0.05, 0.3),
        _ramp(-reach(16, 14), -0.1, 0.1),
        _ramp(-reach(20, 18), -0.1, 0.1),
        _ramp(angle, 6, 14),
        1 - _ramp(angle, 60, 85),
    )


def _acts(hand: Hand, config: GestureConfig) -> bool:
    return hand.gesture in config.actions and hand.score >= config.min_score


def with_v_fallback(hand: Hand, aspect: float, config: GestureConfig) -> Hand:
    """Label a hand Victory from its landmarks when the classifier gave no usable gesture."""
    if hand.gesture != "None" and hand.score >= config.min_score:
        return hand
    score = v_sign_score(hand.landmarks, aspect)
    return replace(hand, gesture="Victory", score=score) if score >= config.v_min_score else hand


def mirror_hand(hand: Hand) -> Hand:
    """Map a hand found on the mirrored frame back to the original frame."""
    landmarks = hand.landmarks.copy()
    landmarks[:, 0] = 1 - landmarks[:, 0]
    side = {"Left": "Right", "Right": "Left"}.get(hand.handedness, hand.handedness)
    return replace(hand, landmarks=landmarks, handedness=side)


def merge_hands(primary: list[Hand], mirrored: list[Hand], config: GestureConfig) -> list[Hand]:
    """Mirrored results only fill in when the normal pass produced no usable gesture."""
    if any(_acts(h, config) for h in primary):
        return primary
    return primary + [h for h in mirrored if _acts(h, config)]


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
        self._last_t: float | None = None
        self._intervals: deque[float] = deque(maxlen=9)

    def update(self, hands: Sequence[Hand], t: float) -> list[str]:
        cfg = self._config
        if self._last_t is not None and t > self._last_t:
            self._intervals.append(t - self._last_t)
        self._last_t = t
        # The median follows a slow camera but ignores a single stall.
        typical = median(self._intervals) if self._intervals else 0.0
        release_s = max(cfg.release_s, _FRAME_GAPS * typical)
        seen = {h.gesture for h in hands if h.score >= cfg.min_score}
        fired: list[str] = []
        for name, action in cfg.actions.items():
            tr = self._tracks[name]
            # Checked before presence so a long gap between frames also counts as a release.
            if tr.hold_start is not None and t - tr.last_seen >= release_s:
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
