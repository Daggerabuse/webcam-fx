import numpy as np

from webcam_fx.config import GestureConfig
from webcam_fx.gestures import GestureDebouncer
from webcam_fx.types import Hand

FPS = 30
EPS = 1e-9


def hand(gesture: str, score: float = 0.9) -> Hand:
    return Hand(
        landmarks=np.zeros((21, 2), np.float32), handedness="Right", gesture=gesture, score=score
    )


def feed(
    frames: list[list[Hand]], config: GestureConfig | None = None
) -> list[tuple[float, list[str]]]:
    """Feeds frames at 30 FPS; returns (t, actions) for every frame that fired something."""
    deb = GestureDebouncer(config or GestureConfig())
    out = []
    for i, hands in enumerate(frames):
        t = i / FPS
        actions = deb.update(hands, t)
        if actions:
            out.append((t, actions))
    return out


def held(gesture: str, n: int, score: float = 0.9) -> list[list[Hand]]:
    return [[hand(gesture, score)] for _ in range(n)]


def absent(n: int) -> list[list[Hand]]:
    return [[] for _ in range(n)]


def test_short_hold_does_not_fire() -> None:
    assert feed(held("Victory", 5) + absent(30)) == []


def test_long_hold_fires_once() -> None:
    fires = feed(held("Victory", 60))
    assert len(fires) == 1
    t, actions = fires[0]
    assert actions == ["disintegrate"]
    assert 0.3 <= t < 0.3 + 2 / FPS


def test_low_score_never_fires() -> None:
    assert feed(held("Victory", 60, score=0.59)) == []


def test_unmapped_gestures_never_fire() -> None:
    assert feed(held("Open_Palm", 60) + held("None", 60)) == []


def test_short_dropout_keeps_timer() -> None:
    fires = feed(held("Victory", 5) + absent(2) + held("Victory", 30))
    assert [(round(t * FPS), a) for t, a in fires] == [(9, ["disintegrate"])]


def test_dropout_after_firing_does_not_refire() -> None:
    fires = feed(held("Victory", 12) + absent(2) + held("Victory", 60))
    assert len(fires) == 1


def test_low_score_frames_count_as_dropout() -> None:
    frames = held("Victory", 5) + held("Victory", 2, score=0.1) + held("Victory", 30)
    assert len(feed(frames)) == 1


def test_refire_waits_for_cooldown() -> None:
    # Released after frame 14, held again from frame 21; the hold completes at 1.0 s but the
    # cooldown (first firing at 0.3 s) only ends at 1.8 s.
    fires = feed(held("Victory", 15) + absent(6) + held("Victory", 60))
    assert len(fires) == 2
    first, second = fires[0][0], fires[1][0]
    assert second >= first + 1.5 - EPS
    assert second < first + 1.5 + 2 / FPS


def test_refire_after_long_gap() -> None:
    fires = feed(held("Victory", 15) + absent(60) + held("Victory", 15))
    assert len(fires) == 2
    assert fires[1][0] < 3.0


def test_sequential_gestures_both_fire() -> None:
    fires = feed(held("Victory", 15) + absent(6) + held("Thumb_Up", 15))
    assert [a for _, a in fires] == [["disintegrate"], ["restore"]]


def test_two_hands_same_gesture_fire_once() -> None:
    frames = [[hand("Victory"), hand("Victory")] for _ in range(30)]
    assert [a for _, a in feed(frames)] == [["disintegrate"]]


def test_two_hands_different_gestures_fire_together() -> None:
    frames = [[hand("Victory"), hand("Closed_Fist")] for _ in range(30)]
    fires = feed(frames)
    assert len(fires) == 1
    assert fires[0][1] == ["disintegrate", "glitch"]


def test_no_hands_never_fires() -> None:
    assert feed(absent(300)) == []


def test_zero_hold_fires_on_first_frame_only() -> None:
    cfg = GestureConfig(actions={"Open_Palm": "shield"}, hold_s=0.0)
    fires = feed(held("Open_Palm", 60), cfg)
    assert fires == [(0.0, ["shield"])]
