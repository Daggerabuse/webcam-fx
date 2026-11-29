import numpy as np

from webcam_fx.config import GestureConfig
from webcam_fx.gestures import (
    GestureDebouncer,
    merge_hands,
    mirror_hand,
    v_sign_score,
    with_v_fallback,
)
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


def _pose(index: float, middle: float, ring: float, pinky: float, spread: float) -> np.ndarray:
    """A 2D hand pointing up; each finger's length factor is 1 extended, negative curled."""
    p = np.zeros((21, 2), np.float32)
    p[0] = (0.5, 0.9)
    for k, (x, f, tilt) in enumerate(
        (
            (-0.06, index, -spread / 2),
            (-0.02, middle, spread / 2),
            (0.02, ring, 0.0),
            (0.06, pinky, 0.0),
        )
    ):
        base = 5 + 4 * k
        root = np.array([0.5 + x, 0.65], np.float32)
        d = np.array([np.sin(np.radians(tilt)), -np.cos(np.radians(tilt))], np.float32)
        p[base] = root
        p[base + 1] = root + d * 0.06  # PIP
        p[base + 2] = root + d * (0.06 + 0.05 * f)
        p[base + 3] = root + d * (0.06 + 0.09 * f)  # tip: below the PIP when f < 0
    return p


V_POSE = _pose(1, 1, -0.5, -0.5, 30)


def _rotated(p: np.ndarray, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    return ((p - 0.5) @ r.T + 0.5).astype(np.float32)


def test_v_sign_scores_high_at_any_rotation_and_when_mirrored() -> None:
    for degrees in (0, 25, -40, 90, 180):
        assert v_sign_score(_rotated(V_POSE, degrees), 1.0) > 0.9
    flipped = V_POSE.copy()
    flipped[:, 0] = 1 - flipped[:, 0]
    assert v_sign_score(flipped, 1.0) > 0.9


def test_v_sign_rejects_other_hand_shapes() -> None:
    shapes = {
        "open palm": _pose(1, 1, 1, 1, 30),
        "fingers together": _pose(1, 1, -0.5, -0.5, 0),
        "pointing": _pose(1, -0.5, -0.5, -0.5, 30),
        "fist": _pose(-0.5, -0.5, -0.5, -0.5, 30),
    }
    for name, shape in shapes.items():
        assert v_sign_score(shape, 1.0) < 0.5, name
    assert v_sign_score(np.zeros((21, 2), np.float32), 1.0) == 0.0


def test_v_sign_undoes_the_frame_aspect_ratio() -> None:
    stretched = V_POSE.copy()
    stretched[:, 0] = 0.5 + (stretched[:, 0] - 0.5) * 9 / 16
    assert v_sign_score(stretched, 16 / 9) > 0.9


def test_v_fallback_only_replaces_an_unusable_result() -> None:
    cfg = GestureConfig(v_fallback=True)
    unknown = Hand(V_POSE, "Right", "None", 0.8)
    assert with_v_fallback(unknown, 1.0, cfg).gesture == "Victory"
    sure = Hand(V_POSE, "Right", "Thumb_Up", 0.9)
    assert with_v_fallback(sure, 1.0, cfg) is sure
    open_palm = Hand(_pose(1, 1, 1, 1, 30), "Right", "None", 0.8)
    assert with_v_fallback(open_palm, 1.0, cfg).gesture == "None"


def test_v_fallback_result_fires_through_the_debouncer() -> None:
    cfg = GestureConfig(v_fallback=True)
    hands = [[with_v_fallback(Hand(V_POSE, "Right", "None", 0.8), 1.0, cfg)] for _ in range(30)]
    assert [a for _, a in feed(hands, cfg)] == [["disintegrate"]]


def test_mirror_hand_maps_back_to_the_original_frame() -> None:
    h = Hand(V_POSE, "Left", "Victory", 0.9)
    back = mirror_hand(mirror_hand(h))
    assert np.allclose(back.landmarks, h.landmarks) and back.handedness == "Left"
    assert mirror_hand(h).handedness == "Right"
    assert mirror_hand(h).landmarks[0, 0] == 1 - h.landmarks[0, 0]


def test_mirrored_result_only_fills_in() -> None:
    cfg = GestureConfig(mirror=True)
    found = hand("Thumb_Up")
    mirrored = hand("Victory")
    assert merge_hands([found], [mirrored], cfg) == [found]
    nothing = hand("None")
    assert merge_hands([nothing], [mirrored], cfg) == [nothing, mirrored]
    assert merge_hands([], [hand("Victory", 0.3), hand("None")], cfg) == []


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
