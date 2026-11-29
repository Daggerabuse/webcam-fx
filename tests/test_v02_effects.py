"""The v0.2 vanish effects, the overlay hook and the flash limits."""

from typing import Any, cast

import cv2
import numpy as np
import pytest

from webcam_fx.config import Config
from webcam_fx.effects import EFFECTS, flash
from webcam_fx.effects.flash import MAX_FLASHES, MAX_RISE, FlashLimiter
from webcam_fx.effects.reveal import person_box
from webcam_fx.pipeline import Pipeline
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import StageTimer
from webcam_fx.types import Frame, FrameContext, Hand, Image

NEW = [
    "afterimage-dash",
    "lightning-strike",
    "manga-panel",
    "ninja-smoke",
    "paper-cranes",
    "petal-storm",
    "power-up-aura",
    "shadow-sink",
]
FLASHING = ["afterimage-dash", "lightning-strike", "power-up-aura"]
DT = 1 / 30


@pytest.fixture(autouse=True)
def _fresh_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flash, "LIMITER", FlashLimiter())


def _ctx(t: float = 0.0, empty: bool = False) -> FrameContext:
    room = np.full((180, 320, 3), 90, np.uint8)
    mask = np.zeros((180, 320), np.float32)
    frame = room.copy()
    if not empty:
        mask[50:180, 120:200] = 1
        frame[mask > 0] = (30, 60, 80)
    return FrameContext(frame, mask, room, [], t, DT)


def _build(name: str) -> Any:
    return cast(Any, EFFECTS[name].build(Config()))


def _run(effect: Any, action: str, empty: bool) -> list[Image]:
    effect.trigger(action, _ctx(empty=empty))
    end = "hidden" if action == "disintegrate" else "idle"
    frames = []
    for i in range(200):
        ctx = _ctx(i * DT, empty)
        before = ctx.frame.copy()
        frames.append(effect.render(ctx))
        assert np.array_equal(ctx.frame, before), "drew on a frame it does not own"
        if effect.state == end:
            return frames
    raise AssertionError(f"{effect.name} never reached {end}")


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("empty", [False, True])
def test_vanishes_to_the_background_and_restores_exactly(name: str, empty: bool) -> None:
    effect = _build(name)
    start = _ctx(empty=empty)
    assert effect.render(start) is start.frame
    going = _run(effect, "disintegrate", empty)
    assert np.array_equal(going[-1], start.background)
    ctx = _ctx(empty=empty)
    assert np.array_equal(effect.render(ctx), ctx.background) and ctx.mask.max() == 0
    back = _run(effect, "restore", empty)
    assert np.array_equal(back[-1], start.frame)
    assert any((f != start.frame).any() for f in back[:-1])


def test_afterimage_drops_its_snapshot_when_done() -> None:
    effect = _build("afterimage-dash")
    _run(effect, "disintegrate", False)
    assert effect._snapshot is None
    _run(effect, "restore", False)
    assert effect._snapshot is None


def test_anchor_falls_back_to_the_middle_without_a_person() -> None:
    assert person_box(_ctx().mask) == (50, 180, 120, 200)
    y0, y1, x0, x1 = person_box(_ctx(empty=True).mask)
    assert 0 <= y0 < y1 <= 180 and 0 <= x0 < x1 <= 320


def test_limiter_allows_three_starts_in_any_second() -> None:
    limiter = FlashLimiter()
    starts = [i * 0.1 for i in range(60) if limiter.allow(i * 0.1)]
    assert len(starts) > MAX_FLASHES
    for t in starts:
        assert sum(t <= s < t + 1.0 for s in starts) <= MAX_FLASHES


def test_retriggering_fast_cannot_flash_more_often() -> None:
    effects = [_build(name) for name in FLASHING]  # the limit is shared between them
    flashed = 0
    for i in range(30):  # a new animation every 1/30 s
        effect = effects[i % len(effects)]
        effect._plan(_ctx(i * DT))
        flashed += effect._pulse(_ctx(i * DT), effect.flash_at) > 0
    assert flashed == MAX_FLASHES


@pytest.mark.parametrize("name", FLASHING)
def test_one_flash_per_animation(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[float] = []
    limiter = FlashLimiter()
    monkeypatch.setattr(limiter, "allow", lambda t: asked.append(t) is None)
    monkeypatch.setattr(flash, "LIMITER", limiter)
    effect = _build(name)
    _run(effect, "disintegrate", False)
    assert len(asked) == 1
    _run(effect, "restore", False)
    assert len(asked) == 2


def test_manga_dots_stay_coarse_and_are_built_once_per_resolution() -> None:
    effect = _build("manga-panel")
    assert all(effect._pitch(h) >= 6 for h in (180, 360, 720, 1080))
    _run(effect, "disintegrate", False)
    screen, lines = effect._screen, effect._lines
    _run(effect, "restore", False)
    assert effect._screen is screen and effect._lines is lines


@pytest.mark.parametrize("colour", [(230, 20, 20), (20, 230, 230), (5, 5, 5), (245, 245, 245)])
@pytest.mark.parametrize("dt", [DT, 0.1])  # 0.1 is the longest step the pipeline allows
def test_manga_cut_stays_within_the_limit_in_coloured_rooms(
    colour: tuple[int, int, int], dt: float
) -> None:
    room = np.full((180, 320, 3), colour, np.uint8)
    mask = _ctx().mask
    effect = _build("manga-panel")
    previous = float(room.mean())
    for action, end in [("disintegrate", "hidden"), ("restore", "idle")]:
        effect.trigger(action, FrameContext(room, mask.copy(), room, [], 0.0, dt))
        while effect.state != end:
            mean = float(effect.render(FrameContext(room, mask.copy(), room, [], 0.0, dt)).mean())
            assert abs(mean - previous) <= MAX_RISE + 1
            assert mean - float(room.mean()) <= MAX_RISE + 1
            previous = mean


@pytest.mark.parametrize("brightness", [0, 90, 230])
def test_aura_leaves_the_person_as_captured_until_the_burst(brightness: int) -> None:
    room = np.full((180, 320, 3), brightness, np.uint8)
    mask = _ctx().mask
    frame = room.copy()
    frame[mask > 0] = (30, 60, 80)
    effect = _build("power-up-aura")
    effect.trigger("disintegrate", FrameContext(frame, mask.copy(), room, [], 0.0, DT))
    checked = 0
    while effect._progress < effect.flash_at - effect.flash_half - DT:
        out = effect.render(FrameContext(frame, mask.copy(), room, [], 0.0, DT))
        assert np.array_equal(out[mask > 0], frame[mask > 0])
        checked += 1
    assert checked > 20


def test_petal_soft_layer_is_brief_and_never_solid(monkeypatch: pytest.MonkeyPatch) -> None:
    effect = _build("petal-storm")
    used: list[float] = []
    draw = effect._draw_soft

    def record(out: Image, points: Any, seen: Any, strength: float) -> None:
        used.append(effect._progress)
        assert 0 < strength <= 1
        draw(out, points, seen, strength)

    monkeypatch.setattr(effect, "_draw_soft", record)
    _run(effect, "disintegrate", False)
    assert used and min(used) > 0.41 and max(used) < 0.59
    assert len(used) * DT <= 0.4


def test_petals_are_capped() -> None:
    effect = _build("petal-storm")
    effect._plan(_ctx())
    assert len(effect._petals) == Config().petal_storm.petals <= 500


def _scene_ctx(dt: float, mask: np.ndarray | None = None) -> FrameContext:
    """A textured room and a textured person, so a reverse can be compared pixel for pixel."""
    rng = np.random.default_rng(3)
    room = rng.integers(60, 200, (180, 320, 3), np.uint8)
    if mask is None:
        mask = _ctx().mask
    frame = room.copy()
    frame[mask > 0] = rng.integers(20, 90, (int((mask > 0).sum()), 3), np.uint8)
    return FrameContext(frame, mask.copy(), room, [], 0.0, dt)


def _by_progress(effect: Any, action: str, mask: np.ndarray | None = None) -> dict[float, Image]:
    """Frames at exact steps of 1/64, keyed by progress."""
    effect._duration = 1.0  # with dt 1/64 the progress values are exact both ways
    effect.trigger(action, _scene_ctx(1 / 64, mask))
    end = "hidden" if action == "disintegrate" else "idle"
    frames = {}
    for _ in range(64):
        out = effect.render(_scene_ctx(1 / 64, mask))
        frames[effect._progress] = out
    assert effect.state == end
    return frames


@pytest.mark.parametrize("name", ["paper-cranes", "shadow-sink"])
def test_the_way_back_is_the_exact_reverse(name: str) -> None:
    effect = _build(name)
    going = _by_progress(effect, "disintegrate")
    back = _by_progress(effect, "restore")
    shared = sorted(set(going) & set(back))
    assert len(shared) == 63
    for progress in shared:
        assert np.array_equal(going[progress], back[progress]), progress


@pytest.mark.parametrize("height", [180, 720])
def test_cranes_are_few_and_paper_coloured(height: int) -> None:
    effect = _build("paper-cranes")
    width = height * 16 // 9
    mask = np.ones((height, width), np.float32)  # a person filling the whole frame
    frame = np.zeros((height, width, 3), np.uint8)
    effect.trigger("disintegrate", FrameContext(frame, mask, frame, [], 0.0, DT))
    assert 0 < len(effect._cranes) <= Config().paper_cranes.cranes <= 50
    assert len(effect._colours) == len(effect._cranes)
    assert min(min(c) for c in effect._colours) >= 170  # light even over black clothes


@pytest.mark.parametrize("left", [20, 240])  # you on the left, or on the right
def test_the_flock_flies_one_way(left: int) -> None:
    mask = np.zeros((180, 320), np.float32)
    mask[40:180, left : left + 60] = 1
    effect = _build("paper-cranes")
    effect.trigger("disintegrate", _scene_ctx(DT, mask))
    vx, vy = effect._cranes[:, 3], effect._cranes[:, 4]
    assert (vy < 0).all()  # up
    assert (vx > 0).all() if left < 160 else (vx < 0).all()  # towards the roomier side
    heading = np.degrees(np.arctan2(-vy, np.abs(vx)))
    assert heading.max() - heading.min() <= 15


@pytest.mark.parametrize("bottom", [180, 140])  # the floor out of view, and in view
def test_the_background_fills_your_place_while_you_sink(bottom: int) -> None:
    mask = np.zeros((180, 320), np.float32)
    mask[20:bottom, 130:190] = 1
    effect = _build("shadow-sink")
    effect._duration = 1.0
    effect.trigger("disintegrate", _scene_ctx(0.5, mask))
    ctx = _scene_ctx(0.5, mask)  # half way under
    out = effect.render(ctx)
    assert ctx.mask.max() == 0 and effect._person_now is None
    assert np.array_equal(out[20:50, 130:190], ctx.background[20:50, 130:190])
    assert not np.array_equal(out, ctx.background)


def _talisman_track(effect: Any, action: str, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Per frame: progress, whether smoke was drawn, and the talisman (opacity, height)."""
    seen: dict[str, Any] = {}
    draw_talisman, draw_smoke = effect._draw_talisman, effect._draw_smoke

    def talisman(out: Image, opacity: float, fall: float) -> None:
        blank = np.zeros_like(out)
        draw_talisman(blank, opacity, fall)  # alone on black, to see where it is
        rows = np.flatnonzero(blank.max(axis=(1, 2)) > 0)
        seen["talisman"] = (opacity, float(rows.mean()) if rows.size else None)
        draw_talisman(out, opacity, fall)

    def smoke(out: Image, mask: np.ndarray, strength: float, progress: float) -> None:
        seen["smoke"] = strength
        draw_smoke(out, mask, strength, progress)

    monkeypatch.setattr(effect, "_draw_talisman", talisman)
    monkeypatch.setattr(effect, "_draw_smoke", smoke)
    effect._duration = 1.0
    effect.trigger(action, _scene_ctx(1 / 64))
    track = []
    for _ in range(64):
        seen.clear()
        ctx = _scene_ctx(1 / 64)
        out = effect.render(ctx)
        track.append((effect._progress, "smoke" in seen, seen.get("talisman"), out, ctx))
    monkeypatch.undo()
    return track


def test_talisman_appears_after_the_smoke_falls_and_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    effect = _build("ninja-smoke")
    going = _talisman_track(effect, "disintegrate", monkeypatch)
    back = _talisman_track(effect, "restore", monkeypatch)

    # Once the smoke has cleared the slip is there to see, on an otherwise empty room.
    clear = [f for f in going if not f[1] and f[2] is not None]
    assert clear and all(not np.array_equal(f[3], f[4].background) for f in clear[:5])
    assert all(f[2] is None for f in going if f[0] < 0.38)  # not before the smoke is up
    heights = [f[2][1] for f in going if f[2] is not None]
    assert heights == sorted(heights) and heights[-1] - heights[0] > 30  # it falls
    assert going[-1][2] is None and np.array_equal(going[-1][3], going[-1][4].background)
    opacity = [f[2][0] for f in going if f[2] is not None]
    assert opacity[-1] < 0.1  # faded out, not switched off

    there = {f[0]: f[2] for f in going if f[2] is not None}
    again = {f[0]: f[2] for f in back if f[2] is not None}
    assert there == again  # the same places and opacities, met in the opposite order
    assert [f[0] for f in back] == sorted((f[0] for f in back), reverse=True)


class _Truth:
    def __init__(self, source: SyntheticSource) -> None:
        self.source = source

    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[np.ndarray, list[Hand]]:
        return self.source.mask_for(frame.index), []

    def close(self) -> None:
        pass


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("brightness", [0.3, 1.0])
def test_frame_mean_never_jumps_past_the_limit(name: str, brightness: float) -> None:
    source = SyntheticSource(640, 360)
    pipeline = Pipeline(Config(), _Truth(source))  # type: ignore[arg-type]
    pipeline.demo(name)  # endless vanish and restore
    previous = None
    for i in range(200):
        frame = source.read()
        assert frame is not None
        image = cast(Image, cv2.convertScaleAbs(frame.image, alpha=brightness))
        mean = float(pipeline.process(Frame(image, 100 + i * DT, i), StageTimer()).mean())
        if previous is not None:
            assert mean - previous <= MAX_RISE + 1, f"frame {i}"
        if name in [*FLASHING, "manga-panel"]:
            assert mean - float(image.mean()) <= MAX_RISE + 1, f"frame {i}"
        previous = mean


@pytest.mark.parametrize("name", list(EFFECTS))
def test_nothing_naming_an_effect_reaches_the_call(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_text(*args: object, **kwargs: object) -> None:
        raise AssertionError("an effect drew text")

    monkeypatch.setattr(cv2, "putText", no_text)
    source = SyntheticSource(320, 180)
    pipeline = Pipeline(Config(), _Truth(source))  # type: ignore[arg-type]
    pipeline.demo(name)
    for i in range(60):
        frame = source.read()
        assert frame is not None
        pipeline.process(Frame(frame.image, 100 + i * DT, i), StageTimer())
    assert not any(n in line for line in pipeline.status(effect_names=False) for n in EFFECTS)
