"""Lightning strike, afterimage dash and ninja smoke, the overlay hook and flash limits."""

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

NEW = ["afterimage-dash", "lightning-strike", "ninja-smoke"]
FLASHING = ["afterimage-dash", "lightning-strike"]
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
        effect = effects[i % 2]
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
        if name in FLASHING:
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
