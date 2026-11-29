"""Changes after the live tests: clean plate by default, r keeps the plate, fewer copies."""

from typing import cast

import numpy as np
import pytest

import webcam_fx.__main__ as cli
from webcam_fx.__main__ import build_parser, main
from webcam_fx.background import BackgroundModel
from webcam_fx.config import BackgroundConfig, Config
from webcam_fx.effects import EFFECTS, VanishEffect
from webcam_fx.pipeline import Pipeline
from webcam_fx.stats import StageTimer
from webcam_fx.types import Frame, FrameContext, Hand

DT = 1 / 30
EMPTY = np.zeros((180, 320), np.float32)
PERSON = EMPTY.copy()
PERSON[40:140, 120:200] = 1.0
CFG = BackgroundConfig(plate_countdown_s=1.0, plate_capture_s=1.0, plate_timeout_s=4.0)


def _room(level: int) -> np.ndarray:
    return np.full((180, 320, 3), level, np.uint8)


def _with_person(level: int) -> np.ndarray:
    frame = _room(level)
    frame[PERSON > 0] = (20, 20, 20)
    return frame


def _feed(model: BackgroundModel, frame: np.ndarray, mask: np.ndarray, n: int, t: float) -> float:
    for _ in range(n):
        t += DT
        model.update(frame, mask, t)
    return t


@pytest.mark.parametrize(
    ("argv", "plate"),
    [
        ([], True),
        (["--continuous"], False),
        (["--bench", "5"], False),  # benchmarks stay comparable
        (["--bench", "5", "--clean-plate"], True),
    ],
)
def test_live_runs_start_with_a_clean_plate(argv: list[str], plate: bool) -> None:
    assert cli._start_with_plate(build_parser().parse_args(argv)) is plate


def test_continuous_and_clean_plate_flags_exclude_each_other() -> None:
    small = ["--source", "synthetic", "--bench", "1", "--width", "64", "--height", "36"]
    assert main([*small, "--continuous"]) == 0
    with pytest.raises(SystemExit) as e:
        main(["--continuous", "--clean-plate", "--source", "synthetic", "--bench", "1"])
    assert e.value.code == 2


def test_failed_start_up_plate_says_it_falls_back_to_continuous_learning() -> None:
    model = BackgroundModel(CFG)
    model.request_clean_plate()
    _feed(model, _with_person(150), PERSON, 200, 0.0)  # the person never leaves
    assert model.metrics["state"] == "learning"
    assert "continuous learning" in model.plate_status


def test_failed_recapture_still_keeps_the_old_plate() -> None:
    model = BackgroundModel(CFG)
    model.request_clean_plate()
    t = _feed(model, _room(150), EMPTY, 80, 0.0)
    assert model.metrics["state"] == "frozen"
    model.request_clean_plate()
    _feed(model, _with_person(150), PERSON, 200, t)
    assert model.metrics["state"] == "frozen"
    assert "kept the old background" in model.plate_status


def test_r_continues_learning_from_the_plate() -> None:
    model = BackgroundModel(CFG)
    model.request_clean_plate()
    t = _feed(model, _room(150), EMPTY, 80, 0.0)
    assert model.metrics["state"] == "frozen"
    model.reset()
    _feed(model, _with_person(150), PERSON, 5, t)  # sitting in front of the plate
    assert model.metrics["state"] == "learning"
    assert model.coverage == 1.0  # nothing to re-learn, so no blurred guess behind them
    behind = model.estimate()[PERSON > 0]
    assert abs(float(behind.mean()) - 150) < 1


def test_r_without_a_plate_still_forgets() -> None:
    model = BackgroundModel(CFG)
    _feed(model, _room(150), EMPTY, 5, 0.0)
    assert model.coverage == 1.0
    model.reset()
    assert model.coverage == 0.0


class _Script:
    def __init__(self) -> None:
        self.mask = PERSON.copy()

    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[np.ndarray, list[Hand]]:
        return self.mask.copy(), []

    def close(self) -> None:
        pass


def test_the_effect_box_reaches_the_stats_log() -> None:
    script = _Script()
    pipeline = Pipeline(Config(), script)  # type: ignore[arg-type]
    pipeline.handle_key(ord("1"))
    for i in range(10):
        pipeline.process(Frame(_with_person(150), 10 + i * DT, i), StageTimer())
    share = pipeline.metrics()["effect_box"]
    assert isinstance(share, float) and 0 < share < 0.5


@pytest.mark.parametrize("name", ["ink-bleed", "pixel-dissolve", "refraction", "disintegrate"])
def test_nothing_to_hide_returns_the_frame_without_a_copy(name: str) -> None:
    effect = cast(VanishEffect, EFFECTS[name].build(Config()))
    frame = _with_person(150)
    ctx = FrameContext(frame, PERSON.copy(), _room(150), [], 0.0, DT)
    effect.trigger("disintegrate", ctx)
    for _ in range(150):  # well past every dissolve and particle flight
        effect.render(FrameContext(frame, PERSON.copy(), _room(150), [], 0.0, DT))
    assert effect.state == "hidden"
    empty = FrameContext(frame, EMPTY.copy(), _room(150), [], 0.0, DT)
    assert effect.render(empty) is frame  # the person has left: nothing to hide, no copy
