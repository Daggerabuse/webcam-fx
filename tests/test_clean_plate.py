"""Clean-plate capture, driven in memory with synthetic frames and masks."""

import numpy as np

from webcam_fx.__main__ import build_parser, main
from webcam_fx.background import BackgroundModel
from webcam_fx.config import BackgroundConfig, Config
from webcam_fx.perception import SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import Stats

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


class Clock:
    def __init__(self, model: BackgroundModel) -> None:
        self.model, self.t = model, 0.0

    def feed(self, frame: np.ndarray, mask: np.ndarray, n: int) -> None:
        for _ in range(n):
            self.t += DT
            self.model.update(frame, mask, self.t)


def _captured(level: int = 150) -> tuple[BackgroundModel, Clock]:
    model = BackgroundModel(CFG)
    clock = Clock(model)
    clock.feed(_with_person(90), PERSON, 5)
    model.request_clean_plate()
    clock.feed(_with_person(90), PERSON, 31)  # the person is still leaving at the countdown end
    clock.feed(_room(level), EMPTY, 45)
    return model, clock


def test_continuous_learning_is_the_default() -> None:
    model = BackgroundModel(BackgroundConfig())
    Clock(model).feed(_room(100), EMPTY, 10)
    assert model.metrics["state"] == "learning" and model.metrics["clean_plate"] == "idle"


def test_capture_averages_only_person_free_frames_then_freezes() -> None:
    model, _ = _captured()
    assert model.metrics["state"] == "frozen"
    assert model.coverage == 1.0
    assert model.estimate().mean() == 150  # no person frame and no 90-level frame got in


def test_capture_really_averages() -> None:
    model = BackgroundModel(CFG)
    clock = Clock(model)
    clock.feed(_room(100), EMPTY, 3)
    model.request_clean_plate()
    clock.feed(_room(100), EMPTY, 31)
    for i in range(40):
        clock.feed(_room(100 + (i % 2) * 10), EMPTY, 1)
    assert model.metrics["state"] == "frozen"
    assert 103 <= float(model._bg.mean()) <= 107  # type: ignore[union-attr]


def test_frozen_plate_ignores_later_frames_but_follows_exposure() -> None:
    model, clock = _captured()
    clock.feed(_with_person(150), PERSON, 300)
    assert float(model._bg.mean()) == 150  # type: ignore[union-attr]
    clock.feed(_with_person(120), PERSON, 60)  # exposure x0.8
    assert float(model._bg.mean()) == 150  # type: ignore[union-attr]
    assert abs(float(model.estimate(True)[PERSON > 0].mean()) - 120) < 2


def test_frozen_plate_survives_a_covered_lens() -> None:
    model, clock = _captured()
    clock.feed(_room(0), EMPTY, 400)  # far past the guard's reset hold
    assert model.metrics["state"] == "frozen"
    assert float(model._bg.mean()) == 150  # type: ignore[union-attr]


def test_second_press_recaptures_and_old_plate_serves_meanwhile() -> None:
    model, clock = _captured(150)
    model.request_clean_plate()
    clock.feed(_with_person(150), PERSON, 10)
    assert model.metrics["clean_plate"] == "countdown"
    assert model.metrics["state"] == "frozen"
    assert float(model._bg.mean()) == 150  # type: ignore[union-attr]
    clock.feed(_room(100), EMPTY, 90)
    assert model.metrics["state"] == "frozen" and model.metrics["clean_plate"] == "idle"
    assert float(model._bg.mean()) == 100  # type: ignore[union-attr]


def test_person_who_never_leaves_keeps_the_old_plate() -> None:
    model, clock = _captured(150)
    model.request_clean_plate()
    clock.feed(_with_person(150), PERSON, 200)
    assert model.metrics["state"] == "frozen"
    assert float(model._bg.mean()) == 150  # type: ignore[union-attr]
    assert "failed" in model.plate_status


def test_failed_first_capture_returns_to_learning() -> None:
    model = BackgroundModel(CFG)
    clock = Clock(model)
    model.request_clean_plate()
    clock.feed(_with_person(150), PERSON, 200)
    assert model.metrics["state"] == "learning" and model.metrics["clean_plate"] == "idle"
    assert "failed" in model.plate_status


def test_person_passing_through_the_capture_is_rejected() -> None:
    model = BackgroundModel(CFG)
    clock = Clock(model)
    model.request_clean_plate()
    clock.feed(_room(150), EMPTY, 40)
    clock.feed(_with_person(150), PERSON, 5)
    clock.feed(_room(150), EMPTY, 60)
    assert model.metrics["state"] == "frozen"
    assert float(model._bg.mean()) == 150  # type: ignore[union-attr]


def test_dark_frames_are_not_captured() -> None:
    model = BackgroundModel(CFG)
    clock = Clock(model)
    model.request_clean_plate()
    clock.feed(_room(150), EMPTY, 31)
    clock.feed(_room(0), EMPTY, 10)
    clock.feed(_room(150), EMPTY, 40)
    assert model.metrics["state"] == "frozen"
    assert float(model._bg.mean()) == 150  # type: ignore[union-attr]


def test_reset_returns_to_continuous_learning_from_the_plate() -> None:
    model, clock = _captured()
    model.reset()
    clock.feed(_room(150), EMPTY, 3)
    assert model.metrics["state"] == "learning"
    assert model.estimate().mean() == 150
    model.reset()  # no plate any more: this one forgets
    clock.feed(_room(80), EMPTY, 3)
    assert model.estimate().mean() == 80


def test_key_and_flag_reach_the_model() -> None:
    source = SyntheticSource(320, 180, n_frames=5)
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    keys = iter([ord("c")])
    run(source, [NullSink()], pipeline, Stats(), poll_key=lambda: next(keys, -1))
    assert pipeline.background.metrics["clean_plate"] == "countdown"
    assert any("step out" in line for line in pipeline.status())
    assert build_parser().parse_args(["--clean-plate"]).clean_plate
    assert not build_parser().parse_args([]).clean_plate


def test_main_runs_with_the_clean_plate_flag() -> None:
    argv = ["--source", "synthetic", "--bench", "5", "--width", "320", "--height", "180"]
    assert main([*argv, "--clean-plate"]) == 0
