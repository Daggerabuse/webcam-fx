"""The shortcuts behind the performance work must not change any pixel that matters."""

import cv2
import numpy as np
import pytest

from webcam_fx.boxes import WEIGHT_MIN, fit, low_box
from webcam_fx.config import Config
from webcam_fx.effects import EFFECTS
from webcam_fx.pipeline import Pipeline
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import StageTimer, Stats
from webcam_fx.types import Frame, Hand


@pytest.mark.parametrize("scale", [2, 4])
def test_resizing_a_box_gives_the_same_pixels_as_the_whole_image(scale: int) -> None:
    rng = np.random.default_rng(1)
    low = np.zeros((180 * 4 // scale, 320 * 4 // scale), np.float32)
    low[40:90, 60:140] = rng.random((50, 80), dtype=np.float32)
    found = low_box(low)
    assert found is not None
    (ly0, ly1, lx0, lx1), (y0, y1, x0, x1) = fit(found, low.shape, (720, 1280))
    whole = cv2.resize(low, (1280, 720))
    part = cv2.resize(low[ly0:ly1, lx0:lx1], (x1 - x0, y1 - y0))
    assert np.array_equal(part, whole[y0:y1, x0:x1])
    outside = whole.copy()
    outside[y0:y1, x0:x1] = 0
    assert float(outside.max()) < WEIGHT_MIN  # nothing outside the box could show


def test_inexact_scales_fall_back_to_the_whole_frame() -> None:
    low = np.zeros((10, 10), np.float32)
    low[4, 4] = 1
    found = low_box(low)
    assert found is not None
    assert fit(found, low.shape, (41, 40)) == ((0, 10, 0, 10), (0, 41, 0, 40))


def test_empty_weights_have_no_box() -> None:
    assert low_box(np.full((8, 8), WEIGHT_MIN / 2, np.float32)) is None


class _Soft:
    """A soft-edged mask with the faint floor real segmenters leave everywhere."""

    def __init__(self, source: SyntheticSource) -> None:
        self.source = source

    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[np.ndarray, list[Hand]]:
        soft = cv2.GaussianBlur(self.source.mask_for(frame.index), (0, 0), 3)
        return np.maximum(soft, 1e-4), []

    def close(self) -> None:
        pass


@pytest.mark.parametrize("vanish", [n for n, s in EFFECTS.items() if s.kind == "vanish"])
def test_effects_never_draw_on_the_camera_frame(vanish: str) -> None:
    source = SyntheticSource(320, 180)
    pipeline = Pipeline(Config(), _Soft(source))  # type: ignore[arg-type]
    pipeline.demo(vanish)
    pipeline.handle_key(ord("2"))
    pipeline.handle_key(ord("3"))
    changed = 0
    for i in range(90):
        frame = source.read()
        assert frame is not None
        before = frame.image.copy()
        out = pipeline.process(Frame(frame.image, 100 + i / 30, i), StageTimer())
        assert np.array_equal(frame.image, before)
        changed += not np.array_equal(out, before)
    assert changed > 60  # the effects really ran


def test_stage_statistics_match_a_direct_computation() -> None:
    stats = Stats(window=10)
    for i in range(12):
        stages = {"a": 0.001 * (i + 1)}
        if i % 3 == 0:
            stages["b"] = 0.002 * i
        stats.frame_done(i, i + 0.01, i, stages)
    window = list(range(2, 12))
    assert stats.stage_ms["a"] == pytest.approx(np.mean([(i + 1) for i in window]))
    assert stats.stage_max_ms["a"] == pytest.approx(12.0)
    b = [2.0 * i for i in window if i % 3 == 0]
    assert stats.stage_ms["b"] == pytest.approx(np.mean(b))
    assert stats.stage_max_ms["b"] == pytest.approx(max(b))
