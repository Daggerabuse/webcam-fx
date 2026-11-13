import numpy as np
import pytest

from webcam_fx.stats import StageTimer, Stats, draw_overlay


def test_latency_percentiles() -> None:
    s = Stats()
    for i in range(5):
        s.frame_done(0.0, (i + 1) / 1000, i, {})  # latencies 1..5 ms
    assert s.latency_ms(50) == pytest.approx(3.0)
    assert s.latency_ms(100) == pytest.approx(5.0)
    assert Stats().latency_ms(50) == 0.0


def test_fps() -> None:
    s = Stats()
    assert s.fps == 0.0
    for i in range(31):
        s.frame_done(i / 30, i / 30, i, {})
    assert s.fps == pytest.approx(30.0)


def test_dropped_from_index_gaps() -> None:
    s = Stats()
    for i in (0, 1, 4, 5):
        s.frame_done(0.0, 0.1, i, {})
    assert s.dropped == 2
    assert s.frames == 4


def test_stage_means_and_timer() -> None:
    s = Stats()
    s.frame_done(0, 1, 0, {"a": 0.001, "b": 0.002})
    s.frame_done(0, 2, 1, {"a": 0.003, "b": 0.004})
    assert s.stage_ms == pytest.approx({"a": 2.0, "b": 3.0})
    assert list(s.stage_ms) == ["a", "b"]

    t = StageTimer()
    for _ in range(2):
        with t.stage("x"):
            pass
    got = t.take()
    assert list(got) == ["x"] and got["x"] >= 0
    assert t.take() == {}


def test_markdown_names() -> None:
    s = Stats()
    s.frame_done(0, 1, 0, {"overlay": 0.001})
    md = s.to_markdown()
    for name in ("fps", "latency_ms p95", "stage_ms overlay", "dropped", "frames"):
        assert name in md


def test_draw_overlay_changes_pixels() -> None:
    img = np.zeros((180, 320, 3), np.uint8)
    draw_overlay(img, Stats(), ["hello"])
    assert img.shape == (180, 320, 3) and img.dtype == np.uint8
    assert img.any()
