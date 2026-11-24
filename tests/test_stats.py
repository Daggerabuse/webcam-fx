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
    # One slow frame barely moves the mean; the max names the stage that spiked.
    s.frame_done(0, 3, 2, {"a": 0.002, "b": 0.25, "c": 0.005})  # c: reported by one frame
    assert s.stage_max_ms == pytest.approx({"a": 3.0, "b": 250.0, "c": 5.0})
    assert s.summary()["stage_max_ms"] == {"a": 3.0, "b": 250.0, "c": 5.0}
    assert "| stage_max_ms b | 250.0 |" in s.to_markdown()
    img = np.zeros((240, 480, 3), np.uint8)
    draw_overlay(img, s)  # the extra column must not break drawing
    assert img.any()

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


def test_overlay_shadow_is_as_wide_as_the_text() -> None:
    s = Stats()
    s.camera = {"reported_fps": 30.0, "width": 1280, "height": 720, "fourcc": "YUY2"}
    img = np.full((720, 1280, 3), 128, np.uint8)  # grey: shadow is darker, text brighter
    draw_overlay(img, s)
    grey = img[:, :, 0].astype(int)
    # Rightmost inked column of each pass; the long camera line is the widest.
    shadow_end = np.flatnonzero((grey < 64).any(axis=0))[-1]
    text_end = np.flatnonzero((grey > 192).any(axis=0))[-1]
    assert text_end > 500  # the long line was drawn
    assert abs(shadow_end - text_end) <= 2


def test_capture_stats_separate_camera_rate_from_processed_fps() -> None:
    s = Stats()
    assert s.capture() == {} and s.summary()["capture"] == {}  # synthetic / file sources
    assert "capture" not in s.to_markdown()

    s.camera = {"reported_fps": 30.0, "width": 1280, "height": 720, "fourcc": "YUY2"}
    draw_overlay(np.zeros((180, 320, 3), np.uint8), s)  # no frames yet: must not raise
    # The camera delivers 10 fps; the pipeline keeps every second frame, so 5 fps.
    for i in range(0, 21, 2):
        s.frame_done(i / 10, i / 10 + 0.02, i, {}, read_s=0.1 if i else 0.4)
    assert s.fps == pytest.approx(5.0)
    assert s.capture_fps == pytest.approx(10.0)
    assert s.dropped == 10
    assert s.read_ms(50) == pytest.approx(100.0)
    c = s.summary()["capture"]
    assert c["reported_fps"] == 30.0 and c["delivered_fps"] == 10.0  # type: ignore[index]
    md = s.to_markdown()
    for name in ("capture reported_fps", "capture delivered_fps", "capture read_ms p95"):
        assert name in md
