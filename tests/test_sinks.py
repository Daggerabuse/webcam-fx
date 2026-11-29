"""Virtual camera and window sinks, with fakes: no OBS device or real window is touched."""

import sys
import types

import numpy as np
import pytest

from webcam_fx import sinks
from webcam_fx.config import Config
from webcam_fx.perception import SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink, OutputWindowSink, PreviewSink, VirtualCamSink
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import Stats


class _FakeCamera:
    def __init__(self, width: int, height: int, fps: int, fmt: object) -> None:
        self.device = "Fake Virtual Camera"
        self.size = (width, height)
        self.frames: list[np.ndarray] = []
        self.closed = False

    def send(self, image: np.ndarray) -> None:
        self.frames.append(image.copy())

    def close(self) -> None:
        self.closed = True


def _fake_module(camera: object) -> types.ModuleType:
    module = types.ModuleType("pyvirtualcam")
    module.Camera = camera  # type: ignore[attr-defined]
    module.PixelFormat = types.SimpleNamespace(BGR="bgr")  # type: ignore[attr-defined]
    return module


def test_sends_resized_frames_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyvirtualcam", _fake_module(_FakeCamera))
    sink = VirtualCamSink(320, 180, 30)
    assert sink.device == "Fake Virtual Camera"
    sink.send(np.zeros((180, 320, 3), np.uint8))
    sink.send(np.zeros((480, 640, 3), np.uint8))  # camera delivered another size
    assert [f.shape for f in sink._cam.frames] == [(180, 320, 3)] * 2
    sink.close()
    assert sink._cam.closed


def test_missing_backend_is_a_clear_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_backend(*args: object, **kwargs: object) -> None:
        raise RuntimeError("virtual camera output could not be started")

    monkeypatch.setitem(sys.modules, "pyvirtualcam", _fake_module(no_backend))
    with pytest.raises(RuntimeError, match="OBS Studio"):
        VirtualCamSink(320, 180, 30)


def test_missing_package_is_a_clear_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyvirtualcam", None)  # makes the import fail
    with pytest.raises(RuntimeError, match="uv sync --extra vcam"):
        VirtualCamSink(320, 180, 30)


def test_virtual_camera_gets_the_frame_without_the_stats_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pyvirtualcam", _fake_module(_FakeCamera))
    source = SyntheticSource(320, 180, n_frames=3)
    reference = SyntheticSource(320, 180, n_frames=3)
    clean = [reference.read() for _ in range(3)]
    vcam = VirtualCamSink(320, 180, 30)
    run(source, [NullSink(), vcam], Pipeline(Config(), SyntheticPerception(source)), Stats())
    assert len(vcam._cam.frames) == 3
    for sent, frame in zip(vcam._cam.frames, clean, strict=True):
        assert frame is not None and np.array_equal(sent, frame.image)


class _KeepingSink:
    overlay = True

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def send(self, image: np.ndarray) -> None:
        self.frames.append(image)

    def close(self) -> None:
        pass


def _run_recording_background_input(
    show_stats: bool, sinks: list[object]
) -> tuple[list[np.ndarray], np.ndarray]:
    source = SyntheticSource(320, 180, n_frames=5)
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    learned_from: list[np.ndarray] = []  # the arrays themselves, so later drawing shows
    update = pipeline.background.update

    def recording_update(frame: np.ndarray, mask: np.ndarray) -> None:
        learned_from.append(frame)
        update(frame, mask)

    pipeline.background.update = recording_update  # type: ignore[method-assign]
    run(source, sinks, pipeline, Stats(), show_stats=show_stats)  # type: ignore[arg-type]
    return learned_from, pipeline.background.estimate()


def test_overlay_is_drawn_on_a_preview_only_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyvirtualcam", _fake_module(_FakeCamera))
    reference = SyntheticSource(320, 180, n_frames=5)
    clean = [reference.read() for _ in range(5)]
    preview, vcam = _KeepingSink(), VirtualCamSink(320, 180, 30)
    learned_from, background = _run_recording_background_input(True, [preview, vcam])
    _, background_no_overlay = _run_recording_background_input(False, [NullSink()])

    assert np.array_equal(background, background_no_overlay)
    for frame, seen, shown, sent in zip(
        clean, learned_from, preview.frames, vcam._cam.frames, strict=True
    ):
        assert frame is not None
        assert np.array_equal(seen, frame.image)  # never drawn on, even after the update
        assert np.array_equal(sent, frame.image)
        assert not np.array_equal(shown, frame.image)  # the preview does get the overlay


def _record_windows(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[np.ndarray]]:
    shown: dict[str, list[np.ndarray]] = {}
    monkeypatch.setattr(
        sinks.cv2, "imshow", lambda title, image: shown.setdefault(title, []).append(image.copy())
    )
    monkeypatch.setattr(sinks.cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(sinks.cv2, "getWindowProperty", lambda *a: 1.0)
    return shown


def test_output_window_never_gets_the_overlay_effect_names_or_debug_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown = _record_windows(monkeypatch)
    n = 12
    source = SyntheticSource(320, 180, n_frames=n)
    reference = SyntheticSource(320, 180, n_frames=n)
    clean = [reference.read() for _ in range(n)]
    output = OutputWindowSink()
    preview = PreviewSink(also_watch=(output.title,))
    # d cycles to the mask and background views; s turns the overlay off and on again.
    keys = iter([ord(k) for k in "d-d-s-s-d-e-"])
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    run(source, [output, preview], pipeline, Stats(), poll_key=lambda: next(keys, -1))
    assert len(shown[output.title]) == n
    for frame, sent, previewed in zip(clean, shown[output.title], shown["webcam-fx"], strict=True):
        assert frame is not None and np.array_equal(sent, frame.image)
        assert not np.array_equal(previewed, frame.image)  # overlay or a debug view


def test_closing_the_output_window_quits(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_windows(monkeypatch)
    monkeypatch.setattr(
        sinks.cv2, "getWindowProperty", lambda title, prop: 0.0 if "output" in title else 1.0
    )
    source = SyntheticSource(320, 180, n_frames=10)
    output = OutputWindowSink()
    preview = PreviewSink(also_watch=(output.title,))
    counter = NullSink()
    run(
        source,
        [output, preview, counter],
        Pipeline(Config(), SyntheticPerception(source)),
        Stats(),
        poll_key=preview.poll_key,
    )
    assert counter.count == 1
    monkeypatch.setattr(sinks.cv2, "pollKey", lambda: -1)
    assert output.poll_key() == ord("q")  # the bench, which has no preview
