"""Regression tests for the failures found in the independent review."""

import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
import pytest

from webcam_fx import sources
from webcam_fx.__main__ import main
from webcam_fx.background import BackgroundModel
from webcam_fx.config import (
    BackgroundConfig,
    CaptureConfig,
    Config,
    GestureConfig,
    RefractionConfig,
)
from webcam_fx.effects.refraction import Refraction
from webcam_fx.gestures import GestureDebouncer
from webcam_fx.perception import Perception, SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink, PreviewSink, VirtualCamSink
from webcam_fx.sources import CameraSource, SyntheticSource, ThreadedSource
from webcam_fx.stats import StageTimer, Stats
from webcam_fx.types import Frame, FrameContext, Hand

W, H = 320, 180
ROOM = (100, 100, 100)


def _person_mask() -> np.ndarray:
    mask = np.zeros((H, W), np.float32)
    mask[40:140, 120:200] = 1
    return mask


def _scene(colour: tuple[int, int, int] = (30, 200, 240)) -> np.ndarray:
    image = np.full((H, W, 3), ROOM, np.uint8)
    image[40:140, 120:200] = colour
    return image


class _FakeVcam:
    def __init__(self, width: int, height: int, fps: int, fmt: object) -> None:
        self.device = "Fake Virtual Camera"
        self.frames: list[np.ndarray] = []
        self.fail = False

    def send(self, image: np.ndarray) -> None:
        if self.fail:
            raise RuntimeError("virtual camera went away")
        self.frames.append(image.copy())

    def close(self) -> None:
        pass


@pytest.fixture
def vcam(monkeypatch: pytest.MonkeyPatch) -> VirtualCamSink:
    module = types.ModuleType("pyvirtualcam")
    module.Camera = _FakeVcam  # type: ignore[attr-defined]
    module.PixelFormat = types.SimpleNamespace(BGR="bgr")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyvirtualcam", module)
    return VirtualCamSink(W, H, 30)


class _Keeping:
    overlay = True

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def send(self, image: np.ndarray) -> None:
        self.frames.append(image.copy())

    def close(self) -> None:
        pass


@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("presses", [1, 2])
def test_virtual_camera_never_gets_a_debug_view(
    vcam: VirtualCamSink, overlay: bool, presses: int
) -> None:
    vcam.overlay = overlay
    source = SyntheticSource(W, H, n_frames=6)
    reference = SyntheticSource(W, H, n_frames=6)
    clean = [f.image for f in iter(reference.read, None)]
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    preview = _Keeping()
    keys = iter([ord("d")] * presses)
    run(
        source,
        [preview, vcam],
        pipeline,
        Stats(),
        show_stats=overlay,
        poll_key=lambda: next(keys, -1),
    )
    sent = vcam._cam.frames
    assert pipeline.view != "output"
    assert not np.array_equal(preview.frames[-1], clean[-1])  # the preview does show it
    if overlay:
        # Stats text covers part of the frame. The person must still be there: the mask
        # view and the background view both replace exactly those pixels.
        person = source.mask_for(5) > 0
        assert float((sent[-1] == clean[-1]).all(axis=2)[person].mean()) > 0.5
    else:
        assert all(np.array_equal(a, b) for a, b in zip(sent, clean, strict=True))


def test_debug_view_name_stays_off_the_public_overlay() -> None:
    source = SyntheticSource(W, H, n_frames=1)
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    pipeline.handle_key(ord("d"))
    assert not any("view" in line for line in pipeline.status(effect_names=False))
    assert any("view" in line for line in pipeline.status())


def _track_closes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record closes and still run them, so no model handle outlives the test."""
    closed: list[str] = []
    close_source, close_perceiver = SyntheticSource.close, SyntheticPerception.close

    def source(self: SyntheticSource) -> None:
        closed.append("source")
        close_source(self)

    def perceiver(self: SyntheticPerception) -> None:
        closed.append("perceiver")
        close_perceiver(self)

    monkeypatch.setattr(SyntheticSource, "close", source)
    monkeypatch.setattr(SyntheticPerception, "close", perceiver)
    return closed


def test_every_resource_is_closed_when_the_preview_never_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = _track_closes(monkeypatch)
    monkeypatch.setattr(SyntheticSource, "read", lambda self: None)  # ends before frame one
    try:
        assert main(["--source", "synthetic", "--width", "64", "--height", "36"]) == 0
    except cv2.error:
        pytest.fail("closing the preview raised")
    assert closed == ["source", "perceiver"]


def test_one_failing_close_does_not_skip_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = _track_closes(monkeypatch)

    def broken(self: NullSink) -> None:
        raise ValueError("close failed")

    monkeypatch.setattr(NullSink, "close", broken)
    try:
        code = main(["--source", "synthetic", "--bench", "2", "--width", "64", "--height", "36"])
    except ValueError:
        pytest.fail("a failing close escaped")
    assert code == 0
    assert closed == ["source", "perceiver"]


def test_preview_close_tolerates_a_window_the_user_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gone(name: str) -> None:
        raise cv2.error("NULL window")

    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(cv2, "destroyWindow", gone)
    sink = PreviewSink()
    sink.send(np.zeros((2, 2, 3), np.uint8))
    sink.close()


class _Stuck:
    """A camera whose read blocks until the test lets it go."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.reading = threading.Event()
        self.in_read = False
        self.closed_during_read = False
        self.closed = threading.Event()

    def read(self) -> Frame | None:
        self.in_read = True
        self.reading.set()
        self.release.wait(10)
        self.in_read = False
        return None

    def close(self) -> None:
        self.closed_during_read = self.in_read
        self.closed.set()


def test_stalled_camera_ends_read_with_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, "_STALL_TIMEOUT_S", 0.1, raising=False)
    inner = _Stuck()
    source = ThreadedSource(inner)
    outcome: list[object] = []

    def reader() -> None:
        try:
            outcome.append(source.read())
        except RuntimeError as e:
            outcome.append(e)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    thread.join(1.0)
    try:
        assert not thread.is_alive(), "read() is still blocked on the stalled camera"
        assert isinstance(outcome[0], RuntimeError)
    finally:
        inner.release.set()
        source.close()


def test_close_never_releases_the_camera_during_a_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, "_CLOSE_WAIT_S", 0.05, raising=False)
    inner = _Stuck()
    source = ThreadedSource(inner)
    assert inner.reading.wait(1)
    try:
        close = threading.Thread(target=source.close, daemon=True)
        close.start()
        close.join(3)
        assert not close.is_alive()
        assert not inner.closed_during_read
    finally:
        inner.release.set()
    assert inner.closed.wait(2), "the capture thread must release the camera when it returns"
    assert not inner.closed_during_read


class _FlakyCapture:
    failures = 0

    def __init__(self, index: int, backend: int) -> None:
        self.left = _FlakyCapture.failures

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.left > 0:
            self.left -= 1
            return False, None
        return True, np.zeros((2, 2, 3), np.uint8)

    def set(self, prop: int, value: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        return cv2.VideoWriter.fourcc(*"MJPG") if prop == cv2.CAP_PROP_FOURCC else 2

    def release(self) -> None:
        pass


def test_transient_camera_read_failure_keeps_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", _FlakyCapture)
    monkeypatch.setattr(sources, "_READ_RETRY_S", 0.0, raising=False)
    camera = CameraSource(CaptureConfig(warmup_frames=0))
    camera._cap.left = 3  # type: ignore[attr-defined]
    frame = camera.read()
    assert frame is not None and frame.index == 0


def test_dead_camera_is_reported_not_a_clean_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", _FlakyCapture)
    monkeypatch.setattr(sources, "_READ_RETRY_S", 0.0, raising=False)
    camera = CameraSource(CaptureConfig(warmup_frames=0))
    camera._cap.left = 10_000  # type: ignore[attr-defined]
    source = ThreadedSource(camera)
    try:
        with pytest.raises(RuntimeError, match="camera"):
            source.read()
    finally:
        source.close()


def test_never_seen_pixels_survive_a_full_mask_loss_while_the_person_moves() -> None:
    model = BackgroundModel(BackgroundConfig())
    mask, empty = _person_mask(), np.zeros((H, W), np.float32)
    for i in range(30):
        model.update(_scene(), mask, i / 30)
    moved = _scene((90, 160, 180))  # shifted or relit: no longer what the mask last covered
    for i in range(30, 150):  # 4 s of lost mask, well inside dropout_max_frames
        model.update(moved, empty, i / 30)
    assert model._known is not None and model._known[90, 160] == 0


def test_room_is_learned_once_the_protection_runs_out() -> None:
    config = BackgroundConfig(dropout_max_frames=40)
    model = BackgroundModel(config)
    mask, empty = _person_mask(), np.zeros((H, W), np.float32)
    for i in range(30):
        model.update(_scene(), mask, i / 30)
    room = np.full((H, W, 3), ROOM, np.uint8)
    for i in range(30, 30 + 40 + config.absent_frames + 5):
        model.update(room, empty, i / 30)
    assert model._known is not None and model._known[90, 160] == 255


def test_uncovered_pixels_are_learned_while_the_mask_still_sees_the_person() -> None:
    model = BackgroundModel(BackgroundConfig(margin_px=8, ring_px=4))
    left, right = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    left[40:140, 40:100] = 1
    right[40:140, 220:280] = 1

    def scene(where: np.ndarray) -> np.ndarray:
        image = np.full((H, W, 3), ROOM, np.uint8)
        image[where > 0] = (30, 200, 240)
        return image

    for i in range(10):
        model.update(scene(left), left, i / 30)
    for i in range(10, 10 + BackgroundConfig().absent_frames + 10):
        model.update(scene(right), right, i / 30)
    assert model._known is not None and model._known[90, 70] == 255


def _bare_perception(recognize: Any) -> Perception:
    """A Perception with fake models, so this runs where the model files are absent."""
    p = object.__new__(Perception)
    mask = types.SimpleNamespace(numpy_view=lambda: np.zeros((36, 64), np.float32))
    p._config = Config().perception
    p._config = type(p._config)(infer_width=64)
    p._gestures = GestureConfig()
    p._segmenter = types.SimpleNamespace(
        segment_for_video=lambda *a: types.SimpleNamespace(confidence_masks=[mask]),
        close=lambda: None,
    )
    p._recognizer = types.SimpleNamespace(close=lambda: None)
    p._mirrored = None
    p._mask = None
    p._refiner = None
    p._ts_ms = -1
    p._pool = ThreadPoolExecutor(max_workers=1)
    p._job = None
    p._hands = []  # unused now; lets these tests fail on their assertion on the old code
    p._gesture_failed = False
    p._recognize = recognize  # type: ignore[method-assign]
    return p


def _frame(i: int) -> Frame:
    return Frame(np.zeros((36, 64, 3), np.uint8), 100 + i / 30, i)


def test_one_gesture_result_is_not_a_held_gesture() -> None:
    victory = Hand(np.zeros((21, 2), np.float32), "Right", "Victory", 0.9)
    unblock = threading.Event()
    calls: list[int] = []

    def recognize(image: object, ts: int) -> tuple[list[Hand], float]:
        calls.append(ts)
        if len(calls) > 1:
            unblock.wait(5)  # the worker stalls after one false detection
            return [], 0.0
        return [victory], 0.0

    perception = _bare_perception(recognize)
    debouncer = GestureDebouncer(GestureConfig())
    fired: list[str] = []
    try:
        perception(_frame(0), StageTimer())
        assert perception._job is not None
        perception._job.result(timeout=2)
        for i in range(1, 20):  # 0.63 s of frames while the worker is stuck
            _, hands = perception(_frame(i), StageTimer())
            fired += debouncer.update(hands, 100 + i / 30)
    finally:
        unblock.set()
        perception.close()
    assert fired == []


def test_gesture_worker_error_does_not_end_the_stream() -> None:
    def recognize(image: object, ts: int) -> tuple[list[Hand], float]:
        raise ValueError("transient model error")

    perception = _bare_perception(recognize)
    try:
        perception(_frame(0), StageTimer())
        assert perception._job is not None
        perception._job.exception(timeout=2)
        _, hands = perception(_frame(1), StageTimer())
        assert hands == []
    finally:
        perception.close()


@pytest.mark.parametrize("fps", [3, 5, 6])
def test_gestures_fire_at_low_frame_rates(fps: int) -> None:
    victory = Hand(np.zeros((21, 2), np.float32), "Right", "Victory", 0.9)
    debouncer = GestureDebouncer(GestureConfig())
    fired = [a for i in range(fps * 3) for a in debouncer.update([victory], i / fps)]
    assert fired == ["disintegrate"]


def test_gestures_fire_with_zero_release_time() -> None:
    victory = Hand(np.zeros((21, 2), np.float32), "Right", "Victory", 0.9)
    debouncer = GestureDebouncer(GestureConfig(release_s=0))
    fired = [a for i in range(60) for a in debouncer.update([victory], i / 30)]
    assert fired == ["disintegrate"]


def test_one_long_frame_gap_still_counts_as_a_release() -> None:
    victory = Hand(np.zeros((21, 2), np.float32), "Right", "Victory", 0.9)
    debouncer = GestureDebouncer(GestureConfig())
    fired: list[str] = []
    for i in range(5):
        fired += debouncer.update([victory], i / 30)
    fired += debouncer.update([victory], 4 / 30 + 0.45)  # a stall, not a slow camera
    assert fired == []


class _MaskScript:
    def __init__(self, masks: list[np.ndarray]) -> None:
        self.masks = masks
        self.i = 0

    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[np.ndarray, list[Hand]]:
        mask = self.masks[min(self.i, len(self.masks) - 1)]
        self.i += 1
        return mask.copy(), []

    def close(self) -> None:
        pass


@pytest.mark.parametrize("plate", [False, True])
@pytest.mark.parametrize("name", ["disintegrate", "ink-bleed", "pixel-dissolve", "refraction"])
def test_hidden_person_stays_hidden_through_a_mask_dropout(name: str, plate: bool) -> None:
    config = Config(vanish=name)
    mask, empty = _person_mask(), np.zeros((H, W), np.float32)
    room = np.full((H, W, 3), ROOM, np.uint8)
    script = _MaskScript([mask])
    pipeline = Pipeline(config, script)  # type: ignore[arg-type]
    timer = StageTimer()
    t = 10.0

    def step(image: np.ndarray, current: np.ndarray) -> np.ndarray:
        nonlocal t
        script.masks, script.i = [current], 0
        t += 1 / 30
        return pipeline.process(Frame(image, t, 0), timer)

    pipeline.background.update(room, empty, t)  # the room is known
    if plate:
        pipeline.background._bg[:] = room  # type: ignore[index]
        pipeline.background._known[:] = 255  # type: ignore[index]
        pipeline.background._frozen = True
    step(_scene(), mask)
    pipeline.handle_key(ord("1"))
    for _ in range(120):
        step(_scene(), mask)
        if pipeline._current.state == "hidden":
            break
    assert pipeline._current.state == "hidden"
    for _ in range(5):
        step(_scene(), mask)
    for _ in range(8):  # the segmenter loses the person, who has not moved
        out = step(_scene(), empty)
        behind = out[60:120, 140:180].astype(np.float32)
        assert float(np.abs(behind - 100).mean()) < 12


def test_virtual_camera_failure_keeps_the_preview_running(vcam: VirtualCamSink) -> None:
    source = SyntheticSource(W, H, n_frames=5)
    preview = _Keeping()
    vcam._cam.fail = True
    run(source, [vcam, preview], Pipeline(Config(), SyntheticPerception(source)), Stats())
    assert len(preview.frames) == 5


def test_refraction_works_only_around_the_person_on_real_masks() -> None:
    effect = Refraction(RefractionConfig())
    h, w = 720, 1280
    mask = np.full((h, w), 1e-6, np.float32)  # real segmenters leave tiny values everywhere
    cv2.ellipse(mask, (640, 400), (180, 300), 0, 0, 360, 1.0, -1)
    frame = np.full((h, w, 3), 90, np.uint8)
    ctx = FrameContext(frame, mask, frame.copy(), [], 0, 1 / 30)
    effect.trigger("disintegrate", ctx)
    effect.render(ctx)
    assert effect._roi is not None
    y0, y1, x0, x1 = effect._roi
    assert (y1 - y0) * (x1 - x0) < 0.5 * h * w


def test_bench_does_not_draw_the_overlay(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--source", "synthetic", "--bench", "3", "--width", "64", "--height", "36"]) == 0
    assert "overlay" not in capsys.readouterr().out
