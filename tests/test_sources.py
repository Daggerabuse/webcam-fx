import contextlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from webcam_fx.config import CaptureConfig
from webcam_fx.sources import CameraSource, SyntheticSource, ThreadedSource, VideoFileSource
from webcam_fx.types import Frame


def test_synthetic_basics() -> None:
    src = SyntheticSource(160, 90, n_frames=3)
    frames = [f for f in iter(src.read, None)]
    assert [f.index for f in frames] == [0, 1, 2]
    assert frames[0].image.shape == (90, 160, 3) and frames[0].image.dtype == np.uint8


def test_synthetic_deterministic() -> None:
    a, b = SyntheticSource(160, 90, seed=3), SyntheticSource(160, 90, seed=3)
    for _ in range(5):
        fa, fb = a.read(), b.read()
        assert fa is not None and fb is not None
        assert fa.image.tobytes() == fb.image.tobytes()


def test_synthetic_mask_and_motion() -> None:
    src = SyntheticSource(320, 180)
    frames = [src.read() for _ in range(31)]
    for i in (0, 30):
        f = frames[i]
        assert f is not None
        m = src.mask_for(i)
        assert m.dtype == np.float32 and m.shape == (180, 320)
        assert m.any()
        assert np.array_equal(f.image[m == 0], src.true_background[m == 0])
        assert not np.array_equal(f.image[m == 1], src.true_background[m == 1])
    assert not np.array_equal(src.mask_for(0), src.mask_for(30))


def test_video_file_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "t.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 48))
    for i in range(10):
        w.write(np.full((48, 64, 3), i * 20, np.uint8))
    w.release()
    src = VideoFileSource(path)
    frames = [f for f in iter(src.read, None)]
    src.close()
    assert [f.index for f in frames] == list(range(10))


def test_video_file_missing(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        VideoFileSource(tmp_path / "nope.avi")


_MJPG, _YUY2 = cv2.VideoWriter.fourcc(*"MJPG"), cv2.VideoWriter.fourcc(*"YUY2")


class FakeCapture:
    """Stands in for cv2.VideoCapture, with the DSHOW quirk seen on the real camera."""

    mjpg_supported = True
    last: "FakeCapture"

    def __init__(self, index: int, backend: int) -> None:
        self.props: dict[int, float] = {
            cv2.CAP_PROP_FOURCC: _YUY2,
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
            cv2.CAP_PROP_FPS: 30,
        }
        self.requested: list[float] = []  # every fourcc asked for
        self.reads = 0
        FakeCapture.last = self

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        self.reads += 1
        return True, np.zeros((2, 2, 3), np.uint8)

    def set(self, prop: int, value: float) -> bool:
        if prop == cv2.CAP_PROP_FOURCC:
            self.requested.append(value)
            if value == _MJPG and not self.mjpg_supported:
                return False
        self.props[prop] = value
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.props[cv2.CAP_PROP_FOURCC] = _YUY2  # a size change resets the format
        return True

    def get(self, prop: int) -> float:
        return self.props[prop]

    def release(self) -> None:
        pass


@pytest.fixture
def fake_capture(monkeypatch: pytest.MonkeyPatch) -> type[FakeCapture]:
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(FakeCapture, "mjpg_supported", True)
    return FakeCapture


@pytest.mark.parametrize("fmt", ["auto", "mjpg"])
def test_camera_mjpg_sticks_and_is_reported(fake_capture: type[FakeCapture], fmt: str) -> None:
    src = CameraSource(CaptureConfig(format=fmt))
    assert src.info == {"reported_fps": 30.0, "width": 1280, "height": 720, "fourcc": "MJPG"}
    assert (src.width, src.height) == (1280, 720)


@pytest.mark.parametrize("fmt", ["auto", "mjpg"])
def test_camera_mjpg_refused_falls_back_to_640x480(
    fake_capture: type[FakeCapture], monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    monkeypatch.setattr(fake_capture, "mjpg_supported", False)
    out = io.StringIO()
    with contextlib.redirect_stderr(out):
        src = CameraSource(CaptureConfig(format=fmt))
    assert src.info == {"reported_fps": 30.0, "width": 640, "height": 480, "fourcc": "YUY2"}
    assert (src.width, src.height) == (640, 480)
    assert "falling back to 640x480" in out.getvalue()


def test_camera_yuy2_is_requested_as_asked(fake_capture: type[FakeCapture]) -> None:
    src = CameraSource(CaptureConfig(format="yuy2"))
    assert src.info == {"reported_fps": 30.0, "width": 1280, "height": 720, "fourcc": "YUY2"}
    assert fake_capture.last.requested == [_YUY2]  # MJPG never asked for, no fallback


def test_camera_discards_warm_up_frames(fake_capture: type[FakeCapture]) -> None:
    src = CameraSource(CaptureConfig(warmup_frames=3))
    assert fake_capture.last.reads == 3
    frame = src.read()
    assert frame is not None and frame.index == 0  # the first frame the app sees


class FakeSource:
    def __init__(self, n: int, delay: float) -> None:
        self._n, self._delay, self._i = n, delay, 0
        self.closed = False

    def read(self) -> Frame | None:
        if self._i >= self._n:
            return None
        time.sleep(self._delay)
        self._i += 1
        return Frame(np.zeros((2, 2, 3), np.uint8), time.perf_counter(), self._i - 1)

    def close(self) -> None:
        self.closed = True


def _drain(src: ThreadedSource, delay: float) -> list[int]:
    got: list[int] = []
    while (f := src.read()) is not None:
        got.append(f.index)
        time.sleep(delay)
    return got


def test_threaded_drops_when_consumer_slow() -> None:
    inner = FakeSource(200, 0.001)
    src = ThreadedSource(inner)
    got = _drain(src, 0.005)
    t0 = time.perf_counter()
    src.close()
    assert time.perf_counter() - t0 < 1.5
    assert inner.closed
    assert got == sorted(set(got))  # strictly increasing, no repeats
    assert any(b - a > 1 for a, b in zip(got, got[1:], strict=False))


def test_threaded_no_drops_when_consumer_fast() -> None:
    src = ThreadedSource(FakeSource(20, 0.01))
    got = _drain(src, 0)
    src.close()
    assert got == list(range(20))
