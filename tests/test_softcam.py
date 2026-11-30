"""The webcam-fx camera (softcam through ctypes), with a fake DLL: no camera is created."""

import ctypes
import hashlib
from pathlib import Path

import numpy as np
import pytest

from webcam_fx import softcam
from webcam_fx.config import Config
from webcam_fx.perception import SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import VirtualCamSink
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import Stats

ROOT = Path(__file__).resolve().parents[1]
# Changing the patch or the softcam commit is deliberate: update both here.
PATCH_SHA256 = "d34648e3e40e81d3d0af89f16f9c027c3d8dc4a58741c376a63542c7b9c5c428"
SOFTCAM_SHA = "afb424c2415b04da627fa1a7b4706575c2ba3010"  # tshino/softcam v1.8.1


class FakeDll:
    """Records what the real DLL would read from each frame pointer."""

    def __init__(self, create_ok: bool = True) -> None:
        self.create_ok = create_ok
        self.created: tuple[int, int, float] | None = None
        self.frames: list[np.ndarray] = []
        self.deleted = False

    def scCreateCamera(self, w: int, h: int, fps: float) -> int | None:
        self.created = (w, h, fps)
        return 1 if self.create_ok else None

    def scSendFrame(self, cam: int, bits: int) -> None:
        assert cam == 1 and not self.deleted and self.created is not None
        w, h, _ = self.created
        data = ctypes.string_at(bits, w * h * 3)
        self.frames.append(np.frombuffer(data, np.uint8).reshape(h, w, 3).copy())

    def scDeleteCamera(self, cam: int) -> None:
        self.deleted = True


def test_patch_and_softcam_commit_are_pinned() -> None:
    patch = (ROOT / "packaging/softcam/webcam-fx.patch").read_bytes()
    assert hashlib.sha256(patch).hexdigest() == PATCH_SHA256
    assert b"\r" not in patch  # .gitattributes keeps it LF, or git apply fails
    assert f"SOFTCAM_SHA: {SOFTCAM_SHA}" in (ROOT / ".github/workflows/release.yml").read_text()


def test_size_is_rounded_down_to_multiples_of_4_and_framerate_is_0() -> None:
    dll = FakeDll()
    cam = softcam.Softcam(dll, 1282, 723)
    assert cam.size == (1280, 720)
    assert dll.created == (1280, 720, 0.0)  # 0: scSendFrame never sleeps to pace
    assert cam.device == "webcam-fx"


def test_too_small_or_busy_camera_is_refused() -> None:
    with pytest.raises(ValueError):
        softcam.Softcam(FakeDll(), 3, 100)
    with pytest.raises(RuntimeError, match="in use"):
        softcam.Softcam(FakeDll(create_ok=False), 320, 180)


def test_send_checks_the_shape_and_copies_views_contiguous() -> None:
    dll = FakeDll()
    cam = softcam.Softcam(dll, 8, 4)
    with pytest.raises(ValueError):
        cam.send(np.zeros((4, 12, 3), np.uint8))  # would make the DLL read past the end
    with pytest.raises(ValueError):
        cam.send(np.zeros((4, 8, 3), np.float32))
    big = np.arange(4 * 16 * 3, dtype=np.uint8).reshape(4, 16, 3)
    view = big[:, ::2]  # not contiguous
    cam.send(view)
    assert np.array_equal(dll.frames[-1], view)


def test_close_sends_black_before_deleting_and_is_idempotent() -> None:
    dll = FakeDll()
    cam = softcam.Softcam(dll, 8, 4)
    cam.send(np.full((4, 8, 3), 200, np.uint8))
    cam.close()
    cam.close()
    assert dll.deleted and len(dll.frames) == 2
    assert not dll.frames[-1].any()


def _installed(monkeypatch: pytest.MonkeyPatch, dll: object) -> None:
    monkeypatch.setattr(softcam, "installed", lambda: Path("softcam.dll"))
    monkeypatch.setattr(softcam, "load", lambda path: dll)


def test_sink_prefers_the_installed_camera_and_resizes(monkeypatch: pytest.MonkeyPatch) -> None:
    dll = FakeDll()
    _installed(monkeypatch, dll)
    sink = VirtualCamSink(322, 182, 30)
    assert sink.device == "webcam-fx"
    sink.send(np.zeros((182, 322, 3), np.uint8))
    assert dll.frames[-1].shape == (180, 320, 3)
    sink.close()
    assert dll.deleted and not dll.frames[-1].any()


def test_sink_reports_a_broken_dll_as_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(path: Path) -> None:
        raise OSError("not a valid Win32 application")

    monkeypatch.setattr(softcam, "installed", lambda: Path("softcam.dll"))
    monkeypatch.setattr(softcam, "load", broken)
    with pytest.raises(RuntimeError, match="webcam-fx camera could not be started"):
        VirtualCamSink(320, 180, 30)


class _Keeping:
    overlay = True

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def send(self, image: np.ndarray) -> None:
        self.frames.append(image.copy())

    def close(self) -> None:
        pass


def test_camera_frame_is_never_mirrored_and_has_no_overlay_or_debug_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dll = FakeDll()
    _installed(monkeypatch, dll)
    n = 12
    source = SyntheticSource(320, 180, n_frames=n)
    clean = [f.image for f in iter(SyntheticSource(320, 180, n_frames=n).read, None)]
    assert not np.array_equal(clean[0], clean[0][:, ::-1])  # so a mirror would show
    vcam, preview = VirtualCamSink(320, 180, 30), _Keeping()
    # d cycles through the debug views; s turns the overlay off and on again.
    keys = iter([ord(k) for k in "d-d-s-s-d-e-"])
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    run(source, [preview, vcam], pipeline, Stats(), poll_key=lambda: next(keys, -1))
    vcam.close()
    sent = dll.frames[:-1]  # the last one is the black frame from close
    assert len(sent) == n
    for frame, out, shown in zip(clean, sent, preview.frames, strict=True):
        assert np.array_equal(out, frame)
        assert not np.array_equal(shown, frame)  # the preview gets the overlay or a debug view
