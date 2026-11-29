"""Frame sources: camera, video file, synthetic, and a drop-oldest threaded wrapper."""

import sys
import threading
import time
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np

from webcam_fx.config import CaptureConfig
from webcam_fx.types import Frame, Image, Mask

_READ_ATTEMPTS = 30  # consecutive failed reads before the camera counts as gone
_READ_RETRY_S = 0.03
_STALL_TIMEOUT_S = 5.0  # no frame for this long ends the stream with an error
_CLOSE_WAIT_S = 2.0  # how long close() waits for a read in progress


class FrameSource(Protocol):
    def read(self) -> Frame | None: ...  # None = end of stream

    def close(self) -> None: ...


class CameraSource:
    def __init__(self, config: CaptureConfig) -> None:
        self._cap = cv2.VideoCapture(config.camera, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"cannot open camera {config.camera}")
        want = "YUY2" if config.format == "yuy2" else "MJPG"  # auto: ask for MJPG, keep the result
        self._configure(want, config.width, config.height, config.fps)
        size = (config.width, config.height)
        if want == "MJPG" and self._fourcc() != want and size != (640, 480):
            print(
                f"camera refused MJPG (gave {self._fourcc()}); falling back to 640x480",
                file=sys.stderr,
            )
            self._configure(want, 640, 480, config.fps)
        # What the driver negotiated, which can differ from what was requested above.
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.info: dict[str, object] = {
            "reported_fps": round(self._cap.get(cv2.CAP_PROP_FPS), 2),
            "width": self.width,
            "height": self.height,
            "fourcc": self._fourcc(),
        }
        for _ in range(config.warmup_frames):
            self._cap.read()
        self._index = 0

    def _fourcc(self) -> str:
        code = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))

    def _configure(self, fourcc: str, width: int, height: int, fps: int) -> None:
        # FOURCC last: measured on DSHOW, setting the height afterwards reverts it to YUY2.
        # Other drivers want it first, so try that order too and trust only the read-back.
        props = [
            (cv2.CAP_PROP_FRAME_WIDTH, width),
            (cv2.CAP_PROP_FRAME_HEIGHT, height),
            (cv2.CAP_PROP_FPS, fps),
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*fourcc)),
        ]
        for order in (props, props[-1:] + props[:-1]):
            for prop, value in order:
                self._cap.set(prop, value)
            if self._fourcc() == fourcc:
                return

    def read(self) -> Frame | None:
        for _ in range(_READ_ATTEMPTS):  # a single failed read is not a dead camera
            t0 = time.perf_counter()
            ok, image = self._cap.read()
            t = time.perf_counter()
            if ok:
                self._index += 1
                return Frame(cast(Image, image), t, self._index - 1, t - t0)
            time.sleep(_READ_RETRY_S)
        raise RuntimeError(f"camera stopped delivering frames ({_READ_ATTEMPTS} failed reads)")

    def close(self) -> None:
        self._cap.release()


class VideoFileSource:
    def __init__(self, path: str | Path) -> None:
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"cannot open video file {path}")
        self._index = 0

    def read(self) -> Frame | None:
        ok, image = self._cap.read()
        t = time.perf_counter()
        if not ok:
            return None
        self._index += 1
        return Frame(cast(Image, image), t, self._index - 1)

    def close(self) -> None:
        self._cap.release()


class SyntheticSource:
    def __init__(
        self, width: int = 1280, height: int = 720, n_frames: int | None = None, seed: int = 0
    ) -> None:
        self._w, self._h, self._n = width, height, n_frames
        rng = np.random.default_rng(seed)
        x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        grad = np.stack([60 + 120 * x + 0 * y, 40 + 120 * y + 0 * x, 200 - 100 * x * y], axis=2)
        noise = rng.normal(0, 4, (height, width, 3))
        self.true_background: Image = np.clip(grad + noise, 0, 255).astype(np.uint8)
        self._axes = (max(1, width // 10), max(1, int(height * 0.3)))
        self._index = 0

    def _center(self, index: int) -> tuple[int, int]:
        # triangle wave, period 120 frames, sweeping nearly edge to edge
        phase = (index % 120) / 120
        tri = 1 - abs(2 * phase - 1)
        margin = self._axes[0] + 2
        return margin + round(tri * (self._w - 2 * margin)), self._h // 2

    def _draw(self, img: Image, index: int, color: tuple[int, int, int] | int) -> None:
        cv2.ellipse(img, self._center(index), self._axes, 0, 0, 360, color, -1)

    def mask_for(self, index: int) -> Mask:
        mask = np.zeros((self._h, self._w), np.uint8)
        self._draw(mask, index, 1)
        return mask.astype(np.float32)

    def read(self) -> Frame | None:
        if self._n is not None and self._index >= self._n:
            return None
        image = self.true_background.copy()
        self._draw(image, self._index, (30, 200, 240))
        self._index += 1
        return Frame(image, time.perf_counter(), self._index - 1)

    def close(self) -> None:
        pass


class ThreadedSource:
    def __init__(self, inner: FrameSource) -> None:
        self._inner = inner
        self.info: dict[str, object] = getattr(inner, "info", {})  # camera facts, if any
        self._cond = threading.Condition()
        self._slot: Frame | None = None
        self._ended = False
        self._stop = False
        self._error: str | None = None
        self._done = False  # the capture thread has left its loop
        self._abandoned = False  # close() gave up waiting: the thread releases the camera
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._capture()
        finally:
            with self._cond:
                self._done = True
                release_here = self._abandoned
            if release_here:
                self._inner.close()

    def _capture(self) -> None:
        while not self._stop:
            error = None
            try:
                frame = self._inner.read()
            except Exception as e:  # a dead capture thread must end the stream, not hang read()
                frame, error = None, str(e)
            with self._cond:
                if frame is None:
                    self._ended, self._error = True, error
                else:
                    self._slot = frame  # overwrites an unread frame: drop, never queue
                self._cond.notify_all()
            if frame is None:
                return

    def read(self) -> Frame | None:
        with self._cond:
            arrived = self._cond.wait_for(
                lambda: self._slot is not None or self._ended or self._stop,
                timeout=_STALL_TIMEOUT_S,
            )
            if not arrived:
                raise RuntimeError(f"camera stalled: no frame for {_STALL_TIMEOUT_S:g} s")
            frame, self._slot = self._slot, None
            if frame is None and self._error is not None:
                raise RuntimeError(self._error)
            return frame

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=_CLOSE_WAIT_S)
        with self._cond:
            if not self._done:  # releasing during a read is unsafe: the thread does it after
                self._abandoned = True
                print("camera read still blocked; releasing it when it returns", file=sys.stderr)
                return
        self._inner.close()
