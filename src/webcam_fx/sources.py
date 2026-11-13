"""Frame sources: camera, video file, synthetic, and a drop-oldest threaded wrapper."""

import threading
import time
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np

from webcam_fx.config import CaptureConfig
from webcam_fx.types import Frame, Image, Mask


class FrameSource(Protocol):
    def read(self) -> Frame | None: ...  # None = end of stream

    def close(self) -> None: ...


class CameraSource:
    def __init__(self, config: CaptureConfig) -> None:
        self._cap = cv2.VideoCapture(config.camera, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"cannot open camera {config.camera}")
        # FOURCC first: uncompressed YUY2 caps most webcams at low fps at 720p
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        self._cap.set(cv2.CAP_PROP_FPS, config.fps)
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
        self._cond = threading.Condition()
        self._slot: Frame | None = None
        self._ended = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            try:
                frame = self._inner.read()
            except Exception:
                frame = None  # a dead capture thread must end the stream, not hang read()
            with self._cond:
                if frame is None:
                    self._ended = True
                else:
                    self._slot = frame  # overwrites an unread frame: drop, never queue
                self._cond.notify_all()
            if frame is None:
                return

    def read(self) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._slot is not None or self._ended or self._stop)
            frame, self._slot = self._slot, None
            return frame

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2)
        self._inner.close()
