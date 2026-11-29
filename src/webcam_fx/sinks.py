"""Frame sinks: headless counter, OpenCV preview window, virtual camera."""

import sys
from typing import Protocol

import cv2

from webcam_fx.types import Image


class Sink(Protocol):
    overlay: bool  # True: receives the frame with the stats overlay drawn on it

    def send(self, image: Image) -> None: ...

    def close(self) -> None: ...


class NullSink:
    overlay = True

    def __init__(self) -> None:
        self.count = 0

    def send(self, image: Image) -> None:
        self.count += 1

    def close(self) -> None:
        pass


class PreviewSink:
    overlay = True

    def __init__(self, title: str = "webcam-fx") -> None:
        self._title = title
        self._key = -1

    def send(self, image: Image) -> None:
        cv2.imshow(self._title, image)
        self._key = cv2.waitKey(1)

    def poll_key(self) -> int:
        key, self._key = self._key, -1
        return key & 0xFF if key != -1 else -1

    def close(self) -> None:
        try:
            cv2.destroyWindow(self._title)
        except cv2.error:
            pass  # no frame was ever shown, or the user already closed the window


class VirtualCamSink:
    """Sends frames to a system virtual camera (OBS Virtual Camera on Windows).

    Raises RuntimeError with a one-line reason when it cannot be created, so the
    caller can fall back to preview only.
    """

    overlay = False  # people on the call must never see the debug stats
    _failed = False  # set when a send fails; the preview carries on without this sink

    def __init__(self, width: int, height: int, fps: int) -> None:
        try:
            import pyvirtualcam  # optional GPLv2 dependency: the "vcam" extra
        except ImportError as e:
            raise RuntimeError("pyvirtualcam is not installed; run: uv sync --extra vcam") from e
        try:
            self._cam = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR)
        except RuntimeError as e:
            raise RuntimeError(f"no virtual camera backend (is OBS Studio installed?): {e}") from e
        self._size = (width, height)
        self.device: str = self._cam.device

    def send(self, image: Image) -> None:
        if self._failed:
            return
        if (image.shape[1], image.shape[0]) != self._size:
            # The camera may deliver a different size than was requested.
            image = cv2.resize(image, self._size)  # type: ignore[assignment]
        try:
            self._cam.send(image)
        except (RuntimeError, OSError) as e:  # the local preview keeps running without it
            self._failed = True
            print(f"virtual camera stopped, preview only: {e}", file=sys.stderr)

    def close(self) -> None:
        self._cam.close()
