"""Frame sinks: headless counter, OpenCV preview window, virtual camera."""

import sys
from typing import Any, Protocol

import cv2

from webcam_fx import softcam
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


def _closed(title: str) -> bool:
    try:
        return bool(cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1)
    except cv2.error:
        return True


class PreviewSink:
    overlay = True

    def __init__(self, title: str = "webcam-fx", also_watch: tuple[str, ...] = ()) -> None:
        self._title = title
        self._watch = (title, *also_watch)  # closing any of these windows quits
        self._key = -1

    def send(self, image: Image) -> None:
        cv2.imshow(self._title, image)
        self._key = cv2.waitKey(1)  # also runs the other windows' events
        # The X button: without this the next imshow would reopen the window.
        if any(_closed(title) for title in self._watch):
            self._key = ord("q")

    def poll_key(self) -> int:
        key, self._key = self._key, -1
        return key & 0xFF if key != -1 else -1

    def close(self) -> None:
        try:
            cv2.destroyWindow(self._title)
        except cv2.error:
            pass  # no frame was ever shown, or the user already closed the window


class OutputWindowSink:
    """A window with only the clean output, for OBS Window Capture.

    Gets what the virtual camera gets: no overlay, no effect names, no debug views.
    Its events run in the preview's waitKey; poll_key is for runs without a preview.
    """

    overlay = False
    title = "webcam-fx output"

    def send(self, image: Image) -> None:
        cv2.imshow(self.title, image)

    def poll_key(self) -> int:
        key = cv2.pollKey()
        return ord("q") if _closed(self.title) else key & 0xFF if key != -1 else -1

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.title)
        except cv2.error:
            pass  # never shown, or already closed


class VirtualCamSink:
    """Sends frames to the installed webcam-fx camera (softcam), else to pyvirtualcam.

    Raises RuntimeError with a one-line reason when it cannot be created, so the
    caller can fall back to preview only.
    """

    overlay = False  # people on the call must never see the debug stats
    _failed = False  # set when a send fails; the preview carries on without this sink

    def __init__(self, width: int, height: int, fps: int) -> None:
        dll = softcam.installed()
        if dll is not None:
            try:
                self._cam: Any = softcam.Softcam(softcam.load(dll), width, height)
            except (OSError, AttributeError, ValueError) as e:  # bad DLL, missing export, size
                raise RuntimeError(f"the webcam-fx camera could not be started: {e}") from e
            self._size: tuple[int, int] = self._cam.size  # rounded down to multiples of 4
            self.device: str = self._cam.device
            return
        try:
            import pyvirtualcam  # optional GPLv2 dependency: the "vcam" extra
        except ImportError as e:
            if getattr(sys, "frozen", False):
                why = "the webcam-fx camera is not installed; see the README"
            else:
                why = "pyvirtualcam is not installed; run: uv sync --extra vcam"
            raise RuntimeError(why) from e
        try:
            self._cam = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR)
        except RuntimeError as e:
            raise RuntimeError(f"no virtual camera backend (is OBS Studio installed?): {e}") from e
        self._size = (width, height)
        self.device = self._cam.device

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
