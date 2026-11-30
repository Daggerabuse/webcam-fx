"""The webcam-fx camera: the patched softcam DLL (MIT) through ctypes.

The sender loads the *installed* DLL, so it and the filter inside Zoom, Discord and
browsers are always the same build (see packaging/softcam).
"""

import ctypes
import sys
from pathlib import Path
from typing import Any

import numpy as np

from webcam_fx.types import Image


def camera_dir() -> Path:
    """%ProgramFiles%\\webcam-fx\\camera, read from HKLM: a user can override the variable."""
    if sys.platform != "win32":
        raise OSError("the webcam-fx camera is Windows only")
    import winreg

    key = r"SOFTWARE\Microsoft\Windows\CurrentVersion"
    flags = winreg.KEY_READ | winreg.KEY_WOW64_64KEY
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key, 0, flags) as k:
        return Path(winreg.QueryValueEx(k, "ProgramFilesDir")[0]) / "webcam-fx" / "camera"


def installed() -> Path | None:
    if sys.platform != "win32":
        return None
    dll = camera_dir() / "x64" / "softcam.dll"
    return dll if dll.is_file() else None


def load(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))  # extern "C" __cdecl exports
    lib.scCreateCamera.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.scCreateCamera.restype = ctypes.c_void_p
    lib.scDeleteCamera.argtypes = [ctypes.c_void_p]
    lib.scDeleteCamera.restype = None
    lib.scSendFrame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.scSendFrame.restype = None
    lib.scIsConnected.argtypes = [ctypes.c_void_p]
    lib.scIsConnected.restype = ctypes.c_bool
    return lib


class Softcam:
    """One camera; softcam allows a single sender per system."""

    device = "webcam-fx"

    def __init__(self, lib: Any, width: int, height: int) -> None:
        w, h = width // 4 * 4, height // 4 * 4  # softcam needs multiples of 4
        if w < 4 or h < 4:
            raise ValueError(f"camera size too small: {width}x{height}")
        self.size = (w, h)
        self._lib = lib
        # framerate 0: send at once. Otherwise scSendFrame sleeps ~1 frame to pace;
        # the capture loop already runs at the camera's rate.
        self._cam = lib.scCreateCamera(w, h, 0.0)
        if not self._cam:
            raise RuntimeError("the webcam-fx camera is in use by another program")

    def send(self, image: Image) -> None:
        w, h = self.size
        # The DLL reads w*h*3 bytes from the pointer: anything else would read past the end.
        if image.shape != (h, w, 3) or image.dtype != np.uint8:
            raise ValueError(f"expected a {w}x{h} BGR uint8 frame, got {image.shape} {image.dtype}")
        image = np.ascontiguousarray(image)
        self._lib.scSendFrame(self._cam, image.ctypes.data)

    def close(self) -> None:
        if self._cam:
            # Without this the call keeps showing the last real frame, darkened.
            w, h = self.size
            black = np.zeros((h, w, 3), np.uint8)  # a name keeps it alive during the call
            self._lib.scSendFrame(self._cam, black.ctypes.data)
            self._lib.scDeleteCamera(self._cam)
            self._cam = None
