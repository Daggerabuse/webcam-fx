"""v0.4 spike: register the patched softcam DLL, send a test pattern, time scSendFrame.

Run from an *administrator* terminal (registration writes to HKLM):
    uv run python scripts/spike_softcam.py C:\\path\\to\\x64\\softcam.dll [--seconds 60]

It registers the DLL, runs two phases of --seconds each at 1280x720
(1: scCreateCamera framerate=30, softcam paces; 2: framerate=0, we pace to 30 fps),
prints scSendFrame timings, sends a black frame, deletes the camera and unregisters.
"""

import argparse
import ctypes
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 1280, 720, 30  # softcam needs width and height to be multiples of 4
REGSVR32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "regsvr32.exe"


def regsvr32(dll: Path, unregister: bool = False) -> None:
    args = [str(REGSVR32), "/s"] + (["/u"] if unregister else []) + [str(dll)]
    code = subprocess.call(args)
    if code:
        raise SystemExit(f"{' '.join(args)} failed with exit code {code}")


def load(dll: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dll))  # extern "C" __cdecl exports
    lib.scCreateCamera.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.scCreateCamera.restype = ctypes.c_void_p
    lib.scDeleteCamera.argtypes = [ctypes.c_void_p]
    lib.scDeleteCamera.restype = None
    lib.scSendFrame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.scSendFrame.restype = None
    lib.scIsConnected.argtypes = [ctypes.c_void_p]
    lib.scIsConnected.restype = ctypes.c_bool
    return lib


def pattern(i: int, base: np.ndarray) -> np.ndarray:
    frame = base.copy()
    x = (i * 8) % W
    frame[:, x : x + 40] = 255  # moving white bar
    cv2.putText(
        frame, f"webcam-fx test {i:06d}", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4
    )
    return frame  # BGR uint8, top-down, contiguous: what scSendFrame wants


def percentile_ms(ns: list[int], p: float) -> float:
    return float(np.percentile(ns, p)) / 1e6


def phase(lib: ctypes.CDLL, framerate: float, seconds: float, base: np.ndarray) -> None:
    print(f"\n--- phase: scCreateCamera({W}, {H}, framerate={framerate:g}) for {seconds:g} s ---")
    cam = lib.scCreateCamera(W, H, framerate)
    if not cam:
        raise SystemExit("scCreateCamera failed (another softcam sender running, or a bad size?)")
    print(
        "Sending. Open the camera 'webcam-fx' in Discord / Zoom / Chrome now"
        " (reopen it after a phase switch)."
    )
    times: list[int] = []
    period = 1 / FPS
    start = time.perf_counter()
    next_at = start
    i = 0
    try:
        while time.perf_counter() - start < seconds:
            frame = pattern(i, base)
            t0 = time.perf_counter_ns()
            lib.scSendFrame(cam, frame.ctypes.data)
            times.append(time.perf_counter_ns() - t0)
            i += 1
            if framerate == 0:  # softcam does not pace; act like a 30 fps capture loop
                next_at += period
                time.sleep(max(0.0, next_at - time.perf_counter()))
        elapsed = time.perf_counter() - start
        print(
            f"frames {i}, {i / elapsed:.1f} fps; scSendFrame ms:"
            f" mean {np.mean(times) / 1e6:.3f}, p50 {percentile_ms(times, 50):.3f},"
            f" p95 {percentile_ms(times, 95):.3f}, max {max(times) / 1e6:.3f};"
            f" scIsConnected={lib.scIsConnected(cam)}"
        )
    finally:
        black = np.zeros((H, W, 3), np.uint8)
        for _ in range(3):  # a few, so a reader that polls slowly still picks one up
            lib.scSendFrame(cam, black.ctypes.data)
        lib.scDeleteCamera(cam)
        print("sent black frame, camera deleted")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "dll", type=Path, help="the x64 softcam.dll from the softcam-spike workflow artifact"
    )
    ap.add_argument("--seconds", type=float, default=60, help="length of each phase (default 60)")
    args = ap.parse_args()

    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise SystemExit("needs 64-bit Python on Windows (the x64 DLL)")
    if not ctypes.windll.shell32.IsUserAnAdmin():
        raise SystemExit("run this from an administrator terminal: registration writes to HKLM")
    dll = args.dll.resolve()
    if not dll.is_file():
        raise SystemExit(f"not found: {dll}")

    print(f"Registering {dll}")
    print("(the registry stores this absolute path: do not move the file until unregistered)")
    regsvr32(dll)
    try:
        lib = load(dll)
        base = np.zeros((H, W, 3), np.uint8)
        base[:, :, 0] = np.linspace(0, 200, W, dtype=np.uint8)  # blue ramp left to right
        base[:, :, 1] = np.linspace(0, 120, H, dtype=np.uint8)[:, None]  # green ramp top to bottom
        print(
            "\nWhat to check in each app: device name 'webcam-fx', moving bar and counter,\n"
            "smooth 30 fps, and that the picture turns black (not the last frame, darkened)\n"
            "when a phase ends."
        )
        phase(lib, FPS, args.seconds, base)
        phase(lib, 0, args.seconds, base)
        input("\nCheck the apps now show black. Close them, then press Enter to unregister...")
    finally:
        regsvr32(dll, unregister=True)
        print("Unregistered. 'webcam-fx' should be gone from camera lists after the apps restart.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
