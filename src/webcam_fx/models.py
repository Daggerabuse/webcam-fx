"""The MediaPipe models: download from Google's official storage and verify SHA-256."""

import hashlib
import os
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models"
# filename -> (url, sha256)
MODELS = {
    "gesture_recognizer.task": (
        f"{BASE}/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
    ),
    "selfie_segmenter.tflite": (
        f"{BASE}/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
        "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
    ),
    "selfie_segmenter_landscape.tflite": (  # optional: --segmenter landscape
        f"{BASE}/image_segmenter/selfie_segmenter_landscape/float16/1/"
        "selfie_segmenter_landscape.tflite",
        "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e",
    ),
}


def _matches(path: Path, expected: str) -> bool:
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected


def verified(directory: Path) -> bool:
    return all(_matches(directory / name, sha) for name, (_, sha) in MODELS.items())


def fetch(directory: Path, report: Callable[[str], None] = print) -> bool:
    """Download what is missing or wrong. False on a hash mismatch; network errors raise."""
    directory.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, (url, expected) in MODELS.items():
        path = directory / name
        if path.exists():
            if _matches(path, expected):
                report(f"ok {name}")  # verified: never rewritten
                continue
            path.unlink()  # never leave an unverified model on disk
            report(f"replacing {name}: its hash does not match")
        report(f"downloading {name}")
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            print(f"HASH MISMATCH {name}: expected {expected}, got {actual}", file=sys.stderr)
            failed = True
            continue
        # Written beside the target and renamed, so an interrupted run leaves no partial model.
        part = path.with_name(path.name + ".part")
        try:
            part.write_bytes(data)
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
        report(f"ok {name} ({len(data)} bytes)")
    return not failed
