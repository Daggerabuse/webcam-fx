"""Download the MediaPipe models from Google's official storage and verify SHA-256.

This is the only network access in the project. Run: uv run python scripts/fetch_models.py
"""

import hashlib
import sys
import urllib.request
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
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    failed = False
    for name, (url, expected) in MODELS.items():
        path = MODELS_DIR / name
        if not path.exists():
            print(f"downloading {name}")
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            # Never leave an unverified model on disk.
            path.unlink(missing_ok=True)
            print(f"HASH MISMATCH {name}: expected {expected}, got {actual}", file=sys.stderr)
            failed = True
            continue
        path.write_bytes(data)
        print(f"ok {name} ({len(data)} bytes)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
