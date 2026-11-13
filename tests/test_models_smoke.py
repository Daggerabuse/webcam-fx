"""MediaPipe API smoke test on a synthetic image. Skipped when models are not downloaded."""

from pathlib import Path

import mediapipe as mp
import numpy as np
import pytest

MODELS = Path(__file__).resolve().parent.parent / "models"
pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not (MODELS / "gesture_recognizer.task").exists(), reason="no models"),
]


def _image() -> mp.Image:
    rgb = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def test_gesture_recognizer_runs() -> None:
    vision = mp.tasks.vision
    options = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "gesture_recognizer.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    with vision.GestureRecognizer.create_from_options(options) as recognizer:
        result = recognizer.recognize_for_video(_image(), 0)
    # Noise contains no hands; the call and result shape are what is under test.
    assert result.gestures == []
    assert result.hand_landmarks == []


def test_image_segmenter_runs() -> None:
    vision = mp.tasks.vision
    options = vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "selfie_segmenter.tflite")),
        running_mode=vision.RunningMode.VIDEO,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    with vision.ImageSegmenter.create_from_options(options) as segmenter:
        result = segmenter.segment_for_video(_image(), 0)
    mask = result.confidence_masks[0].numpy_view()
    assert mask.dtype == np.float32
    assert mask.shape[:2] == (720, 1280)
    assert 0.0 <= float(mask.min()) and float(mask.max()) <= 1.0
