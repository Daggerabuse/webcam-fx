"""MediaPipe wrappers: person mask and hands for one frame."""

import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Protocol, cast

import cv2
import mediapipe as mp
import numpy as np

from webcam_fx.config import GestureConfig, PerceptionConfig
from webcam_fx.gestures import merge_hands, mirror_hand, with_v_fallback
from webcam_fx.mask_refine import MaskRefiner
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import StageTimer
from webcam_fx.types import Frame, Hand, Image, Mask


class Perceiver(Protocol):
    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[Mask, list[Hand]]: ...

    def close(self) -> None: ...


SEGMENTERS = {
    "general": "selfie_segmenter.tflite",
    "landscape": "selfie_segmenter_landscape.tflite",
}


_FETCH = "uv run python scripts/fetch_models.py"


class Perception:
    def __init__(self, config: PerceptionConfig, gestures: GestureConfig | None = None) -> None:
        self._config = config
        self._gestures = gestures or GestureConfig()
        vision = mp.tasks.vision
        segmenter = SEGMENTERS[config.segmenter]
        for name in (segmenter, "gesture_recognizer.task"):
            if not (config.models_dir / name).exists():
                frozen = getattr(sys, "frozen", False)
                fix = "webcam-fx-cli.exe --fetch-models" if frozen else _FETCH
                raise RuntimeError(f"model {name} not found in {config.models_dir}; run: {fix}")

        def base(name: str) -> object:
            return mp.tasks.BaseOptions(model_asset_path=str(config.models_dir / name))

        self._segmenter = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=base(segmenter),
                running_mode=vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
        )

        def recognizer() -> Any:
            return vision.GestureRecognizer.create_from_options(
                vision.GestureRecognizerOptions(
                    base_options=base("gesture_recognizer.task"),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=config.num_hands,
                )
            )

        self._recognizer = recognizer()
        # A separate instance: VIDEO mode tracks hands, so it must see one consistent view.
        self._mirrored = recognizer() if self._gestures.mirror else None
        self._mask: Mask | None = None
        self._refiner = MaskRefiner(config) if config.mask_refine else None
        self._ts_ms = -1
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._job: Future[tuple[list[Hand], float]] | None = None
        self._gesture_failed = False  # reported once until recognition works again

    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[Mask, list[Hand]]:
        h, w = frame.image.shape[:2]
        scale = self._config.infer_width / w
        small = cv2.resize(frame.image, (self._config.infer_width, round(h * scale)))
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        )
        # VIDEO mode rejects non-increasing timestamps, which a fast file source can produce.
        self._ts_ms = max(self._ts_ms + 1, int(frame.t_captured * 1000))

        # Gesture recognition takes 15-23 ms, most of a 33 ms frame, so it runs on a
        # worker. Each finished result is reported exactly once: repeating it while the
        # worker is busy would count one detection as a held gesture. A frame that arrives
        # while the worker is busy is simply not submitted.
        hands: list[Hand] = []
        if self._job is not None and self._job.done():
            try:
                hands, seconds = self._job.result()
                timer.add("gesture_async", seconds)
                self._gesture_failed = False
            except Exception as e:  # gestures pause; the video must keep running
                if not self._gesture_failed:
                    print(f"gesture recognition failed: {e}", file=sys.stderr)
                self._gesture_failed = True
            self._job = None
        if self._job is None:
            self._job = self._pool.submit(self._recognize, mp_image, self._ts_ms)

        with timer.stage("segment"):
            result = self._segmenter.segment_for_video(mp_image, self._ts_ms)
            new = result.confidence_masks[0].numpy_view().reshape(small.shape[:2])
            a = self._config.mask_ema
            if self._refiner is not None:
                self._mask = self._refiner(new, cast(Image, small))
            elif self._mask is None:
                self._mask = new.copy()
            else:
                cv2.addWeighted(new, a, self._mask, 1 - a, 0, dst=self._mask)
            mask = cv2.resize(self._mask, (w, h), interpolation=cv2.INTER_LINEAR)

        return mask.astype(np.float32, copy=False), hands

    def _recognize(self, mp_image: Any, ts_ms: int) -> tuple[list[Hand], float]:
        t0 = time.perf_counter()
        hands = self._hands_from(self._recognizer.recognize_for_video(mp_image, ts_ms), mp_image)
        cfg = self._gestures
        if self._mirrored is not None and not any(
            h.gesture in cfg.actions and h.score >= cfg.min_score for h in hands
        ):
            flipped = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=cv2.flip(mp_image.numpy_view(), 1)
            )
            found = self._mirrored.recognize_for_video(flipped, ts_ms)
            mirrored = [mirror_hand(h) for h in self._hands_from(found, flipped)]
            hands = merge_hands(hands, mirrored, cfg)
        return hands, time.perf_counter() - t0

    def _hands_from(self, found: Any, image: Any) -> list[Hand]:
        hands = [
            Hand(
                landmarks=np.array([(p.x, p.y) for p in landmarks], dtype=np.float32),
                handedness=handedness[0].category_name,
                gesture=gestures[0].category_name,
                score=gestures[0].score,
            )
            for landmarks, handedness, gestures in zip(
                found.hand_landmarks, found.handedness, found.gestures, strict=True
            )
        ]
        if not self._gestures.v_fallback:
            return hands
        aspect = image.width / image.height
        return [with_v_fallback(h, aspect, self._gestures) for h in hands]

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._segmenter.close()
        self._recognizer.close()
        if self._mirrored is not None:
            self._mirrored.close()


class SyntheticPerception:
    """Ground-truth mask from a SyntheticSource, for tests and benchmarks without a person.

    If `real` is given it is run too, so its inference cost is measured, but its result
    is discarded (the models find no person in a drawn ellipse).
    """

    def __init__(self, source: SyntheticSource, real: Perceiver | None = None) -> None:
        self._source = source
        self._real = real

    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[Mask, list[Hand]]:
        if self._real is not None:
            self._real(frame, timer)
        with timer.stage("synthetic_mask"):
            return self._source.mask_for(frame.index), []

    def close(self) -> None:
        if self._real is not None:
            self._real.close()
