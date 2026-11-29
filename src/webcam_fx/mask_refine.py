"""Optional mask cleanup: motion-aware temporal smoothing and image-guided edges."""

from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.config import PerceptionConfig
from webcam_fx.types import Image, Mask

_MOTION_FULL = 0.06  # grey-level change (0..1) at which a pixel follows the new mask fully
_EDGE_LOW, _EDGE_HIGH = 0.2, 0.8  # refined values outside this range become 0 or 1

_Grey = npt.NDArray[np.float32]


class MaskRefiner:
    def __init__(self, config: PerceptionConfig) -> None:
        self._config = config
        self._grey: _Grey | None = None
        self._state: Mask | None = None

    def __call__(self, new: Mask, image: Image) -> Mask:
        """new and image have the same size; image is BGR."""
        grey = cast(_Grey, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
        if self._state is None or self._grey is None or self._state.shape != new.shape:
            self._state = new.astype(np.float32)
        else:
            # Still pixels average heavily (no flicker); moving ones follow the model at once
            # (no lag behind the person).
            motion = cv2.GaussianBlur(np.abs(grey - self._grey), (5, 5), 0)
            rate = self._config.refine_static_weight
            weight = rate + (1 - rate) * np.clip(motion / _MOTION_FULL, 0, 1)
            self._state = cast(Mask, weight * new + (1 - weight) * self._state)
        self._grey = grey
        guided = self._guided(grey, self._state)
        return cast(Mask, np.clip((guided - _EDGE_LOW) / (_EDGE_HIGH - _EDGE_LOW), 0, 1))

    def _guided(self, guide: _Grey, mask: Mask) -> Mask:
        """Guided filter: an edge-preserving blur that snaps the mask to image edges.

        The coefficients are smooth, so they are fitted at half size and applied at full size.
        """
        h, w = guide.shape
        half = (max(1, w // 2), max(1, h // 2))
        g = cv2.resize(guide, half, interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask, half, interpolation=cv2.INTER_AREA)
        k = (2 * max(1, self._config.refine_radius_px // 2) + 1,) * 2

        def box(a: Any) -> _Grey:
            return cast(_Grey, cv2.blur(a, k))

        mean_g, mean_m = box(g), box(m)
        slope = (box(g * m) - mean_g * mean_m) / (
            box(g * g) - mean_g * mean_g + self._config.refine_eps
        )
        offset = mean_m - slope * mean_g
        return cast(Mask, cv2.resize(box(slope), (w, h)) * guide + cv2.resize(box(offset), (w, h)))
