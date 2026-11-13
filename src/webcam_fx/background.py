"""Online background model: learns the scene behind the person without a clean-plate step.

Every pixel that is safely outside the person mask updates a running average. Pixels the
person has never uncovered are "unknown" and get filled from the surrounding known colours.
"""

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt

from webcam_fx.config import BackgroundConfig
from webcam_fx.types import Image, Mask

_SMALL = 4  # mask morphology runs at 1/4 resolution
_FILL = 8  # the unknown-pixel fill is computed at 1/8 resolution


class BackgroundModel:
    def __init__(self, config: BackgroundConfig) -> None:
        self._config = config
        self._frames = 0
        self._bg: npt.NDArray[np.float32] | None = None
        self._known: npt.NDArray[np.uint8] | None = None  # 255 where the background was seen
        self._fill: Image | None = None

    def reset(self) -> None:
        self._bg = self._known = self._fill = None
        self._frames = 0

    @property
    def coverage(self) -> float:
        """Fraction of pixels whose true background has been observed."""
        return 0.0 if self._known is None else cv2.countNonZero(self._known) / self._known.size

    def update(self, frame: Image, mask: Mask) -> None:
        h, w = mask.shape
        if self._bg is None or self._known is None or self._bg.shape[:2] != (h, w):
            self._bg = np.zeros((h, w, 3), np.float32)
            self._known = np.zeros((h, w), np.uint8)
            self._fill = None

        # Grow the person region by a margin before deciding what is safe to learn from.
        small = cv2.resize(mask, (w // _SMALL, h // _SMALL), interpolation=cv2.INTER_LINEAR)
        k = 2 * max(1, self._config.margin_px // _SMALL) + 1
        grown = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        safe_small = (grown < self._config.safe_threshold).astype(np.uint8) * 255
        safe = cv2.resize(safe_small, (w, h), interpolation=cv2.INTER_NEAREST)

        first_seen = cv2.bitwise_and(safe, cv2.bitwise_not(self._known))
        seen_before = cv2.bitwise_and(safe, self._known)
        # alpha=1 copies the frame into newly uncovered pixels; a slow average elsewhere
        # follows lighting changes without letting brief mask errors burn in.
        cv2.accumulateWeighted(frame, self._bg, 1.0, mask=first_seen)
        cv2.accumulateWeighted(frame, self._bg, self._config.alpha, mask=seen_before)
        cv2.bitwise_or(self._known, safe, dst=self._known)
        self._frames += 1

    def estimate(self) -> Image:
        """Current background as uint8; unknown pixels are filled from their surroundings."""
        if self._bg is None or self._known is None:
            raise RuntimeError("estimate() called before the first update()")
        out = cast(Image, cv2.convertScaleAbs(self._bg))
        if cv2.countNonZero(self._known) == self._known.size:
            return out
        if self._fill is None or self._frames % self._config.fill_every == 0:
            self._fill = self._compute_fill(out)
        unknown = cv2.bitwise_not(self._known)
        cv2.copyTo(self._fill, unknown, out)
        return out

    def _compute_fill(self, bg: Image) -> Image:
        """Blurred extrapolation of known colours into unknown areas (normalised convolution).

        shortcut: a blur, not real inpainting, so large never-seen areas look smooth;
        upgrade to cv2.inpaint or a learned inpainter if that shows in practice.
        """
        assert self._known is not None
        h, w = self._known.shape
        size = (max(1, w // _FILL), max(1, h // _FILL))
        # Unknown pixels are zero in bg, so area-averaging already yields colour * weight.
        colour = cv2.resize(bg, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        weight = cv2.resize(self._known, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        weight /= 255.0
        # Each pass pulls colour one kernel further into the hole; stop once it is covered.
        for _ in range(64):
            if float(weight.min()) > 1e-3:
                break
            hole = weight <= 1e-3
            blurred_c = cv2.blur(colour, (9, 9))
            blurred_w = cv2.blur(weight, (9, 9))
            colour[hole] = blurred_c[hole]
            weight[hole] = blurred_w[hole]
        if float(weight.max()) <= 1e-3:
            return np.zeros_like(bg)  # nothing known yet
        filled = cv2.GaussianBlur(colour / np.maximum(weight, 1e-3)[..., None], (0, 0), 2)
        full = cv2.resize(cv2.convertScaleAbs(filled), (w, h), interpolation=cv2.INTER_LINEAR)
        return cast(Image, full)
