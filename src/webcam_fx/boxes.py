"""Bounding boxes for per-frame work: effects only change pixels near the person.

A blend weight below WEIGHT_MIN moves an 8-bit pixel by at most a quarter level, so work
outside the box of larger weights cannot change the picture.
"""

import numpy as np
import numpy.typing as npt

WEIGHT_MIN = 1 / 1024

Box = tuple[int, int, int, int]  # y0, y1, x0, x1


def low_box(low: np.ndarray, threshold: float = WEIGHT_MIN, pad: int = 1) -> Box | None:
    """Box around the values >= threshold, padded by pad pixels for interpolation."""
    rows = np.flatnonzero(low.max(axis=1) >= threshold)
    if not rows.size:
        return None
    cols = np.flatnonzero(low.max(axis=0) >= threshold)
    lh, lw = low.shape[:2]
    return (
        max(0, int(rows[0]) - pad),
        min(lh, int(rows[-1]) + 1 + pad),
        max(0, int(cols[0]) - pad),
        min(lw, int(cols[-1]) + 1 + pad),
    )


def fit(box: Box, low_shape: tuple[int, ...], full_shape: tuple[int, ...]) -> tuple[Box, Box]:
    """The low-resolution box and the full-resolution box it covers.

    Resizing a crop gives the same pixels as resizing the whole image only at an exact
    integer scale, so any other size falls back to the whole frame.
    """
    (lh, lw), (h, w) = low_shape[:2], full_shape[:2]
    s = h // lh
    if h != lh * s or w != lw * s:
        return (0, lh, 0, lw), (0, h, 0, w)
    y0, y1, x0, x1 = box
    return box, (y0 * s, y1 * s, x0 * s, x1 * s)


def paste(
    frame: npt.NDArray[np.uint8], box: Box, crop: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """A new image: frame with box replaced by crop, which must be a new array itself.

    When box is the whole frame, crop is returned as it is: no extra full-frame copy.
    """
    y0, y1, x0, x1 = box
    if (y0, y1, x0, x1) == (0, frame.shape[0], 0, frame.shape[1]):
        return crop
    out = frame.copy()
    out[y0:y1, x0:x1] = crop
    return out


def share(box: Box | None, shape: tuple[int, ...]) -> float:
    """The part of a frame of this shape that box covers."""
    if box is None:
        return 0.0
    y0, y1, x0, x1 = box
    return (y1 - y0) * (x1 - x0) / (shape[0] * shape[1])
