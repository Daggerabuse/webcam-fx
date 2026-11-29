"""Data types shared by every pipeline stage. No heavy imports here."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Image = npt.NDArray[np.uint8]  # HxWx3, BGR
Mask = npt.NDArray[np.float32]  # HxW, 0..1, 1 = person


@dataclass(frozen=True, slots=True)
class Frame:
    image: Image
    t_captured: float  # time.perf_counter() right after the capture call returned
    index: int  # sequence number assigned by the source; gaps mean dropped frames
    read_s: float = 0.0  # seconds blocked in the camera read; 0 = not a camera


@dataclass(frozen=True, slots=True)
class Hand:
    landmarks: npt.NDArray[np.float32]  # (21, 2) x,y normalised to 0..1 of the image
    handedness: str  # "Left" or "Right"
    gesture: str  # MediaPipe category name, "None" when nothing is recognised
    score: float


@dataclass(slots=True)
class FrameContext:
    frame: Image
    mask: Mask
    background: Image  # current background estimate, same shape as frame
    hands: list[Hand]
    t: float  # seconds, monotonic
    dt: float  # seconds since the previous frame
    owned: bool = False  # frame is the pipeline's own copy, so effects may draw on it
