"""Per-stage timing and rolling frame statistics."""

import time
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import cv2
import numpy as np

from webcam_fx.types import Image


class StageTimer:
    def __init__(self) -> None:
        self._acc: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._acc[name] = self._acc.get(name, 0.0) + time.perf_counter() - t0

    def add(self, name: str, seconds: float) -> None:
        """Record a duration measured elsewhere, e.g. on a worker thread."""
        self._acc[name] = self._acc.get(name, 0.0) + seconds

    def take(self) -> dict[str, float]:
        acc, self._acc = self._acc, {}
        return acc


class Stats:
    def __init__(self, window: int = 120) -> None:
        self._t_sent: deque[float] = deque(maxlen=window)
        self._latency: deque[float] = deque(maxlen=window)
        self._stages: deque[dict[str, float]] = deque(maxlen=window)
        self._last_index: int | None = None
        self.dropped = 0
        self.frames = 0

    def frame_done(
        self, t_captured: float, t_sent: float, index: int, stages: dict[str, float]
    ) -> None:
        if self._last_index is not None and index > self._last_index + 1:
            self.dropped += index - self._last_index - 1
        self._last_index = index
        self.frames += 1
        self._t_sent.append(t_sent)
        self._latency.append(t_sent - t_captured)
        self._stages.append(stages)

    @property
    def fps(self) -> float:
        if len(self._t_sent) < 2:
            return 0.0
        return (len(self._t_sent) - 1) / (self._t_sent[-1] - self._t_sent[0])

    def latency_ms(self, percentile: float) -> float:
        if not self._latency:
            return 0.0
        return float(np.percentile(self._latency, percentile)) * 1000

    @property
    def stage_ms(self) -> dict[str, float]:
        names = dict.fromkeys(k for s in self._stages for k in s)
        # Mean over the frames that have the stage: async stages do not report every frame.
        return {
            k: sum(s[k] for s in self._stages if k in s)
            / sum(1 for s in self._stages if k in s)
            * 1000
            for k in names
        }

    def summary(self) -> dict[str, object]:
        return {
            "frames": self.frames,
            "fps": round(self.fps, 2),
            "latency_ms": {f"p{p}": round(self.latency_ms(p), 2) for p in (50, 95, 99)},
            "stage_ms": {k: round(v, 2) for k, v in self.stage_ms.items()},
            "dropped": self.dropped,
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lat: dict[str, float] = s["latency_ms"]  # type: ignore[assignment]
        stages: dict[str, float] = s["stage_ms"]  # type: ignore[assignment]
        rows = [("frames", s["frames"]), ("fps", s["fps"])]
        rows += [(f"latency_ms {k}", v) for k, v in lat.items()]
        rows += [(f"stage_ms {k}", v) for k, v in stages.items()]
        rows.append(("dropped", s["dropped"]))
        return "\n".join(["| metric | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows])


def draw_overlay(image: Image, stats: Stats, extra: Sequence[str] = ()) -> None:
    lines = [
        f"FPS {stats.fps:.1f}",
        f"latency p50 {stats.latency_ms(50):.1f} ms  p95 {stats.latency_ms(95):.1f} ms",
        *(f"{k} {v:.2f} ms" for k, v in stats.stage_ms.items()),
        f"dropped {stats.dropped}",
        *extra,
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, text in enumerate(lines):
        org = (12, 30 + i * 28)
        cv2.putText(image, text, org, font, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, org, font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
