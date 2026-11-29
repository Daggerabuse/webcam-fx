"""Per-stage timing and rolling frame statistics."""

import json
import sys
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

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
        self._captured: deque[tuple[float, int]] = deque(maxlen=window)
        self._read: deque[float] = deque(maxlen=window)
        self._last_index: int | None = None
        self.camera: dict[str, object] = {}  # CameraSource.info; empty for other sources
        self.dropped = 0
        self.frames = 0

    def frame_done(
        self,
        t_captured: float,
        t_sent: float,
        index: int,
        stages: dict[str, float],
        read_s: float = 0.0,
    ) -> None:
        if self._last_index is not None and index > self._last_index + 1:
            self.dropped += index - self._last_index - 1
        self._last_index = index
        self.frames += 1
        self._t_sent.append(t_sent)
        self._latency.append(t_sent - t_captured)
        self._stages.append(stages)
        self._captured.append((t_captured, index))
        if read_s > 0:
            self._read.append(read_s)

    @property
    def fps(self) -> float:
        if len(self._t_sent) < 2:
            return 0.0
        return (len(self._t_sent) - 1) / (self._t_sent[-1] - self._t_sent[0])

    @property
    def capture_fps(self) -> float:
        """Frames the source delivered per second, including ones the pipeline dropped."""
        if len(self._captured) < 2:
            return 0.0
        (t0, i0), (t1, i1) = self._captured[0], self._captured[-1]
        return (i1 - i0) / (t1 - t0) if t1 > t0 else 0.0

    def read_ms(self, percentile: float) -> float:
        """Time the capture thread was blocked in the camera read, per frame."""
        if not self._read:
            return 0.0
        return float(np.percentile(self._read, percentile)) * 1000

    def capture(self) -> dict[str, object]:
        """Camera-side numbers; empty unless the source is a camera."""
        if not self.camera and not self._read:
            return {}
        return {
            **self.camera,
            "delivered_fps": round(self.capture_fps, 2),
            "read_ms": {f"p{p}": round(self.read_ms(p), 2) for p in (50, 95)},
        }

    def latency_ms(self, percentile: float) -> float:
        if not self._latency:
            return 0.0
        return float(np.percentile(self._latency, percentile)) * 1000

    def _stage_totals(self) -> dict[str, tuple[float, int, float]]:
        """Per stage, in one pass over the window: sum, frame count and maximum."""
        totals: dict[str, tuple[float, int, float]] = {}
        for stages in self._stages:
            for k, v in stages.items():
                total, n, top = totals.get(k, (0.0, 0, v))
                totals[k] = (total + v, n + 1, max(top, v))
        return totals

    @property
    def stage_ms(self) -> dict[str, float]:
        # Mean over the frames that have the stage: async stages do not report every frame.
        return {k: total / n * 1000 for k, (total, n, _) in self._stage_totals().items()}

    @property
    def stage_max_ms(self) -> dict[str, float]:
        """Slowest frame in the window per stage: shows which stage a latency spike is in."""
        return {k: top * 1000 for k, (_, _, top) in self._stage_totals().items()}

    def summary(self) -> dict[str, object]:
        return {
            "frames": self.frames,
            "fps": round(self.fps, 2),
            "latency_ms": {f"p{p}": round(self.latency_ms(p), 2) for p in (50, 95, 99)},
            "stage_ms": {k: round(v, 2) for k, v in self.stage_ms.items()},
            "stage_max_ms": {k: round(v, 2) for k, v in self.stage_max_ms.items()},
            "dropped": self.dropped,
            "capture": self.capture(),
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lat: dict[str, float] = s["latency_ms"]  # type: ignore[assignment]
        stages: dict[str, float] = s["stage_ms"]  # type: ignore[assignment]
        rows = [("frames", s["frames"]), ("fps", s["fps"])]
        rows += [(f"latency_ms {k}", v) for k, v in lat.items()]
        rows += [(f"stage_ms {k}", v) for k, v in stages.items()]
        rows += [(f"stage_max_ms {k}", round(v, 2)) for k, v in self.stage_max_ms.items()]
        rows.append(("dropped", s["dropped"]))
        for k, v in self.capture().items():
            if isinstance(v, dict):
                rows += [(f"capture {k} {p}", x) for p, x in v.items()]
            else:
                rows.append((f"capture {k}", v))
        return "\n".join(["| metric | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows])


def append_stats_line(path: Path, stats: Stats, extra: Mapping[str, object]) -> None:
    """Append one JSON line of numbers. A failed write must not stop the video."""
    record = {"time": round(time.time(), 3), **stats.summary(), **extra}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as e:
        print(f"stats log not written: {e}", file=sys.stderr)
    else:
        print(f"stats line appended to {path}", file=sys.stderr)


def draw_overlay(image: Image, stats: Stats, extra: Sequence[str] = ()) -> None:
    lines = [
        f"FPS {stats.fps:.1f}",
        f"latency p50 {stats.latency_ms(50):.1f} ms  p95 {stats.latency_ms(95):.1f} ms",
        *(
            f"{k} {total / n * 1000:.2f} ms  max {top * 1000:.0f}"
            for k, (total, n, top) in stats._stage_totals().items()
        ),
        f"dropped {stats.dropped}",
        *extra,
    ]
    if c := stats.capture():
        # Delivered far below reported means the camera, not the pipeline, sets the FPS.
        lines[1:1] = [
            f"camera {c.get('width')}x{c.get('height')} {c.get('fourcc')}: "
            f"reports {c.get('reported_fps')} fps, delivers {stats.capture_fps:.1f}",
            f"camera read p50 {stats.read_ms(50):.1f} ms  p95 {stats.read_ms(95):.1f} ms",
        ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, text in enumerate(lines):
        x, y = 12, 30 + i * 28
        # Outline from shifted copies at the same thickness: in OpenCV 5 a thicker stroke
        # has wider glyph advances, so a thick shadow drifts right of the text.
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            cv2.putText(image, text, (x + dx, y + dy), font, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(image, text, (x, y), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
