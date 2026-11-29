"""Frame pipeline and the main loop."""

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

import cv2

from webcam_fx.background import BackgroundModel
from webcam_fx.config import Config
from webcam_fx.effects import Effect
from webcam_fx.effects.disintegrate import Disintegrate
from webcam_fx.effects.glitch import Glitch
from webcam_fx.gestures import GestureDebouncer
from webcam_fx.perception import Perceiver
from webcam_fx.sinks import Sink
from webcam_fx.sources import FrameSource
from webcam_fx.stats import StageTimer, Stats, append_stats_line, draw_overlay
from webcam_fx.types import Frame, FrameContext, Image

_VIEWS = ("output", "mask", "background")


class Pipeline:
    def __init__(self, config: Config, perceiver: Perceiver) -> None:
        self.config = config
        self.perceiver = perceiver
        self.background = BackgroundModel(config.background)
        self.debouncer = GestureDebouncer(config.gestures)
        self.disintegrate = Disintegrate(config.disintegrate)
        # Order matters: disintegrate narrows the mask that glitch then works on.
        self.effects: list[Effect] = [self.disintegrate, Glitch(config.glitch)]
        self.view = "output"
        self.auto_actions: list[str] = []  # fired every frame; used by the benchmark
        self._pending: list[str] = []
        self._last_t: float | None = None

    def process(self, frame: Frame, timer: StageTimer) -> Image:
        mask, hands = self.perceiver(frame, timer)
        with timer.stage("background"):
            self.background.update(frame.image, mask)
            background = self.background.estimate(match_exposure=True)
        t = frame.t_captured
        # Clamp so a stall (or the first frame) cannot make an animation jump.
        dt = 1 / 30 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.1)
        self._last_t = t
        ctx = FrameContext(frame.image, mask, background, hands, t, dt)
        with timer.stage("effects"):
            actions = self.debouncer.update(hands, t) + self._pending + self.auto_actions
            self._pending = []
            for action in actions:
                for effect in self.effects:
                    effect.trigger(action, ctx)
            for effect in self.effects:
                if effect.active:
                    ctx.frame = effect.render(ctx)
        if self.view == "mask":
            grey = cv2.convertScaleAbs(mask, alpha=255)
            return cast(Image, cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
        if self.view == "background":
            return background
        return ctx.frame

    def handle_key(self, key: int) -> None:
        if key == ord("d"):
            self.view = _VIEWS[(_VIEWS.index(self.view) + 1) % len(_VIEWS)]
        elif key == ord("r"):
            self.background.reset()
        elif key == ord("c"):
            self.background.request_clean_plate()
        elif key == ord("1"):
            # Each action is ignored unless it applies, so this toggles vanish/reappear.
            self._pending += ["disintegrate", "restore"]
        elif key == ord("2"):
            self._pending.append("glitch")

    def metrics(self) -> dict[str, object]:
        """State for the stats log: numbers and labels, never image data."""
        return {
            "background": self.background.metrics,
            "effect": self.disintegrate.state,
            "view": self.view,
            "tuning": asdict(self.config.background),
        }

    def status(self) -> list[str]:
        lines = [f"background known: {self.background.coverage:.0%}", self.background.status]
        if self.background.coverage < 0.95:
            lines.append("step out of frame to capture background")
        if plate := self.background.plate_status:
            lines.append(plate)
        active = [e.name for e in self.effects if e.active]
        if active:
            lines.append(f"effects: {', '.join(active)} ({self.disintegrate.state})")
        if self.view != "output":
            lines.append(f"view: {self.view}")
        return lines


def run(
    source: FrameSource,
    sinks: Sequence[Sink],
    pipeline: Pipeline,
    stats: Stats,
    *,
    max_frames: int | None = None,
    show_stats: bool = True,
    poll_key: Callable[[], int] | None = None,
    stats_log: Path | None = None,
) -> None:
    timer = StageTimer()
    stats.camera = getattr(source, "info", {})
    n = 0
    while max_frames is None or n < max_frames:
        # Timed so the stage times add up to the frame interval: with a camera this is
        # mostly idle time waiting for the next frame, not work.
        with timer.stage("source_wait"):
            frame = source.read()
        if frame is None:
            break
        n += 1
        image = pipeline.process(frame, timer)
        # Clean frame to the virtual camera first, so the overlay work does not delay it.
        with timer.stage("output"):
            for sink in sinks:
                if not sink.overlay:
                    sink.send(image)
        shown = image
        if show_stats:
            with timer.stage("overlay"):
                # A copy: image may be the source's frame or one the pipeline still holds.
                shown = image.copy()
                draw_overlay(shown, stats, pipeline.status())
        with timer.stage("output"):
            for sink in sinks:
                if sink.overlay:
                    sink.send(shown)
        t_sent = time.perf_counter()
        stats.frame_done(frame.t_captured, t_sent, frame.index, timer.take(), frame.read_s)
        if poll_key is not None:
            key = poll_key()
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                show_stats = not show_stats
            elif key == ord("l"):
                if stats_log is not None:
                    append_stats_line(stats_log, stats, pipeline.metrics())
            else:
                pipeline.handle_key(key)
