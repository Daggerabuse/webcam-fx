"""Frame pipeline and the main loop."""

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

import cv2

from webcam_fx.background import BackgroundModel
from webcam_fx.config import Config
from webcam_fx.effects import EFFECTS, Effect, VanishEffect
from webcam_fx.gestures import GestureDebouncer
from webcam_fx.perception import Perceiver
from webcam_fx.sinks import Sink, VirtualCamSink
from webcam_fx.sources import FrameSource
from webcam_fx.stats import StageTimer, Stats, append_stats_line, draw_overlay
from webcam_fx.types import Frame, FrameContext, Image, Mask

_VIEWS = ("output", "mask", "background")
_VANISH_ACTIONS = ("disintegrate", "restore")
# A vanish gesture made during the opposite animation waits until this state is reached.
_BLOCKED_BY = {"restore": "dissolving", "disintegrate": "restoring"}
_READY = {"restore": "hidden", "disintegrate": "idle"}


class Pipeline:
    def __init__(self, config: Config, perceiver: Perceiver) -> None:
        self.config = config
        self.perceiver = perceiver
        self.background = BackgroundModel(config.background)
        self.debouncer = GestureDebouncer(config.gestures)
        built = {name: spec.build(config) for name, spec in EFFECTS.items()}
        self.vanish = [
            cast(VanishEffect, built[n]) for n, s in EFFECTS.items() if s.kind == "vanish"
        ]
        self.toggles = [built[n] for n, s in EFFECTS.items() if s.kind == "toggle"]
        # Order matters: a vanish effect narrows the mask the toggles then work on.
        self.effects: list[Effect] = [*self.vanish, *self.toggles]
        self.disintegrate = cast(VanishEffect, built["disintegrate"])
        self._current = next(e for e in self.vanish if e.name == config.vanish)
        self._selected = self._current  # takes over once the current effect is idle
        self.view = "output"
        self.auto_actions: list[str] = []  # fired every frame; used by the benchmark
        self._pending: list[str] = []
        self._queued: str | None = None  # a vanish gesture waiting for an animation
        self._last_t: float | None = None
        self._debug: tuple[Mask, Image] | None = None  # mask and background of the last frame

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
            gestures = self.debouncer.update(hands, t)
            for action in gestures:
                if action in _VANISH_ACTIONS:  # the newest vanish gesture replaces a waiting one
                    blocked = self._current.state == _BLOCKED_BY[action]
                    self._queued = action if blocked else None
            actions = gestures + self._pending + self.auto_actions
            self._pending = []
            # Never swapped mid-animation, or the person would pop back into view.
            if not self._current.active:
                self._current = self._selected
            if self._queued is not None and self._current.state == _READY[self._queued]:
                actions.append(self._queued)
                self._queued = None
            for action in actions:
                targets = [self._current] if action in _VANISH_ACTIONS else self.toggles
                for effect in targets:
                    effect.trigger(action, ctx)
            # While vanishing, a brief mask loss must not bring the person back into view.
            if self._current.active:
                ctx.mask = self.background.hide_mask(mask)
            for effect in self.effects:
                if effect.active:
                    out = effect.render(ctx)
                    # Never the camera's frame once an effect has made its own image.
                    ctx.owned = ctx.owned or out is not ctx.frame
                    ctx.frame = out
        self._debug = mask, background
        return ctx.frame

    def preview_image(self, output: Image) -> Image:
        """What the local preview shows. Debug views must never reach any other sink."""
        if self.view == "output" or self._debug is None:
            return output
        mask, background = self._debug
        if self.view == "background":
            return background
        grey = cv2.convertScaleAbs(mask, alpha=255)
        return cast(Image, cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))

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
        elif key == ord("3"):
            self._pending.append("echo")
        elif key == ord("e"):
            names = self.vanish
            self._selected = names[(names.index(self._selected) + 1) % len(names)]

    def demo(self, name: str) -> None:
        """Keep an effect running from the first frame, for benchmarks and demos."""
        if EFFECTS[name].kind == "toggle":
            self._pending.append(name)
            return
        self._current = self._selected = next(e for e in self.vanish if e.name == name)
        # Both are sent every frame and ignored unless applicable: an endless
        # dissolve/restore cycle, so the effect is animating for the whole run.
        self.auto_actions = list(_VANISH_ACTIONS)

    def metrics(self) -> dict[str, object]:
        """State for the stats log: numbers and labels, never image data."""
        return {
            "background": self.background.metrics,
            "effect": self._current.state,
            "vanish_effect": self._current.name,
            # Part of the frame the vanish effect worked on last frame: large means slow.
            "effect_box": round(float(getattr(self._current, "box_share", 0.0)), 4),
            "toggles": [e.name for e in self.toggles if e.active],
            "view": self.view,
            "tuning": asdict(self.config.background),
        }

    def status(self, effect_names: bool = True) -> list[str]:
        """Overlay lines. effect_names=False is for anything other than the local preview."""
        lines = [f"background known: {self.background.coverage:.0%}", self.background.status]
        if self.background.coverage < 0.95:
            lines.append("step out of frame to capture background")
        if plate := self.background.plate_status:
            lines.append(plate)
        if effect_names:
            label = f"vanish effect: {self._current.name}"
            if self._selected is not self._current:
                label += f" (next: {self._selected.name})"
            lines.append(label)
            active = [e.name for e in self.effects if e.active]
            if active:
                lines.append(f"effects: {', '.join(active)} ({self._current.state})")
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
        shown, public = pipeline.preview_image(image), image
        if show_stats:
            with timer.stage("overlay"):
                # A copy: image may be the source's frame or one the pipeline still holds.
                shown = shown.copy()
                draw_overlay(shown, stats, pipeline.status())
                # --vcam-overlay shows stats on the call, but never the effect names.
                if any(s.overlay and isinstance(s, VirtualCamSink) for s in sinks):
                    public = image.copy()
                    draw_overlay(public, stats, pipeline.status(effect_names=False))
        with timer.stage("output"):
            for sink in sinks:
                if sink.overlay:
                    sink.send(public if isinstance(sink, VirtualCamSink) else shown)
        t_sent = time.perf_counter()
        stats.frame_done(frame.t_captured, t_sent, frame.index, timer.take(), frame.read_s)
        if poll_key is not None:
            key = poll_key()
            if ord("A") <= key <= ord("Z"):  # Caps Lock or Shift
                key += ord("a") - ord("A")
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                show_stats = not show_stats
            elif key == ord("l"):
                if stats_log is not None:
                    append_stats_line(stats_log, stats, pipeline.metrics())
            else:
                pipeline.handle_key(key)
