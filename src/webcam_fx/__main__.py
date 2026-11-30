"""Command line entry point."""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from webcam_fx import camera_install
from webcam_fx.background import scaled_radius
from webcam_fx.config import CaptureConfig, Config
from webcam_fx.effects import EFFECTS
from webcam_fx.models import fetch
from webcam_fx.perception import Perceiver, Perception, SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink, OutputWindowSink, PreviewSink, Sink, VirtualCamSink
from webcam_fx.sources import (
    CameraSource,
    FrameSource,
    SyntheticSource,
    ThreadedSource,
    VideoFileSource,
)
from webcam_fx.stats import Stats

# flag, config section, field, type, min, max, help
_TUNING: tuple[tuple[str, str, str, type, float, float, str], ...] = (
    (
        "--warmup-frames",
        "capture",
        "warmup_frames",
        int,
        0,
        300,
        "camera frames discarded at start",
    ),
    ("--infer-width", "perception", "infer_width", int, 64, 1920, "model input width in pixels"),
    ("--mask-ema", "perception", "mask_ema", float, 0.01, 1, "weight of the newest mask"),
    ("--alpha", "background", "alpha", float, 0.001, 1, "background learning rate per frame"),
    ("--margin-px", "background", "margin_px", int, 1, 200, "no learning this close to you"),
    ("--safe-threshold", "background", "safe_threshold", float, 0.01, 0.99, "mask below = safe"),
    ("--dropout-hold-frames", "background", "absent_frames", int, 1, 600, "mask-loss hold"),
    (
        "--dropout-max-frames",
        "background",
        "dropout_max_frames",
        int,
        1,
        18000,
        "longest image-evidence protection (evidence mode)",
    ),
    (
        "--dropout-diff",
        "background",
        "dropout_diff",
        float,
        1,
        255,
        "per-channel difference counted as changed (evidence mode)",
    ),
    ("--fill-every", "background", "fill_every", int, 1, 600, "frames between fill updates"),
    ("--guard-threshold", "background", "guard_threshold", float, 1, 255, "guard limit, maximum"),
    ("--guard-relative", "background", "guard_relative", float, 0.01, 1, "limit / room brightness"),
    ("--guard-floor", "background", "guard_floor", float, 0, 255, "guard limit, minimum"),
    ("--guard-hold-s", "background", "guard_hold_s", float, 0.1, 600, "seconds until new scene"),
    ("--black-level", "background", "black_level", float, 0, 255, "model darker = dark frame"),
    ("--ring-px", "background", "ring_px", int, 1, 199, "inner radius of the gain ring"),
    ("--gain-max", "background", "gain_max", float, 1, 4, "exposure gain limit (1 disables)"),
    ("--gain-ema", "background", "gain_ema", float, 0.01, 1, "weight of the newest gain"),
    ("--gesture-min-score", "gestures", "min_score", float, 0, 1, "lowest accepted gesture score"),
    ("--gesture-hold-s", "gestures", "hold_s", float, 0, 5, "gesture hold before firing"),
    ("--gesture-release-s", "gestures", "release_s", float, 0, 5, "tolerated gesture dropout"),
    ("--gesture-cooldown-s", "gestures", "cooldown_s", float, 0, 30, "time between firings"),
    ("--gesture-v-score", "gestures", "v_min_score", float, 0.01, 1, "lowest landmark V score"),
    ("--plate-countdown-s", "background", "plate_countdown_s", float, 0, 60, "time to step out"),
    ("--plate-capture-s", "background", "plate_capture_s", float, 0.1, 60, "averaging time"),
    ("--plate-timeout-s", "background", "plate_timeout_s", float, 0.1, 600, "give up after"),
    ("--plate-min-frames", "background", "plate_min_frames", int, 1, 3000, "frames for a plate"),
    (
        "--plate-settle-frames",
        "background",
        "plate_settle_frames",
        int,
        0,
        300,
        "clear frames first",
    ),
    ("--refine-radius-px", "perception", "refine_radius_px", int, 1, 32, "mask-refine radius"),
    ("--refine-eps", "perception", "refine_eps", float, 1e-5, 1, "lower hugs image edges more"),
    (
        "--refine-static-weight",
        "perception",
        "refine_static_weight",
        float,
        0.01,
        1,
        "newest mask's weight on still pixels",
    ),
    ("--refraction-amp-px", "refraction", "amplitude_px", float, 0, 40, "ripple size at 720p"),
    ("--refraction-edge-gain", "refraction", "edge_gain", float, 0, 20, "extra ripple on motion"),
    ("--pixel-block-px", "pixel_dissolve", "block_px", int, 2, 128, "block size at 720p"),
    ("--pixel-duration-s", "pixel_dissolve", "duration_s", float, 0.1, 10, "dissolve time"),
    ("--ink-duration-s", "ink_bleed", "duration_s", float, 0.1, 10, "bleed time"),
    ("--ink-roughness", "ink_bleed", "roughness", float, 0, 1, "how irregular the front is"),
    ("--echo-copies", "echo", "copies", int, 1, 12, "copies in the trail"),
    ("--echo-interval-s", "echo", "interval_s", float, 0.02, 2, "time between copies"),
    ("--echo-opacity", "echo", "opacity", float, 0.01, 1, "opacity of the newest copy"),
)


def _bounded(kind: type, low: float, high: float) -> Callable[[str], float]:
    def parse(text: str) -> float:
        try:
            value: float = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a valid {kind.__name__}: {text}") from None
        if not low <= value <= high:  # also rejects nan
            raise argparse.ArgumentTypeError(f"must be between {low} and {high}")
        return value

    return parse


def _jsonl_path(text: str) -> Path:
    path = Path(text)
    if path.suffix != ".jsonl":  # the extension is what keeps the log out of git
        raise argparse.ArgumentTypeError("the stats log must end in .jsonl")
    return path


def tuned_config(config: Config, args: argparse.Namespace) -> Config:
    """Apply the tuning flags to config."""
    changes: dict[str, dict[str, object]] = {}
    for _, section, name, *_ in _TUNING:
        changes.setdefault(section, {})[name] = getattr(args, f"{section}__{name}")
    changes["background"]["dropout_mode"] = args.dropout_mode
    changes["perception"]["segmenter"] = args.segmenter
    changes["perception"]["mask_refine"] = args.mask_refine
    changes["gestures"]["v_fallback"] = args.gesture_v_fallback
    changes["gestures"]["mirror"] = args.gesture_mirror
    sections = {k: replace(getattr(config, k), **v) for k, v in changes.items()}
    return replace(config, vanish=args.vanish, **sections)


def _unused_flags(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    """Warnings for flags set away from their default that this mode never reads."""
    default = parser.parse_args([])

    def changed(dest: str) -> bool:
        return bool(getattr(args, dest) != getattr(default, dest))

    bench, vcam = bool(args.bench), args.vcam and not args.bench
    camera = "is only used with a camera, not with --source"
    file_only = args.source not in (None, "synthetic") and not vcam
    refine = [(f, f"{s}__{n}") for f, s, n, *_ in _TUNING if n.startswith("refine_")]
    v_score, min_score = args.gestures__v_min_score, args.gestures__min_score
    rules = [
        ("--vcam", args.vcam and bench, "is ignored with --bench"),
        ("--vcam-overlay", args.vcam_overlay and not vcam, "needs --vcam, without --bench"),
        ("--stats-log", changed("stats_log") and bench, "is ignored with --bench"),
        ("--camera", args.source and changed("camera"), camera),
        ("--camera-format", args.source and changed("camera_format"), camera),
        ("--warmup-frames", args.source and changed("capture__warmup_frames"), camera),
        (
            "--fps",
            args.source and changed("fps") and not vcam,
            "is only used by a camera or --vcam",
        ),
        ("--width", file_only and changed("width"), "is not used with a video file without --vcam"),
        (
            "--height",
            file_only and changed("height"),
            "is not used with a video file without --vcam",
        ),
        (
            "--mask-ema",
            args.mask_refine and changed("perception__mask_ema"),
            "is replaced by --mask-refine",
        ),
        (
            "--gesture-v-score",
            not args.gesture_v_fallback and changed("gestures__v_min_score"),
            "needs --gesture-v-fallback",
        ),
        (
            "--gesture-v-score",
            args.gesture_v_fallback and v_score < min_score,
            f"({v_score}) is below --gesture-min-score ({min_score}), so weaker V signs never fire",
        ),
        *(
            (flag, not args.mask_refine and changed(dest), "needs --mask-refine")
            for flag, dest in refine
        ),
    ]
    return [f"warning: {flag} {why}" for flag, hit, why in rules if hit]


def build_parser() -> argparse.ArgumentParser:
    d = CaptureConfig()
    defaults = Config()
    p = argparse.ArgumentParser(prog="webcam-fx")
    p.add_argument("--camera", type=int, default=d.camera)
    p.add_argument("--width", type=int, default=d.width)
    p.add_argument("--height", type=int, default=d.height)
    p.add_argument("--fps", type=int, default=d.fps)
    p.add_argument(
        "--camera-format",
        choices=["auto", "mjpg", "yuy2"],
        default=d.format,
        help="pixel format to request; auto asks for MJPG and keeps whatever the camera gives. "
        "If MJPG is refused (auto or mjpg) the camera falls back to 640x480",
    )
    p.add_argument("--source", help="video file path, or 'synthetic'")
    p.add_argument("--fetch-models", action="store_true", help="download the models, then exit")
    setup = p.add_mutually_exclusive_group()
    setup.add_argument(
        "--vcam-install",
        action="store_true",
        help="Windows app, as administrator: install or update the webcam-fx camera, then exit",
    )
    setup.add_argument(
        "--vcam-uninstall",
        action="store_true",
        help="Windows app, as administrator: remove the webcam-fx camera, then exit",
    )
    p.add_argument(
        "--bench",
        type=_bounded(int, 1, 10_000_000),
        metavar="N",
        help="headless run of N frames (N >= 1)",
    )
    p.add_argument(
        "--effect",
        choices=list(EFFECTS),
        help="keep this effect running from the first frame (for benchmarks and demos)",
    )
    p.add_argument(
        "--vanish",
        choices=[n for n, s in EFFECTS.items() if s.kind == "vanish"],
        default=defaults.vanish,
        help="vanish effect selected at start; the e key cycles them (default: %(default)s)",
    )
    p.add_argument("--echo", action="store_true", help="start with the echo trail on (key 3)")
    p.add_argument(
        "--mask-refine",
        action="store_true",
        help="experimental: motion-aware mask smoothing and image-guided edges",
    )
    p.add_argument(
        "--vcam",
        action="store_true",
        help="also send to the webcam-fx camera if installed, else the OBS virtual camera",
    )
    p.add_argument(
        "--output-window",
        action="store_true",
        help="also show a window with only the clean output, for OBS Window Capture",
    )
    p.add_argument(
        "--vcam-overlay", action="store_true", help="show the stats overlay on the virtual camera"
    )
    p.add_argument(
        "--stats-log",
        type=_jsonl_path,
        default=defaults.stats.log_path,
        help="file the l key appends one JSON line of numbers to; must end in .jsonl "
        "(default: %(default)s)",
    )
    plate = p.add_mutually_exclusive_group()
    plate.add_argument(
        "--clean-plate",
        action="store_true",
        help="capture a clean plate at start (same as pressing c); the default except with --bench",
    )
    plate.add_argument(
        "--continuous",
        action="store_true",
        help="skip the start-up clean plate and learn the background continuously",
    )
    p.add_argument(
        "--segmenter",
        choices=["general", "landscape"],
        default=defaults.perception.segmenter,
        help="person segmentation model (default: %(default)s)",
    )
    p.add_argument(
        "--gesture-v-fallback",
        action="store_true",
        help="detect a V sign from hand landmarks when the classifier finds nothing",
    )
    p.add_argument(
        "--gesture-mirror",
        action="store_true",
        help="also try the mirrored frame when no gesture is found (more CPU on the worker)",
    )
    tuning = p.add_argument_group("tuning (defaults are the built-in values)")
    tuning.add_argument(
        "--dropout-mode",
        choices=["evidence", "legacy"],
        default=defaults.background.dropout_mode,
        help="how a lost mask is handled; legacy is the old hold only (default: %(default)s)",
    )
    for flag, section, name, kind, low, high, text in _TUNING:
        tuning.add_argument(
            flag,
            dest=f"{section}__{name}",
            type=_bounded(kind, low, high),
            default=getattr(getattr(defaults, section), name),
            metavar=kind.__name__.upper(),
            help=f"{text} [{low}..{high}] (default: %(default)s)",
        )
    return p


def _start_with_plate(args: argparse.Namespace) -> bool:
    """Live runs capture a clean plate first; benchmarks only when asked, to stay comparable."""
    return bool(args.clean_plate or not (args.continuous or args.bench))


def _close_all(closers: Sequence[Callable[[], None]]) -> None:
    """Run every close, so one failure cannot leave the camera or a model open."""
    for close in closers:
        try:
            close()
        except Exception as e:
            print(f"error while closing: {e}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if args.vcam_install:
        return camera_install.install()
    if args.vcam_uninstall:
        return camera_install.uninstall()
    if args.fetch_models:
        try:
            return 0 if fetch(Config().perception.models_dir) else 1
        except Exception as e:  # network, proxy, certificate or disk
            print(f"model download failed: {e}", file=sys.stderr)
            return 1
    if scaled_radius(args.background__ring_px) >= scaled_radius(args.background__margin_px):
        # Both are used at 1/4 resolution, so e.g. 20 and 23 would give the same kernel.
        p.error("--ring-px must be smaller than --margin-px, also after dividing both by 4")
    if args.background__plate_timeout_s < args.background__plate_capture_s:
        p.error("--plate-timeout-s must not be shorter than --plate-capture-s")

    for warning in _unused_flags(args, p):
        print(warning, file=sys.stderr)

    capture = CaptureConfig(args.camera, args.width, args.height, args.fps, args.camera_format)
    width, height = args.width, args.height
    config = tuned_config(Config(capture=capture), args)
    capture = config.capture
    source: FrameSource | None = None
    perceiver: Perceiver | None = None
    sinks: list[Sink] = []
    try:
        if args.source == "synthetic":
            source = SyntheticSource(args.width, args.height, n_frames=args.bench)
            # Run the real models for their cost when they are downloaded; the mask is
            # ground truth either way because no model sees a person in a drawn ellipse.
            have_models = (config.perception.models_dir / "gesture_recognizer.task").exists()
            real = Perception(config.perception, config.gestures) if have_models else None
            perceiver = SyntheticPerception(source, real)
        elif args.source:
            source = VideoFileSource(args.source)
            perceiver = Perception(config.perception, config.gestures)
        else:
            camera = CameraSource(capture)
            source = ThreadedSource(camera)
            # The negotiated size, not the requested one: the camera may have fallen back.
            width, height = camera.width, camera.height
            print(f"camera: {camera.info}", file=sys.stderr)
            perceiver = Perception(config.perception, config.gestures)
        pipeline = Pipeline(config, perceiver)
        if _start_with_plate(args):
            pipeline.handle_key(ord("c"))  # falls back to continuous learning if it fails
        if args.echo and args.effect != "echo":  # --effect echo already turns it on
            pipeline.handle_key(ord("3"))
        if args.effect:
            pipeline.demo(args.effect)
        if args.bench:
            output = OutputWindowSink() if args.output_window else None
            sinks = [NullSink(), *([output] if output else [])]
            stats = Stats(window=args.bench)
            run(
                source,
                sinks,
                pipeline,
                stats,
                max_frames=args.bench,
                show_stats=False,
                poll_key=output.poll_key if output else None,  # the window needs its events run
            )
            print(stats.to_markdown())
            print(json.dumps(stats.summary()))
        else:
            outputs = [OutputWindowSink()] if args.output_window else []
            preview = PreviewSink(also_watch=tuple(o.title for o in outputs))
            sinks = [*outputs, preview]
            if args.vcam:
                try:
                    vcam = VirtualCamSink(width, height, args.fps)
                    vcam.overlay = args.vcam_overlay
                    sinks.append(vcam)
                    print(f"virtual camera: {vcam.device}", file=sys.stderr)
                except RuntimeError as e:
                    print(f"virtual camera unavailable, preview only: {e}", file=sys.stderr)
            stats = Stats(config.stats.window)
            run(
                source,
                sinks,
                pipeline,
                stats,
                poll_key=preview.poll_key,
                stats_log=args.stats_log,
            )
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    finally:
        _close_all(
            [
                *(sink.close for sink in sinks),
                *([source.close] if source is not None else []),
                *([perceiver.close] if perceiver is not None else []),
            ]
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
