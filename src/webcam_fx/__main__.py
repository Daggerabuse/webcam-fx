"""Command line entry point."""

import argparse
import json
import sys
from collections.abc import Sequence

from webcam_fx.config import CaptureConfig, Config
from webcam_fx.perception import Perceiver, Perception, SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink, PreviewSink, Sink, VirtualCamSink
from webcam_fx.sources import (
    CameraSource,
    FrameSource,
    SyntheticSource,
    ThreadedSource,
    VideoFileSource,
)
from webcam_fx.stats import Stats


def main(argv: Sequence[str] | None = None) -> int:
    d = CaptureConfig()
    p = argparse.ArgumentParser(prog="webcam-fx")
    p.add_argument("--camera", type=int, default=d.camera)
    p.add_argument("--width", type=int, default=d.width)
    p.add_argument("--height", type=int, default=d.height)
    p.add_argument("--fps", type=int, default=d.fps)
    p.add_argument("--source", help="video file path, or 'synthetic'")
    p.add_argument("--bench", type=int, metavar="N", help="headless run of N frames")
    p.add_argument(
        "--effect",
        choices=["disintegrate", "glitch"],
        help="keep this effect running from the first frame (for benchmarks and demos)",
    )
    p.add_argument("--vcam", action="store_true", help="also send to the OBS virtual camera")
    args = p.parse_args(argv)

    capture = CaptureConfig(args.camera, args.width, args.height, args.fps)
    config = Config(capture=capture)
    source: FrameSource | None = None
    perceiver: Perceiver | None = None
    sinks: list[Sink] = []
    try:
        if args.source == "synthetic":
            source = SyntheticSource(args.width, args.height, n_frames=args.bench)
            # Run the real models for their cost when they are downloaded; the mask is
            # ground truth either way because no model sees a person in a drawn ellipse.
            have_models = (config.perception.models_dir / "gesture_recognizer.task").exists()
            real = Perception(config.perception) if have_models else None
            perceiver = SyntheticPerception(source, real)
        elif args.source:
            source = VideoFileSource(args.source)
            perceiver = Perception(config.perception)
        else:
            source = ThreadedSource(CameraSource(capture))
            perceiver = Perception(config.perception)
        pipeline = Pipeline(config, perceiver)
        if args.effect == "disintegrate":
            # Both are sent every frame and ignored unless applicable: an endless
            # dissolve/restore cycle, so the effect is animating for the whole run.
            pipeline.auto_actions = ["disintegrate", "restore"]
        elif args.effect == "glitch":
            pipeline.handle_key(ord("2"))
        if args.bench:
            sinks = [NullSink()]
            stats = Stats(window=args.bench)
            run(source, sinks, pipeline, stats, max_frames=args.bench)
            print(stats.to_markdown())
            print(json.dumps(stats.summary()))
        else:
            preview = PreviewSink()
            sinks = [preview]
            if args.vcam:
                try:
                    vcam = VirtualCamSink(args.width, args.height, args.fps)
                    sinks.append(vcam)
                    print(f"virtual camera: {vcam.device}", file=sys.stderr)
                except RuntimeError as e:
                    print(f"virtual camera unavailable, preview only: {e}", file=sys.stderr)
            stats = Stats(config.stats.window)
            run(source, sinks, pipeline, stats, poll_key=preview.poll_key)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    finally:
        for sink in sinks:
            sink.close()
        if source is not None:
            source.close()
        if perceiver is not None:
            perceiver.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
