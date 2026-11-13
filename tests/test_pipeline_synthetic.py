import json

import pytest

from webcam_fx.__main__ import main
from webcam_fx.config import Config
from webcam_fx.perception import SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import Stats


def _run(n_frames: int | None, **kw: object) -> tuple[NullSink, Stats]:
    sink, stats = NullSink(), Stats()
    source = SyntheticSource(320, 180, n_frames=n_frames)
    run(
        source,
        [sink],
        Pipeline(Config(), SyntheticPerception(source)),
        stats,
        **kw,  # type: ignore[arg-type]
    )
    return sink, stats


def test_full_run() -> None:
    sink, stats = _run(100)
    assert sink.count == 100 and stats.frames == 100 and stats.dropped == 0


def test_max_frames() -> None:
    sink, _ = _run(None, max_frames=10)
    assert sink.count == 10


def test_quit_key() -> None:
    sink, _ = _run(None, poll_key=lambda: ord("q"))
    assert sink.count == 1


def test_main_bench(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--source", "synthetic", "--bench", "20", "--width", "320", "--height", "180"])
    assert rc == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(last)["frames"] == 20


def test_keys_drive_effects_through_the_pipeline() -> None:
    source = SyntheticSource(320, 180, n_frames=40)
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    keys = iter([ord("1"), ord("2")])
    sink = NullSink()
    run(source, [sink], pipeline, Stats(), poll_key=lambda: next(keys, -1))
    assert sink.count == 40
    assert pipeline.disintegrate.state == "dissolving"
    assert [e.name for e in pipeline.effects if e.active] == ["disintegrate", "glitch"]
    assert any("effects:" in line for line in pipeline.status())
