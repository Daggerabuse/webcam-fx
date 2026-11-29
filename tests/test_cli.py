import json
import subprocess
from pathlib import Path

import pytest

from webcam_fx.__main__ import _TUNING, build_parser, main, tuned_config
from webcam_fx.config import Config, StatsConfig
from webcam_fx.effects import EFFECTS
from webcam_fx.perception import SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import Stats


def test_help_lists_every_tuning_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--help"])
    assert e.value.code == 0
    text = capsys.readouterr().out
    for flag, *_ in _TUNING:
        assert flag in text
    assert "--dropout-mode" in text and "--stats-log" in text


def test_defaults_are_the_config_defaults() -> None:
    assert tuned_config(Config(), build_parser().parse_args([])) == Config()


def test_flags_reach_the_config() -> None:
    args = build_parser().parse_args(
        [
            "--gain-max",
            "1.25",
            "--guard-relative",
            "0.4",
            "--warmup-frames",
            "3",
            "--dropout-hold-frames",
            "22",
            "--dropout-mode",
            "legacy",
            "--mask-ema",
            "0.5",
            "--gesture-hold-s",
            "0.5",
        ]
    )
    config = tuned_config(Config(), args)
    assert config.background.gain_max == 1.25
    assert config.background.guard_relative == 0.4
    assert config.capture.warmup_frames == 3
    assert config.background.absent_frames == 22
    assert config.background.dropout_mode == "legacy"
    assert config.perception.mask_ema == 0.5
    assert config.gestures.hold_s == 0.5
    assert config.gestures.actions == Config().gestures.actions


@pytest.mark.parametrize(
    "argv",
    [
        ["--gain-max", "0.5"],
        ["--gain-max", "nan"],
        ["--dropout-hold-frames", "0"],
        ["--alpha", "abc"],
        ["--ring-px", "30", "--margin-px", "24"],
        ["--stats-log", "stats.txt"],
        ["--plate-capture-s", "5", "--plate-timeout-s", "2"],
        ["--segmenter", "other"],
        ["--vanish", "glitch"],
        ["--echo-copies", "0"],
        ["--pixel-block-px", "1"],
    ],
)
def test_bad_values_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2


@pytest.mark.parametrize("name", list(EFFECTS))
def test_every_effect_runs_from_the_command_line(name: str) -> None:
    size = ["--width", "320", "--height", "180"]
    assert main(["--source", "synthetic", "--bench", "8", *size, "--effect", name]) == 0


def test_effect_flags_reach_the_config() -> None:
    args = build_parser().parse_args(
        ["--vanish", "ink-bleed", "--mask-refine", "--echo-copies", "3", "--pixel-block-px", "9"]
    )
    config = tuned_config(Config(), args)
    assert config.vanish == "ink-bleed" and config.perception.mask_refine
    assert config.echo.copies == 3 and config.pixel_dissolve.block_px == 9


def _scalars(value: object) -> list[object]:
    if isinstance(value, dict):
        return [x for v in value.values() for x in _scalars(v)]
    if isinstance(value, list):
        assert len(value) <= 3  # a gain triple at most: never pixel data
        return [x for v in value for x in _scalars(v)]
    return [value]


def _run_with_keys(log: Path, keys: list[int]) -> NullSink:
    source = SyntheticSource(320, 180, n_frames=30)
    sink = NullSink()
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    pressed = iter(keys)
    run(source, [sink], pipeline, Stats(), poll_key=lambda: next(pressed, -1), stats_log=log)
    return sink


def test_stats_key_appends_one_json_line_of_numbers(tmp_path: Path) -> None:
    log = tmp_path / "sub" / "stats.jsonl"
    keys = [-1] * 19 + [ord("l")] + [-1] * 5 + [ord("l")]
    _run_with_keys(log, keys)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    record = json.loads(lines[1])
    assert record["fps"] > 0
    assert "background" in record["stage_ms"] and "background" in record["stage_max_ms"]
    bg = record["background"]
    assert bg["state"] in ("learning", "paused")
    assert {"d_raw", "d_corrected", "guard_limit"} <= set(bg)
    assert len(bg["gain"]) == 3
    assert record["tuning"]["gain_max"] == Config().background.gain_max
    assert all(isinstance(x, int | float | str | bool) or x is None for x in _scalars(record))
    assert log.stat().st_size < 10_000
    assert list(log.parent.iterdir()) == [log]  # nothing but the log is written


def test_stats_log_failure_does_not_stop_the_stream(tmp_path: Path) -> None:
    assert _run_with_keys(tmp_path, [ord("l")]).count == 30  # the path is a directory


def test_default_stats_log_is_git_ignored() -> None:
    path = StatsConfig().log_path
    assert path.suffix == ".jsonl"
    done = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", str(path)],
        cwd=path.parent,
        check=False,
    )
    if done.returncode == 128:
        pytest.skip("not a git checkout")
    assert done.returncode == 0
