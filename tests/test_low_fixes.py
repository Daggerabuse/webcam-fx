"""Regression tests for the low-severity review findings."""

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import webcam_fx.__main__ as cli
from webcam_fx.__main__ import main
from webcam_fx.config import Config
from webcam_fx.perception import SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import StageTimer, Stats
from webcam_fx.types import Frame, Hand

SMALL = ["--source", "synthetic", "--bench", "1", "--width", "64", "--height", "36"]
W, H = 160, 90


def test_echo_flag_with_echo_effect_starts_on(monkeypatch: pytest.MonkeyPatch) -> None:
    kept: list[Pipeline] = []
    real_run = cli.run

    def keep(source: Any, sinks: Any, pipeline: Pipeline, stats: Any, **kw: Any) -> None:
        kept.append(pipeline)
        real_run(source, sinks, pipeline, stats, **kw)

    monkeypatch.setattr(cli, "run", keep)
    assert main([*SMALL, "--echo", "--effect", "echo"]) == 0
    assert [e.active for e in kept[0].toggles if e.name == "echo"] == [True]


@pytest.mark.parametrize("value", ["0", "-5"])
def test_bench_needs_a_positive_frame_count(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    def no_camera(*args: object) -> None:
        pytest.fail("--bench must not open the real camera")

    monkeypatch.setattr(cli, "CameraSource", no_camera)
    with pytest.raises(SystemExit) as e:
        main(["--bench", value])
    assert e.value.code == 2


def test_ring_and_margin_must_differ_at_the_working_resolution() -> None:
    with pytest.raises(SystemExit) as e:
        main([*SMALL, "--ring-px", "20", "--margin-px", "23"])
    assert e.value.code == 2
    assert main([*SMALL, "--ring-px", "16", "--margin-px", "20"]) == 0


class _Script:
    """A person in frame, with a scripted gesture per frame."""

    def __init__(self, gestures: dict[int, str]) -> None:
        self.gestures = gestures
        self.i = 0
        self.mask = np.zeros((H, W), np.float32)
        self.mask[20:70, 60:100] = 1

    def __call__(self, frame: Frame, timer: StageTimer) -> tuple[np.ndarray, list[Hand]]:
        name = self.gestures.get(self.i)
        self.i += 1
        hands = [Hand(np.zeros((21, 2), np.float32), "Right", name, 0.9)] if name else []
        return self.mask.copy(), hands

    def close(self) -> None:
        pass


def _play(gestures: dict[int, str], frames: int, keys: dict[int, str] | None = None) -> list[str]:
    script = _Script(gestures)
    pipeline = Pipeline(Config(), script)  # type: ignore[arg-type]
    image = np.full((H, W, 3), 100, np.uint8)
    states = []
    for i in range(frames):
        if keys and i in keys:
            pipeline.handle_key(ord(keys[i]))
        pipeline.process(Frame(image, 10 + i / 30, i), StageTimer())
        states.append(pipeline._current.state)
    return states


def _hold(name: str, start: int, n: int = 13) -> dict[int, str]:
    return {i: name for i in range(start, start + n)}


def test_thumbs_up_during_a_dissolve_brings_the_person_back() -> None:
    states = _play({**_hold("Victory", 0), **_hold("Thumb_Up", 19)}, 170)
    assert "hidden" in states and "restoring" in states
    assert states[-1] == "idle"


def test_a_newer_gesture_replaces_the_waiting_one() -> None:
    gestures = {**_hold("Victory", 0), **_hold("Thumb_Up", 19), **_hold("Victory", 55)}
    assert _play(gestures, 170)[-1] == "hidden"


def test_the_key_during_a_dissolve_does_not_queue_a_return() -> None:
    assert _play({}, 150, keys={1: "1", 20: "1"})[-1] == "hidden"


@pytest.mark.parametrize("key", ["Q", "q"])
def test_quit_works_with_caps_lock(key: str) -> None:
    source = SyntheticSource(W, H, n_frames=10)
    sink = NullSink()
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    run(source, [sink], pipeline, Stats(), poll_key=lambda: ord(key))
    assert sink.count == 1


def test_letter_keys_work_with_caps_lock() -> None:
    source = SyntheticSource(W, H, n_frames=3)
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    keys = iter([ord("D")])
    run(source, [NullSink()], pipeline, Stats(), poll_key=lambda: next(keys, -1))
    assert pipeline.view == "mask"


def _fetcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: bytes) -> ModuleType:
    script = Path(__file__).resolve().parent.parent / "scripts" / "fetch_models.py"
    spec = importlib.util.spec_from_file_location("fetch_models_under_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(module, "MODELS", {"m.task": ("https://example.invalid/m", digest)})
    monkeypatch.setattr(module, "MODELS_DIR", tmp_path)

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def read(self) -> bytes:
            return data

    monkeypatch.setattr(module.urllib.request, "urlopen", lambda *a, **k: Response())
    return module


def _interrupt_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    real = Path.write_bytes

    def half(self: Path, data: Any) -> int:
        real(self, bytes(data)[: len(data) // 2])
        raise OSError("disk full")  # an interrupted or failed write

    monkeypatch.setattr(Path, "write_bytes", half)


def test_interrupted_download_leaves_no_partial_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _fetcher(tmp_path, monkeypatch, b"model bytes" * 100)
    _interrupt_writes(monkeypatch)
    with pytest.raises(OSError):
        module.main()
    assert list(tmp_path.iterdir()) == []


def test_rerun_never_rewrites_a_verified_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"model bytes" * 100
    module = _fetcher(tmp_path, monkeypatch, data)
    (tmp_path / "m.task").write_bytes(data)
    _interrupt_writes(monkeypatch)
    assert module.main() == 0
    assert (tmp_path / "m.task").read_bytes() == data


@pytest.mark.parametrize(
    ("argv", "flag"),
    [
        (["--vcam-overlay"], "--vcam-overlay"),
        (["--vcam"], "--vcam"),
        (["--refine-eps", "0.01"], "--refine-eps"),
        (["--mask-refine", "--mask-ema", "0.5"], "--mask-ema"),
        (["--gesture-v-score", "0.8"], "--gesture-v-score"),
        (["--gesture-v-fallback", "--gesture-min-score", "0.9"], "--gesture-v-score"),
        (["--camera", "1"], "--camera"),
        (["--camera-format", "yuy2"], "--camera-format"),
        (["--warmup-frames", "3"], "--warmup-frames"),
        (["--fps", "15"], "--fps"),
    ],
)
def test_flags_without_effect_are_reported(
    capsys: pytest.CaptureFixture[str], argv: list[str], flag: str
) -> None:
    assert main([*SMALL, *argv]) == 0
    assert any(
        line.startswith(f"warning: {flag} ") for line in capsys.readouterr().err.splitlines()
    )


def test_flags_in_use_are_not_reported(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--mask-refine", "--refine-eps", "0.01", "--gesture-v-fallback"]
    assert main([*SMALL, *argv]) == 0
    assert "warning:" not in capsys.readouterr().err
