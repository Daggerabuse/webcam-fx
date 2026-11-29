"""The packaged app's settings, paths, download retry and window close."""

import sys
from pathlib import Path

import numpy as np
import pytest

from webcam_fx import config, launcher, sinks


def test_settings_round_trip_and_bad_files_give_defaults(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "settings.json"
    assert launcher.load_settings(path) == (0, "disintegrate")
    launcher.save_settings(path, 2, "ink-bleed")
    assert launcher.load_settings(path) == (2, "ink-bleed")
    for bad in ["{", "[1]", '{"camera": "1", "vanish": "glitch"}', '{"camera": 99, "vanish": []}']:
        path.write_text(bad, encoding="utf-8")
        assert launcher.load_settings(path) == (0, "disintegrate")


def test_frozen_app_writes_under_localappdata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = config.data_dir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.data_dir() == tmp_path / "webcam-fx"
    assert (source / "pyproject.toml").exists()


def test_download_is_retried_until_it_works_or_is_cancelled() -> None:
    results = iter(["offline", "offline", None])
    asked: list[str] = []
    assert launcher.retry_until(lambda: next(results), lambda e: not asked.append(e))
    assert asked == ["offline", "offline"]
    assert not launcher.retry_until(lambda: "offline", lambda e: False)


@pytest.mark.parametrize("visible, key", [(1.0, -1), (0.0, ord("q")), (-1.0, ord("q"))])
def test_closing_the_preview_window_quits(
    monkeypatch: pytest.MonkeyPatch, visible: float, key: int
) -> None:
    monkeypatch.setattr(sinks.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(sinks.cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(sinks.cv2, "getWindowProperty", lambda *a: visible)
    sink = sinks.PreviewSink()
    sink.send(np.zeros((2, 2, 3), np.uint8))
    assert sink.poll_key() == key
