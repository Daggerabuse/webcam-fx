"""The packaged app's settings, paths, download retry and window close."""

import sys
from pathlib import Path

import numpy as np
import pytest

from webcam_fx import camera_install, config, launcher, sinks, softcam


def test_settings_round_trip_and_bad_files_give_defaults(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "settings.json"
    default = launcher.Settings(0, "disintegrate", vcam=True, camera_asked=False)
    assert launcher.load_settings(path) == default
    chosen = launcher.Settings(2, "ink-bleed", vcam=False, camera_asked=True)
    launcher.save_settings(path, chosen)
    assert launcher.load_settings(path) == chosen
    for bad in [
        "{",
        "[1]",
        '{"camera": "1", "vanish": "glitch"}',
        '{"camera": 99, "vanish": [], "vcam": 0, "camera_asked": "yes"}',
    ]:
        path.write_text(bad, encoding="utf-8")
        assert launcher.load_settings(path) == default
    path.write_text('{"camera": 1}', encoding="utf-8")  # a 0.3 file keeps its camera
    assert launcher.load_settings(path).camera == 1


@pytest.mark.parametrize(
    "flag, code, expected",
    [
        ("--vcam-install", 1223, None),  # UAC declined: not installed, no error
        ("--vcam-install", 0, "full restart"),
        ("--vcam-uninstall", 0, "was removed"),
        ("--vcam-install", 1, "exit code 1"),
    ],
)
def test_camera_action_messages(
    monkeypatch: pytest.MonkeyPatch, flag: str, code: int, expected: str | None
) -> None:
    monkeypatch.setattr(camera_install, "pending_delete", lambda: False)
    ran: list[str] = []
    text = launcher.camera_action(flag, lambda f: ran.append(f) or code)
    assert ran == [flag]
    assert text is None if expected is None else expected in (text or "")


@pytest.mark.parametrize("flag", ["--vcam-install", "--vcam-uninstall"])
def test_camera_action_mentions_files_left_for_a_restart(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    monkeypatch.setattr(camera_install, "pending_delete", lambda: True)
    monkeypatch.setattr(camera_install, "loaded_by", lambda: ["msedge.exe"])
    text = launcher.camera_action(flag, lambda f: 0) or ""
    assert "restart Windows" in text and "msedge.exe" in text


def test_camera_action_reports_a_launch_failure() -> None:
    def fail(_: str) -> int:
        raise OSError("no exe")

    assert "no exe" in (launcher.camera_action("--vcam-install", fail) or "")


@pytest.mark.parametrize("answer, code, shown", [(False, 0, 0), (True, 1223, 0), (True, 0, 1)])
def test_first_run_offer_is_asked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: bool, code: int, shown: int
) -> None:
    path = tmp_path / "settings.json"
    monkeypatch.setattr(camera_install, "state", lambda: "missing")
    asked: list[bool] = []
    messages: list[str] = []
    for _ in range(2):
        settings = launcher.load_settings(path)
        launcher.first_run_camera(
            settings, path, lambda: asked.append(True) or answer, messages.append, lambda f: code
        )
    assert asked == [True] and len(messages) == shown
    assert launcher.load_settings(path).camera_asked


@pytest.mark.parametrize("state", [None, "current", "outdated"])
def test_no_offer_without_a_camera_to_install_or_when_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str | None
) -> None:
    monkeypatch.setattr(camera_install, "state", lambda: state)
    settings = launcher.Settings()
    launcher.first_run_camera(settings, tmp_path / "s.json", lambda: pytest.fail(), print)
    assert not settings.camera_asked


@pytest.mark.parametrize("installed, vcam", [(True, True), (True, False), (False, True)])
def test_vcam_only_when_installed_and_ticked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, installed: bool, vcam: bool
) -> None:
    monkeypatch.setattr(softcam, "installed", lambda: tmp_path if installed else None)
    args = launcher.app_args(launcher.Settings(vcam=vcam))
    assert ("--vcam" in args) == (installed and vcam)
    assert "--output-window" in args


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
