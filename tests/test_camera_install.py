"""--vcam-install / --vcam-uninstall with admin, registry and regsvr32 faked: no admin needed."""

import ctypes
import os
import shutil
import sys
from pathlib import Path

import pytest

from webcam_fx import camera_install as ci
from webcam_fx import softcam
from webcam_fx.__main__ import main

ROOT = Path(__file__).resolve().parents[1]


class Fake:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bundle = tmp / "app" / "_internal" / "softcam"
        self.camera = tmp / "Program Files" / "webcam-fx" / "camera"
        self.registry: dict[str, Path] = {}  # arch -> registered DLL
        self.calls: list[tuple[str, Path, bool]] = []
        self.busy: set[Path] = set()
        self.admin = True
        self.regsvr32_code = 0
        self.bundled(b"v1")
        monkeypatch.setattr(ci, "bundled_dir", lambda: self.bundle)
        monkeypatch.setattr(ci, "is_admin", lambda: self.admin)
        monkeypatch.setattr(softcam, "camera_dir", lambda: self.camera)
        monkeypatch.setattr(ci, "regsvr32", self.regsvr32)
        monkeypatch.setattr(ci, "registered", lambda arch, dll: self.registry.get(arch) == dll)
        monkeypatch.setattr(ci, "in_use", lambda dll: dll in self.busy)

    def bundled(self, version: bytes) -> None:
        for arch in ci.ARCHS:
            (self.bundle / arch).mkdir(parents=True, exist_ok=True)
            (self.bundle / arch / "softcam.dll").write_bytes(version + arch.encode())

    def dll(self, arch: str) -> Path:
        return self.camera / arch / "softcam.dll"

    def regsvr32(self, arch: str, dll: Path, unregister: bool = False) -> int:
        self.calls.append((arch, dll, unregister))
        if not self.regsvr32_code:
            if unregister:
                self.registry.pop(arch, None)
            else:
                self.registry[arch] = dll
        return self.regsvr32_code


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fake:
    return Fake(tmp_path, monkeypatch)


def test_install_copies_bundled_dlls_registers_both_and_prints_the_restart_note(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ci.install() == ci.OK
    for arch in ci.ARCHS:
        assert fake.dll(arch).read_bytes() == b"v1" + arch.encode()
        assert fake.registry[arch] == fake.dll(arch)
    assert [(a, u) for a, _, u in fake.calls] == [("x64", False), ("x86", False)]
    cmd = (fake.camera / "uninstall-camera.cmd").read_bytes()
    assert b'regsvr32.exe" /s /u' in cmd and b"\r\n" in cmd and b"\r\r" not in cmd
    out = capsys.readouterr().out
    assert "installed" in out and "full restart" in out and "system tray" in out
    assert not list(fake.camera.rglob("*.new"))


def test_same_version_is_nothing_to_do(fake: Fake, capsys: pytest.CaptureFixture[str]) -> None:
    ci.install()
    fake.calls.clear()
    fake.busy = {fake.dll("x64")}  # in use does not matter when nothing changes
    assert ci.install() == ci.OK
    assert fake.calls == []
    assert "nothing to do" in capsys.readouterr().out


def test_same_files_but_unregistered_registers_again(fake: Fake) -> None:
    ci.install()
    fake.registry.clear()
    assert ci.install() == ci.OK
    assert set(fake.registry) == set(ci.ARCHS)


def test_new_version_replaces_and_reregisters(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    ci.install()
    fake.bundled(b"v2")
    fake.calls.clear()
    assert ci.install() == ci.OK
    assert fake.dll("x86").read_bytes() == b"v2x86"
    assert len(fake.calls) == 2
    assert "updated" in capsys.readouterr().out


def test_update_while_in_use_changes_nothing(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    ci.install()
    fake.bundled(b"v2")
    fake.busy = {fake.dll("x86")}
    assert ci.install() == ci.IN_USE
    assert fake.dll("x64").read_bytes() == b"v1x64"  # not half updated
    assert "including from the system tray" in capsys.readouterr().err


def test_not_admin_and_source_run_are_refused(
    fake: Fake, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.admin = False
    assert ci.install() == ci.NOT_ADMIN
    assert ci.uninstall() == ci.NOT_ADMIN
    assert "administrator" in capsys.readouterr().err
    assert not fake.camera.exists()
    fake.admin = True
    monkeypatch.setattr(ci, "bundled_dir", lambda: None)  # never a path from elsewhere
    assert ci.install() == ci.NOT_BUNDLED
    assert not fake.camera.exists()


def test_regsvr32_failure_is_reported(fake: Fake, capsys: pytest.CaptureFixture[str]) -> None:
    fake.regsvr32_code = 3
    assert ci.install() == ci.FAILED
    assert "exit code 3" in capsys.readouterr().err


def test_uninstall_in_use_keeps_everything_then_removes_when_free(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    ci.install()
    fake.busy = {fake.dll("x64")}
    assert ci.uninstall() == ci.IN_USE
    assert fake.dll("x64").exists() and set(fake.registry) == set(ci.ARCHS)
    assert "Quit Zoom, Discord, Teams" in capsys.readouterr().err
    fake.busy.clear()
    assert ci.uninstall() == ci.OK
    assert fake.registry == {}
    assert not fake.camera.parent.exists()  # the empty webcam-fx folder goes too
    assert ci.uninstall() == ci.OK  # again: nothing to do


def test_in_use_is_false_for_a_missing_or_free_file(tmp_path: Path) -> None:
    assert not ci.in_use(tmp_path / "missing.dll")
    (tmp_path / "free.dll").write_bytes(b"x")
    assert not ci.in_use(tmp_path / "free.dll")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL loading")
def test_in_use_is_true_while_a_process_has_the_dll_loaded(tmp_path: Path) -> None:
    dll = tmp_path / "softcam.dll"
    shutil.copy(Path(os.environ["SystemRoot"]) / "System32" / "version.dll", dll)
    handle = ctypes.WinDLL(str(dll))._handle
    try:
        assert ci.in_use(dll)
    finally:
        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(handle))
    assert not ci.in_use(dll)


def test_clsid_matches_the_patch() -> None:
    patch = (ROOT / "packaging/softcam/webcam-fx.patch").read_text()
    assert f"+// {ci.CLSID} (webcam-fx;" in patch


def test_cli_flags(fake: Fake) -> None:
    assert main(["--vcam-install"]) == ci.OK
    assert main(["--vcam-uninstall"]) == ci.OK
    with pytest.raises(SystemExit) as e:
        main(["--vcam-install", "--vcam-uninstall"])
    assert e.value.code == 2
