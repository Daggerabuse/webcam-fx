"""--vcam-install / --vcam-uninstall with admin, registry, regsvr32 and reboot deletes faked."""

import base64
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from webcam_fx import camera_install as ci
from webcam_fx import softcam
from webcam_fx.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
real_delete = ci._delete
real_installed = softcam.installed  # conftest stubs it; here the registry is faked


class Fake:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bundle = tmp / "app" / "_internal" / "softcam"
        self.camera = tmp / "Program Files" / "webcam-fx" / "camera"
        self.registry: dict[str, Path] = {}  # arch -> registered DLL
        self.calls: list[tuple[str, Path, bool]] = []
        self.busy: set[Path] = set()  # loaded by a running app: cannot be deleted
        self.at_reboot: list[Path] = []
        self.admin = True
        self.regsvr32_code = 0
        self.bundled(b"v1")
        monkeypatch.setattr(ci, "bundled_dir", lambda: self.bundle)
        monkeypatch.setattr(ci, "is_admin", lambda: self.admin)
        monkeypatch.setattr(softcam, "camera_dir", lambda: self.camera)
        monkeypatch.setattr(softcam, "registered_dll", self.registry.get)
        monkeypatch.setattr(softcam, "installed", real_installed)
        monkeypatch.setattr(ci, "regsvr32", self.regsvr32)
        monkeypatch.setattr(ci, "_delete", self.delete)
        monkeypatch.setattr(ci, "_delete_at_reboot", self.at_reboot.append)
        monkeypatch.setattr(ci, "loaded_by", lambda: ["Discord.exe"])

    def bundled(self, version: bytes) -> None:
        for arch in ci.ARCHS:
            (self.bundle / arch).mkdir(parents=True, exist_ok=True)
            (self.bundle / arch / "softcam.dll").write_bytes(version + arch.encode())

    def dll(self, arch: str) -> Path:
        """The current bundle's DLL in its version folder."""
        return self.camera / ci._version(self.bundle) / arch / "softcam.dll"

    def delete(self, path: Path) -> None:
        if path in self.busy:
            raise PermissionError(path)
        real_delete(path)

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


def test_install_puts_the_dlls_in_a_version_folder_and_registers_both(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ci.state() == "missing"
    assert ci.install() == ci.OK
    for arch in ci.ARCHS:
        assert fake.dll(arch).read_bytes() == b"v1" + arch.encode()
        assert fake.registry[arch] == fake.dll(arch)
    assert [(a, u) for a, _, u in fake.calls] == [("x64", False), ("x86", False)]
    assert (fake.camera / ci.UNINSTALL_NAME).read_bytes() == ci.uninstall_cmd().encode()
    out = capsys.readouterr().out
    assert "installed" in out and "full restart" in out and "system tray" in out
    assert not list(fake.camera.rglob("*.new"))
    assert ci.state() == "current" and not ci.pending_delete()
    assert softcam.installed() == fake.dll("x64")


def test_same_version_is_nothing_to_do_and_needs_no_admin(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    ci.install()
    fake.calls.clear()
    fake.admin = False
    assert ci.install() == ci.OK
    assert fake.calls == []
    assert "same version" in capsys.readouterr().out
    fake.bundled(b"v2")
    assert ci.state() == "outdated"
    assert ci.install() == ci.NOT_ADMIN


def test_same_files_but_unregistered_registers_again(fake: Fake) -> None:
    ci.install()
    fake.registry.pop("x86")
    assert ci.state() == "outdated"
    fake.busy = {fake.dll("x64")}  # loaded: kept, not copied over
    assert ci.install() == ci.OK
    assert set(fake.registry) == set(ci.ARCHS)


def test_update_while_the_old_dll_is_loaded_deletes_it_at_restart(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    ci.install()
    old = fake.dll("x64")
    fake.bundled(b"v2")
    fake.busy = {old}
    fake.calls.clear()
    assert ci.install() == ci.OK
    assert fake.dll("x64").read_bytes() == b"v2x64"
    assert fake.registry == {a: fake.dll(a) for a in ci.ARCHS}
    assert all(not u for _, _, u in fake.calls)  # /u on the old one would drop the new CLSID
    assert fake.at_reboot == [old, old.parent, old.parent.parent]
    assert not (old.parent.parent / "x86").exists()  # free files go now
    out = capsys.readouterr().out
    assert "updated" in out and ci.LATER_NOTE in out and "Discord.exe" in out
    assert ci.pending_delete() and ci.state() == "current"


def test_update_when_free_removes_the_old_version_now(fake: Fake) -> None:
    ci.install()
    old_folder = fake.dll("x64").parent.parent
    fake.bundled(b"v2")
    assert ci.install() == ci.OK
    assert not old_folder.exists() and fake.at_reboot == []
    assert {p.name for p in fake.camera.iterdir()} == {fake.dll("x64").parts[-3], ci.UNINSTALL_NAME}
    assert not ci.pending_delete()


def test_update_from_the_unversioned_layout(fake: Fake) -> None:
    for arch in ci.ARCHS:  # batch 3 installs: camera\x64\softcam.dll
        (fake.camera / arch).mkdir(parents=True)
        (fake.camera / arch / "softcam.dll").write_bytes(b"v0")
        fake.registry[arch] = fake.camera / arch / "softcam.dll"
    assert ci.state() == "outdated"
    assert ci.install() == ci.OK
    assert not (fake.camera / "x64").exists() and ci.state() == "current"


def test_not_admin_and_source_run_are_refused(
    fake: Fake, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.admin = False
    assert ci.install() == ci.NOT_ADMIN
    assert "administrator" in capsys.readouterr().err
    assert not fake.camera.exists()
    fake.admin = True
    ci.install()
    fake.admin = False
    assert ci.uninstall() == ci.NOT_ADMIN
    monkeypatch.setattr(ci, "bundled_dir", lambda: None)  # never a path from elsewhere
    assert ci.install() == ci.NOT_BUNDLED
    assert ci.state() is None


def test_regsvr32_failure_is_reported(fake: Fake, capsys: pytest.CaptureFixture[str]) -> None:
    fake.regsvr32_code = 3
    assert ci.install() == ci.FAILED
    assert "exit code 3" in capsys.readouterr().err


def test_uninstall_while_loaded_unregisters_and_deletes_the_rest_at_restart(
    fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    ci.install()
    dll = fake.dll("x64")
    fake.busy = {dll}
    fake.calls.clear()
    assert ci.uninstall() == ci.OK
    assert fake.registry == {}
    assert [(a, d, u) for a, d, u in fake.calls] == [
        ("x64", dll, True),
        ("x86", fake.dll("x86"), True),
    ]
    assert fake.at_reboot == [dll, dll.parent, dll.parent.parent, fake.camera, fake.camera.parent]
    assert not fake.dll("x86").exists() and not (fake.camera / ci.UNINSTALL_NAME).exists()
    out = capsys.readouterr().out
    assert "removed" in out and ci.LATER_NOTE in out
    assert ci.pending_delete() and ci.state() == "missing"


def test_uninstall_when_free_removes_everything(fake: Fake) -> None:
    ci.install()
    assert ci.uninstall() == ci.OK
    assert fake.registry == {} and fake.at_reboot == []
    assert not fake.camera.parent.exists()  # the empty webcam-fx folder goes too
    fake.admin = False
    assert ci.uninstall() == ci.OK  # again: nothing to do, no admin needed


def test_uninstall_reports_a_failed_reboot_delete(
    fake: Fake, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ci.install()
    fake.busy = {fake.dll("x64")}

    def refuse(path: Path) -> None:
        raise PermissionError("access denied")

    monkeypatch.setattr(ci, "_delete_at_reboot", refuse)
    assert ci.uninstall() == ci.FAILED
    assert fake.registry == {}
    assert "unregistered, but its files could not be removed" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL loading")
def test_a_loaded_dll_cannot_be_deleted_so_it_waits_for_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "v1"
    (root / "x64").mkdir(parents=True)
    (root / "x86").mkdir()
    (root / "x86" / "softcam.dll").write_bytes(b"free")
    dll = root / "x64" / "softcam.dll"
    shutil.copy(Path(os.environ["SystemRoot"]) / "System32" / "version.dll", dll)
    at_reboot: list[Path] = []
    monkeypatch.setattr(ci, "_delete_at_reboot", at_reboot.append)
    handle = ctypes.WinDLL(str(dll))._handle
    try:
        assert not ci._remove_tree(root)
    finally:
        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(handle))
    assert at_reboot == [dll, dll.parent, root]
    assert not (root / "x86").exists()
    assert ci._remove_tree(root) and not root.exists()


def test_uninstall_cmd_carries_the_remove_script() -> None:
    cmd = ci.uninstall_cmd()
    assert "\r\n" in cmd and "\r\r" not in cmd and "\n" not in cmd.replace("\r\n", "")
    assert 'regsvr32.exe" /s /u "%%v\\x64\\softcam.dll"' in cmd
    encoded = cmd.split("-EncodedCommand ")[1].split(" ")[0]
    assert base64.b64decode(encoded).decode("utf-16-le") == ci.REMOVE_PS1
    assert max(len(line) for line in cmd.splitlines()) < 8000  # cmd.exe's line limit


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell")
def test_remove_script_deletes_free_files_and_reports_loaded_ones(tmp_path: Path) -> None:
    root = tmp_path / "webcam-fx" / "camera"
    (root / "v1" / "x64").mkdir(parents=True)
    (root / "v1" / "x86").mkdir()
    (root / "v1" / "x86" / "softcam.dll").write_bytes(b"free")
    (root / ci.UNINSTALL_NAME).write_text("x")
    dll = root / "v1" / "x64" / "softcam.dll"
    shutil.copy(Path(os.environ["SystemRoot"]) / "System32" / "version.dll", dll)
    encoded = base64.b64encode(ci.REMOVE_PS1.encode("utf-16-le")).decode()
    ps = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"

    def remove() -> str:
        env = {**os.environ, "WEBCAM_FX_CAMERA": str(root) + "\\"}
        args = [str(ps), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
        return subprocess.run(args, env=env, capture_output=True, text=True, check=True).stdout

    handle = ctypes.WinDLL(str(dll))._handle
    try:  # without admin MoveFileEx fails quietly: only the message is checked
        assert "restart Windows" in remove()
    finally:
        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(handle))
    assert dll.exists() and not (root / "v1" / "x86").exists()
    assert not (root / ci.UNINSTALL_NAME).exists()
    assert "restart" not in remove()
    assert not root.parent.exists()


def test_clsid_matches_the_patch() -> None:
    patch = (ROOT / "packaging/softcam/webcam-fx.patch").read_text()
    assert f"+// {ci.CLSID} (webcam-fx;" in patch


def test_cli_flags(fake: Fake) -> None:
    assert main(["--vcam-install"]) == ci.OK
    assert main(["--vcam-uninstall"]) == ci.OK
    with pytest.raises(SystemExit) as e:
        main(["--vcam-install", "--vcam-uninstall"])
    assert e.value.code == 2


def test_later_note_names_the_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ci, "loaded_by", lambda: ["Discord.exe", "chrome.exe"])
    assert ci.later_note().endswith("restart): Discord.exe, chrome.exe")
    monkeypatch.setattr(ci, "loaded_by", lambda: [])
    assert ci.later_note() == ci.LATER_NOTE


def test_installed_ignores_a_registration_outside_the_camera_folder(
    fake: Fake, tmp_path: Path
) -> None:
    other = tmp_path / "elsewhere.dll"
    other.write_bytes(b"x")
    fake.registry["x64"] = other
    assert softcam.installed() is None
