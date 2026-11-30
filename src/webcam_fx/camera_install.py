"""Install and remove the webcam-fx camera: webcam-fx-cli.exe --vcam-install / --vcam-uninstall.

Runs elevated, so it copies only the DLLs bundled with this exe (never a path argument)
into %ProgramFiles%\\webcam-fx\\camera, a folder only administrators can write: the DLL
loads inside Zoom, Discord and browsers. Registration stores the absolute DLL path.
"""

import hashlib
import os
import shutil
import sys
from pathlib import Path

from webcam_fx import softcam

OK, FAILED, NOT_ADMIN, IN_USE, NOT_BUNDLED = 0, 1, 3, 4, 5  # 2 is argparse's usage error
ARCHS = ("x64", "x86")
CLSID = "{956F4CB5-DD50-4CFF-8BD1-61A7CCCDFA5D}"  # from packaging/softcam/webcam-fx.patch

RESTART_NOTE = (
    "Apps that are already running only see the camera after a full restart:\n"
    "quit Zoom, Discord, Teams and your browser (including from the system tray),\n"
    "then open them again and pick the camera 'webcam-fx'."
)
IN_USE_MSG = (
    "The webcam-fx camera is in use. Quit Zoom, Discord, Teams and your browser,\n"
    "including from the system tray, then try again."
)
UNINSTALL_CMD = r"""@echo off
rem Removes the webcam-fx camera, also after the app folder was deleted.
rem Right-click this file and choose "Run as administrator".
net session >nul 2>&1 || goto :not_admin
cd /d "%TEMP%"
call :free x64 || goto :in_use
call :free x86 || goto :in_use
if exist "%~dp0x64\softcam.dll" "%SystemRoot%\System32\regsvr32.exe" /s /u "%~dp0x64\softcam.dll"
if exist "%~dp0x86\softcam.dll" "%SystemRoot%\SysWOW64\regsvr32.exe" /s /u "%~dp0x86\softcam.dll"
echo The webcam-fx camera was removed.
pause
rem Deletes this folder, this file included: the line is parsed before the goto ends the script.
(goto) 2>nul & rd /s /q "%~dp0" & rd "%~dp0.." 2>nul

:free
rem A loaded DLL cannot be opened for writing.
if not exist "%~dp0%1\softcam.dll" exit /b 0
2>nul (>>"%~dp0%1\softcam.dll" (call )) || exit /b 1
exit /b 0

:in_use
echo The webcam-fx camera is in use. Quit Zoom, Discord, Teams and your browser,
echo including from the system tray, then try again.
pause
exit /b 4

:not_admin
echo Run this as administrator: right-click it, Run as administrator.
pause
exit /b 3
"""


def bundled_dir() -> Path | None:
    """_internal/softcam of the frozen app; a source run has nothing to install."""
    meipass = getattr(sys, "_MEIPASS", None)
    return Path(meipass) / "softcam" if getattr(sys, "frozen", False) and meipass else None


def is_admin() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def regsvr32(arch: str, dll: Path, unregister: bool = False) -> int:
    """The x86 DLL needs the 32-bit regsvr32 in SysWOW64."""
    if sys.platform != "win32":
        raise OSError("regsvr32 is Windows only")
    import ctypes
    import subprocess

    buf = ctypes.create_unicode_buffer(260)
    get = ctypes.windll.kernel32
    n = (
        get.GetSystemDirectoryW(buf, 260)
        if arch == "x64"
        else get.GetSystemWow64DirectoryW(buf, 260)
    )
    if not n:
        raise OSError(f"no system folder for {arch} regsvr32")
    args = [str(Path(buf.value) / "regsvr32.exe"), "/s", *(["/u"] if unregister else []), str(dll)]
    return subprocess.run(args, check=False).returncode


def registered(arch: str, dll: Path) -> bool:
    """Whether the COM registration in this arch's registry view points at dll."""
    if sys.platform != "win32":
        return False
    import winreg

    view = winreg.KEY_WOW64_64KEY if arch == "x64" else winreg.KEY_WOW64_32KEY
    key = rf"SOFTWARE\Classes\CLSID\{CLSID}\InprocServer32"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key, 0, winreg.KEY_READ | view) as k:
            path = str(winreg.QueryValueEx(k, "")[0])
    except OSError:
        return False
    return os.path.normcase(os.path.abspath(path)) == os.path.normcase(str(dll))


def in_use(dll: Path) -> bool:
    """A DLL loaded by any process cannot be opened for writing."""
    try:
        with open(dll, "r+b"):
            return False
    except FileNotFoundError:
        return False
    except PermissionError:
        return True


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install() -> int:
    src = bundled_dir()
    if src is None or not all((src / a / "softcam.dll").is_file() for a in ARCHS):
        print("only the Windows app (webcam-fx-cli.exe) can install the camera", file=sys.stderr)
        return NOT_BUNDLED
    if not is_admin():
        print(
            "run this from an administrator terminal: it writes to Program Files", file=sys.stderr
        )
        return NOT_ADMIN
    dst = softcam.camera_dir()
    dlls = {a: dst / a / "softcam.dll" for a in ARCHS}
    changed = [
        a
        for a in ARCHS
        if not dlls[a].is_file() or _sha256(dlls[a]) != _sha256(src / a / "softcam.dll")
    ]
    if not changed and all(registered(a, dlls[a]) for a in ARCHS):
        print("the webcam-fx camera is already installed (same version): nothing to do")
        return OK
    update = any(dlls[a].exists() for a in changed)
    if any(in_use(dlls[a]) for a in changed):
        print(IN_USE_MSG, file=sys.stderr)
        return IN_USE
    try:
        for a in changed:
            dlls[a].parent.mkdir(parents=True, exist_ok=True)
            new = dlls[a].with_suffix(".new")
            shutil.copyfile(src / a / "softcam.dll", new)
            os.replace(new, dlls[a])
        (dst / "uninstall-camera.cmd").write_text(UNINSTALL_CMD.replace("\n", "\r\n"), newline="")
    except PermissionError:  # loaded between the check and the copy
        print(IN_USE_MSG, file=sys.stderr)
        return IN_USE
    for a in ARCHS:
        code = regsvr32(a, dlls[a])
        if code:
            print(f"registering the {a} camera failed (regsvr32 exit code {code})", file=sys.stderr)
            return FAILED
    print(f"the webcam-fx camera was {'updated' if update else 'installed'} in {dst}")
    print(RESTART_NOTE)
    return OK


def uninstall() -> int:
    if not is_admin():
        print(
            "run this from an administrator terminal: it writes to Program Files", file=sys.stderr
        )
        return NOT_ADMIN
    dst = softcam.camera_dir()
    dlls = {a: dst / a / "softcam.dll" for a in ARCHS}
    if not dst.exists():
        print("the webcam-fx camera is not installed: nothing to do")
        return OK
    if any(in_use(dll) for dll in dlls.values()):
        print(IN_USE_MSG, file=sys.stderr)
        return IN_USE
    for a, dll in dlls.items():
        if dll.is_file():
            code = regsvr32(a, dll, unregister=True)
            if code:
                print(
                    f"unregistering the {a} camera failed (regsvr32 exit code {code})",
                    file=sys.stderr,
                )
                return FAILED
    try:
        shutil.rmtree(dst)
    except PermissionError:
        print(IN_USE_MSG, file=sys.stderr)
        return IN_USE
    try:
        dst.parent.rmdir()  # %ProgramFiles%\webcam-fx, if nothing else is in it
    except OSError:
        pass
    print("the webcam-fx camera was removed")
    return OK
