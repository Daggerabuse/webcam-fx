"""Install and remove the webcam-fx camera: webcam-fx-cli.exe --vcam-install / --vcam-uninstall.

Runs elevated, so it copies only the DLLs bundled with this exe (never a path argument)
into %ProgramFiles%\\webcam-fx\\camera, a folder only administrators can write: the DLL
loads inside Zoom, Discord and browsers. Registration stores the absolute DLL path.

Chromium apps keep the DLL loaded once they listed the cameras, so nothing waits for it:
each build goes into its own camera\\<version> folder and is registered there, and a file
that is still loaded is deleted when Windows restarts. Running apps keep the old DLL.
"""

import base64
import hashlib
import os
import shutil
import sys
from pathlib import Path

from webcam_fx import softcam

OK, FAILED, NOT_ADMIN, NOT_BUNDLED = 0, 1, 3, 5  # 2 is argparse's usage error; 4 was "in use"
ARCHS = ("x64", "x86")
CLSID = softcam.CLSID
UNINSTALL_NAME = "uninstall-camera.cmd"

RESTART_NOTE = (
    "Apps that are already running only see the camera after a full restart:\n"
    "quit Zoom, Discord, Teams and your browser (including from the system tray),\n"
    "then open them again and pick the camera 'webcam-fx'."
)
LATER_NOTE = "Some files are still loaded and will be deleted when you restart Windows."

# Deletes the folder in WEBCAM_FX_CAMERA like _remove_tree; uninstall-camera.cmd runs it
# when the app folder may be gone.
REMOVE_PS1 = r"""
$root = $env:WEBCAM_FX_CAMERA.TrimEnd('\')
Add-Type -Namespace WebcamFx -Name Native -MemberDefinition '
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    public static extern bool MoveFileEx(string from, string to, int flags);'
$later = $false
$items = @(Get-ChildItem -LiteralPath $root -Recurse -Force) + @(Get-Item -LiteralPath $root)
foreach ($item in ($items | Sort-Object { $_.FullName.Length } -Descending)) {
    try {
        if ($item.PSIsContainer) { [IO.Directory]::Delete($item.FullName) }
        else { [IO.File]::Delete($item.FullName) }
    } catch {
        [void][WebcamFx.Native]::MoveFileEx($item.FullName, $null, 4)
        $later = $true
    }
}
$parent = [IO.Path]::GetDirectoryName($root)
if ($later) {
    [void][WebcamFx.Native]::MoveFileEx($parent, $null, 4)
    'The webcam-fx camera was removed.'
    'Some files are still loaded and will be deleted when you restart Windows.'
} else {
    try { [IO.Directory]::Delete($parent) } catch {}
    'The webcam-fx camera was removed.'
}
"""
UNINSTALL_CMD = r"""@echo off
rem Removes the webcam-fx camera, also after the app folder was deleted.
rem Right-click this file and choose "Run as administrator".
net session >nul 2>&1 || goto :not_admin
cd /d "%TEMP%"
for /d %%v in ("%~dp0*") do (
  if exist "%%v\x64\softcam.dll" "%SystemRoot%\System32\regsvr32.exe" /s /u "%%v\x64\softcam.dll"
  if exist "%%v\x86\softcam.dll" "%SystemRoot%\SysWOW64\regsvr32.exe" /s /u "%%v\x86\softcam.dll"
)
set "WEBCAM_FX_CAMERA=%~dp0"
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
rem The script deletes this file too: the line is parsed before the goto ends the script.
(goto) 2>nul & "%PS%" -NoProfile -NonInteractive -EncodedCommand {script} & pause

:not_admin
echo Run this as administrator: right-click it, Run as administrator.
pause
exit /b 3
"""


def uninstall_cmd() -> str:
    script = base64.b64encode(REMOVE_PS1.encode("utf-16-le")).decode("ascii")
    return UNINSTALL_CMD.replace("{script}", script).replace("\n", "\r\n")


def bundled_dir() -> Path | None:
    """_internal/softcam of the frozen app; a source run has nothing to install."""
    meipass = getattr(sys, "_MEIPASS", None)
    return Path(meipass) / "softcam" if getattr(sys, "frozen", False) and meipass else None


def is_admin() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def _system_dir(arch: str) -> Path:
    """System32, or SysWOW64 for x86: never a tool found through PATH."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes

    buf = ctypes.create_unicode_buffer(260)
    get = ctypes.windll.kernel32
    n = (
        get.GetSystemDirectoryW(buf, 260)
        if arch == "x64"
        else get.GetSystemWow64DirectoryW(buf, 260)
    )
    if not n:
        raise OSError(f"no system folder for {arch}")
    return Path(buf.value)


def regsvr32(arch: str, dll: Path, unregister: bool = False) -> int:
    """The x86 DLL needs the 32-bit regsvr32 in SysWOW64."""
    import subprocess

    exe = _system_dir(arch) / "regsvr32.exe"
    args = [str(exe), "/s", *(["/u"] if unregister else []), str(dll)]
    return subprocess.run(args, check=False).returncode


def loaded_by() -> list[str]:
    """Names of the processes that have softcam.dll loaded, as far as this user can see."""
    # shortcut: matches softcam.dll by name and may miss 32-bit processes; switch to the
    # Restart Manager API (RmGetList) if users report wrong or missing names.
    if sys.platform != "win32":
        return []
    import subprocess

    try:
        out = subprocess.run(
            [str(_system_dir("x64") / "tasklist.exe"), "/m", "softcam.dll", "/fo", "csv", "/nh"],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({ln.split('","')[0].strip('"') for ln in out.splitlines() if ln.startswith('"')})


def later_note() -> str:
    names = loaded_by()
    used = f"\nStill loaded by (they keep the old camera until they restart): {', '.join(names)}"
    return LATER_NOTE + (used if names else "")


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _version(src: Path) -> str:
    """The version folder name: it changes whenever either bundled DLL does."""
    hashes = "".join(_sha256(src / a / "softcam.dll") for a in ARCHS)
    return hashlib.sha256(hashes.encode()).hexdigest()[:12]


def _bundled() -> Path | None:
    src = bundled_dir()
    return src if src and all((src / a / "softcam.dll").is_file() for a in ARCHS) else None


def _target(src: Path) -> dict[str, Path]:
    folder = softcam.camera_dir() / _version(src)
    return {a: folder / a / "softcam.dll" for a in ARCHS}


def _current(src: Path, dlls: dict[str, Path]) -> bool:
    return all(
        dlls[a].is_file()
        and _sha256(dlls[a]) == _sha256(src / a / "softcam.dll")
        and softcam.registered_dll(a) == dlls[a]
        for a in ARCHS
    )


def state() -> str | None:
    """'missing', 'outdated' or 'current'; None when this app has no camera to install."""
    src = _bundled()
    if src is None:
        return None
    if softcam.installed() is None:
        return "missing"
    return "current" if _current(src, _target(src)) else "outdated"


def pending_delete() -> bool:
    """Whether files of a removed or replaced version wait for a Windows restart."""
    dst = softcam.camera_dir()
    dll = softcam.installed()
    if dll is None:
        return dst.exists()
    keep = {dll.parent.parent, dst / UNINSTALL_NAME}
    return any(p not in keep for p in dst.iterdir())


def _delete(path: Path) -> None:
    if path.is_dir():
        os.rmdir(path)
    else:
        os.unlink(path)


def _delete_at_reboot(path: Path) -> None:
    """MOVEFILE_DELAY_UNTIL_REBOOT: needs administrator rights."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.MoveFileExW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
    if not kernel32.MoveFileExW(str(path), None, 4):
        raise ctypes.WinError(ctypes.get_last_error())


def _remove_tree(root: Path) -> bool:
    """Deletes root; a loaded DLL, and the folders above it, go at the next restart.

    True when everything is gone now.
    """
    later = False
    for path in sorted([*root.rglob("*"), root], key=lambda p: len(p.parts), reverse=True):
        try:
            _delete(path)
        except OSError:  # a DLL loaded by a running app, or a folder that still holds one
            _delete_at_reboot(path)
            later = True
    return not later


def install() -> int:
    src = _bundled()
    if src is None:
        print("only the Windows app (webcam-fx-cli.exe) can install the camera", file=sys.stderr)
        return NOT_BUNDLED
    dlls = _target(src)
    if _current(src, dlls):  # reading needs no admin
        print("the webcam-fx camera is already installed (same version): nothing to do")
        return OK
    if not is_admin():
        print(
            "run this from an administrator terminal: it writes to Program Files", file=sys.stderr
        )
        return NOT_ADMIN
    dst = softcam.camera_dir()
    update = softcam.installed() is not None
    try:
        for a in ARCHS:
            if dlls[a].is_file() and _sha256(dlls[a]) == _sha256(src / a / "softcam.dll"):
                continue  # this version is already here, maybe loaded: keep it
            dlls[a].parent.mkdir(parents=True, exist_ok=True)
            new = dlls[a].with_suffix(".new")
            shutil.copyfile(src / a / "softcam.dll", new)
            os.replace(new, dlls[a])
        (dst / UNINSTALL_NAME).write_text(uninstall_cmd(), newline="")
    except OSError as e:
        print(f"copying the camera files failed: {e}", file=sys.stderr)
        return FAILED
    for a in ARCHS:
        code = regsvr32(a, dlls[a])
        if code:
            print(f"registering the {a} camera failed (regsvr32 exit code {code})", file=sys.stderr)
            return FAILED
    # The old version is no longer registered; never regsvr32 /u it, that would remove the
    # registration of the new one (same CLSID).
    folder = dlls["x64"].parent.parent
    old = [p for p in dst.iterdir() if p not in (folder, dst / UNINSTALL_NAME)]
    try:
        later = not all([_remove_tree(p) for p in old])
    except OSError as e:
        later = False
        print(f"the old camera files could not be removed: {e}", file=sys.stderr)
    print(f"the webcam-fx camera was {'updated' if update else 'installed'} in {folder}")
    if later:
        print(later_note())
    print(RESTART_NOTE)
    return OK


def uninstall() -> int:
    dst = softcam.camera_dir()
    if not dst.exists():
        print("the webcam-fx camera is not installed: nothing to do")
        return OK
    if not is_admin():
        print(
            "run this from an administrator terminal: it writes to Program Files", file=sys.stderr
        )
        return NOT_ADMIN
    for a in ARCHS:
        # Unregistering works while apps have the DLL loaded; any copy of it removes the CLSID.
        registered = softcam.registered_dll(a)
        found = [*dst.glob(f"*/{a}/softcam.dll"), *dst.glob(f"{a}/softcam.dll")]
        dll = registered if registered in found else next(iter(found), None)
        if dll is not None:
            code = regsvr32(a, dll, unregister=True)
            if code:
                print(
                    f"unregistering the {a} camera failed (regsvr32 exit code {code})",
                    file=sys.stderr,
                )
                return FAILED
    try:
        later = not _remove_tree(dst)
        if later:
            _delete_at_reboot(dst.parent)  # skipped at restart if something else is in it
        else:
            try:
                dst.parent.rmdir()  # %ProgramFiles%\webcam-fx, if nothing else is in it
            except OSError:
                pass
    except OSError as e:
        print(
            f"the camera is unregistered, but its files could not be removed: {e}", file=sys.stderr
        )
        return FAILED
    print("the webcam-fx camera was removed")
    if later:
        print(later_note())
    return OK
