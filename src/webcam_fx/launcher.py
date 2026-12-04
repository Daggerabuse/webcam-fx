"""Windows app entry point: model download window, optional settings window, then the app."""

import functools
import json
import os
import sys
import threading
import tkinter as tk
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tkinter import messagebox, ttk

from webcam_fx import camera_install, softcam
from webcam_fx.__main__ import main
from webcam_fx.config import Config, data_dir
from webcam_fx.effects import EFFECTS
from webcam_fx.models import fetch, verified

_TITLE = "webcam-fx"
_CAMERAS = range(4)  # indices only: camera names would need another dependency
_VANISH = [name for name, spec in EFFECTS.items() if spec.kind == "vanish"]


_CANCELLED = 1223  # ERROR_CANCELLED: the UAC prompt was declined
_INSTALL, _UNINSTALL = "--vcam-install", "--vcam-uninstall"
_OFFER = (
    "Add a camera named webcam-fx that Zoom, Discord, Teams and browsers can use?\n\n"
    "Windows will ask for administrator permission once. It installs a small driver file "
    "in Program Files. You can remove it in Settings."
)
_STATE_TEXT = {
    "missing": "The webcam-fx camera is not installed.",
    "outdated": "The webcam-fx camera needs an update.",
    "current": "The webcam-fx camera is installed.",
}


@dataclass
class Settings:
    camera: int = Config().capture.camera
    vanish: str = Config().vanish
    vcam: bool = True  # send to the webcam-fx camera when it is installed
    camera_asked: bool = False  # the first-run install offer was answered


def load_settings(path: Path) -> Settings:
    """Saved settings; anything unreadable or out of range gives the default."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        data = {}
    s = Settings()
    camera, vanish = data.get("camera"), data.get("vanish")
    if type(camera) is int and camera in _CAMERAS:
        s.camera = camera
    if isinstance(vanish, str) and vanish in _VANISH:
        s.vanish = vanish
    for flag in ("vcam", "camera_asked"):
        if type(data.get(flag)) is bool:
            setattr(s, flag, data[flag])
    return s


def save_settings(path: Path, settings: Settings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(settings)), encoding="utf-8")


def run_elevated(flag: str) -> int:
    """webcam-fx-cli.exe next to this exe, through the UAC prompt; its exit code, or 1223."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes
    from ctypes import wintypes

    class ShellExecuteInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("fMask", wintypes.ULONG),
            ("hwnd", wintypes.HWND),
            ("lpVerb", wintypes.LPCWSTR),
            ("lpFile", wintypes.LPCWSTR),
            ("lpParameters", wintypes.LPCWSTR),
            ("lpDirectory", wintypes.LPCWSTR),
            ("nShow", ctypes.c_int),
            ("hInstApp", wintypes.HINSTANCE),
            ("lpIDList", ctypes.c_void_p),
            ("lpClass", wintypes.LPCWSTR),
            ("hkeyClass", wintypes.HKEY),
            ("dwHotKey", wintypes.DWORD),
            ("hIconOrMonitor", wintypes.HANDLE),
            ("hProcess", wintypes.HANDLE),
        ]

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(ShellExecuteInfo)]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    cli = Path(sys.executable).with_name("webcam-fx-cli.exe")
    info = ShellExecuteInfo(
        cbSize=ctypes.sizeof(ShellExecuteInfo),
        fMask=0x140,  # SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC
        lpVerb="runas",
        lpFile=str(cli),
        lpParameters=flag,
        lpDirectory=os.environ.get("SystemRoot", "C:\\Windows"),  # not a folder it could lock
        nShow=0,  # SW_HIDE: the launcher shows the result itself
    )
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        error = ctypes.get_last_error()
        if error == _CANCELLED:
            return _CANCELLED
        raise ctypes.WinError(error)
    try:
        kernel32.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(code.value)
    finally:
        kernel32.CloseHandle(info.hProcess)


def camera_action(flag: str, elevate: Callable[[str], int] = run_elevated) -> str | None:
    """Runs --vcam-install or --vcam-uninstall elevated; the text to show, None if declined."""
    try:
        code = elevate(flag)
    except OSError as e:
        return f"Windows could not start webcam-fx-cli.exe: {e}"
    if code == _CANCELLED:
        return None
    if code == camera_install.OK:
        if flag == _UNINSTALL:
            text = "The webcam-fx camera was removed."
        else:
            text = "The webcam-fx camera is ready.\n\n" + camera_install.RESTART_NOTE
        if camera_install.pending_delete():  # the hidden CLI's output is not visible here
            text += "\n\n" + camera_install.later_note()
        return text
    return (
        f"That did not work (exit code {code}). For details, run "
        f"webcam-fx-cli.exe {flag} in an administrator terminal."
    )


def retry_until(attempt: Callable[[], str | None], ask_retry: Callable[[str], bool]) -> bool:
    """attempt returns None or an error message; ask_retry False gives up."""
    while (error := attempt()) is not None:
        print(f"model download failed: {error}", file=sys.stderr)
        if not ask_retry(error):
            return False
    return True


def download_models(directory: Path) -> bool:
    if verified(directory):
        return True
    root = tk.Tk()
    root.title(_TITLE)
    ttk.Label(
        root, text="Downloading the models (about 9 MB), first run only...", padding=24
    ).pack()
    closed = False

    def close() -> None:
        nonlocal closed
        closed = True

    root.protocol("WM_DELETE_WINDOW", close)

    def attempt() -> str | None:
        errors: list[str] = []

        def work() -> None:
            try:
                if not fetch(directory):
                    errors.append("a downloaded file did not pass its check")
            except Exception as e:  # network, proxy, certificate or disk: all can be retried
                errors.append(str(e))

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        while thread.is_alive() and not closed:  # keeps the window responsive
            root.update()
            thread.join(0.05)
        if closed:
            return "cancelled"
        return errors[0] if errors else None

    def ask_retry(error: str) -> bool:
        return not closed and messagebox.askretrycancel(
            _TITLE,
            "The models could not be downloaded.\n\n"
            f"Check your internet connection, then press Retry.\n\nDetails: {error}",
            parent=root,
        )

    try:
        return retry_until(attempt, ask_retry)
    finally:
        root.destroy()


def offer_camera() -> bool:
    """The one-time first-run question: [Install camera] [Not now]."""
    root = tk.Tk()
    root.title(_TITLE)
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=16)
    frame.grid()
    ttk.Label(frame, text=_OFFER, wraplength=380).grid(row=0, column=0, columnspan=2)
    chosen = False

    def install(_: object = None) -> None:
        nonlocal chosen
        chosen = True
        root.destroy()

    yes = ttk.Button(frame, text="Install camera", command=install, default="active")
    yes.grid(row=1, column=0, pady=(12, 0))
    ttk.Button(frame, text="Not now", command=root.destroy).grid(row=1, column=1, pady=(12, 0))
    root.bind("<Return>", install)
    root.bind("<Escape>", lambda _: root.destroy())
    yes.focus_set()
    root.mainloop()
    return chosen


def ask_settings(settings: Settings) -> Settings | None:
    """The settings window. None when it was closed without pressing Start."""
    root = tk.Tk()
    root.title(f"{_TITLE} settings")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=16)
    frame.grid()
    camera_var = tk.StringVar(value=str(settings.camera))
    vanish_var = tk.StringVar(value=settings.vanish)
    boxes = []
    for row, (label, var, values) in enumerate(
        [
            ("Camera number", camera_var, [str(i) for i in _CAMERAS]),
            ("Vanish effect", vanish_var, _VANISH),
        ]
    ):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        box = ttk.Combobox(frame, textvariable=var, values=values, state="readonly")
        box.grid(row=row, column=1, pady=4)
        boxes.append(box)
    vcam_var = tk.BooleanVar(value=settings.vcam)
    vcam_box = ttk.Checkbutton(frame, text="Send to the webcam-fx camera", variable=vcam_var)
    status = ttk.Label(frame, wraplength=360)
    message = ttk.Label(frame, wraplength=360)
    buttons = ttk.Frame(frame)
    actions = {
        "Install camera": _INSTALL,
        "Update camera": _INSTALL,
        "Remove camera": _UNINSTALL,
    }
    shown = {
        None: [],
        "missing": ["Install camera"],
        "outdated": ["Update camera", "Remove camera"],
        "current": ["Remove camera"],
    }

    def refresh() -> None:
        state = camera_install.state()
        vcam_box.state(["!disabled" if state in ("current", "outdated") else "disabled"])
        status.configure(text=_STATE_TEXT.get(state or "", "This build has no webcam-fx camera."))
        for child in buttons.winfo_children():
            child.destroy()
        for column, text in enumerate(shown[state]):
            ttk.Button(buttons, text=text, command=functools.partial(act, actions[text])).grid(
                row=0, column=column, padx=(0, 8)
            )

    def act(flag: str) -> None:
        root.configure(cursor="watch")
        root.update()
        try:
            text = camera_action(flag)
        finally:
            root.configure(cursor="")
        if text is not None:
            message.configure(text=text)
        refresh()

    vcam_box.grid(row=2, column=0, columnspan=2, sticky="w", pady=(12, 4))
    status.grid(row=3, column=0, columnspan=2, sticky="w")
    buttons.grid(row=4, column=0, columnspan=2, sticky="w", pady=4)
    message.grid(row=5, column=0, columnspan=2, sticky="w")
    refresh()
    chosen: Settings | None = None

    def start(_: object = None) -> None:
        nonlocal chosen
        chosen = Settings(
            int(camera_var.get()), vanish_var.get(), vcam_var.get(), settings.camera_asked
        )
        root.destroy()

    ttk.Button(frame, text="Start", command=start, default="active").grid(
        row=6, column=0, columnspan=2, pady=(12, 0)
    )
    root.bind("<Return>", start)
    root.bind("<Escape>", lambda _: root.destroy())
    boxes[0].focus_set()
    root.mainloop()
    return chosen


def _error_box(text: str) -> None:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(_TITLE, text, parent=root)
    root.destroy()


def first_run_camera(
    settings: Settings,
    path: Path,
    ask: Callable[[], bool],
    show: Callable[[str], None],
    elevate: Callable[[str], int] = run_elevated,
) -> None:
    """Offers the camera once; "Not now" and a declined UAC prompt are both remembered."""
    if settings.camera_asked or camera_install.state() != "missing":
        return
    if ask():
        text = camera_action(_INSTALL, elevate)
        if text is not None:
            show(text)
    settings.camera_asked = True
    save_settings(path, settings)


def app_args(settings: Settings) -> list[str]:
    args = ["--camera", str(settings.camera), "--vanish", settings.vanish, "--output-window"]
    return [*args, "--vcam"] if settings.vcam and softcam.installed() else args


def _info_box(text: str) -> None:
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo(_TITLE, text, parent=root)
    root.destroy()


def _interactive(settings_window: bool, log: Path) -> int:
    path = data_dir() / "settings.json"
    settings = load_settings(path)
    try:
        if settings_window:
            chosen = ask_settings(settings)
            if chosen is None:
                return 0
            settings = chosen
            save_settings(path, settings)
        if not download_models(Config().perception.models_dir):
            return 1
        first_run_camera(settings, path, offer_camera, _info_box)
        code = main(app_args(settings))
    except Exception:  # without a console a traceback would vanish silently
        traceback.print_exc()
        code = 1
    if code:
        sys.stderr.flush()
        try:
            tail = "\n".join(log.read_text(encoding="utf-8").splitlines()[-4:])
        except OSError:
            tail = ""
        _error_box(
            f"webcam-fx stopped with an error:\n\n{tail}\n\n"
            "If the camera did not open, close other apps that use it, or pick another number "
            f"with 'webcam-fx settings'.\n\nLog: {log}"
        )
    return code


def run(argv: Sequence[str] | None = None) -> int:
    """No arguments or --settings: the app. Anything else is passed to the command line."""
    args = list(sys.argv[1:] if argv is None else argv)
    log = data_dir() / "webcam-fx.log"
    if sys.stdout is None or sys.stderr is None:  # the windowed exe has no console
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = log.open("w", encoding="utf-8", buffering=1)
    if args == ["--check-gui"]:  # CI: proves that tcl/tk was packaged
        root = tk.Tk()
        ttk.Combobox(root)
        root.destroy()
        return 0
    if args in ([], ["--settings"]):
        return _interactive(bool(args), log)
    return main(args)
