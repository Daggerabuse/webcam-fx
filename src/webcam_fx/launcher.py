"""Windows app entry point: model download window, optional settings window, then the app."""

import json
import sys
import threading
import tkinter as tk
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from tkinter import messagebox, ttk

from webcam_fx.__main__ import main
from webcam_fx.config import Config, data_dir
from webcam_fx.effects import EFFECTS
from webcam_fx.models import fetch, verified

_TITLE = "webcam-fx"
_CAMERAS = range(4)  # indices only: camera names would need another dependency
_VANISH = [name for name, spec in EFFECTS.items() if spec.kind == "vanish"]


def load_settings(path: Path) -> tuple[int, str]:
    """Saved camera and vanish effect; anything unreadable or out of range gives the default."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        data = {}
    camera, vanish = data.get("camera"), data.get("vanish")
    return (
        camera if type(camera) is int and camera in _CAMERAS else Config().capture.camera,
        vanish if isinstance(vanish, str) and vanish in _VANISH else Config().vanish,
    )


def save_settings(path: Path, camera: int, vanish: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"camera": camera, "vanish": vanish}), encoding="utf-8")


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


def ask_settings(camera: int, vanish: str) -> tuple[int, str] | None:
    """The settings window. None when it was closed without pressing Start."""
    root = tk.Tk()
    root.title(f"{_TITLE} settings")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=16)
    frame.grid()
    camera_var = tk.StringVar(value=str(camera))
    vanish_var = tk.StringVar(value=vanish)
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
    chosen: tuple[int, str] | None = None

    def start(_: object = None) -> None:
        nonlocal chosen
        chosen = int(camera_var.get()), vanish_var.get()
        root.destroy()

    ttk.Button(frame, text="Start", command=start, default="active").grid(
        row=2, column=0, columnspan=2, pady=(12, 0)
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


def _interactive(settings_window: bool, log: Path) -> int:
    path = data_dir() / "settings.json"
    camera, vanish = load_settings(path)
    try:
        if settings_window:
            chosen = ask_settings(camera, vanish)
            if chosen is None:
                return 0
            camera, vanish = chosen
            save_settings(path, camera, vanish)
        if not download_models(Config().perception.models_dir):
            return 1
        code = main(["--camera", str(camera), "--vanish", vanish, "--output-window"])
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
