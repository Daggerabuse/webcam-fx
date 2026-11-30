# PyInstaller one-folder build. From the repo root:
#   uv run --no-sync pyinstaller --noconfirm packaging/webcam-fx.spec
# The models are not bundled, and pyvirtualcam (GPL-2.0) must never be.
import shutil
import sys
from importlib.metadata import distributions
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).parent

# The webcam-fx camera DLLs, as data: the x86 one must not go through binary analysis.
# The release workflow builds them into packaging/softcam/bin; smoke.ps1 requires them.
softcam_dlls = [
    (str(dll), f"softcam/{dll.parent.name}")
    for dll in sorted((root / "packaging" / "softcam" / "bin").glob("*/softcam.dll"))
]
if not softcam_dlls:
    print("WARNING: no softcam DLLs in packaging/softcam/bin; the build has no webcam-fx camera")

a = Analysis(
    [str(root / "packaging" / "entry.py")],
    pathex=[str(root / "src")],
    binaries=collect_dynamic_libs("mediapipe"),  # libmediapipe.dll is loaded through ctypes
    datas=collect_data_files("mediapipe") + softcam_dlls,
    hiddenimports=["mediapipe.tasks.c"],
    # sounddevice: unused audio that would ship PortAudio's ASIO builds; mediapipe runs without it.
    excludes=["pyvirtualcam", "sounddevice", "_sounddevice_data"],
)
pyz = PYZ(a.pure)
exes = [
    EXE(pyz, a.scripts, [], exclude_binaries=True, name=name, console=console, upx=False)
    for name, console in (("webcam-fx", False), ("webcam-fx-cli", True))
]
COLLECT(*exes, a.binaries, a.datas, upx=False, name="webcam-fx")

app = Path(DISTPATH) / "webcam-fx"
(app / "webcam-fx settings.cmd").write_text('@start "" "%~dp0webcam-fx.exe" --settings\n')
licenses = app / "licenses"
licenses.mkdir()
shutil.copy(root / "LICENSE", licenses / "webcam-fx-LICENSE.txt")
shutil.copy(Path(sys.base_prefix) / "LICENSE.txt", licenses / "Python-LICENSE.txt")
shutil.copy(Path(sys.base_prefix) / "tcl" / "tk8.6" / "license.terms", licenses / "Tk-license.terms.txt")
# Upstream texts the Python install lacks (OpenSSL, libffi, Tcl) or the wheel lacks (flatbuffers).
for text in (root / "packaging" / "licenses").iterdir():
    shutil.copy(text, licenses / text.name)
# Only distributions with a module or file in the build: build tools never ship.
shipped = {name.split(".")[0] for name, *_ in a.pure}
shipped |= {Path(dest).parts[0] for dest, *_ in a.binaries + a.datas}
for dist in distributions():
    tops = {Path(f.parts[0]).name.split(".")[0] for f in dist.files or [] if f.parts[0] != ".."}
    tops |= {f.parts[0] for f in dist.files or []}  # folders such as numpy.libs
    if dist.metadata["Name"] != "pyinstaller" and not tops & shipped:  # its bootloader ships
        continue
    for file in dist.files or []:
        name = file.name.lower()
        if name.startswith(("license", "licence", "notice", "copying")) and file.suffix != ".py":
            target = licenses / dist.metadata["Name"] / "_".join(file.parts[-3:])
            target.parent.mkdir(exist_ok=True)
            shutil.copy(file.locate(), target)
