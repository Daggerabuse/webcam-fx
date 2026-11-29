"""Entry point of both exes: webcam-fx.exe is the app, webcam-fx-cli.exe the command line."""

import sys
from pathlib import Path

if Path(sys.executable).stem.endswith("-cli"):
    from webcam_fx.__main__ import main

    sys.exit(main())

from webcam_fx.launcher import run

sys.exit(run())
