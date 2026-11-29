"""Download the models into models/ and verify them. Run: uv run python scripts/fetch_models.py"""

import sys

from webcam_fx.config import PerceptionConfig
from webcam_fx.models import fetch

if __name__ == "__main__":
    sys.exit(0 if fetch(PerceptionConfig().models_dir) else 1)
