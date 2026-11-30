import pytest

from webcam_fx import softcam


@pytest.fixture(autouse=True)
def _no_installed_softcam(monkeypatch: pytest.MonkeyPatch) -> None:
    # A real installed webcam-fx camera must not change which backend the tests use.
    monkeypatch.setattr(softcam, "installed", lambda: None)
