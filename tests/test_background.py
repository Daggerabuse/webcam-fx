import numpy as np
import pytest

from webcam_fx.background import BackgroundModel
from webcam_fx.config import BackgroundConfig
from webcam_fx.sources import SyntheticSource

ELLIPSE_BGR = (30, 200, 240)  # the synthetic "person" colour


def _feed(n: int) -> tuple[BackgroundModel, SyntheticSource, list[float]]:
    source = SyntheticSource(320, 180, n_frames=n)
    model = BackgroundModel(BackgroundConfig())
    coverage = []
    while (frame := source.read()) is not None:
        model.update(frame.image, source.mask_for(frame.index))
        coverage.append(model.coverage)
    return model, source, coverage


def test_converges_to_true_background_after_full_sweep() -> None:
    model, source, coverage = _feed(120)
    assert coverage[-1] == 1.0
    diff = np.abs(model.estimate().astype(int) - source.true_background.astype(int))
    assert diff.max() <= 1


def test_coverage_never_decreases() -> None:
    _, _, coverage = _feed(120)
    assert 0.0 < coverage[0] < 1.0
    assert all(b >= a for a, b in zip(coverage, coverage[1:], strict=False))


def test_person_pixels_are_never_learned() -> None:
    model, _, _ = _feed(120)
    is_person_colour = np.all(model.estimate() == np.array(ELLIPSE_BGR, np.uint8), axis=2)
    assert not is_person_colour.any()


def test_unknown_area_is_filled_plausibly() -> None:
    # After a few frames the area behind the person is still unknown and must be
    # filled from the surroundings: no black hole, no person colour, close to the truth.
    model, source, coverage = _feed(5)
    assert coverage[-1] < 1.0
    estimate = model.estimate().astype(int)
    hole = source.mask_for(4) > 0
    error = np.abs(estimate - source.true_background.astype(int))[hole]
    assert error.mean() < 20  # the synthetic background is a smooth gradient
    assert estimate[hole].min() > 0


def test_reset_forgets_everything() -> None:
    model, _, _ = _feed(10)
    model.reset()
    assert model.coverage == 0.0
    with pytest.raises(RuntimeError):
        model.estimate()


def test_whole_frame_person_gives_black_not_crash() -> None:
    model = BackgroundModel(BackgroundConfig())
    model.update(np.full((180, 320, 3), 200, np.uint8), np.ones((180, 320), np.float32))
    assert model.coverage == 0.0
    assert model.estimate().shape == (180, 320, 3)
