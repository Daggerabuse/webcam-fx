import cv2
import numpy as np
import pytest

from webcam_fx.background import BackgroundModel
from webcam_fx.config import BackgroundConfig, DisintegrateConfig
from webcam_fx.effects.disintegrate import Disintegrate
from webcam_fx.sources import SyntheticSource
from webcam_fx.types import FrameContext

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


DT = 1 / 30
EMPTY = np.zeros((180, 320), np.float32)  # mask with no person
DARK = np.zeros((180, 320, 3), np.uint8)  # what a covered lens delivers


def test_covered_lens_is_not_learned_and_updates_resume() -> None:
    model, source, _ = _feed(120)
    before = model.estimate().copy()
    assert model.status.startswith("background: learning (d=")
    for i in range(60):  # 2 s, well short of the hold
        model.update(DARK, EMPTY, i * DT)
        assert model.paused
        assert model.status.startswith("background: paused (d=1")  # black vs ~130 mean
        assert model.status.endswith(f"reset in {BackgroundConfig().guard_hold_s - i * DT:.1f}s")
        assert model.coverage == 1.0
        assert np.array_equal(model.estimate(), before)
    model.update(source.true_background, EMPTY, 60 * DT)
    assert not model.paused
    assert np.abs(model.estimate().astype(int) - before).max() <= 1


def test_moved_camera_without_a_person_is_learned_after_the_hold() -> None:
    model, source, _ = _feed(120)
    moved = source.true_background[::-1, ::-1].copy()  # different scene, same colours
    n = round(BackgroundConfig().guard_hold_s / DT)
    for i in range(n):
        model.update(moved, EMPTY, i * DT)
        assert model.paused
    model.update(moved, EMPTY, n * DT)
    assert not model.paused
    assert model.coverage == 1.0
    assert np.array_equal(model.estimate(), moved)


def test_brightness_change_is_not_a_scene_change() -> None:
    model, source, _ = _feed(120)
    darker = (source.true_background * 0.75).astype(np.uint8)
    model.update(darker, EMPTY, 0.0)
    assert not model.paused
    # Raw d depends on which pixels are comparable, which the dropout mode changes slightly.
    assert 30 <= model.metrics["d_raw"] <= 36  # type: ignore[operator]
    assert model.metrics["d_corrected"] == pytest.approx(0, abs=1)


def _person_frame(background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    frame = background.copy()
    frame[mask > 0] = ELLIPSE_BGR
    return frame


def test_exposure_change_with_person_never_resets_and_stays_hidden() -> None:
    # Live report: sitting in frame, exposure shifted, d=39, reset after 8 s, known 68%.
    source = SyntheticSource(320, 180)
    model = BackgroundModel(BackgroundConfig())
    for i in range(5):
        model.update(source.true_background, EMPTY, i * DT)
    live_bg = (source.true_background * np.array([0.7, 0.72, 0.75])).astype(np.uint8)
    mask = source.mask_for(30)
    frame = _person_frame(live_bg, mask)
    effect = Disintegrate(DisintegrateConfig())
    n = round(12 / DT)  # 12 s, well past the 8 s hold
    for i in range(n):
        model.update(frame, mask, (5 + i) * DT)
        assert not model.paused
        ctx = FrameContext(frame, mask.copy(), model.estimate(True), [], i * DT, DT)
        if i == 0:
            effect.trigger("disintegrate", ctx)
        out = effect.render(ctx)
    assert model.coverage == 1.0
    assert effect.state == "hidden"
    hidden = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    assert np.abs(out.astype(int) - live_bg)[hidden].mean() < 2


def test_moved_camera_with_person_waits_for_them_to_step_out() -> None:
    model, source, _ = _feed(120)
    moved = source.true_background[::-1, ::-1].copy()
    mask = source.mask_for(30)
    n = round(12 / DT)
    for i in range(n):
        model.update(_person_frame(moved, mask), mask, i * DT)
        assert model.paused
    assert model.coverage == 1.0  # nothing discarded while the person blocks the view
    assert model.status.endswith("resets when you step out")
    # They leave: a dropout is not leaving, so it takes absent_frames empty frames, and
    # the last one re-learns the whole scene.
    absent = BackgroundConfig().absent_frames
    for i in range(absent - 1):
        model.update(moved, EMPTY, (n + i) * DT)
        assert model.paused
    model.update(moved, EMPTY, (n + absent) * DT)
    assert not model.paused
    assert model.coverage == 1.0
    assert np.array_equal(model.estimate(), moved)


@pytest.mark.parametrize("exposure", [1.0, 1.2])
def test_mask_dropouts_while_sitting_do_not_teach_the_person(exposure: float) -> None:
    # Live: sitting in frame, the "d" view slowly darkened into the person's silhouette.
    # Cause: mask dropouts took the smoothed mask below safe_threshold, and each such
    # frame learned the person at alpha. 30 s at 30 fps, 1-3 frame dropouts, segmenter
    # confidence 0.9, smoothed with the perceiver's mask_ema.
    source = SyntheticSource(320, 180)
    model = BackgroundModel(BackgroundConfig())
    for i in range(5):
        model.update(source.true_background, EMPTY, i * DT)
    person = source.mask_for(30) > 0
    live_bg = np.clip(source.true_background * exposure, 0, 255).astype(np.uint8)
    frame = live_bg.copy()
    frame[person] = (40, 40, 40)  # dark clothes
    under = cv2.dilate(person.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    stored = model._bg[under].copy()  # type: ignore[index]
    ema, smoothed = 0.6, EMPTY.copy()
    dropouts = {i: 1 + k % 3 for k, i in enumerate(range(40, 900, 60))}  # 1-3 frames
    dropped_until = -1
    for i in range(900):
        if i in dropouts:
            dropped_until = i + dropouts[i]
        raw = EMPTY if i < dropped_until else person * np.float32(0.9)
        smoothed = (ema * raw + (1 - ema) * smoothed).astype(np.float32)
        model.update(frame, smoothed, (5 + i) * DT)
        # Instrument: no pixel within 6 px of the person may ever be written.
        assert np.array_equal(model._bg[under], stored), f"frame {i}"  # type: ignore[index]
        assert not model.paused
    hidden = np.abs(model.estimate(True).astype(int) - live_bg)[person].mean()
    assert hidden < 1.5  # the patch behind the person matches the live room


def test_exposure_is_matched_only_where_the_model_is_stale() -> None:
    # The "d" view showed the person's outline as a brighter/darker patch: the gain was
    # applied to pixels that already follow the camera, too.
    source = SyntheticSource(320, 180)
    model = BackgroundModel(BackgroundConfig())
    for i in range(5):
        model.update(source.true_background, EMPTY, i * DT)
    mask = source.mask_for(30)
    live_bg = np.clip(source.true_background * 1.2, 0, 255).astype(np.uint8)
    for i in range(300):
        model.update(_person_frame(live_bg, mask), mask, (5 + i) * DT)
    error = np.abs(model.estimate(True).astype(int) - live_bg).mean(axis=2)
    assert error[mask > 0].mean() < 1.5
    assert error[mask == 0].mean() < 1.5


def test_pipeline_learns_from_the_mask_of_the_same_frame() -> None:
    # Alignment: the mask is computed from the frame it is applied to (no queue lag, same
    # size, no flip). A person jumping 40 px per frame would leak with a 1-frame-old mask.
    from webcam_fx.config import Config
    from webcam_fx.pipeline import Pipeline
    from webcam_fx.stats import StageTimer
    from webcam_fx.types import Frame

    def perceive(frame: Frame, timer: StageTimer) -> tuple[np.ndarray, list[object]]:
        is_person = np.all(frame.image == ELLIPSE_BGR, axis=2)
        return is_person.astype(np.float32), []

    source = SyntheticSource(320, 180)
    pipeline = Pipeline(Config(), perceive)  # type: ignore[arg-type]
    for i in range(60):
        image = source.true_background.copy()
        x = (40 * i) % 280
        image[40:140, x : x + 40] = ELLIPSE_BGR
        pipeline.process(Frame(image, i * DT, i), StageTimer())
    learned = pipeline.background.estimate()
    assert not np.all(learned == np.array(ELLIPSE_BGR, np.uint8), axis=2).any()


def test_large_moving_person_does_not_trigger_the_guard() -> None:
    model, source, _ = _feed(120)
    for i in range(60):
        x = 2 * i  # a 180 px wide person (over half the frame) walking through
        frame = source.true_background.copy()
        frame[:, x : x + 180] = ELLIPSE_BGR
        mask = EMPTY.copy()
        mask[:, x : x + 180] = 1.0
        model.update(frame, mask, i * DT)
        assert not model.paused
    diff = np.abs(model.estimate().astype(int) - source.true_background.astype(int))
    assert diff.max() <= 1


def test_guard_does_not_block_initial_learning() -> None:
    model = BackgroundModel(BackgroundConfig())
    model.update(DARK, EMPTY, 0.0)
    assert not model.paused
    assert model.coverage == 1.0


def _hidden_residual(config: BackgroundConfig) -> float:
    """Learn the empty room, then hide a still person after the camera changed its gain."""
    source = SyntheticSource(320, 180)
    model = BackgroundModel(config)
    for i in range(5):
        model.update(source.true_background, EMPTY, i * DT)
    wb = np.array([0.8, 0.85, 0.9], np.float32)  # auto-exposure + white balance shift
    live_bg = np.clip(source.true_background * wb, 0, 255).astype(np.uint8)
    mask = source.mask_for(30)
    frame = live_bg.copy()
    frame[mask > 0] = ELLIPSE_BGR
    effect = Disintegrate(DisintegrateConfig())
    for i in range(30):
        model.update(frame, mask, (5 + i) * DT)
        ctx = FrameContext(frame, mask.copy(), model.estimate(True), [], i * DT, DT)
        if i == 0:
            effect.trigger("disintegrate", ctx)
        out = effect.render(ctx)
    for _ in range(70):
        ctx = FrameContext(frame, mask.copy(), model.estimate(True), [], 0.0, DT)
        out = effect.render(ctx)
    assert effect.state == "hidden"
    hidden = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    return float(np.abs(out.astype(int) - live_bg)[hidden].mean())


def test_exposure_change_is_compensated_in_the_hidden_region() -> None:
    off = _hidden_residual(BackgroundConfig(gain_max=1.0))
    on = _hidden_residual(BackgroundConfig())
    assert off > 10  # the faint silhouette: the stored patch is ~15% too bright
    assert on < 2  # ~ the 4-level noise of the synthetic background
    assert on < off / 5


def test_gain_returns_to_one_without_a_person() -> None:
    model, source, _ = _feed(120)
    for i in range(30):
        model.update(source.true_background, EMPTY, i * DT)
    assert np.array_equal(model.estimate(True), model.estimate())


def _room(level: int) -> np.ndarray:
    return np.full((180, 320, 3), level, np.uint8)


def test_fill_is_not_recomputed_every_frame_while_paused() -> None:
    source = SyntheticSource(320, 180)
    mask = source.mask_for(30)
    model = BackgroundModel(BackgroundConfig())
    i = 0
    while True:  # stop on a frame count where the fill is due, with the person area unknown
        model.update(_person_frame(source.true_background, mask), mask, i * DT)
        model.estimate(True)
        i += 1
        if model._frames % BackgroundConfig().fill_every == 0:
            break
    calls = 0
    compute = model._compute_fill

    def counted(bg: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return compute(bg)

    model._compute_fill = counted  # type: ignore[method-assign,assignment]
    moved = _person_frame(source.true_background[::-1, ::-1].copy(), mask)
    for k in range(30):
        model.update(moved, mask, (i + k) * DT)
        model.estimate(True)
        assert model.paused
    assert calls <= 3


@pytest.mark.parametrize("empty_frames", [30, 0])
def test_black_first_frame_does_not_stay_behind_the_person(empty_frames: int) -> None:
    # A dark warm-up frame was stored, the guard paused, and it refused to reset while the
    # person was in frame: hiding them showed a black silhouette.
    source = SyntheticSource(320, 180)
    mask = source.mask_for(30)
    model = BackgroundModel(BackgroundConfig())
    model.update(DARK, EMPTY, 0.0)
    t = 0.0
    for _ in range(empty_frames):
        t += DT
        model.update(_room(120), EMPTY, t)
    frame = _room(120)
    frame[mask > 0] = (20, 20, 20)
    for _ in range(330):
        t += DT
        model.update(frame, mask, t)
    assert not model.paused
    assert abs(float(model.estimate(True)[mask > 0].mean()) - 120) < 3


@pytest.mark.parametrize("level", [40, 20])
def test_dim_room_does_not_learn_black_frames(level: int) -> None:
    model = BackgroundModel(BackgroundConfig())
    model.update(_room(level), EMPTY, 0.0)
    for i in range(30):
        model.update(DARK, EMPTY, (i + 1) * DT)
        assert model.paused
    assert abs(float(model._bg.mean()) - level) < 0.5  # type: ignore[union-attr]


def test_dim_room_with_sensor_noise_keeps_learning() -> None:
    rng = np.random.default_rng(0)
    model = BackgroundModel(BackgroundConfig())
    model.update(_room(20), EMPTY, 0.0)
    for i in range(60):
        noisy = np.clip(20 + rng.normal(0, 3, (180, 320, 3)), 0, 255).astype(np.uint8)
        model.update(noisy, EMPTY, (i + 1) * DT)
        assert not model.paused


@pytest.mark.parametrize("exposure", [1.0, 0.8])
def test_shadow_around_the_person_does_not_darken_the_patch(exposure: float) -> None:
    source = SyntheticSource(320, 180)
    mask = source.mask_for(30)
    model = BackgroundModel(BackgroundConfig())
    model.update(_room(150), EMPTY, 0.0)
    live = round(150 * exposure)
    shadow = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
    frame = _room(live)
    frame[shadow] = (40, 40, 40)
    frame[mask > 0] = (20, 20, 20)
    for i in range(60):
        model.update(frame, mask, (i + 1) * DT)
    assert abs(float(model.estimate(True)[mask > 0].mean()) - live) < 5


def test_exposure_gain_limit_is_tight() -> None:
    source = SyntheticSource(320, 180)
    mask = source.mask_for(30)
    model = BackgroundModel(BackgroundConfig())
    model.update(_room(150), EMPTY, 0.0)
    frame = _room(60)
    frame[mask > 0] = (20, 20, 20)
    for i in range(60):
        model.update(frame, mask, (i + 1) * DT)
    assert float(model._gain.min()) >= 1 / 1.5 - 0.01


def _sit_with_dropouts(
    config: BackgroundConfig, dropout: int, exposure: float = 1.0, frames: int = 900
) -> tuple[BackgroundModel, np.ndarray, np.ndarray, float]:
    """Room learned, then a dark person sits still; the mask vanishes every 2 s."""
    source = SyntheticSource(320, 180)
    mask = source.mask_for(30)
    model = BackgroundModel(config)
    model.update(_room(150), EMPTY, 0.0)
    live = _room(round(150 * exposure))
    live[mask > 0] = (20, 20, 20)
    t = 0.0
    for _ in range(30):  # the mask locks on before the first dropout
        t += DT
        model.update(live, mask, t)
    for i in range(frames):
        t += DT
        model.update(live, EMPTY if i % 60 < dropout else mask, t)
    return model, mask, live, t


@pytest.mark.parametrize("exposure", [1.0, 0.8])
@pytest.mark.parametrize("dropout", [20, 40])
def test_repeated_long_dropouts_do_not_darken_the_model(dropout: int, exposure: float) -> None:
    model, mask, _, _ = _sit_with_dropouts(BackgroundConfig(), dropout, exposure)
    assert model._bg is not None
    assert abs(float(model._bg[mask > 0].mean()) - 150) < 1


def test_legacy_dropout_mode_keeps_the_old_behaviour() -> None:
    model, mask, _, _ = _sit_with_dropouts(BackgroundConfig(dropout_mode="legacy"), 20)
    assert model._bg is not None
    assert float(model._bg[mask > 0].mean()) < 100


def test_person_stepping_out_after_dropouts_is_learned_again() -> None:
    model, mask, _, t = _sit_with_dropouts(BackgroundConfig(), 20, frames=120)
    for i in range(30):
        model.update(_room(150), EMPTY, t + (i + 1) * DT)
    assert model._learned is not None and np.all(model._learned[mask > 0] == 255)
    assert not model._person


def test_dropout_does_not_burn_a_person_into_never_seen_pixels() -> None:
    source = SyntheticSource(320, 180)
    mask = source.mask_for(30)
    frame = _room(150)
    frame[mask > 0] = (20, 20, 20)
    model = BackgroundModel(BackgroundConfig())
    t = 0.0
    for i in range(330):
        t += DT
        model.update(frame, EMPTY if i > 30 and i % 60 < 20 else mask, t)
    assert model._known is not None and not model._known[mask > 0].any()
    for _ in range(30):  # they really leave: the uncovered room is learned
        t += DT
        model.update(_room(150), EMPTY, t)
    assert model.coverage == 1.0
    assert abs(float(model.estimate()[mask > 0].mean()) - 150) < 1


def test_protection_ends_after_the_maximum_hold() -> None:
    config = BackgroundConfig(dropout_max_frames=60)
    model, mask, live, t = _sit_with_dropouts(config, 0, frames=0)
    for i in range(150):  # the mask is gone for good, so this counts as a scene change
        model.update(live, EMPTY, t + (i + 1) * DT)
    assert model._bg is not None and float(model._bg[mask > 0].mean()) < 140


def test_person_edges_missed_by_the_mask_do_not_leak() -> None:
    # The segmentation misses 12 px of hair/shoulder halo all round: the person is drawn
    # larger than its mask. The margin must keep those pixels out of the model.
    source = SyntheticSource(320, 180)
    model = BackgroundModel(BackgroundConfig())
    shrink = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    while (frame := source.read()) is not None and frame.index < 120:
        model.update(frame.image, cv2.erode(source.mask_for(frame.index), shrink))
    assert model.coverage == 1.0
    diff = np.abs(model.estimate().astype(int) - source.true_background.astype(int))
    assert diff.max() <= 1
