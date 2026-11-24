import cv2
import numpy as np

from webcam_fx.config import DisintegrateConfig, GlitchConfig
from webcam_fx.effects.disintegrate import Disintegrate
from webcam_fx.effects.glitch import Glitch
from webcam_fx.sources import SyntheticSource
from webcam_fx.types import FrameContext, Image

DT = 1 / 30


def _ctx(source: SyntheticSource, index: int = 0) -> FrameContext:
    """A static scene: the person stays at frame `index` of the synthetic sweep."""
    frame = source.true_background.copy()
    mask = source.mask_for(index)
    frame[mask > 0] = (30, 200, 240)
    return FrameContext(frame, mask, source.true_background, [], index * DT, DT)


def _play(effect: Disintegrate, source: SyntheticSource, frames: int) -> list[Image]:
    return [effect.render(_ctx(source)) for _ in range(frames)]


def test_idle_effects_return_the_input_untouched() -> None:
    source = SyntheticSource(320, 180)
    for effect in (Disintegrate(DisintegrateConfig()), Glitch(GlitchConfig())):
        ctx = _ctx(source)
        assert not effect.active
        assert effect.render(ctx) is ctx.frame


def test_disintegrate_hides_person_then_restores() -> None:
    source = SyntheticSource(320, 180)
    effect = Disintegrate(DisintegrateConfig())
    ctx = _ctx(source)
    person = ctx.mask > 0.5
    effect.trigger("disintegrate", ctx)
    assert effect.state == "dissolving"

    outputs = _play(effect, source, 70)  # 2.33 s > sweep 1.2 s + life 0.9 s
    assert effect.state == "hidden"
    assert all(o.shape == ctx.frame.shape and o.dtype == np.uint8 for o in outputs)
    mid = outputs[15]
    assert (mid != ctx.frame).any() and (mid != ctx.background).any()  # mid-animation
    assert np.abs(outputs[-1].astype(int) - ctx.background)[person].max() <= 1

    # While hidden the person stays hidden and the mask handed on is empty.
    ctx = _ctx(source)
    hidden = effect.render(ctx)
    assert np.abs(hidden.astype(int) - ctx.background)[person].max() <= 1
    assert ctx.mask.max() == 0

    effect.trigger("restore", _ctx(source))
    assert effect.state == "restoring"
    outputs = _play(effect, source, 70)
    assert effect.state == "idle" and not effect.active
    assert (outputs[30] != outputs[-1]).any()
    assert np.array_equal(outputs[-1], _ctx(source).frame)


def test_disintegrate_ignores_inapplicable_actions() -> None:
    source = SyntheticSource(320, 180)
    effect = Disintegrate(DisintegrateConfig())
    effect.trigger("restore", _ctx(source))  # nothing to restore
    assert effect.state == "idle"
    effect.trigger("disintegrate", _ctx(source))
    effect.render(_ctx(source))
    effect.trigger("restore", _ctx(source))  # not hidden yet
    effect.trigger("disintegrate", _ctx(source))  # already running
    assert effect.state == "dissolving"


def test_disintegrate_is_deterministic_for_a_seed() -> None:
    source = SyntheticSource(320, 180)
    runs = []
    for _ in range(2):
        effect = Disintegrate(DisintegrateConfig(seed=7))
        effect.trigger("disintegrate", _ctx(source))
        runs.append(_play(effect, source, 20))
    assert all(np.array_equal(a, b) for a, b in zip(*runs, strict=True))


def test_disintegrate_without_a_person_does_not_crash() -> None:
    source = SyntheticSource(320, 180)
    ctx = _ctx(source)
    ctx.mask[:] = 0
    effect = Disintegrate(DisintegrateConfig())
    effect.trigger("disintegrate", ctx)
    for _ in range(70):
        ctx = _ctx(source)
        ctx.mask[:] = 0
        effect.render(ctx)
    assert effect.state == "hidden"


def test_glitch_toggles_and_only_touches_the_person_rows() -> None:
    source = SyntheticSource(320, 180)
    effect = Glitch(GlitchConfig())
    ctx = _ctx(source)
    effect.trigger("glitch", ctx)
    assert effect.active
    out = effect.render(ctx)
    assert out.shape == ctx.frame.shape and out.dtype == np.uint8
    assert (out != ctx.frame).any()
    # Bands only move pixels sideways, so rows without any person stay untouched.
    empty_rows = ctx.mask.max(axis=1) == 0
    assert empty_rows.any()
    assert np.array_equal(out[empty_rows], ctx.frame[empty_rows])
    effect.trigger("glitch", ctx)
    assert not effect.active


def test_glitch_is_deterministic_for_a_seed() -> None:
    source = SyntheticSource(320, 180)
    outs = []
    for _ in range(2):
        effect = Glitch(GlitchConfig(seed=3))
        effect.trigger("glitch", _ctx(source))
        outs.append([effect.render(_ctx(source)) for _ in range(8)])
    assert all(np.array_equal(a, b) for a, b in zip(*outs, strict=True))


def test_hidden_state_shows_exactly_the_background_over_person_and_halo() -> None:
    # Live report: a faint silhouette while hidden. The composite itself must leave no
    # residual opacity: exactly the background on the person and an 8 px halo around it.
    source = SyntheticSource(320, 180)
    effect = Disintegrate(DisintegrateConfig())
    effect.trigger("disintegrate", _ctx(source))
    _play(effect, source, 70)
    assert effect.state == "hidden"
    ctx = _ctx(source)
    halo = cv2.dilate(ctx.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    out = effect.render(ctx)
    assert np.array_equal(out[halo], ctx.background[halo])
