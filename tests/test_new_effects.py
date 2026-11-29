"""Registry, vanish effects, echo, key handling and mask refinement on generated frames."""

from typing import Any, cast

import cv2
import numpy as np
import pytest

from webcam_fx.config import Config, PerceptionConfig
from webcam_fx.effects import EFFECTS, VanishEffect, register
from webcam_fx.effects.echo import Echo
from webcam_fx.mask_refine import MaskRefiner
from webcam_fx.perception import SyntheticPerception
from webcam_fx.pipeline import Pipeline, run
from webcam_fx.sinks import NullSink, PreviewSink, VirtualCamSink
from webcam_fx.sources import SyntheticSource
from webcam_fx.stats import StageTimer, Stats
from webcam_fx.types import Frame, FrameContext, Image

DT = 1 / 30
NEW_VANISH = ["refraction", "pixel-dissolve", "ink-bleed"]
PERSON_BGR = (30, 200, 240)


def _scene(x: int = 100) -> tuple[Image, np.ndarray, Image]:
    """A textured generated room with a soft-edged generated person."""
    rng = np.random.default_rng(0)
    room = np.clip(rng.normal(120, 18, (180, 320, 3)), 0, 255).astype(np.uint8)
    room = cv2.GaussianBlur(room, (5, 5), 0)
    mask = np.zeros((180, 320), np.uint8)
    cv2.ellipse(mask, (x + 40, 90), (40, 70), 0, 0, 360, 255, -1)
    soft = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255
    frame = room.copy()
    frame[soft > 0.5] = PERSON_BGR
    return frame, soft, room


def _ctx(x: int = 100) -> FrameContext:
    frame, mask, room = _scene(x)
    return FrameContext(frame, mask, room, [], 0.0, DT)


def _build(name: str) -> VanishEffect:
    return cast(VanishEffect, EFFECTS[name].build(Config()))


def _until(effect: VanishEffect, state: str, x: int = 100) -> list[Image]:
    frames = []
    for _ in range(200):
        frames.append(effect.render(_ctx(x)))
        if effect.state == state:
            return frames
    raise AssertionError(f"{effect.name} never reached {state}")


def _person_like(image: Image, mask: np.ndarray) -> float:
    """Share of the solid person area still showing the person's colour."""
    solid = mask > 0.9
    near = np.abs(image.astype(int) - np.array(PERSON_BGR)).max(axis=2) < 30
    return float(near[solid].mean())


def test_registry_lists_every_effect_in_cycle_order() -> None:
    vanish = [n for n, s in EFFECTS.items() if s.kind == "vanish"]
    assert vanish == [
        "afterimage-dash",
        "disintegrate",
        "ink-bleed",
        "lightning-strike",
        "manga-panel",
        "ninja-smoke",
        "paper-cranes",
        "petal-storm",
        "pixel-dissolve",
        "power-up-aura",
        "refraction",
        "shadow-sink",
    ]
    assert [n for n, s in EFFECTS.items() if s.kind == "toggle"] == ["echo", "glitch"]


def test_registry_rejects_duplicates_and_bad_kinds() -> None:
    with pytest.raises(ValueError):
        register("echo", "toggle", lambda c: Echo(c.echo))
    with pytest.raises(ValueError):
        register("other", "unknown", lambda c: Echo(c.echo))
    assert "other" not in EFFECTS


@pytest.mark.parametrize("name", NEW_VANISH)
def test_idle_effect_returns_the_input(name: str) -> None:
    effect = _build(name)
    ctx = _ctx()
    assert not effect.active and effect.render(ctx) is ctx.frame


@pytest.mark.parametrize("name", NEW_VANISH)
def test_vanish_animates_hides_and_restores_exactly(name: str) -> None:
    effect = _build(name)
    start = _ctx()
    person = start.mask
    effect.trigger("disintegrate", start)
    assert effect.state == "dissolving"
    going = _until(effect, "hidden")
    assert len(going) > 10
    mid = going[len(going) // 2]
    assert 0.0 < _person_like(mid, person) < 1.0 or name == "refraction"
    assert (mid != start.frame).any() and (mid != start.background).any()
    assert _person_like(going[-1], person) == 0.0

    ctx = _ctx()
    effect.render(ctx)
    assert effect.state == "hidden" and ctx.mask.max() == 0

    effect.trigger("restore", _ctx())
    assert effect.state == "restoring"
    back = _until(effect, "idle")
    assert (back[len(back) // 2] != start.frame).any()
    assert np.array_equal(back[-1], start.frame)
    assert not effect.active


@pytest.mark.parametrize("name", ["pixel-dissolve", "ink-bleed"])
def test_hidden_shows_exactly_the_background(name: str) -> None:
    effect = _build(name)
    effect.trigger("disintegrate", _ctx())
    _until(effect, "hidden")
    ctx = _ctx()
    halo = cv2.dilate(ctx.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    assert np.array_equal(effect.render(ctx)[halo], ctx.background[halo])


@pytest.mark.parametrize("name", NEW_VANISH)
def test_inapplicable_actions_are_ignored(name: str) -> None:
    effect = _build(name)
    effect.trigger("restore", _ctx())
    assert effect.state == "idle"
    effect.trigger("disintegrate", _ctx())
    effect.render(_ctx())
    effect.trigger("restore", _ctx())
    effect.trigger("disintegrate", _ctx())
    assert effect.state == "dissolving"


@pytest.mark.parametrize("name", NEW_VANISH)
def test_no_person_does_not_crash(name: str) -> None:
    effect = _build(name)
    ctx = _ctx()
    ctx.mask[:] = 0
    effect.trigger("disintegrate", ctx)
    for _ in range(100):
        ctx = _ctx()
        ctx.mask[:] = 0
        assert np.array_equal(effect.render(ctx), ctx.frame) or name == "refraction"
    assert effect.state == "hidden"


@pytest.mark.parametrize("name", NEW_VANISH)
def test_same_seed_renders_the_same(name: str) -> None:
    runs = []
    for _ in range(2):
        effect = _build(name)
        effect.trigger("disintegrate", _ctx())
        runs.append([effect.render(_ctx()) for _ in range(20)])
    assert all(np.array_equal(a, b) for a, b in zip(*runs, strict=True))


def _hidden_refraction() -> tuple[VanishEffect, list[Image]]:
    effect = _build("refraction")
    effect.trigger("disintegrate", _ctx())
    return effect, _until(effect, "hidden")


def test_refraction_ripples_only_around_the_person_and_never_shows_them() -> None:
    effect, _ = _hidden_refraction()
    first, second = effect.render(_ctx()), effect.render(_ctx())
    ctx = _ctx()
    assert (first != second).any()  # the haze moves
    assert _person_like(first, ctx.mask) == 0.0
    # Wider than the hide region, which reaches about 20 px past the mask.
    around = cv2.dilate(ctx.mask, np.ones((61, 61), np.uint8)) > 0
    assert np.array_equal(first[~around], ctx.background[~around])
    # A faint distortion, not a smear of the room.
    assert float(np.abs(first.astype(int) - ctx.background)[ctx.mask > 0.5].mean()) < 15


def test_refraction_shows_movement_as_a_stronger_ripple() -> None:
    def change(moving: bool) -> float:
        effect, _ = _hidden_refraction()
        effect.render(_ctx())
        for k in range(8):
            out = effect.render(_ctx(100 + (k * 6 if moving else 0)))
        ctx = _ctx(100 + (7 * 6 if moving else 0))
        return float(np.abs(out.astype(int) - ctx.background).mean())

    assert change(True) > change(False) * 1.2


def test_pixel_dissolve_uses_coarse_blocks() -> None:
    effect = _build("pixel-dissolve")
    start = _ctx()
    effect.trigger("disintegrate", start)
    frames = [effect.render(_ctx()) for _ in range(22)]
    # Blocks are at least a few pixels wide: many neighbours along a row are identical.
    row = frames[-1][90, 105:175].astype(int)
    assert (np.abs(np.diff(row, axis=0)).max(axis=1) == 0).mean() > 0.6


def test_ink_bleed_goes_from_the_edges_inward() -> None:
    effect = _build("ink-bleed")
    start = _ctx()
    effect.trigger("disintegrate", start)
    frames = _until(effect, "hidden")
    mid = frames[int(len(frames) * 0.45)]
    distance = cv2.distanceTransform((start.mask > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    rim = (distance > 0) & (distance <= 6)
    core = distance >= 0.7 * distance.max()
    near = np.abs(mid.astype(int) - np.array(PERSON_BGR)).max(axis=2) < 30
    assert near[core].mean() > near[rim].mean() + 0.5


def test_echo_leaves_fading_copies_behind_a_moving_person() -> None:
    effect = Echo(Config().echo)
    effect.trigger("echo", _ctx())
    assert effect.active
    out = _ctx().frame
    for k in range(20):
        ctx = FrameContext(*_scene(60 + k * 6)[:2], _scene()[2], [], k * DT, DT)
        out = effect.render(ctx)
    live = ctx.mask > 0.01
    assert (out[live & (ctx.mask > 0.99)] == ctx.frame[live & (ctx.mask > 0.99)]).all()
    behind = (out != ctx.frame).any(axis=2) & ~live
    assert behind.any()
    assert (behind[:, : 60 + 19 * 6].mean()) > (behind[:, 60 + 19 * 6 + 90 :].mean())


def test_echo_fades_out_after_the_person_stops_and_toggles_off() -> None:
    effect = Echo(Config().echo)
    effect.trigger("echo", _ctx())
    for k in range(10):
        effect.render(FrameContext(*_scene(60 + k * 8)[:2], _scene()[2], [], 0.0, DT))
    for _ in range(40):
        ctx = _ctx(140)
        ctx.mask[:] = 0
        out = effect.render(ctx)
    assert np.array_equal(out, ctx.frame)
    effect.trigger("echo", ctx)
    assert not effect.active and effect.render(ctx) is ctx.frame


def _pipeline(frames: int = 5, config: Config | None = None) -> tuple[Pipeline, SyntheticSource]:
    source = SyntheticSource(320, 180, n_frames=frames)
    return Pipeline(config or Config(), SyntheticPerception(source)), source


def test_cycle_key_selects_the_next_effect_and_wraps() -> None:
    pipeline, _ = _pipeline()
    seen = [pipeline.metrics()["vanish_effect"]]
    source = SyntheticSource(320, 180)
    for i in range(4):
        pipeline.handle_key(ord("e"))
        frame = source.read()
        assert frame is not None
        pipeline.process(frame, StageTimer())
        seen.append(pipeline.metrics()["vanish_effect"])
        assert i < 4
    assert seen == [
        "disintegrate",
        "ink-bleed",
        "lightning-strike",
        "manga-panel",
        "ninja-smoke",
    ]


def test_cycling_waits_until_the_running_effect_is_idle() -> None:
    pipeline, source = _pipeline(1000)
    timer = StageTimer()

    def step() -> None:
        frame = source.read()
        assert frame is not None
        pipeline.process(Frame(frame.image, frame.index * DT, frame.index), timer)

    step()
    pipeline.handle_key(ord("1"))
    step()
    assert pipeline.disintegrate.state == "dissolving"
    pipeline.handle_key(ord("e"))
    step()
    assert pipeline.metrics()["vanish_effect"] == "disintegrate"
    assert any("next: ink-bleed" in line for line in pipeline.status())
    for _ in range(100):
        step()
    assert pipeline.disintegrate.state == "hidden"
    pipeline.handle_key(ord("1"))  # the running effect brings the person back
    for _ in range(100):
        step()
    assert pipeline.disintegrate.state == "idle"
    assert pipeline.metrics()["vanish_effect"] == "ink-bleed"


def test_echo_key_toggles_independently_of_the_vanish_effect() -> None:
    pipeline, source = _pipeline(10)
    pipeline.handle_key(ord("3"))
    run(source, [NullSink()], pipeline, Stats())
    assert pipeline.metrics()["toggles"] == ["echo"]
    assert pipeline.metrics()["effect"] == "idle"


class _Preview(PreviewSink):
    def __init__(self) -> None:
        super().__init__()
        self.last: Image | None = None

    def send(self, image: Image) -> None:
        self.last = image.copy()


class _FakeCam:
    device = "fake"

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.last: Image | None = None

    def send(self, image: Image) -> None:
        self.last = image.copy()

    def close(self) -> None:
        pass


def _vcam(overlay: bool, size: tuple[int, int] = (320, 180)) -> tuple[VirtualCamSink, _FakeCam]:
    sink = VirtualCamSink.__new__(VirtualCamSink)
    cam = _FakeCam()
    cast(Any, sink)._cam = cam
    cast(Any, sink)._size = size
    sink.overlay = overlay
    return sink, cam


def test_effect_name_never_reaches_the_virtual_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[list[str]] = []
    import webcam_fx.pipeline as module

    real = module.draw_overlay

    def spy(image: Image, stats: Stats, extra: Any = ()) -> None:
        drawn.append(list(extra))
        real(image, stats, extra)

    monkeypatch.setattr(module, "draw_overlay", spy)
    # 720p: on a small frame the status lines fall below the bottom edge.
    source = SyntheticSource(1280, 720, n_frames=2)
    pipeline = Pipeline(Config(), SyntheticPerception(source))
    preview = _Preview()
    sink, cam = _vcam(overlay=True, size=(1280, 720))  # the case with stats on the call
    run(source, [preview, sink], pipeline, Stats())
    assert preview.last is not None and cam.last is not None
    assert not np.array_equal(preview.last, cam.last)  # the preview has the extra label
    private, public = drawn[-2], drawn[-1]
    assert any("vanish effect" in line for line in private)
    assert not any("effect" in line.replace("background", "") for line in public)


def test_clean_virtual_camera_has_no_overlay_at_all() -> None:
    pipeline, source = _pipeline(3)
    reference, ref_source = _pipeline(3)
    plain = NullSink()
    sink, cam = _vcam(overlay=False)
    preview = _Preview()
    run(source, [preview, sink, plain], pipeline, Stats())
    frames: list[Image] = []

    class Keep(NullSink):
        overlay = False

        def send(self, image: Image) -> None:
            frames.append(image.copy())

    run(ref_source, [Keep()], reference, Stats())
    assert cam.last is not None and np.array_equal(cam.last, frames[-1])


def test_mask_refine_is_off_by_default() -> None:
    assert PerceptionConfig().mask_refine is False


def _edge_scene(x: int = 80) -> tuple[Image, np.ndarray]:
    image = np.full((180, 320, 3), 190, np.uint8)
    truth = np.zeros((180, 320), np.uint8)
    cv2.circle(truth, (x + 60, 90), 60, 255, -1)
    image[truth > 0] = 45
    return image, truth.astype(np.float32) / 255


def test_refiner_reduces_flicker_on_a_still_person() -> None:
    rng = np.random.default_rng(0)
    image, truth = _edge_scene()
    refiner = MaskRefiner(PerceptionConfig(mask_refine=True))
    raw, refined = [], []
    for _ in range(40):
        noisy = np.clip(truth + rng.normal(0, 0.12, truth.shape), 0, 1).astype(np.float32)
        raw.append(noisy)
        refined.append(refiner(noisy, image))
    assert np.std(refined[10:], axis=0).mean() < np.std(raw[10:], axis=0).mean() / 3


def test_refiner_snaps_a_blurry_mask_to_the_image_edge() -> None:
    image, truth = _edge_scene()
    blurry = cv2.GaussianBlur(truth, (0, 0), 6)
    refined = MaskRefiner(PerceptionConfig(mask_refine=True))(blurry, image)
    band = cv2.dilate(truth, np.ones((25, 25))) - cv2.erode(truth, np.ones((25, 25))) > 0
    assert np.abs(refined - truth)[band].mean() < np.abs(blurry - truth)[band].mean() / 2


def test_refiner_follows_a_moving_person_without_lag() -> None:
    refiner = MaskRefiner(PerceptionConfig(mask_refine=True))
    out = np.zeros((180, 320), np.float32)
    for k in range(12):
        image, truth = _edge_scene(40 + k * 12)
        out = refiner(truth, image)
    assert np.abs(out - truth).mean() < 0.02


def test_refined_mask_keeps_type_and_range() -> None:
    image, truth = _edge_scene()
    out = MaskRefiner(PerceptionConfig(mask_refine=True))(truth, image)
    assert out.dtype == np.float32 and out.shape == truth.shape
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
