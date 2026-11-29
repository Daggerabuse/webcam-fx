"""All tunable constants in one place. A TOML loader is V1; defaults are the MVP."""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def data_dir() -> Path:
    """Where models and logs go: the repo from source, a per-user folder for the packaged app."""
    if getattr(sys, "frozen", False):
        local = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return Path(local) / "webcam-fx"
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class CaptureConfig:
    camera: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    format: str = "auto"  # auto | mjpg | yuy2; auto asks for MJPG and keeps what the camera gives
    warmup_frames: int = 10  # discarded at start: webcams can deliver dark frames while settling


@dataclass(frozen=True, slots=True)
class StatsConfig:
    window: int = 120  # frames in the rolling window
    # Numbers only, appended by the "l" key. Git-ignored through *.jsonl.
    log_path: Path = data_dir() / "webcam-fx-stats.jsonl"


@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    models_dir: Path = data_dir() / "models"
    infer_width: int = 640  # models run on a downscaled copy; both resize internally anyway
    mask_ema: float = 0.6  # weight of the newest mask; lower = smoother but laggier
    num_hands: int = 2
    segmenter: str = "general"  # general (256x256 input) | landscape (256x144 input)
    # Optional mask cleanup (--mask-refine), replacing mask_ema when on.
    mask_refine: bool = False
    refine_radius_px: int = 6  # guided-filter radius at the inference size
    refine_eps: float = 0.002  # lower follows image edges more closely
    refine_static_weight: float = 0.25  # weight of the newest mask on pixels that do not move


@dataclass(frozen=True, slots=True)
class BackgroundConfig:
    alpha: float = 0.03  # running-average rate for already-known pixels
    margin_px: int = 24  # stay this far from the person so edge halos never leak in
    safe_threshold: float = 0.1  # mask value below which a pixel counts as background
    # Mask dropouts: a person pixel stays unlearnable, and the person counts as present,
    # until the mask has been empty there for this many consecutive frames.
    absent_frames: int = 15
    # evidence: after that hold, a pixel the person covered stays protected while the image
    # says they are still there, up to dropout_max_frames. legacy: the hold alone.
    dropout_mode: str = "evidence"
    dropout_max_frames: int = 300
    dropout_diff: float = 20.0  # per-channel difference (0-255) that counts as "changed"
    fill_every: int = 15  # frames between recomputing the fill for unknown pixels
    # Global-change guard: mean abs difference (0-255) between the frame and the learned
    # background over known non-person pixels, after dividing out a per-channel gain (so
    # exposure changes do not count); above it nothing is learned (lens covered). In dim
    # rooms the limit is lower, a quarter of the stored brightness.
    guard_threshold: float = 25.0
    guard_relative: float = 0.25  # limit as a fraction of the stored brightness
    guard_floor: float = 6.0  # limit in the darkest rooms; sensor noise measures 3 to 5
    black_level: float = 8.0  # stored brightness below which the model is a dark frame
    guard_hold_s: float = 8.0  # a change lasting this long is a new scene: re-learn it
    # Exposure matching: per-channel gain live/stored, measured in a ring from ring_px to
    # margin_px around the person (outside the hide region, inside the frozen margin).
    ring_px: int = 16
    gain_max: float = 1.5  # gain is clamped to [1/gain_max, gain_max]; 1.0 disables it
    gain_ema: float = 0.3  # weight of the newest per-frame estimate
    # Optional clean plate ("c" key): average an empty room, then stop learning.
    plate_countdown_s: float = 3.0  # time to step out of frame
    plate_capture_s: float = 3.0  # shortest averaging time
    plate_timeout_s: float = 20.0  # give up and keep the old background after this
    plate_min_frames: int = 15  # accepted frames needed for a plate
    plate_settle_frames: int = 5  # person-free frames required before accepting any


@dataclass(frozen=True, slots=True)
class GestureConfig:
    min_score: float = 0.6  # classifier score below this is ignored
    hold_s: float = 0.3  # a gesture must persist this long before it fires
    release_s: float = 0.15  # dropouts shorter than this do not count as a release
    cooldown_s: float = 1.5  # minimum time between two firings of the same gesture
    v_fallback: bool = False  # landmark-based Victory when the classifier finds nothing
    v_min_score: float = 0.7  # lowest landmark score that counts as a V sign
    mirror: bool = False  # also try the mirrored frame when the first pass finds no gesture
    # MediaPipe gesture category -> action name understood by the pipeline
    actions: dict[str, str] = field(
        default_factory=lambda: {
            "Victory": "disintegrate",
            "Thumb_Up": "restore",
            "Closed_Fist": "glitch",
        }
    )


@dataclass(frozen=True, slots=True)
class DisintegrateConfig:
    block_px: int = 5  # particle size at 720p height; scaled with the frame
    sweep_s: float = 1.2  # time for the dissolve front to cross the person
    life_s: float = 0.9  # flight time of one particle
    seed: int = 0


@dataclass(frozen=True, slots=True)
class GlitchConfig:
    split_px: int = 8  # red/blue channel offset at 720p height
    bands: int = 6  # horizontal bands displaced at any moment
    max_shift_px: int = 60
    hold_frames: int = 3  # frames a band layout stays before being re-rolled
    seed: int = 0


@dataclass(frozen=True, slots=True)
class RefractionConfig:
    duration_s: float = 1.2  # fade between person and haze
    amplitude_px: float = 1.2  # ripple size at 720p on a still person
    edge_gain: float = 1.5  # extra ripple where the mask just moved
    wavelength_px: float = 64.0  # at 720p
    speed_hz: float = 0.9


@dataclass(frozen=True, slots=True)
class PixelDissolveConfig:
    block_px: int = 22  # block size at 720p
    duration_s: float = 1.5
    flicker_hz: float = 15.0
    seed: int = 0


@dataclass(frozen=True, slots=True)
class InkBleedConfig:
    duration_s: float = 1.8
    softness: float = 0.1  # width of the wet front, as a share of the person's depth
    roughness: float = 0.35  # how irregular the front is
    seed: int = 0


@dataclass(frozen=True, slots=True)
class LightningStrikeConfig:
    duration_s: float = 1.6
    seed: int = 0


@dataclass(frozen=True, slots=True)
class AfterimageDashConfig:
    duration_s: float = 1.5
    seed: int = 0


@dataclass(frozen=True, slots=True)
class NinjaSmokeConfig:
    duration_s: float = 2.4  # includes the talisman left behind
    seed: int = 0


@dataclass(frozen=True, slots=True)
class PowerUpAuraConfig:
    duration_s: float = 2.0
    seed: int = 0


@dataclass(frozen=True, slots=True)
class MangaPanelConfig:
    duration_s: float = 2.0
    dot_pitch_px: int = 8  # halftone cell at 720p; never drawn below 6
    seed: int = 0


@dataclass(frozen=True, slots=True)
class PetalStormConfig:
    duration_s: float = 2.2
    petals: int = 420  # the cost grows with every petal
    seed: int = 0


@dataclass(frozen=True, slots=True)
class PaperCranesConfig:
    duration_s: float = 2.4
    cranes: int = 45  # at most this many, so that each one reads as a bird
    seed: int = 0


@dataclass(frozen=True, slots=True)
class ShadowSinkConfig:
    duration_s: float = 2.2


@dataclass(frozen=True, slots=True)
class EchoConfig:
    copies: int = 5
    interval_s: float = 0.12  # time between copies
    opacity: float = 0.5  # of the newest copy; older ones fade to nothing


@dataclass(frozen=True, slots=True)
class Config:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    disintegrate: DisintegrateConfig = field(default_factory=DisintegrateConfig)
    glitch: GlitchConfig = field(default_factory=GlitchConfig)
    refraction: RefractionConfig = field(default_factory=RefractionConfig)
    pixel_dissolve: PixelDissolveConfig = field(default_factory=PixelDissolveConfig)
    ink_bleed: InkBleedConfig = field(default_factory=InkBleedConfig)
    lightning_strike: LightningStrikeConfig = field(default_factory=LightningStrikeConfig)
    afterimage_dash: AfterimageDashConfig = field(default_factory=AfterimageDashConfig)
    ninja_smoke: NinjaSmokeConfig = field(default_factory=NinjaSmokeConfig)
    power_up_aura: PowerUpAuraConfig = field(default_factory=PowerUpAuraConfig)
    manga_panel: MangaPanelConfig = field(default_factory=MangaPanelConfig)
    petal_storm: PetalStormConfig = field(default_factory=PetalStormConfig)
    paper_cranes: PaperCranesConfig = field(default_factory=PaperCranesConfig)
    shadow_sink: ShadowSinkConfig = field(default_factory=ShadowSinkConfig)
    echo: EchoConfig = field(default_factory=EchoConfig)
    vanish: str = "disintegrate"  # the vanish effect selected at start
