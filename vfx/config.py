"""Central configuration, constants, and paths for the gesture VFX pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

GOJO_BG_IMAGE_PATH: Path = ASSETS_DIR / "gojo_bg.jpg"
NETERO_BG_IMAGE_PATH: Path = ASSETS_DIR / "netero_bg.jpg"

DEFAULT_DATASET_PATH: Path = DATA_DIR / "gestures.csv"
DEFAULT_PAIR_DATASET_PATH: Path = DATA_DIR / "gestures_pair.csv"
DEFAULT_MODEL_ARTIFACT_PATH: Path = ARTIFACTS_DIR / "gesture_classifier.joblib"

HAND_LANDMARKER_PATH: Path = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

SELFIE_SEGMENTER_PATH: Path = MODELS_DIR / "selfie_segmenter_landscape.tflite"
SELFIE_SEGMENTER_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter_landscape/float16/latest/"
    "selfie_segmenter_landscape.tflite"
)

# Gesture class labels and collection hotkeys.
EFFECT_LABELS: tuple[str, ...] = ("gojo", "itachi", "naruto", "netero")
STACKABLE_EFFECT_LABELS: tuple[str, ...] = ("naruto",)
PAIR_ONLY_LABELS: tuple[str, ...] = ("naruto", "netero")
NEUTRAL_LABEL: str = "neutral"
GESTURE_LABELS: tuple[str, ...] = ("gojo", "itachi", "naruto", "netero", "neutral")

COLLECT_KEY_TO_LABEL: dict[str, str] = {
    "g": "gojo",
    "i": "itachi",
    "n": "neutral",
    "s": "naruto",  # shadow clone cross-hand seal (2 hands)
    "t": "netero",  # 100-type Guanyin Bodhisattva heart seal (2 hands)
}

RESET_KEY: str = "r"
CAPTURE_BG_KEY: str = "b"
QUIT_KEY: str = "q"

# Camera & virtual cam defaults.
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_FRAME_WIDTH: int = 1280
DEFAULT_FRAME_HEIGHT: int = 720
DEFAULT_FPS: int = 30

# Hand landmark layout (MediaPipe Hands: 21 3D points).
NUM_HAND_LANDMARKS: int = 21
LANDMARK_DIMS: int = 3
NUM_FEATURES: int = NUM_HAND_LANDMARKS * LANDMARK_DIMS
NUM_PAIR_GEOMETRY_FEATURES: int = 4
NUM_PAIR_FEATURES: int = NUM_FEATURES * 2 + NUM_PAIR_GEOMETRY_FEATURES


@dataclass(frozen=True)
class StateMachineConfig:
    """Timing and confidence thresholds for the gesture trigger state machine."""

    hold_seconds: float = 0.4
    cooldown_seconds: float = 1.0
    min_confidence: float = 0.78
    miss_grace_seconds: float = 0.08
    neutral_resets_effect: bool = False


@dataclass(frozen=True)
class VisionConfig:
    """Thresholds and model paths for MediaPipe Tasks vision detectors."""

    hand_model_path: Path = HAND_LANDMARKER_PATH
    segmenter_model_path: Path = SELFIE_SEGMENTER_PATH
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    canonicalize_handedness: bool = True


@dataclass(frozen=True)
class GojoEffectConfig:
    """Visual parameters for the Gojo domain-expansion effect."""

    expand_duration_seconds: float = 0.55
    mask_feather_px: int = 15
    mask_ema_alpha: float = 0.55
    render_scale: float = 0.5  # Render swirling field at half-res for high FPS.
    swirl_speed: float = 1.15
    rim_glow_strength: float = 0.72
    star_count: int = 160
    background_image_path: Path | None = GOJO_BG_IMAGE_PATH
    use_background_image: bool = True


@dataclass(frozen=True)
class ItachiEffectConfig:
    """Visual parameters for the Itachi silhouette fade-out and crow particles."""

    fade_duration_seconds: float = 0.75
    crow_burst_count: int = 44
    secondary_burst_count: int = 22
    secondary_burst_delay: float = 0.28
    ambient_crow_interval: float = 0.65
    max_crows: int = 90
    mask_feather_px: int = 11
    mask_ema_alpha: float = 0.6
    bg_blend_strength: float = 1.0


@dataclass(frozen=True)
class NarutoEffectConfig:
    """Visual parameters for the stackable Naruto Shadow Clone effect."""

    max_clones: int = 6
    smoke_duration_seconds: float = 0.68
    smoke_puff_count: int = 24
    pop_in_delay_seconds: float = 0.08
    pop_in_duration_seconds: float = 0.24
    mask_feather_px: int = 13
    mask_ema_alpha: float = 0.6
    max_history_frames: int = 20


@dataclass(frozen=True)
class NeteroEffectConfig:
    """Visual parameters for Netero's 100-Type Guanyin Bodhisattva effect."""

    rise_duration_seconds: float = 0.70
    mask_feather_px: int = 15
    mask_ema_alpha: float = 0.55
    rim_glow_strength: float = 0.80
    arm_pairs: int = 9
    mote_count: int = 65
    show_heart_aura: bool = True
    background_image_path: Path | None = NETERO_BG_IMAGE_PATH
    use_background_image: bool = True


