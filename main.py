#!/usr/bin/env python3
"""Real-time hand-gesture VFX compositor outputting to OBS Virtual Camera.

Hotkeys (preview window):
  b  Capture clean empty background (used by the Itachi silhouette fade-out effect)
  r  Reset active VFX immediately back to normal webcam feed
  l  Toggle hand landmark overlay in preview window (never sent to virtual cam)
  q  Quit
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vfx.camera import WebcamCapture
from vfx.classifier import GestureClassifier
from vfx.config import (
    CAPTURE_BG_KEY,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_FPS,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_MODEL_ARTIFACT_PATH,
    HAND_LANDMARKER_PATH,
    QUIT_KEY,
    RESET_KEY,
    SELFIE_SEGMENTER_PATH,
    GojoEffectConfig,
    NeteroEffectConfig,
    StateMachineConfig,
    VisionConfig,
)
from vfx.effects import (
    BaseEffect,
    EffectContext,
    GojoDomainEffect,
    ItachiCrowFadeEffect,
    NarutoShadowCloneEffect,
    NeteroGuanyinEffect,
)
from vfx.hud import draw_runtime_hud
from vfx.landmarks import normalize_two_hand_landmarks
from vfx.state_machine import GestureStateMachine, StateSnapshot
from vfx.virtual_cam import VirtualCameraOutput
from vfx.vision import DetectedHand, HandLandmarkDetector, PersonSegmenter, draw_hand_landmarks


@dataclass
class FrameOutput:
    """Outputs produced by processing one video frame."""

    composited_bgr: np.ndarray
    hands: list[DetectedHand]
    predicted_label: str | None
    predicted_confidence: float
    snapshot: StateSnapshot


class GestureVFXPipeline:
    """Composable frame processor wiring MediaPipe Tasks, classifier, state machine, and VFX."""

    def __init__(
        self,
        hand_detector: HandLandmarkDetector,
        segmenter: PersonSegmenter,
        classifier: GestureClassifier,
        state_machine: GestureStateMachine | None = None,
        effects: dict[str, BaseEffect] | None = None,
        clean_background_bgr: np.ndarray | None = None,
    ) -> None:
        self.hand_detector = hand_detector
        self.segmenter = segmenter
        self.classifier = classifier
        self.state_machine = state_machine or GestureStateMachine(StateMachineConfig())
        self.effects: dict[str, BaseEffect] = effects or {
            "gojo": GojoDomainEffect(),
            "itachi": ItachiCrowFadeEffect(),
            "naruto": NarutoShadowCloneEffect(),
            "netero": NeteroGuanyinEffect(),
        }
        self.clean_background_bgr: np.ndarray | None = (
            clean_background_bgr.copy() if clean_background_bgr is not None else None
        )
        self._last_timestamp: float | None = None

    def set_clean_background(self, frame_bgr: np.ndarray) -> None:
        self.clean_background_bgr = frame_bgr.copy()

    def reset(self, timestamp: float | None = None) -> StateSnapshot:
        for effect in self.effects.values():
            effect.reset()
        return self.state_machine.reset(timestamp=timestamp)

    def process_frame(self, frame_bgr: np.ndarray, timestamp: float) -> FrameOutput:
        dt = 0.0 if self._last_timestamp is None else max(0.0, timestamp - self._last_timestamp)
        self._last_timestamp = timestamp

        hands = self.hand_detector.detect(frame_bgr, timestamp_seconds=timestamp)
        pair_features: np.ndarray | None = None
        if len(hands) >= 2:
            h, w = frame_bgr.shape[:2]
            top_two = sorted(hands, key=lambda hand: hand.score, reverse=True)[:2]
            pair_features = normalize_two_hand_landmarks(
                top_two[0].landmarks,
                top_two[1].landmarks,
                handedness_a=top_two[0].handedness,
                handedness_b=top_two[1].handedness,
                aspect_ratio=float(w) / float(max(h, 1)),
            )

        prediction = self.classifier.predict_frame(
            [hand.features for hand in hands],
            pair_features=pair_features,
            min_pair_confidence=self.state_machine.config.min_confidence,
        )
        pred_label = prediction.label if prediction is not None else None
        pred_conf = prediction.confidence if prediction is not None else 0.0

        snapshot = self.state_machine.update(pred_label, pred_conf, timestamp=timestamp)

        active_name = snapshot.active_effect
        if active_name is not None and active_name in self.effects:
            effect = self.effects[active_name]
            person_mask = self.segmenter.segment(frame_bgr, timestamp_seconds=timestamp)
            effect_started = snapshot.effect_started_at if snapshot.effect_started_at is not None else timestamp
            ctx = EffectContext(
                frame_bgr=frame_bgr,
                person_mask=person_mask,
                clean_background_bgr=self.clean_background_bgr,
                timestamp=timestamp,
                elapsed=max(0.0, timestamp - effect_started),
                dt=dt,
            )
            if snapshot.triggered_effect == active_name:
                if snapshot.effect_trigger_count > 1:
                    effect.on_retrigger(ctx)
                else:
                    effect.on_enter(ctx)
            composited = effect.render(ctx)
        else:
            composited = frame_bgr

        return FrameOutput(
            composited_bgr=composited,
            hands=hands,
            predicted_label=pred_label,
            predicted_confidence=pred_conf,
            snapshot=snapshot,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time hand-gesture VFX for OBS Virtual Camera.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_ARTIFACT_PATH,
        help="Trained gesture classifier joblib path.",
    )
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX, help="Webcam device index.")
    parser.add_argument("--width", type=int, default=DEFAULT_FRAME_WIDTH, help="Capture/output width.")
    parser.add_argument("--height", type=int, default=DEFAULT_FRAME_HEIGHT, help="Capture/output height.")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Target FPS.")
    parser.add_argument("--hold", type=float, default=0.4, help="Gesture hold debounce in seconds (default: 0.4).")
    parser.add_argument("--cooldown", type=float, default=1.0, help="Cooldown after effect trigger in seconds.")
    parser.add_argument("--min-confidence", type=float, default=0.78, help="Minimum gesture probability.")
    parser.add_argument(
        "--miss-grace",
        type=float,
        default=0.08,
        help="Grace window (s) so single dropped frames do not cancel a hold.",
    )
    parser.add_argument(
        "--neutral-resets",
        action="store_true",
        help="Allow holding 'neutral' for --hold seconds to reset the active effect.",
    )
    parser.add_argument("--hand-model", type=Path, default=HAND_LANDMARKER_PATH, help="HandLandmarker .task path.")
    parser.add_argument(
        "--segmenter-model",
        type=Path,
        default=SELFIE_SEGMENTER_PATH,
        help="ImageSegmenter .tflite path.",
    )
    parser.add_argument(
        "--background-image",
        type=Path,
        default=None,
        help="Optional pre-captured clean background image for the Itachi effect.",
    )
    parser.add_argument("--vcam-backend", type=str, default="obs", help="pyvirtualcam backend (default: obs).")
    parser.add_argument("--vcam-device", type=str, default=None, help="Optional explicit virtual camera device name.")
    parser.add_argument(
        "--no-virtualcam",
        action="store_true",
        help="Skip OBS Virtual Camera output (local preview only).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the OpenCV preview window (useful when running virtual cam only).",
    )
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal webcam mirroring.")
    parser.add_argument(
        "--no-canonicalize-handedness",
        action="store_true",
        help="Do not mirror Left-hand landmarks into the Right-hand frame.",
    )
    parser.add_argument(
        "--procedural-bg",
        action="store_true",
        help="Use procedural backup VFX backgrounds instead of assets/gojo_bg.jpg and assets/netero_bg.jpg.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of auto-downloading missing MediaPipe model files.",
    )
    return parser.parse_args()


def _load_background_image(path: Path | None, width: int, height: int) -> np.ndarray | None:
    if path is None:
        return None
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read background image: {path}")
    if img.shape[1] != width or img.shape[0] != height:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    return img


def main() -> int:
    args = parse_args()
    classifier = GestureClassifier.load(args.model)

    vision_cfg = VisionConfig(
        hand_model_path=args.hand_model,
        segmenter_model_path=args.segmenter_model,
        canonicalize_handedness=not args.no_canonicalize_handedness,
    )
    sm_cfg = StateMachineConfig(
        hold_seconds=args.hold,
        cooldown_seconds=args.cooldown,
        min_confidence=args.min_confidence,
        miss_grace_seconds=args.miss_grace,
        neutral_resets_effect=args.neutral_resets,
    )

    window_name = "Gesture VFX Preview"
    show_landmarks = True
    notice: str | None = None
    notice_until = 0.0
    vcam_status = "disabled"
    fps_ema = float(args.fps)
    last_frame_time = time.monotonic()

    def set_notice(text: str, duration: float = 2.0) -> None:
        nonlocal notice, notice_until
        notice = text
        notice_until = time.monotonic() + duration

    with (
        WebcamCapture(
            index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            mirror=not args.no_mirror,
        ) as cam,
        HandLandmarkDetector(vision_cfg, auto_download=not args.no_download) as hand_detector,
        PersonSegmenter(vision_cfg, auto_download=not args.no_download) as segmenter,
    ):
        clean_bg = _load_background_image(args.background_image, cam.width, cam.height)
        effects: dict[str, BaseEffect] = {
            "gojo": GojoDomainEffect(GojoEffectConfig(use_background_image=not args.procedural_bg)),
            "itachi": ItachiCrowFadeEffect(),
            "naruto": NarutoShadowCloneEffect(),
            "netero": NeteroGuanyinEffect(NeteroEffectConfig(use_background_image=not args.procedural_bg)),
        }
        pipeline = GestureVFXPipeline(
            hand_detector=hand_detector,
            segmenter=segmenter,
            classifier=classifier,
            state_machine=GestureStateMachine(sm_cfg),
            effects=effects,
            clean_background_bgr=clean_bg,
        )

        vcam = VirtualCameraOutput(
            width=cam.width,
            height=cam.height,
            fps=args.fps,
            backend=None if args.vcam_backend.lower() == "auto" else args.vcam_backend,
            device=args.vcam_device,
            enabled=not args.no_virtualcam,
        )
        if not args.no_virtualcam:
            try:
                if vcam.open():
                    vcam_status = f"streaming ({vcam.active_device})"
                    print(f"OBS Virtual Camera ready: {vcam.active_device} ({cam.width}x{cam.height} @ {args.fps} fps)")
            except Exception as exc:
                vcam_status = "unavailable (preview only)"
                print(
                    f"Warning: Could not open OBS Virtual Camera ({exc}).\n"
                    "Continuing in preview-only mode. Open OBS Studio and enable Virtual Camera "
                    "(or pass --no-virtualcam to suppress this warning)."
                )
        if clean_bg is None:
            print("Tip: Step out of frame and press 'b' to capture a clean background for the Itachi effect.")
        print("Hotkeys: b=capture clean bg, r=reset effect, l=toggle landmarks, q=quit")

        try:
            while True:
                frame = cam.read()
                if frame is None:
                    continue

                now = time.monotonic()
                dt = max(now - last_frame_time, 1e-4)
                last_frame_time = now
                fps_ema = 0.88 * fps_ema + 0.12 * (1.0 / dt)

                result = pipeline.process_frame(frame, timestamp=now)
                if result.snapshot.triggered_effect is not None:
                    trig = result.snapshot.triggered_effect
                    if trig == "naruto":
                        total_you = result.snapshot.effect_trigger_count + 1
                        set_notice(f"SHADOW CLONE JUTSU! (x{total_you})", 1.6)
                    elif trig == "netero":
                        set_notice("100-TYPE GUANYIN BODHISATTVA!", 1.8)
                    else:
                        set_notice(f"Triggered: {trig.upper()}", 1.5)

                # Send clean composited frame (no HUD or landmark overlay) to OBS Virtual Camera.
                vcam.send(result.composited_bgr)

                if not args.headless:
                    preview = result.composited_bgr.copy()
                    if show_landmarks and result.hands:
                        draw_hand_landmarks(preview, result.hands)
                    draw_runtime_hud(
                        preview,
                        snapshot=result.snapshot,
                        predicted_label=result.predicted_label,
                        predicted_conf=result.predicted_confidence,
                        has_clean_bg=pipeline.clean_background_bgr is not None,
                        vcam_status=vcam_status,
                        fps=fps_ema,
                        cooldown_seconds=sm_cfg.cooldown_seconds,
                        notice=notice if now < notice_until else None,
                    )
                    cv2.imshow(window_name, preview)

                    raw_key = cv2.waitKey(1) & 0xFF
                    if raw_key == 27:  # ESC
                        break
                    if raw_key != 255:
                        ch = chr(raw_key).lower()
                        if ch == QUIT_KEY:
                            break
                        if ch == CAPTURE_BG_KEY:
                            pipeline.set_clean_background(frame)
                            set_notice("Clean background captured!", 2.0)
                            print("Clean background captured.")
                        elif ch == RESET_KEY:
                            pipeline.reset(timestamp=now)
                            set_notice("Effect reset.", 1.5)
                            print("Effect reset.")
                        elif ch == "l":
                            show_landmarks = not show_landmarks
                            set_notice(f"Landmarks: {'ON' if show_landmarks else 'OFF'}", 1.2)
        except KeyboardInterrupt:
            pass
        finally:
            vcam.close()
            if not args.headless:
                cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
