"""MediaPipe Tasks wrappers for HandLandmarker and ImageSegmenter."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from vfx.config import VisionConfig
from vfx.landmarks import normalize_hand_landmarks
from vfx.models_downloader import ensure_hand_landmarker_model, ensure_segmenter_model


class MonotonicTimestampMs:
    """Produces strictly increasing millisecond timestamps required by MediaPipe VIDEO mode."""

    def __init__(self) -> None:
        self._last_ms: int = -1

    def next(self, time_seconds: float | None = None) -> int:
        raw_ms = int((time.monotonic() if time_seconds is None else time_seconds) * 1000.0)
        if raw_ms <= self._last_ms:
            raw_ms = self._last_ms + 1
        self._last_ms = raw_ms
        return raw_ms


@dataclass(frozen=True)
class DetectedHand:
    """Detected hand landmarks plus normalized classification feature vector."""

    hand_index: int
    handedness: str
    score: float
    landmarks: Sequence[object]
    features: np.ndarray  # shape (63,), float32


class HandLandmarkDetector:
    """Stateful VIDEO-mode wrapper around MediaPipe Tasks `HandLandmarker`."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        auto_download: bool = True,
    ) -> None:
        self.config = config or VisionConfig()
        model_path = Path(self.config.hand_model_path)
        if auto_download:
            model_path = ensure_hand_landmarker_model(model_path)
        elif not model_path.is_file():
            raise FileNotFoundError(f"HandLandmarker model not found: {model_path}")

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.config.num_hands,
            min_hand_detection_confidence=self.config.min_hand_detection_confidence,
            min_hand_presence_confidence=self.config.min_hand_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._clock = MonotonicTimestampMs()

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_seconds: float | None = None,
    ) -> list[DetectedHand]:
        """Run HandLandmarker on a BGR frame and return normalized hands."""
        height, width = frame_bgr.shape[:2]
        aspect_ratio = float(width) / float(max(height, 1))
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = self._clock.next(timestamp_seconds)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        hands: list[DetectedHand] = []
        if not result.hand_landmarks:
            return hands

        for idx, landmarks in enumerate(result.hand_landmarks):
            handedness_label = "Unknown"
            score = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                category = result.handedness[idx][0]
                handedness_label = category.category_name or category.display_name or "Unknown"
                score = float(category.score)

            features = normalize_hand_landmarks(
                landmarks,
                handedness=handedness_label,
                aspect_ratio=aspect_ratio,
                canonicalize_handedness=self.config.canonicalize_handedness,
            )
            hands.append(
                DetectedHand(
                    hand_index=idx,
                    handedness=handedness_label,
                    score=score,
                    landmarks=landmarks,
                    features=features,
                )
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> HandLandmarkDetector:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class PersonSegmenter:
    """Stateful VIDEO-mode wrapper around MediaPipe Tasks `ImageSegmenter`."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        auto_download: bool = True,
    ) -> None:
        self.config = config or VisionConfig()
        model_path = Path(self.config.segmenter_model_path)
        if auto_download:
            model_path = ensure_segmenter_model(model_path)
        elif not model_path.is_file():
            raise FileNotFoundError(f"ImageSegmenter model not found: {model_path}")

        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._clock = MonotonicTimestampMs()

    def segment(
        self,
        frame_bgr: np.ndarray,
        timestamp_seconds: float | None = None,
    ) -> np.ndarray:
        """Return a float32 foreground person probability mask of shape `(H, W)` in `[0, 1]`."""
        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = self._clock.next(timestamp_seconds)
        result = self._segmenter.segment_for_video(mp_image, ts_ms)

        if not result.confidence_masks:
            return np.zeros((height, width), dtype=np.float32)

        # For selfie_segmenter_landscape.tflite, confidence_masks[0] is person probability.
        raw_mask = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32, copy=True)
        if raw_mask.shape != (height, width):
            raw_mask = cv2.resize(raw_mask, (width, height), interpolation=cv2.INTER_LINEAR)
        return np.clip(raw_mask, 0.0, 1.0)

    def close(self) -> None:
        self._segmenter.close()

    def __enter__(self) -> PersonSegmenter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


_HAND_CONNECTIONS = tuple(
    (int(conn.start), int(conn.end))
    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
)


def draw_hand_landmarks(
    frame_bgr: np.ndarray,
    hands: Sequence[DetectedHand],
    highlight_color: tuple[int, int, int] = (255, 220, 80),
) -> np.ndarray:
    """Draw detected hand skeletons and landmarks onto a copy or in-place BGR frame."""
    height, width = frame_bgr.shape[:2]
    for hand in hands:
        points: list[tuple[int, int]] = []
        for lm in hand.landmarks:
            px = int(np.clip(round(float(lm.x) * width), 0, width - 1))
            py = int(np.clip(round(float(lm.y) * height), 0, height - 1))
            points.append((px, py))

        for start_idx, end_idx in _HAND_CONNECTIONS:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(frame_bgr, points[start_idx], points[end_idx], highlight_color, 2, cv2.LINE_AA)

        for idx, pt in enumerate(points):
            color = (60, 255, 180) if idx in (4, 8, 12, 16, 20) else (245, 245, 245)
            radius = 5 if idx in (0, 4, 8, 12, 16, 20) else 3
            cv2.circle(frame_bgr, pt, radius, color, -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, pt, radius, (20, 20, 20), 1, cv2.LINE_AA)

        if points:
            wrist_x, wrist_y = points[0]
            cv2.putText(
                frame_bgr,
                f"{hand.handedness} ({hand.score:.2f})",
                (max(8, wrist_x - 36), max(22, wrist_y + 26)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_bgr,
                f"{hand.handedness} ({hand.score:.2f})",
                (max(8, wrist_x - 36), max(22, wrist_y + 26)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                highlight_color,
                1,
                cv2.LINE_AA,
            )
    return frame_bgr
