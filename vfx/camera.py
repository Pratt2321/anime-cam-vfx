"""Webcam capture helper with consistent mirroring and clear diagnostics."""

from __future__ import annotations

import cv2
import numpy as np


class WebcamCapture:
    """Thin context-managed wrapper around `cv2.VideoCapture`."""

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.index = int(index)
        self.requested_width = int(width)
        self.requested_height = int(height)
        self.requested_fps = int(fps)
        self.mirror = bool(mirror)
        self._cap: cv2.VideoCapture | None = None
        self.width: int = self.requested_width
        self.height: int = self.requested_height
        self.fps: float = float(self.requested_fps)

    def open(self) -> WebcamCapture:
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open webcam index {self.index}. "
                "Verify the camera is connected and grant Camera permission to your terminal/Python app "
                "in System Settings > Privacy & Security > Camera."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        cap.set(cv2.CAP_PROP_FPS, self.requested_fps)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.width = actual_w if actual_w > 0 else self.requested_width
        self.height = actual_h if actual_h > 0 else self.requested_height
        self.fps = actual_fps if actual_fps > 1.0 else float(self.requested_fps)
        self._cap = cap
        return self

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            raise RuntimeError("WebcamCapture is not open.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if self.mirror:
            frame = cv2.flip(frame, 1)
        self.height, self.width = frame.shape[:2]
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> WebcamCapture:
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
