"""Thin pyvirtualcam wrapper targeting OBS Virtual Camera with graceful fallback."""

from __future__ import annotations

import cv2
import numpy as np
import pyvirtualcam


class VirtualCameraOutput:
    """Sends composited BGR frames to OBS Virtual Camera via `pyvirtualcam`."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        backend: str | None = "obs",
        device: str | None = None,
        enabled: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.backend = backend
        self.device = device
        self.enabled = enabled
        self._cam: pyvirtualcam.Camera | None = None
        self.active_device: str | None = None

    def open(self) -> bool:
        """Open the virtual camera if enabled. Returns True when streaming."""
        if not self.enabled:
            return False
        kwargs: dict[str, object] = {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "fmt": pyvirtualcam.PixelFormat.BGR,
        }
        if self.backend:
            kwargs["backend"] = self.backend
        if self.device:
            kwargs["device"] = self.device

        self._cam = pyvirtualcam.Camera(**kwargs)
        self.active_device = self._cam.device
        return True

    @property
    def is_open(self) -> bool:
        return self._cam is not None

    def send(self, frame_bgr: np.ndarray) -> None:
        """Send a BGR uint8 frame and pace to the virtual camera framerate."""
        if self._cam is None:
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        self._cam.send(np.ascontiguousarray(frame_bgr))
        self._cam.sleep_until_next_frame()

    def close(self) -> None:
        if self._cam is not None:
            self._cam.close()
            self._cam = None
            self.active_device = None

    def __enter__(self) -> VirtualCameraOutput:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
