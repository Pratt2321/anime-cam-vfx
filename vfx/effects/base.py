"""Shared interfaces and mask-processing helpers for VFX compositors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def load_cover_background(path: Path | None, width: int, height: int) -> np.ndarray | None:
    """Load an image and cover-fit crop/resize it to `(width, height)` without stretching."""
    if path is None or not Path(path).is_file():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    ih, iw = img.shape[:2]
    if iw == 0 or ih == 0:
        return None
    scale = max(float(width) / float(iw), float(height) / float(ih))
    nw = max(width, int(round(iw * scale)))
    nh = max(height, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    return resized[y0 : y0 + height, x0 : x0 + width].copy()


@dataclass(frozen=True)
class EffectContext:
    """Per-frame inputs supplied to active VFX renderers."""

    frame_bgr: np.ndarray
    person_mask: np.ndarray  # float32 (H, W) in [0, 1]
    clean_background_bgr: np.ndarray | None
    timestamp: float
    elapsed: float
    dt: float


class MaskSmoother:
    """Temporal EMA smoother + edge featherer for soft person alpha masks."""

    def __init__(self, ema_alpha: float = 0.55, feather_px: int = 13) -> None:
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.feather_px = int(max(1, feather_px))
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def process(self, raw_mask: np.ndarray) -> np.ndarray:
        """Apply soft thresholding, feathering, and EMA smoothing to a `[0, 1]` mask."""
        mask = np.clip(raw_mask.astype(np.float32, copy=False), 0.0, 1.0)
        # Mild contrast S-curve removes faint background haze while preserving hair edges.
        mask = np.clip((mask - 0.18) / 0.64, 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)

        ksize = self.feather_px if self.feather_px % 2 == 1 else self.feather_px + 1
        if ksize >= 3:
            mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)

        if self._prev is None or self._prev.shape != mask.shape:
            self._prev = mask.copy()
        else:
            cv2.accumulateWeighted(mask, self._prev, self.ema_alpha)
        return np.clip(self._prev, 0.0, 1.0)


class BaseEffect(ABC):
    """Abstract base class for stateful real-time VFX effects."""

    name: str

    @abstractmethod
    def on_enter(self, ctx: EffectContext) -> None:
        """Called once whenever the state machine activates this effect."""

    def on_retrigger(self, ctx: EffectContext) -> None:
        """Called when a stackable effect is triggered again while already active."""
        self.on_enter(ctx)

    @abstractmethod
    def render(self, ctx: EffectContext) -> np.ndarray:
        """Return a composited uint8 BGR frame matching `ctx.frame_bgr.shape`."""

    def reset(self) -> None:
        """Clear any transient animation or particle state."""
