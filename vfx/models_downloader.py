"""Idempotent downloader for official MediaPipe Tasks model bundles."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from vfx.config import (
    HAND_LANDMARKER_PATH,
    HAND_LANDMARKER_URL,
    SELFIE_SEGMENTER_PATH,
    SELFIE_SEGMENTER_URL,
)


def _download_file(url: str, destination: Path, timeout_seconds: int = 60) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "teamseffects/0.1"})
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        if tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty model file from {url}")
        tmp_path.replace(destination)
        return destination
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def ensure_hand_landmarker_model(path: Path = HAND_LANDMARKER_PATH, force: bool = False) -> Path:
    """Ensure the MediaPipe HandLandmarker .task file is present locally."""
    if not force and path.is_file() and path.stat().st_size > 0:
        return path
    print(f"Downloading HandLandmarker model to {path} ...")
    return _download_file(HAND_LANDMARKER_URL, path)


def ensure_segmenter_model(path: Path = SELFIE_SEGMENTER_PATH, force: bool = False) -> Path:
    """Ensure the MediaPipe ImageSegmenter .tflite file is present locally."""
    if not force and path.is_file() and path.stat().st_size > 0:
        return path
    print(f"Downloading ImageSegmenter model to {path} ...")
    return _download_file(SELFIE_SEGMENTER_URL, path)


def ensure_all_models(
    hand_model_path: Path = HAND_LANDMARKER_PATH,
    segmenter_model_path: Path = SELFIE_SEGMENTER_PATH,
    force: bool = False,
) -> tuple[Path, Path]:
    """Ensure both required MediaPipe Tasks models exist locally."""
    return (
        ensure_hand_landmarker_model(hand_model_path, force=force),
        ensure_segmenter_model(segmenter_model_path, force=force),
    )
