"""Hand landmark normalization and CSV dataset utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from vfx.config import NUM_FEATURES, NUM_HAND_LANDMARKS, NUM_PAIR_FEATURES

CSV_META_COLUMNS: tuple[str, ...] = ("label", "timestamp", "hand_index", "handedness")
FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"lm_{idx:02d}_{axis}" for idx in range(NUM_HAND_LANDMARKS) for axis in ("x", "y", "z")
)
CSV_COLUMNS: tuple[str, ...] = CSV_META_COLUMNS + FEATURE_COLUMNS

PAIR_CSV_META_COLUMNS: tuple[str, ...] = ("label", "timestamp", "handedness_pair")
PAIR_GEOM_COLUMNS: tuple[str, ...] = (
    "geom_palm_dist",
    "geom_index_tip_dist",
    "geom_middle_tip_dist",
    "geom_perp_score",
)
PAIR_FEATURE_COLUMNS: tuple[str, ...] = (
    tuple(f"h0_{col}" for col in FEATURE_COLUMNS)
    + tuple(f"h1_{col}" for col in FEATURE_COLUMNS)
    + PAIR_GEOM_COLUMNS
)
PAIR_CSV_COLUMNS: tuple[str, ...] = PAIR_CSV_META_COLUMNS + PAIR_FEATURE_COLUMNS


@dataclass(frozen=True)
class LandmarkRecord:
    """A single normalized hand sample ready to write to CSV."""

    label: str
    timestamp: float
    hand_index: int
    handedness: str
    features: np.ndarray  # shape (63,), float32


@dataclass(frozen=True)
class PairLandmarkRecord:
    """A two-hand normalized sample (used for cross-hand signs like Naruto)."""

    label: str
    timestamp: float
    handedness_pair: str
    features: np.ndarray  # shape (130,), float32


def _landmarks_to_isotropic(landmarks: Sequence[object], aspect_ratio: float) -> np.ndarray:
    if len(landmarks) != NUM_HAND_LANDMARKS:
        raise ValueError(f"Expected {NUM_HAND_LANDMARKS} hand landmarks, got {len(landmarks)}")
    if aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")

    pts = np.empty((NUM_HAND_LANDMARKS, 3), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        if hasattr(lm, "x"):
            pts[i, 0] = float(lm.x)
            pts[i, 1] = float(lm.y)
            pts[i, 2] = float(lm.z)
        else:
            pts[i, 0] = float(lm[0])
            pts[i, 1] = float(lm[1])
            pts[i, 2] = float(lm[2])

    # x and z share image-width scale in MediaPipe.
    pts[:, 0] *= float(aspect_ratio)
    pts[:, 2] *= float(aspect_ratio)
    return pts


def normalize_hand_landmarks(
    landmarks: Sequence[object],
    handedness: str | None = None,
    aspect_ratio: float = 1.0,
    canonicalize_handedness: bool = True,
) -> np.ndarray:
    """Normalize 21 MediaPipe hand landmarks to a translation- and scale-invariant vector.

    Steps:
      1. Convert normalized image coordinates `(x, y, z)` to isotropic units using
         `aspect_ratio = frame_width / frame_height` (MediaPipe `z` shares the scale of `x`).
      2. Translate so the wrist (landmark 0) sits at `(0, 0, 0)`.
      3. Optionally mirror left-hand samples along `x` so left/right hands share one
         canonical coordinate frame.
      4. Divide by the maximum Euclidean distance from the wrist (clamped above epsilon)
         so coordinates fit inside the unit sphere.

    Returns:
      1D float32 array of length 63 (`21 * 3`).
    """
    pts = _landmarks_to_isotropic(landmarks, aspect_ratio=aspect_ratio)

    # Translation invariance relative to wrist (landmark 0).
    pts -= pts[0].copy()

    # Optional left->right canonicalization so a gesture learned on one hand generalizes.
    if canonicalize_handedness and handedness is not None:
        if handedness.strip().lower() == "left":
            pts[:, 0] = -pts[:, 0]

    # Scale invariance using the farthest landmark from the wrist.
    dists = np.linalg.norm(pts, axis=1)
    max_dist = float(np.max(dists))
    if max_dist > 1e-6:
        pts /= max_dist

    return pts.reshape(NUM_FEATURES).astype(np.float32, copy=False)


_PALM_INDICES = (0, 5, 9, 13, 17)


def normalize_two_hand_landmarks(
    landmarks_a: Sequence[object],
    landmarks_b: Sequence[object],
    handedness_a: str | None = None,
    handedness_b: str | None = None,
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Normalize a pair of hands into a 130-dim vector capturing relative overlap and cross angle.

    Hands are ordered deterministically by palm center `x` (with handedness tie-break)
    so MediaPipe detection ordering swaps do not affect classification.
    """
    pts_a = _landmarks_to_isotropic(landmarks_a, aspect_ratio=aspect_ratio)
    pts_b = _landmarks_to_isotropic(landmarks_b, aspect_ratio=aspect_ratio)

    palm_a = np.mean(pts_a[list(_PALM_INDICES)], axis=0)
    palm_b = np.mean(pts_b[list(_PALM_INDICES)], axis=0)

    key_a = (float(palm_a[0]), (handedness_a or "").lower(), float(palm_a[1]))
    key_b = (float(palm_b[0]), (handedness_b or "").lower(), float(palm_b[1]))
    if key_b < key_a:
        pts_a, pts_b = pts_b, pts_a
        palm_a, palm_b = palm_b, palm_a

    midpoint = 0.5 * (palm_a + palm_b)
    rel_a = pts_a - midpoint
    rel_b = pts_b - midpoint

    combined = np.concatenate([rel_a, rel_b], axis=0)
    max_dist = float(np.max(np.linalg.norm(combined, axis=1)))
    if max_dist > 1e-6:
        rel_a /= max_dist
        rel_b /= max_dist

    norm_palm_a = np.mean(rel_a[list(_PALM_INDICES)], axis=0)
    norm_palm_b = np.mean(rel_b[list(_PALM_INDICES)], axis=0)
    palm_dist = float(np.linalg.norm(norm_palm_a - norm_palm_b))
    index_tip_dist = float(np.linalg.norm(rel_a[8] - rel_b[8]))
    middle_tip_dist = float(np.linalg.norm(rel_a[12] - rel_b[12]))

    # 2D perpendicularity between each hand's wrist -> middle-MCP axis (1.0 when crossed at 90 deg).
    dir_a = rel_a[9, :2] - rel_a[0, :2]
    dir_b = rel_b[9, :2] - rel_b[0, :2]
    len_a = float(np.linalg.norm(dir_a))
    len_b = float(np.linalg.norm(dir_b))
    if len_a > 1e-6 and len_b > 1e-6:
        cos_theta = float(np.clip(np.dot(dir_a, dir_b) / (len_a * len_b), -1.0, 1.0))
        perp_score = float(np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)))
    else:
        perp_score = 0.0

    geom = np.array([palm_dist, index_tip_dist, middle_tip_dist, perp_score], dtype=np.float32)
    vec = np.concatenate([rel_a.reshape(NUM_FEATURES), rel_b.reshape(NUM_FEATURES), geom], axis=0)
    return vec.astype(np.float32, copy=False)


def append_records_to_csv(csv_path: Path, records: Iterable[LandmarkRecord]) -> int:
    """Append normalized landmark records to CSV, writing the header if needed."""
    records_list = list(records)
    if not records_list:
        return 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(CSV_COLUMNS)
        for rec in records_list:
            if rec.features.shape != (NUM_FEATURES,):
                raise ValueError(f"Expected feature vector shape ({NUM_FEATURES},), got {rec.features.shape}")
            writer.writerow(
                [
                    rec.label,
                    f"{rec.timestamp:.6f}",
                    rec.hand_index,
                    rec.handedness,
                    *(f"{float(v):.6f}" for v in rec.features),
                ]
            )
    return len(records_list)


def clear_dataset_csv(csv_path: Path, columns: tuple[str, ...] = CSV_COLUMNS) -> None:
    """Reset a dataset CSV by rewriting only the header row."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)


def append_pair_records_to_csv(csv_path: Path, records: Iterable[PairLandmarkRecord]) -> int:
    """Append two-hand normalized landmark records to CSV, writing the header if needed."""
    records_list = list(records)
    if not records_list:
        return 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(PAIR_CSV_COLUMNS)
        for rec in records_list:
            if rec.features.shape != (NUM_PAIR_FEATURES,):
                raise ValueError(
                    f"Expected pair feature vector shape ({NUM_PAIR_FEATURES},), got {rec.features.shape}"
                )
            writer.writerow(
                [
                    rec.label,
                    f"{rec.timestamp:.6f}",
                    rec.handedness_pair,
                    *(f"{float(v):.6f}" for v in rec.features),
                ]
            )
    return len(records_list)


def load_pair_dataset_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load `(X_pair, y_pair)` arrays from the two-hand CSV dataset."""
    return _load_feature_csv(csv_path, PAIR_FEATURE_COLUMNS)


def count_labels_in_csv(csv_path: Path) -> dict[str, int]:
    """Return per-label sample counts for an existing CSV dataset."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return {}
    counts: dict[str, int] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "label" not in reader.fieldnames:
            return {}
        for row in reader:
            label = (row.get("label") or "").strip()
            if label:
                counts[label] = counts.get(label, 0) + 1
    return counts


def _load_feature_csv(csv_path: Path, feature_columns: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    features: list[list[float]] = []
    labels: list[str] = []

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Dataset CSV is empty: {csv_path}")
        missing = [col for col in ("label", *feature_columns) if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Dataset CSV is missing required columns: {missing[:5]}")

        for line_no, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip()
            if not label:
                continue
            try:
                vec = [float(row[col]) for col in feature_columns]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric feature at CSV line {line_no}") from exc
            if not np.all(np.isfinite(vec)):
                continue
            features.append(vec)
            labels.append(label)

    if not features:
        raise ValueError(f"Dataset CSV contains no valid samples: {csv_path}")

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=object)
    return X, y


def load_dataset_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load `(X, y)` arrays from a landmark CSV produced by `collect_gestures.py`."""
    return _load_feature_csv(csv_path, FEATURE_COLUMNS)
