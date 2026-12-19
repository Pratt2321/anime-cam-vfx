"""Unit tests for landmark normalization and CSV persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from vfx.config import NUM_FEATURES, NUM_HAND_LANDMARKS, NUM_PAIR_FEATURES
from vfx.landmarks import (
    CSV_COLUMNS,
    PAIR_CSV_COLUMNS,
    LandmarkRecord,
    PairLandmarkRecord,
    append_pair_records_to_csv,
    append_records_to_csv,
    clear_dataset_csv,
    count_labels_in_csv,
    load_dataset_csv,
    load_pair_dataset_csv,
    normalize_hand_landmarks,
    normalize_two_hand_landmarks,
)


@dataclass
class _LM:
    x: float
    y: float
    z: float


def _make_hand(offset=(0.2, 0.3, 0.0), scale=0.25, mirror_x=False) -> list[_LM]:
    rng = np.random.default_rng(123)
    base = rng.normal(0.0, 0.4, size=(NUM_HAND_LANDMARKS, 3))
    base[0] = 0.0
    if mirror_x:
        base[:, 0] = -base[:, 0]
    pts = base * scale + np.array(offset, dtype=np.float64)
    return [_LM(float(p[0]), float(p[1]), float(p[2])) for p in pts]


def test_translation_and_scale_invariance() -> None:
    a = normalize_hand_landmarks(_make_hand(offset=(0.1, 0.2, 0.0), scale=0.12), handedness="Right")
    b = normalize_hand_landmarks(_make_hand(offset=(0.75, 0.65, -0.3), scale=0.45), handedness="Right")

    assert a.shape == (NUM_FEATURES,)
    assert a.dtype == np.float32
    assert np.allclose(a[:3], 0.0)
    assert np.allclose(a, b, atol=1e-5)
    assert np.isclose(np.max(np.linalg.norm(a.reshape(NUM_HAND_LANDMARKS, 3), axis=1)), 1.0, atol=1e-5)


def test_handedness_canonicalization_matches_mirrored_hand() -> None:
    right = normalize_hand_landmarks(_make_hand(mirror_x=False), handedness="Right", canonicalize_handedness=True)
    left = normalize_hand_landmarks(_make_hand(mirror_x=True), handedness="Left", canonicalize_handedness=True)
    assert np.allclose(right, left, atol=1e-5)


def test_aspect_ratio_and_validation() -> None:
    hand = _make_hand()
    vec = normalize_hand_landmarks(hand, aspect_ratio=16.0 / 9.0)
    assert np.all(np.isfinite(vec))

    with pytest.raises(ValueError):
        normalize_hand_landmarks(hand[:10])
    with pytest.raises(ValueError):
        normalize_hand_landmarks(hand, aspect_ratio=0.0)


def test_csv_roundtrip_counts_and_clear(tmp_path: Path) -> None:
    csv_path = tmp_path / "gestures.csv"
    f1 = normalize_hand_landmarks(_make_hand(offset=(0.2, 0.2, 0.0)))
    f2 = normalize_hand_landmarks(_make_hand(offset=(0.4, 0.4, 0.0), mirror_x=True))

    written = append_records_to_csv(
        csv_path,
        [
            LandmarkRecord(label="gojo", timestamp=1.0, hand_index=0, handedness="Right", features=f1),
            LandmarkRecord(label="itachi", timestamp=2.0, hand_index=0, handedness="Left", features=f2),
            LandmarkRecord(label="gojo", timestamp=3.0, hand_index=0, handedness="Right", features=f1),
        ],
    )
    assert written == 3
    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert tuple(header) == CSV_COLUMNS
    assert count_labels_in_csv(csv_path) == {"gojo": 2, "itachi": 1}

    X, y = load_dataset_csv(csv_path)
    assert X.shape == (3, NUM_FEATURES)
    assert list(y) == ["gojo", "itachi", "gojo"]
    assert np.allclose(X[0], f1, atol=1e-5)

    clear_dataset_csv(csv_path)
    assert count_labels_in_csv(csv_path) == {}
    with pytest.raises(ValueError):
        load_dataset_csv(csv_path)


def test_two_hand_normalization_order_invariance_and_perp_score(tmp_path: Path) -> None:
    # Build two hands whose wrist -> middle_MCP axes are perpendicular (+ cross).
    def make_axis_hand(wrist, direction) -> list[_LM]:
        dx, dy = direction
        lms = []
        for i in range(NUM_HAND_LANDMARKS):
            t = 0.04 * (i % 5 + 1)
            lms.append(_LM(wrist[0] + dx * t, wrist[1] + dy * t, 0.0))
        lms[0] = _LM(wrist[0], wrist[1], 0.0)
        lms[9] = _LM(wrist[0] + dx * 0.12, wrist[1] + dy * 0.12, 0.0)
        lms[8] = _LM(wrist[0] + dx * 0.22, wrist[1] + dy * 0.22, 0.0)
        lms[12] = _LM(wrist[0] + dx * 0.24, wrist[1] + dy * 0.24, 0.0)
        return lms

    vertical_hand = make_axis_hand((0.48, 0.55), (0.0, -1.0))
    horizontal_hand = make_axis_hand((0.55, 0.45), (-1.0, 0.0))

    ab = normalize_two_hand_landmarks(vertical_hand, horizontal_hand, "Right", "Left")
    ba = normalize_two_hand_landmarks(horizontal_hand, vertical_hand, "Left", "Right")
    assert ab.shape == (NUM_PAIR_FEATURES,)
    assert np.allclose(ab, ba, atol=1e-5)
    # Last feature is 2D perpendicularity |sin(theta)|; axes are 90 degrees apart -> ~1.0.
    assert ab[-1] > 0.95

    pair_csv = tmp_path / "gestures_pair.csv"
    append_pair_records_to_csv(
        pair_csv,
        [PairLandmarkRecord(label="naruto", timestamp=1.0, handedness_pair="Right+Left", features=ab)],
    )
    assert tuple(pair_csv.read_text(encoding="utf-8").splitlines()[0].split(",")) == PAIR_CSV_COLUMNS
    X_pair, y_pair = load_pair_dataset_csv(pair_csv)
    assert X_pair.shape == (1, NUM_PAIR_FEATURES)
    assert list(y_pair) == ["naruto"]
