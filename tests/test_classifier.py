"""Tests for classifier training, persistence, and multi-hand selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from train import train_and_save
from vfx.classifier import GestureClassifier
from vfx.config import NUM_FEATURES, NUM_PAIR_FEATURES
from vfx.landmarks import (
    LandmarkRecord,
    PairLandmarkRecord,
    append_pair_records_to_csv,
    append_records_to_csv,
)


def _synthetic_dataset(csv_path: Path, samples_per_class: int = 25) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    centers = {
        "gojo": rng.normal(0.0, 0.5, size=(NUM_FEATURES,)).astype(np.float32),
        "itachi": rng.normal(0.0, 0.5, size=(NUM_FEATURES,)).astype(np.float32) + 1.2,
        "neutral": rng.normal(0.0, 0.5, size=(NUM_FEATURES,)).astype(np.float32) - 1.2,
    }
    records: list[LandmarkRecord] = []
    for label, center in centers.items():
        for i in range(samples_per_class):
            feat = center + rng.normal(0.0, 0.08, size=(NUM_FEATURES,)).astype(np.float32)
            records.append(
                LandmarkRecord(
                    label=label,
                    timestamp=float(i),
                    hand_index=0,
                    handedness="Right",
                    features=feat,
                )
            )
    append_records_to_csv(csv_path, records)
    return centers


@pytest.mark.parametrize("model_type", ["svm", "logreg", "mlp"])
def test_train_save_load_and_predict(tmp_path: Path, model_type: str) -> None:
    csv_path = tmp_path / "gestures.csv"
    out_path = tmp_path / f"clf_{model_type}.joblib"
    centers = _synthetic_dataset(csv_path, samples_per_class=24)

    metrics = train_and_save(csv_path, out_path, model_type=model_type, cv_folds=4, random_state=42)
    assert out_path.is_file()
    assert metrics["cv_accuracy"] == pytest.approx(1.0)

    clf = GestureClassifier.load(out_path)
    for label, center in centers.items():
        pred = clf.predict(center)
        assert pred.label == label
        assert pred.confidence > 0.7

    # When both hands are visible, prefer non-neutral gesture over neutral.
    best = clf.predict_best_hand([centers["neutral"], centers["gojo"]])
    assert best is not None
    assert best.label == "gojo"
    assert clf.predict_best_hand([]) is None


def test_train_bundle_includes_two_hand_naruto_pair_classifier(tmp_path: Path) -> None:
    csv_path = tmp_path / "gestures.csv"
    pair_csv = tmp_path / "gestures_pair.csv"
    out_path = tmp_path / "bundle.joblib"
    centers = _synthetic_dataset(csv_path, samples_per_class=18)

    rng = np.random.default_rng(19)
    naruto_center = rng.normal(0.0, 0.4, size=(NUM_PAIR_FEATURES,)).astype(np.float32) + 1.5
    neutral_pair_center = rng.normal(0.0, 0.4, size=(NUM_PAIR_FEATURES,)).astype(np.float32) - 1.5
    pair_records: list[PairLandmarkRecord] = []
    for label, center in (("naruto", naruto_center), ("neutral", neutral_pair_center)):
        for i in range(18):
            feat = center + rng.normal(0.0, 0.08, size=(NUM_PAIR_FEATURES,)).astype(np.float32)
            pair_records.append(
                PairLandmarkRecord(label=label, timestamp=float(i), handedness_pair="Right+Left", features=feat)
            )
    append_pair_records_to_csv(pair_csv, pair_records)

    metrics = train_and_save(
        csv_path,
        out_path,
        model_type="svm",
        cv_folds=3,
        pair_data_path=pair_csv,
    )
    assert "pair_metrics" in metrics

    clf = GestureClassifier.load(out_path)
    assert clf.has_pair_model is True

    # Two-hand Naruto prediction takes precedence over single-hand neutral fallback.
    hit = clf.predict_frame([centers["neutral"], centers["neutral"]], pair_features=naruto_center)
    assert hit is not None
    assert hit.label == "naruto"

    # When two hands are neutral, fall back to single-hand classifier (so gojo still works!).
    fallback = clf.predict_frame([centers["gojo"], centers["neutral"]], pair_features=neutral_pair_center)
    assert fallback is not None
    assert fallback.label == "gojo"


def test_ood_gate_rejects_far_unseen_hand_as_neutral(tmp_path: Path) -> None:
    csv_path = tmp_path / "gestures.csv"
    out_path = tmp_path / "bundle.joblib"
    centers = _synthetic_dataset(csv_path, samples_per_class=30)

    train_and_save(csv_path, out_path, model_type="svm", cv_folds=3)
    clf = GestureClassifier.load(out_path)
    assert "gojo" in clf.ood_prototypes

    # Valid gojo sample passes.
    valid = clf.predict(centers["gojo"])
    assert valid.label == "gojo"

    # Wild unseen pose far outside the recorded cluster is rejected as neutral.
    unseen = centers["gojo"] + 6.0
    rejected = clf.predict(unseen)
    assert rejected.label == "neutral"
