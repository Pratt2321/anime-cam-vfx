"""Lightweight scikit-learn gesture classifier pipeline and serialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from vfx.config import NUM_FEATURES, NUM_PAIR_FEATURES, PAIR_ONLY_LABELS


@dataclass(frozen=True)
class PredictionResult:
    """Single-frame gesture classification output."""

    label: str
    confidence: float
    probabilities: dict[str, float]


def build_classifier_pipeline(
    model_type: str = "svm",
    random_state: int = 42,
    calibration_cv: int = 3,
    calibrate: bool = True,
) -> Pipeline:
    """Construct a lightweight scikit-learn Pipeline for 63-dim normalized landmarks."""
    normalized = model_type.strip().lower()
    if normalized == "svm":
        base_svc = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            random_state=random_state,
        )
        estimator: Any = (
            CalibratedClassifierCV(
                base_svc,
                cv=max(2, int(calibration_cv)),
                ensemble=False,
            )
            if calibrate
            else base_svc
        )
    elif normalized == "logreg":
        estimator = LogisticRegression(
            alpha=0.25,
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    elif normalized == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            max_iter=600,
            early_stopping=False,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Choose from: svm, logreg, mlp.")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def trim_class_outliers(
    X: np.ndarray,
    y: np.ndarray,
    neutral_label: str = "neutral",
    min_class_samples: int = 30,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Drop extreme transition outliers from effect classes (never trims `neutral`)."""
    keep_mask = np.ones(len(y), dtype=bool)
    dropped: dict[str, int] = {}
    y_str = np.asarray([str(lbl) for lbl in y], dtype=object)

    for cls in sorted(set(y_str)):
        if cls == neutral_label:
            continue
        idxs = np.where(y_str == cls)[0]
        if len(idxs) < min_class_samples:
            continue
        sub = X[idxs]
        med = np.median(sub, axis=0)
        dists = np.linalg.norm(sub - med, axis=1)
        p50 = float(np.median(dists))
        p90 = float(np.percentile(dists, 90))
        cutoff = max(p90 * 1.4, p50 * 2.5, 1e-4)
        bad = idxs[dists > cutoff]
        if len(bad) > 0:
            keep_mask[bad] = False
            dropped[cls] = int(len(bad))

    return X[keep_mask], y_str[keep_mask], dropped


def compute_ood_prototypes(
    X: np.ndarray,
    y: np.ndarray,
    neutral_label: str = "neutral",
    radius_multiplier: float = 1.35,
    min_class_samples: int = 20,
) -> dict[str, dict[str, Any]]:
    """Compute robust per-class median prototypes and rejection radii for effect classes.

    At inference time, predictions that fall farther than `radius` from their
    predicted class prototype are rejected as `neutral` (prevents unseen random
    hand poses from firing effects with inflated classifier probabilities).
    """
    prototypes: dict[str, dict[str, Any]] = {}
    y_str = np.asarray([str(lbl) for lbl in y], dtype=object)

    for cls in sorted(set(y_str)):
        if cls == neutral_label:
            continue
        sub = X[y_str == cls]
        if len(sub) < min_class_samples:
            continue
        med = np.median(sub, axis=0).astype(np.float32)
        dists = np.linalg.norm(sub - med, axis=1)
        p95 = float(np.percentile(dists, 95))
        radius = float(max(p95 * radius_multiplier, 1e-3))
        prototypes[cls] = {
            "median": med,
            "radius": radius,
        }
    return prototypes


def save_classifier_bundle(
    path: Path,
    pipeline: Pipeline,
    classes: Sequence[str],
    model_type: str,
    metadata: dict[str, Any] | None = None,
    pair_pipeline: Pipeline | None = None,
    pair_classes: Sequence[str] | None = None,
    ood_prototypes: dict[str, dict[str, Any]] | None = None,
    pair_ood_prototypes: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Serialize the fitted single-hand (and optional two-hand pair) pipelines via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "pipeline": pipeline,
        "classes": [str(c) for c in classes],
        "model_type": model_type,
        "num_features": NUM_FEATURES,
        "metadata": dict(metadata or {}),
        "ood_prototypes": dict(ood_prototypes or {}),
    }
    if pair_pipeline is not None and pair_classes is not None:
        bundle["pair_pipeline"] = pair_pipeline
        bundle["pair_classes"] = [str(c) for c in pair_classes]
        bundle["num_pair_features"] = NUM_PAIR_FEATURES
        bundle["pair_ood_prototypes"] = dict(pair_ood_prototypes or {})
    joblib.dump(bundle, path, compress=3)
    return path


def _predict_with_pipeline(
    pipeline: Pipeline,
    fallback_classes: Sequence[str],
    features: np.ndarray,
    expected_dim: int,
) -> PredictionResult:
    vec = np.asarray(features, dtype=np.float32).reshape(1, -1)
    if vec.shape[1] != expected_dim:
        raise ValueError(f"Expected {expected_dim} features, got {vec.shape[1]}")

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(vec)[0]
        pipeline_classes = [str(c) for c in pipeline.classes_]
    else:
        pred = str(pipeline.predict(vec)[0])
        pipeline_classes = [str(c) for c in fallback_classes]
        probs = np.array([1.0 if c == pred else 0.0 for c in pipeline_classes], dtype=np.float64)

    prob_map = {cls_name: float(p) for cls_name, p in zip(pipeline_classes, probs)}
    best_idx = int(np.argmax(probs))
    return PredictionResult(
        label=pipeline_classes[best_idx],
        confidence=float(probs[best_idx]),
        probabilities=prob_map,
    )


class GestureClassifier:
    """Loaded gesture classifier supporting single-hand and optional two-hand pair models."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.pipeline: Pipeline = bundle["pipeline"]
        self.classes: list[str] = [str(c) for c in bundle["classes"]]
        self.model_type: str = str(bundle.get("model_type", "unknown"))
        self.num_features: int = int(bundle.get("num_features", NUM_FEATURES))
        self.metadata: dict[str, Any] = dict(bundle.get("metadata", {}))

        self.pair_pipeline: Pipeline | None = bundle.get("pair_pipeline")
        self.pair_classes: list[str] = [str(c) for c in bundle.get("pair_classes", ())]
        self.num_pair_features: int = int(bundle.get("num_pair_features", NUM_PAIR_FEATURES))
        self.ood_prototypes: dict[str, dict[str, Any]] = dict(bundle.get("ood_prototypes", {}))
        self.pair_ood_prototypes: dict[str, dict[str, Any]] = dict(bundle.get("pair_ood_prototypes", {}))

    @staticmethod
    def _apply_ood_gate(
        pred: PredictionResult,
        features: np.ndarray,
        prototypes: dict[str, dict[str, Any]],
        neutral_label: str = "neutral",
    ) -> PredictionResult:
        if pred.label == neutral_label or pred.label not in prototypes:
            return pred
        proto = prototypes[pred.label]
        med = np.asarray(proto["median"], dtype=np.float32)
        radius = float(proto["radius"])
        vec = np.asarray(features, dtype=np.float32).reshape(-1)
        dist = float(np.linalg.norm(vec - med))
        if dist > radius:
            # Far outside the recorded gesture cluster: reject cleanly as neutral.
            return PredictionResult(
                label=neutral_label,
                confidence=1.0,
                probabilities=pred.probabilities,
            )
        return pred

    @property
    def has_pair_model(self) -> bool:
        return self.pair_pipeline is not None and len(self.pair_classes) >= 2

    @classmethod
    def load(cls, path: Path) -> GestureClassifier:
        if not path.is_file():
            raise FileNotFoundError(
                f"Trained classifier not found at {path}. "
                "Record samples with collect_gestures.py and run train.py first."
            )
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "pipeline" not in bundle or "classes" not in bundle:
            raise ValueError(f"Invalid classifier artifact format: {path}")
        return cls(bundle)

    def predict(self, features: np.ndarray, apply_ood: bool = True, neutral_label: str = "neutral") -> PredictionResult:
        """Classify a single 63-dim normalized hand feature vector."""
        pred = _predict_with_pipeline(self.pipeline, self.classes, features, self.num_features)
        if apply_ood:
            pred = self._apply_ood_gate(pred, features, self.ood_prototypes, neutral_label=neutral_label)
        return pred

    def predict_pair(
        self,
        pair_features: np.ndarray,
        apply_ood: bool = True,
        neutral_label: str = "neutral",
    ) -> PredictionResult | None:
        """Classify a two-hand 130-dim normalized vector if a pair model is loaded."""
        if self.pair_pipeline is None:
            return None
        pred = _predict_with_pipeline(
            self.pair_pipeline,
            self.pair_classes,
            pair_features,
            self.num_pair_features,
        )
        if apply_ood:
            pred = self._apply_ood_gate(pred, pair_features, self.pair_ood_prototypes, neutral_label=neutral_label)
        return pred

    def predict_best_hand(
        self,
        hand_features: Sequence[np.ndarray],
        neutral_label: str = "neutral",
    ) -> PredictionResult | None:
        """Classify all visible hands, prioritizing the highest-confidence non-neutral sign."""
        if not hand_features:
            return None
        predictions = [self.predict(feat) for feat in hand_features]
        non_neutral = [p for p in predictions if p.label != neutral_label]
        if non_neutral:
            return max(non_neutral, key=lambda p: p.confidence)
        return max(predictions, key=lambda p: p.confidence)

    def predict_frame(
        self,
        hand_features: Sequence[np.ndarray],
        pair_features: np.ndarray | None = None,
        min_pair_confidence: float = 0.78,
        pair_priority_labels: Sequence[str] = PAIR_ONLY_LABELS,
        neutral_label: str = "neutral",
    ) -> PredictionResult | None:
        """Check two-hand cross/heart gestures first when 2 hands are visible, else fall back to single-hand."""
        if pair_features is not None and self.has_pair_model:
            pair_pred = self.predict_pair(pair_features, apply_ood=True, neutral_label=neutral_label)
            if (
                pair_pred is not None
                and pair_pred.label in pair_priority_labels
                and pair_pred.confidence >= min_pair_confidence
            ):
                return pair_pred
        return self.predict_best_hand(hand_features, neutral_label=neutral_label)
