#!/usr/bin/env python3
"""Train and save lightweight single-hand + optional two-hand gesture classifiers."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from vfx.classifier import (
    build_classifier_pipeline,
    compute_ood_prototypes,
    save_classifier_bundle,
    trim_class_outliers,
)
from vfx.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_ARTIFACT_PATH,
    DEFAULT_PAIR_DATASET_PATH,
)
from vfx.landmarks import load_dataset_csv, load_pair_dataset_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight gesture classifier from landmark CSVs.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Single-hand gesture CSV path.")
    parser.add_argument(
        "--pair-data",
        type=Path,
        default=DEFAULT_PAIR_DATASET_PATH,
        help="Optional two-hand pair CSV path (for Naruto cross-hand seal).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_ARTIFACT_PATH,
        help="Output joblib artifact path.",
    )
    parser.add_argument(
        "--model",
        choices=("svm", "logreg", "mlp"),
        default="svm",
        help="Classifier family to train (default: svm).",
    )
    parser.add_argument("--cv-folds", type=int, default=5, help="Maximum stratified CV folds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def _fit_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    title: str,
    model_type: str,
    cv_folds: int,
    random_state: int,
):
    X_clean, y_clean, dropped = trim_class_outliers(X, y)
    if dropped:
        print(f"{title} — Trimmed transition outliers: {dropped}")

    counts = Counter(str(label) for label in y_clean)
    classes = sorted(counts.keys())
    min_count = min(counts.values())

    metrics: dict[str, object] = {
        "num_samples": int(len(y_clean)),
        "class_counts": dict(sorted(counts.items())),
        "dropped_outliers": dropped,
    }

    if min_count >= 2 and cv_folds >= 2:
        n_splits = min(cv_folds, min_count)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        inner_min = min_count - (min_count + n_splits - 1) // n_splits
        cv_pipe = build_classifier_pipeline(
            model_type=model_type,
            random_state=random_state,
            calibration_cv=max(2, min(3, inner_min)),
            calibrate=(inner_min >= 2),
        )
        preds = cross_val_predict(cv_pipe, X_clean, y_clean, cv=skf)
        acc = float(accuracy_score(y_clean, preds))
        macro_f1 = float(f1_score(y_clean, preds, average="macro", zero_division=0))
        metrics["cv_folds"] = n_splits
        metrics["cv_accuracy"] = acc
        metrics["cv_macro_f1"] = macro_f1
        print(f"{title} — Cross-validation ({n_splits}-fold stratified, model={model_type}):")
        print(f"  Accuracy: {acc:.4f}   Macro F1: {macro_f1:.4f}")
        print("\nClassification report:")
        print(classification_report(y_clean, preds, labels=classes, zero_division=0))
        print("Confusion matrix (rows=true, cols=pred):")
        print(f"  Classes: {classes}")
        print(confusion_matrix(y_clean, preds, labels=classes))
    else:
        print(
            f"{title} — Skipping cross-validation because smallest class has only {min_count} sample(s). "
            "Collect more samples for reliable evaluation."
        )

    final_pipeline = build_classifier_pipeline(
        model_type=model_type,
        random_state=random_state,
        calibration_cv=max(2, min(5, min_count)),
        calibrate=(min_count >= 2),
    )
    final_pipeline.fit(X_clean, np.asarray([str(lbl) for lbl in y_clean], dtype=object))
    ood_prototypes = compute_ood_prototypes(X_clean, y_clean)
    if ood_prototypes:
        radii_str = ", ".join(f"{k}={v['radius']:.2f}" for k, v in ood_prototypes.items())
        print(f"{title} — OOD rejection radii: {radii_str}")
    return final_pipeline, classes, metrics, ood_prototypes


def train_and_save(
    data_path: Path,
    output_path: Path,
    model_type: str = "svm",
    cv_folds: int = 5,
    random_state: int = 42,
    pair_data_path: Path | None = None,
) -> dict[str, object]:
    """Load CSV(s), evaluate with CV, fit final pipeline(s), and persist artifact bundle."""
    X, y = load_dataset_csv(data_path)
    counts = Counter(str(label) for label in y)
    classes = sorted(counts.keys())

    if len(classes) < 2:
        raise ValueError(
            f"Need at least 2 distinct single-hand classes to train, found {classes}. "
            "Record gojo, itachi, and neutral samples with collect_gestures.py."
        )

    final_pipeline, classes, metrics, ood_prototypes = _fit_and_evaluate(
        X=X,
        y=y,
        title="Single-hand classifier",
        model_type=model_type,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    pair_pipeline = None
    pair_classes: list[str] | None = None
    pair_ood_prototypes: dict[str, dict[str, object]] | None = None
    if pair_data_path is not None and pair_data_path.is_file() and pair_data_path.stat().st_size > 0:
        try:
            X_pair, y_pair = load_pair_dataset_csv(pair_data_path)
            pair_counts = Counter(str(lbl) for lbl in y_pair)
            if len(pair_counts) >= 2:
                print()
                pair_pipeline, pair_classes, pair_metrics, pair_ood_prototypes = _fit_and_evaluate(
                    X=X_pair,
                    y=y_pair,
                    title="Two-hand pair classifier (Naruto / Netero)",
                    model_type=model_type,
                    cv_folds=cv_folds,
                    random_state=random_state,
                )
                metrics["pair_metrics"] = pair_metrics
            else:
                print(
                    f"\nWarning: {pair_data_path} only contains {sorted(pair_counts.keys())}. "
                    "Record 'neutral' with BOTH hands visible in collect_gestures.py so the "
                    "two-hand detector has negative examples."
                )
        except ValueError as exc:
            print(f"\nSkipping two-hand pair dataset ({pair_data_path}): {exc}")

    saved_path = save_classifier_bundle(
        path=output_path,
        pipeline=final_pipeline,
        classes=classes,
        model_type=model_type,
        metadata=metrics,
        pair_pipeline=pair_pipeline,
        pair_classes=pair_classes,
        ood_prototypes=ood_prototypes,
        pair_ood_prototypes=pair_ood_prototypes,
    )
    size_kb = saved_path.stat().st_size / 1024.0
    print(f"\nSaved {model_type} classifier bundle to {saved_path} ({size_kb:.1f} KB)")
    if pair_pipeline is not None:
        print(f"  Includes two-hand pair classes: {pair_classes}")
    return metrics


def main() -> int:
    args = parse_args()
    train_and_save(
        data_path=args.data,
        output_path=args.output,
        model_type=args.model,
        cv_folds=args.cv_folds,
        random_state=args.seed,
        pair_data_path=args.pair_data,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
