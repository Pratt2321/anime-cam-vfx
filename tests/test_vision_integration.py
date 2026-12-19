"""Integration tests verifying real MediaPipe Tasks models and pipeline wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from main import GestureVFXPipeline
from train import train_and_save
from vfx.classifier import GestureClassifier
from vfx.config import HAND_LANDMARKER_PATH, NUM_FEATURES, SELFIE_SEGMENTER_PATH, StateMachineConfig, VisionConfig
from vfx.landmarks import LandmarkRecord, append_records_to_csv
from vfx.state_machine import GestureStateMachine
from vfx.vision import HandLandmarkDetector, PersonSegmenter


def test_mediapipe_tasks_detectors_and_pipeline(tmp_path: Path) -> None:
    assert HAND_LANDMARKER_PATH.is_file(), "hand_landmarker.task should be downloaded"
    assert SELFIE_SEGMENTER_PATH.is_file(), "selfie_segmenter_landscape.tflite should be downloaded"

    # Build a tiny classifier artifact to wire into GestureVFXPipeline.
    rng = np.random.default_rng(0)
    csv_path = tmp_path / "gestures.csv"
    model_path = tmp_path / "clf.joblib"
    records = []
    for offset, label in ((-1.0, "neutral"), (0.0, "gojo"), (1.0, "itachi")):
        for i in range(6):
            feat = np.full((NUM_FEATURES,), offset, dtype=np.float32) + rng.normal(0.0, 0.05, size=(NUM_FEATURES,)).astype(np.float32)
            records.append(LandmarkRecord(label=label, timestamp=float(i), hand_index=0, handedness="Right", features=feat))
    append_records_to_csv(csv_path, records)
    train_and_save(csv_path, model_path, model_type="svm", cv_folds=3)
    classifier = GestureClassifier.load(model_path)

    frame = np.full((360, 640, 3), 200, dtype=np.uint8)
    vision_cfg = VisionConfig(
        hand_model_path=HAND_LANDMARKER_PATH,
        segmenter_model_path=SELFIE_SEGMENTER_PATH,
    )
    with (
        HandLandmarkDetector(vision_cfg, auto_download=False) as hand_detector,
        PersonSegmenter(vision_cfg, auto_download=False) as segmenter,
    ):
        mask = segmenter.segment(frame, timestamp_seconds=0.1)
        assert mask.shape == (360, 640)
        assert mask.dtype == np.float32
        assert 0.0 <= float(mask.min()) <= float(mask.max()) <= 1.0

        hands = hand_detector.detect(frame, timestamp_seconds=0.1)
        assert hands == []

        pipeline = GestureVFXPipeline(
            hand_detector=hand_detector,
            segmenter=segmenter,
            classifier=classifier,
            state_machine=GestureStateMachine(StateMachineConfig(hold_seconds=0.4)),
        )
        out = pipeline.process_frame(frame, timestamp=0.2)
        assert out.composited_bgr.shape == frame.shape
        assert out.snapshot.active_effect is None
        pipeline.set_clean_background(frame)
        assert pipeline.clean_background_bgr is not None
        reset_snap = pipeline.reset(timestamp=0.3)
        assert reset_snap.was_reset is True
