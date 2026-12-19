#!/usr/bin/env python3
"""Collect labeled normalized hand-landmark CSV samples via webcam hotkeys.

Hotkeys:
  g  Record / toggle recording for `gojo` (1-hand sign)
  i  Record / toggle recording for `itachi` (1-hand sign)
  s  Record / toggle recording for `naruto` (2-hand cross shadow-clone seal)
  t  Record / toggle recording for `netero` (2-hand heart seal — 100-Type Guanyin)
  n  Record / toggle recording for `neutral` (include both 1-hand and 2-hand poses!)
  r  Pause active recording (pass --allow-clear to let double-tap `r` wipe CSVs)
  q  Quit and print dataset summary
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from vfx.camera import WebcamCapture
from vfx.config import (
    COLLECT_KEY_TO_LABEL,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_DATASET_PATH,
    DEFAULT_FPS,
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_PAIR_DATASET_PATH,
    HAND_LANDMARKER_PATH,
    PAIR_ONLY_LABELS,
    QUIT_KEY,
    RESET_KEY,
    VisionConfig,
)
from vfx.hud import draw_collection_hud
from vfx.landmarks import (
    CSV_COLUMNS,
    PAIR_CSV_COLUMNS,
    LandmarkRecord,
    PairLandmarkRecord,
    append_pair_records_to_csv,
    append_records_to_csv,
    clear_dataset_csv,
    count_labels_in_csv,
    normalize_two_hand_landmarks,
)
from vfx.vision import DetectedHand, HandLandmarkDetector, draw_hand_landmarks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record labeled MediaPipe hand landmark CSVs.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH, help="Single-hand CSV path.")
    parser.add_argument(
        "--pair-output",
        type=Path,
        default=DEFAULT_PAIR_DATASET_PATH,
        help="Two-hand pair CSV path (used for Naruto cross-hand seal + 2-hand negatives).",
    )
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX, help="Webcam device index.")
    parser.add_argument("--width", type=int, default=DEFAULT_FRAME_WIDTH, help="Capture width.")
    parser.add_argument("--height", type=int, default=DEFAULT_FRAME_HEIGHT, help="Capture height.")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Requested capture FPS.")
    parser.add_argument("--num-hands", type=int, default=2, help="Maximum hands tracked.")
    parser.add_argument("--hand-model", type=Path, default=HAND_LANDMARKER_PATH, help="HandLandmarker .task path.")
    parser.add_argument(
        "--single-shot",
        action="store_true",
        help="Capture one sample per keypress instead of toggling continuous recording.",
    )
    parser.add_argument(
        "--save-all-hands",
        action="store_true",
        help="Save every detected hand for single-hand labels (default: highest-confidence hand only).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirroring of the webcam feed.",
    )
    parser.add_argument(
        "--no-canonicalize-handedness",
        action="store_true",
        help="Do not mirror Left-hand landmarks into the Right-hand frame.",
    )
    parser.add_argument(
        "--reset-seconds",
        type=float,
        default=2.0,
        help="Double-press window for clearing the CSVs with `r`.",
    )
    parser.add_argument(
        "--allow-clear",
        action="store_true",
        help="Allow double-pressing `r` to wipe both CSVs (disabled by default to protect recordings).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of auto-downloading missing MediaPipe model files.",
    )
    return parser.parse_args()


def _select_hands(hands: list[DetectedHand], save_all: bool) -> list[DetectedHand]:
    if not hands:
        return []
    if save_all:
        return hands
    return [max(hands, key=lambda h: h.score)]


def _save_single_hands(csv_path: Path, label: str, hands: list[DetectedHand], now_wall: float) -> int:
    records = [
        LandmarkRecord(
            label=label,
            timestamp=now_wall,
            hand_index=hand.hand_index,
            handedness=hand.handedness,
            features=hand.features,
        )
        for hand in hands
    ]
    return append_records_to_csv(csv_path, records)


def _save_pair_sample(
    pair_csv_path: Path,
    label: str,
    hands: list[DetectedHand],
    aspect_ratio: float,
    now_wall: float,
) -> int:
    if len(hands) < 2:
        return 0
    top_two = sorted(hands, key=lambda h: h.score, reverse=True)[:2]
    pair_features = normalize_two_hand_landmarks(
        top_two[0].landmarks,
        top_two[1].landmarks,
        handedness_a=top_two[0].handedness,
        handedness_b=top_two[1].handedness,
        aspect_ratio=aspect_ratio,
    )
    pair_handedness = f"{top_two[0].handedness}+{top_two[1].handedness}"
    return append_pair_records_to_csv(
        pair_csv_path,
        [
            PairLandmarkRecord(
                label=label,
                timestamp=now_wall,
                handedness_pair=pair_handedness,
                features=pair_features,
            )
        ],
    )


def _record_label_frame(
    csv_path: Path,
    pair_csv_path: Path,
    label: str,
    hands: list[DetectedHand],
    aspect_ratio: float,
    now_wall: float,
    save_all_hands: bool,
) -> tuple[int, int]:
    """Save single-hand and/or two-hand pair rows depending on label and visible hands."""
    single_written = 0
    pair_written = 0

    if label in PAIR_ONLY_LABELS:
        pair_written = _save_pair_sample(pair_csv_path, label, hands, aspect_ratio, now_wall)
        return single_written, pair_written

    selected = _select_hands(hands, save_all=save_all_hands)
    if selected:
        single_written = _save_single_hands(csv_path, label, selected, now_wall)
    # Also store any 2-hand poses for gojo/itachi/neutral as negative examples for the Naruto pair model.
    if len(hands) >= 2:
        pair_written = _save_pair_sample(pair_csv_path, label, hands, aspect_ratio, now_wall)
    return single_written, pair_written


def main() -> int:
    args = parse_args()
    csv_path: Path = args.output
    pair_csv_path: Path = args.pair_output
    counts = count_labels_in_csv(csv_path)
    pair_counts = count_labels_in_csv(pair_csv_path)

    vision_cfg = VisionConfig(
        hand_model_path=args.hand_model,
        num_hands=max(2, args.num_hands),
        canonicalize_handedness=not args.no_canonicalize_handedness,
    )

    window_name = "Collect Hand Gestures"
    active_label: str | None = None
    last_reset_press: float = -10.0
    status_msg: str | None = None
    status_until: float = 0.0

    def set_status(msg: str, duration: float = 2.0) -> None:
        nonlocal status_msg, status_until
        status_msg = msg
        status_until = time.monotonic() + duration

    print(f"Single-hand CSV: {csv_path}")
    print(f"Two-hand CSV:    {pair_csv_path}")
    print(
        "Controls: g=gojo, i=itachi, s=naruto (2h cross), t=netero (2h heart), "
        "n=neutral (record 1h and 2h!), r=pause, q=quit"
    )

    with (
        WebcamCapture(
            index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            mirror=not args.no_mirror,
        ) as cam,
        HandLandmarkDetector(vision_cfg, auto_download=not args.no_download) as detector,
    ):
        try:
            while True:
                frame = cam.read()
                if frame is None:
                    set_status("Warning: empty frame from webcam", 1.0)
                    continue

                h, w = frame.shape[:2]
                aspect_ratio = float(w) / float(max(h, 1))
                now_mono = time.monotonic()
                now_wall = time.time()
                hands = detector.detect(frame, timestamp_seconds=now_mono)

                if active_label is not None:
                    if active_label in PAIR_ONLY_LABELS and len(hands) < 2:
                        pose_hint = "HEART" if active_label == "netero" else "crossed"
                        set_status(f"Show BOTH hands ({pose_hint}) for '{active_label}'!", 0.4)
                    else:
                        sw, pw = _record_label_frame(
                            csv_path,
                            pair_csv_path,
                            active_label,
                            hands,
                            aspect_ratio,
                            now_wall,
                            save_all_hands=args.save_all_hands,
                        )
                        if sw:
                            counts[active_label] = counts.get(active_label, 0) + sw
                        if pw:
                            pair_counts[active_label] = pair_counts.get(active_label, 0) + pw

                preview = frame.copy()
                if hands:
                    draw_hand_landmarks(
                        preview,
                        hands,
                        highlight_color=(80, 120, 255) if active_label else (255, 220, 80),
                    )
                draw_collection_hud(
                    preview,
                    counts=counts,
                    pair_counts=pair_counts,
                    active_recording_label=active_label,
                    hands_detected=len(hands),
                    status_message=status_msg if now_mono < status_until else None,
                    csv_name=csv_path.name,
                    single_shot=args.single_shot,
                )
                cv2.imshow(window_name, preview)

                raw_key = cv2.waitKey(1) & 0xFF
                if raw_key == 255:
                    continue
                if raw_key == 27:  # ESC
                    break

                ch = chr(raw_key).lower()
                if ch == QUIT_KEY:
                    break

                if ch in COLLECT_KEY_TO_LABEL:
                    target_label = COLLECT_KEY_TO_LABEL[ch]
                    if args.single_shot:
                        if target_label in PAIR_ONLY_LABELS and len(hands) < 2:
                            set_status(f"Need BOTH hands visible for '{target_label}'!", 1.5)
                        elif not hands:
                            set_status(f"No hand detected for '{target_label}'", 1.4)
                        else:
                            sw, pw = _record_label_frame(
                                csv_path,
                                pair_csv_path,
                                target_label,
                                hands,
                                aspect_ratio,
                                now_wall,
                                save_all_hands=args.save_all_hands,
                            )
                            if sw:
                                counts[target_label] = counts.get(target_label, 0) + sw
                            if pw:
                                pair_counts[target_label] = pair_counts.get(target_label, 0) + pw
                            set_status(f"Saved {target_label} (1h:+{sw}, 2h:+{pw})", 1.0)
                    else:
                        if active_label == target_label:
                            active_label = None
                            set_status(f"Paused recording '{target_label}'", 1.4)
                        else:
                            active_label = target_label
                            if target_label in PAIR_ONLY_LABELS and pair_counts.get("neutral", 0) == 0:
                                set_status(f"Recording '{target_label}' (2h). Also record 'n' with 2 hands!", 2.4)
                            else:
                                set_status(f"Recording '{target_label}' (press '{ch}' again to stop)", 1.6)
                    continue

                if ch == RESET_KEY:
                    if args.allow_clear and (now_mono - last_reset_press <= args.reset_seconds):
                        active_label = None
                        clear_dataset_csv(csv_path, CSV_COLUMNS)
                        clear_dataset_csv(pair_csv_path, PAIR_CSV_COLUMNS)
                        counts = {}
                        pair_counts = {}
                        last_reset_press = -10.0
                        set_status("Single-hand and 2-hand CSVs cleared.", 2.2)
                        print("Dataset CSVs cleared.")
                    else:
                        active_label = None
                        last_reset_press = now_mono
                        if args.allow_clear:
                            set_status("Recording stopped. Press 'r' again to CLEAR CSVs.", args.reset_seconds)
                        else:
                            set_status("Recording paused (CSVs kept safe).", 1.6)
                    continue
        finally:
            cv2.destroyAllWindows()

    print(f"\nSingle-hand samples: {sum(counts.values())}")
    for lbl in sorted(counts):
        print(f"  {lbl}: {counts[lbl]}")
    print(f"Two-hand pair samples: {sum(pair_counts.values())}")
    for lbl in sorted(pair_counts):
        print(f"  {lbl}: {pair_counts[lbl]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
