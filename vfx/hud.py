"""Preview-window HUD overlays (never sent to the OBS Virtual Camera feed)."""

from __future__ import annotations

import cv2
import numpy as np

from vfx.state_machine import MachinePhase, StateSnapshot


def _draw_panel(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    alpha: float = 0.58,
    color: tuple[int, int, int] = (14, 16, 22),
) -> None:
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def draw_collection_hud(
    frame: np.ndarray,
    counts: dict[str, int],
    pair_counts: dict[str, int],
    active_recording_label: str | None,
    hands_detected: int,
    status_message: str | None,
    csv_name: str,
    single_shot: bool,
) -> np.ndarray:
    """Draw recording status, per-class counts, and hotkey hints for `collect_gestures.py`."""
    h, w = frame.shape[:2]
    _draw_panel(frame, 14, 14, min(w - 14, 590), 178, alpha=0.64)

    cv2.putText(
        frame,
        f"GESTURE COLLECTOR  ({csv_name})",
        (26, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 240, 255),
        1,
        cv2.LINE_AA,
    )

    count_text = (
        f"gojo: {counts.get('gojo', 0)}   "
        f"itachi: {counts.get('itachi', 0)}   "
        f"neutral: {counts.get('neutral', 0)}"
    )
    cv2.putText(frame, count_text, (26, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 235, 255), 1, cv2.LINE_AA)

    pair_text = (
        f"2-hand -> naruto: {pair_counts.get('naruto', 0)}   "
        f"netero: {pair_counts.get('netero', 0)}   "
        f"neutral(2h): {pair_counts.get('neutral', 0)}"
    )
    cv2.putText(frame, pair_text, (26, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (95, 195, 255), 1, cv2.LINE_AA)

    mode_text = "Mode: single-shot" if single_shot else "Mode: toggle continuous"
    hand_color = (90, 255, 150) if hands_detected > 0 else (120, 140, 255)
    cv2.putText(
        frame,
        f"Hands: {hands_detected}   |   {mode_text}",
        (26, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        hand_color,
        1,
        cv2.LINE_AA,
    )

    if active_recording_label is not None:
        cv2.circle(frame, (34, 150), 7, (45, 55, 255), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"REC: {active_recording_label.upper()} (press key again to stop)",
            (50, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (95, 115, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            frame,
            "IDLE - press g / i / s / t / n to record",
            (26, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (205, 210, 220),
            1,
            cv2.LINE_AA,
        )

    if status_message:
        _draw_panel(frame, 14, h - 78, min(w - 14, 780), h - 42, alpha=0.68, color=(20, 32, 48))
        cv2.putText(frame, status_message, (26, h - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 255, 215), 1, cv2.LINE_AA)

    _draw_panel(frame, 14, h - 38, w - 14, h - 8, alpha=0.58)
    cv2.putText(
        frame,
        "Keys: [g] gojo  [i] itachi  [s] naruto(2h)  [t] netero(2h)  [n] neutral  [r] pause  [q] quit",
        (22, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (225, 230, 240),
        1,
        cv2.LINE_AA,
    )
    return frame


def draw_runtime_hud(
    frame: np.ndarray,
    snapshot: StateSnapshot,
    predicted_label: str | None,
    predicted_conf: float,
    has_clean_bg: bool,
    vcam_status: str,
    fps: float,
    cooldown_seconds: float = 1.0,
    notice: str | None = None,
) -> np.ndarray:
    """Draw compact diagnostic HUD on the local preview frame only."""
    h, w = frame.shape[:2]
    _draw_panel(frame, 14, 14, min(w - 14, 470), 146, alpha=0.62)

    effect_str = (snapshot.active_effect or "none").upper()
    if snapshot.active_effect == "naruto" and snapshot.effect_trigger_count >= 1:
        effect_str = f"NARUTO x{snapshot.effect_trigger_count + 1}"
    effect_color = (
        (255, 220, 100)
        if snapshot.active_effect == "gojo"
        else (95, 105, 255)
        if snapshot.active_effect == "itachi"
        else (60, 185, 255)
        if snapshot.active_effect == "naruto"
        else (85, 225, 255)
        if snapshot.active_effect == "netero"
        else (215, 225, 235)
    )
    cv2.putText(
        frame,
        f"EFFECT: {effect_str}   |   STATE: {snapshot.phase.value.upper()}",
        (26, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        effect_color,
        2,
        cv2.LINE_AA,
    )

    pred_str = f"{predicted_label} ({predicted_conf:.2f})" if predicted_label else "no hand"
    cv2.putText(
        frame,
        f"Gesture: {pred_str}   |   FPS: {fps:.1f}",
        (26, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (220, 230, 242),
        1,
        cv2.LINE_AA,
    )

    bg_label = "CLEAN BG: READY" if has_clean_bg else "CLEAN BG: NOT SET (press b)"
    bg_color = (110, 255, 150) if has_clean_bg else (110, 195, 255)
    cv2.putText(frame, bg_label, (26, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bg_color, 1, cv2.LINE_AA)

    cv2.putText(frame, f"OBS VCam: {vcam_status}", (26, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (195, 205, 220), 1, cv2.LINE_AA)

    # Progress bar for 0.4s hold debounce or remaining cooldown.
    bar_x1, bar_y1, bar_x2, bar_y2 = 26, 128, min(w - 26, 452), 138
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (65, 72, 86), -1)
    if snapshot.phase == MachinePhase.HOLDING and snapshot.hold_progress > 0.0:
        fill_x = int(bar_x1 + (bar_x2 - bar_x1) * min(1.0, snapshot.hold_progress))
        cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x, bar_y2), (80, 245, 255), -1)
    elif snapshot.phase == MachinePhase.COOLDOWN and snapshot.cooldown_remaining > 0.0:
        frac = min(1.0, snapshot.cooldown_remaining / max(cooldown_seconds, 1e-4))
        fill_x = int(bar_x1 + (bar_x2 - bar_x1) * frac)
        cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x, bar_y2), (90, 125, 255), -1)

    if notice:
        _draw_panel(frame, 14, h - 76, min(w - 14, 620), h - 42, alpha=0.68, color=(20, 42, 34))
        cv2.putText(frame, notice, (26, h - 53), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (135, 255, 200), 1, cv2.LINE_AA)

    _draw_panel(frame, 14, h - 38, w - 14, h - 8, alpha=0.58)
    cv2.putText(
        frame,
        "Keys:  [b] capture clean background   [r] reset effect   [l] toggle landmarks   [q] quit",
        (24, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (225, 230, 240),
        1,
        cv2.LINE_AA,
    )
    return frame
