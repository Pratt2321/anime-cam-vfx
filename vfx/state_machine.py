"""Deterministic gesture state machine with hold debounce, cooldown, and manual reset."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from vfx.config import EFFECT_LABELS, NEUTRAL_LABEL, STACKABLE_EFFECT_LABELS, StateMachineConfig


class MachinePhase(str, Enum):
    """High-level phase of the gesture trigger state machine."""

    IDLE = "idle"
    HOLDING = "holding"
    COOLDOWN = "cooldown"


@dataclass(frozen=True)
class StateSnapshot:
    """Immutable view of the state machine after processing one frame."""

    phase: MachinePhase
    active_effect: str | None
    effect_started_at: float | None
    triggered_effect: str | None
    candidate_gesture: str | None
    hold_progress: float  # 0.0 -> 1.0
    cooldown_remaining: float  # seconds
    effect_trigger_count: int = 0
    was_reset: bool = False


class GestureStateMachine:
    """Debounces frame-level gesture predictions into stable VFX transitions.

    Transitions:
      - A target gesture (`gojo`, `itachi`, `naruto`, or optionally `neutral` when
        `neutral_resets_effect=True`) must be held continuously for
        `hold_seconds` (default 0.4s) at >= `min_confidence` before firing.
      - Stackable effects (default: `naruto`) can be re-triggered after cooldown
        to increment `effect_trigger_count` (e.g., spawning another shadow clone).
      - Brief single-frame dropouts up to `miss_grace_seconds` do not abort
        an active hold; longer dropouts or a different gesture reset the hold.
      - Once triggered, the state machine enters `COOLDOWN` for `cooldown_seconds`
        to prevent flicker or accidental immediate re-triggering.
      - `reset()` immediately clears the active effect, hold state, and cooldown.
    """

    def __init__(
        self,
        config: StateMachineConfig | None = None,
        effect_labels: tuple[str, ...] = EFFECT_LABELS,
        stackable_labels: tuple[str, ...] = STACKABLE_EFFECT_LABELS,
    ) -> None:
        self.config = config or StateMachineConfig()
        self.effect_labels = frozenset(effect_labels)
        self.stackable_labels = frozenset(stackable_labels)

        self._active_effect: str | None = None
        self._effect_started_at: float | None = None
        self._effect_trigger_count: int = 0
        self._candidate: str | None = None
        self._hold_start: float | None = None
        self._last_candidate_seen: float | None = None
        self._cooldown_until: float = 0.0

    @property
    def active_effect(self) -> str | None:
        return self._active_effect

    @property
    def effect_started_at(self) -> float | None:
        return self._effect_started_at

    @property
    def effect_trigger_count(self) -> int:
        return self._effect_trigger_count

    def reset(self, timestamp: float | None = None) -> StateSnapshot:
        """Immediately clear any active effect, hold debounce, and cooldown."""
        _ = timestamp
        self._active_effect = None
        self._effect_started_at = None
        self._effect_trigger_count = 0
        self._clear_hold()
        self._cooldown_until = 0.0
        return StateSnapshot(
            phase=MachinePhase.IDLE,
            active_effect=None,
            effect_started_at=None,
            triggered_effect=None,
            candidate_gesture=None,
            hold_progress=0.0,
            cooldown_remaining=0.0,
            effect_trigger_count=0,
            was_reset=True,
        )

    def _clear_hold(self) -> None:
        self._candidate = None
        self._hold_start = None
        self._last_candidate_seen = None

    def _is_actionable(self, gesture: str) -> bool:
        if gesture in self.effect_labels:
            if gesture in self.stackable_labels:
                return True
            # Non-stackable active effects stay on without re-triggering.
            return gesture != self._active_effect
        if gesture == NEUTRAL_LABEL and self.config.neutral_resets_effect:
            return self._active_effect is not None
        return False

    def update(
        self,
        gesture: str | None,
        confidence: float,
        timestamp: float,
    ) -> StateSnapshot:
        """Advance the state machine using one frame's prediction and timestamp (seconds)."""
        # Active cooldown blocks new triggers while letting the current effect continue.
        if timestamp < self._cooldown_until:
            self._clear_hold()
            return StateSnapshot(
                phase=MachinePhase.COOLDOWN,
                active_effect=self._active_effect,
                effect_started_at=self._effect_started_at,
                triggered_effect=None,
                candidate_gesture=None,
                hold_progress=0.0,
                cooldown_remaining=max(0.0, self._cooldown_until - timestamp),
                effect_trigger_count=self._effect_trigger_count,
            )

        accepted_gesture = (
            gesture
            if (gesture is not None and confidence >= self.config.min_confidence)
            else None
        )

        # Keep current hold alive through brief dropouts up to miss_grace_seconds.
        if accepted_gesture is None or not self._is_actionable(accepted_gesture):
            if (
                self._candidate is not None
                and self._last_candidate_seen is not None
                and (accepted_gesture is None or accepted_gesture == NEUTRAL_LABEL)
                and not self.config.neutral_resets_effect
                and (timestamp - self._last_candidate_seen) <= self.config.miss_grace_seconds
            ):
                elapsed = max(0.0, timestamp - (self._hold_start or timestamp))
                progress = min(1.0, elapsed / max(self.config.hold_seconds, 1e-6))
                return StateSnapshot(
                    phase=MachinePhase.HOLDING,
                    active_effect=self._active_effect,
                    effect_started_at=self._effect_started_at,
                    triggered_effect=None,
                    candidate_gesture=self._candidate,
                    hold_progress=progress,
                    cooldown_remaining=0.0,
                    effect_trigger_count=self._effect_trigger_count,
                )

            self._clear_hold()
            return StateSnapshot(
                phase=MachinePhase.IDLE,
                active_effect=self._active_effect,
                effect_started_at=self._effect_started_at,
                triggered_effect=None,
                candidate_gesture=None,
                hold_progress=0.0,
                cooldown_remaining=0.0,
                effect_trigger_count=self._effect_trigger_count,
            )

        # Start or continue holding an actionable gesture.
        if accepted_gesture != self._candidate or self._hold_start is None:
            self._candidate = accepted_gesture
            self._hold_start = timestamp
        self._last_candidate_seen = timestamp

        elapsed = max(0.0, timestamp - self._hold_start)
        hold_target = max(self.config.hold_seconds, 1e-6)
        progress = min(1.0, elapsed / hold_target)

        if elapsed + 1e-9 >= self.config.hold_seconds:
            fired = accepted_gesture
            self._clear_hold()
            self._cooldown_until = timestamp + max(0.0, self.config.cooldown_seconds)
            if fired == NEUTRAL_LABEL:
                self._active_effect = None
                self._effect_started_at = None
                self._effect_trigger_count = 0
                return StateSnapshot(
                    phase=MachinePhase.COOLDOWN,
                    active_effect=None,
                    effect_started_at=None,
                    triggered_effect=fired,
                    candidate_gesture=None,
                    hold_progress=0.0,
                    cooldown_remaining=max(0.0, self._cooldown_until - timestamp),
                    effect_trigger_count=0,
                    was_reset=True,
                )

            if fired == self._active_effect and fired in self.stackable_labels:
                self._effect_trigger_count += 1
            else:
                self._active_effect = fired
                self._effect_started_at = timestamp
                self._effect_trigger_count = 1

            return StateSnapshot(
                phase=MachinePhase.COOLDOWN,
                active_effect=self._active_effect,
                effect_started_at=self._effect_started_at,
                triggered_effect=fired,
                candidate_gesture=None,
                hold_progress=0.0,
                cooldown_remaining=max(0.0, self._cooldown_until - timestamp),
                effect_trigger_count=self._effect_trigger_count,
            )

        return StateSnapshot(
            phase=MachinePhase.HOLDING,
            active_effect=self._active_effect,
            effect_started_at=self._effect_started_at,
            triggered_effect=None,
            candidate_gesture=self._candidate,
            hold_progress=progress,
            cooldown_remaining=0.0,
            effect_trigger_count=self._effect_trigger_count,
        )
