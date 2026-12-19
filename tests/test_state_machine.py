"""Unit tests for the gesture debounce/cooldown/reset state machine."""

from __future__ import annotations

from vfx.config import StateMachineConfig
from vfx.state_machine import GestureStateMachine, MachinePhase


def test_hold_debounce_triggers_at_0_4s() -> None:
    sm = GestureStateMachine(StateMachineConfig(hold_seconds=0.4, cooldown_seconds=1.0, min_confidence=0.65))

    s0 = sm.update("gojo", 0.9, timestamp=1.00)
    assert s0.phase == MachinePhase.HOLDING
    assert s0.triggered_effect is None
    assert s0.active_effect is None

    s1 = sm.update("gojo", 0.9, timestamp=1.39)
    assert s1.phase == MachinePhase.HOLDING
    assert s1.triggered_effect is None
    assert s1.hold_progress > 0.95

    s2 = sm.update("gojo", 0.9, timestamp=1.40)
    assert s2.phase == MachinePhase.COOLDOWN
    assert s2.triggered_effect == "gojo"
    assert s2.active_effect == "gojo"
    assert s2.effect_started_at == 1.40


def test_cooldown_blocks_retrigger_and_allows_switching_afterwards() -> None:
    sm = GestureStateMachine(StateMachineConfig(hold_seconds=0.4, cooldown_seconds=1.0, miss_grace_seconds=0.0))

    sm.update("gojo", 0.95, 0.0)
    fired = sm.update("gojo", 0.95, 0.4)
    assert fired.triggered_effect == "gojo"

    # During cooldown (0.4 -> 1.4), holding itachi does not accumulate progress.
    during = sm.update("itachi", 0.95, 1.0)
    assert during.phase == MachinePhase.COOLDOWN
    assert during.active_effect == "gojo"
    assert during.triggered_effect is None

    # At t=1.4 cooldown ends; holding gojo again does NOT toggle it off or re-fire.
    same = sm.update("gojo", 0.95, 1.9)
    assert same.active_effect == "gojo"
    assert same.triggered_effect is None

    # Holding itachi for 0.4s switches cleanly.
    sm.update("itachi", 0.95, 2.0)
    switched = sm.update("itachi", 0.95, 2.4)
    assert switched.triggered_effect == "itachi"
    assert switched.active_effect == "itachi"


def test_grace_window_and_gesture_change_reset_hold() -> None:
    sm = GestureStateMachine(StateMachineConfig(hold_seconds=0.4, miss_grace_seconds=0.08))

    sm.update("gojo", 0.9, 0.0)
    sm.update("gojo", 0.9, 0.2)
    # Single-frame drop within grace window keeps the hold alive.
    kept = sm.update(None, 0.0, 0.25)
    assert kept.phase == MachinePhase.HOLDING
    assert kept.candidate_gesture == "gojo"

    # Dropout exceeding grace window resets hold.
    dropped = sm.update(None, 0.0, 0.35)
    assert dropped.phase == MachinePhase.IDLE
    assert dropped.hold_progress == 0.0

    # Switching mid-hold resets timer to the new gesture.
    sm.update("gojo", 0.9, 1.0)
    sm.update("gojo", 0.9, 1.3)
    swap = sm.update("itachi", 0.9, 1.35)
    assert swap.candidate_gesture == "itachi"
    assert swap.triggered_effect is None
    assert swap.hold_progress == 0.0


def test_manual_reset_clears_active_effect_and_cooldown() -> None:
    sm = GestureStateMachine(StateMachineConfig(hold_seconds=0.4, cooldown_seconds=2.0))
    sm.update("itachi", 0.9, 0.0)
    fired = sm.update("itachi", 0.9, 0.4)
    assert fired.active_effect == "itachi"

    reset_snap = sm.reset(timestamp=0.6)
    assert reset_snap.was_reset is True
    assert reset_snap.phase == MachinePhase.IDLE
    assert reset_snap.active_effect is None
    assert reset_snap.cooldown_remaining == 0.0

    # Can immediately trigger again after reset.
    sm.update("gojo", 0.9, 0.65)
    refired = sm.update("gojo", 0.9, 1.05)
    assert refired.triggered_effect == "gojo"
    assert refired.active_effect == "gojo"


def test_low_confidence_ignored_and_optional_neutral_reset() -> None:
    sm = GestureStateMachine(
        StateMachineConfig(hold_seconds=0.4, min_confidence=0.7, neutral_resets_effect=True)
    )
    low = sm.update("gojo", 0.5, 0.0)
    assert low.phase == MachinePhase.IDLE

    sm.update("gojo", 0.9, 0.1)
    assert sm.update("gojo", 0.9, 0.5).active_effect == "gojo"

    # After cooldown, holding neutral for 0.4s resets active effect.
    sm.update("neutral", 0.9, 1.6)
    cleared = sm.update("neutral", 0.9, 2.0)
    assert cleared.was_reset is True
    assert cleared.active_effect is None


def test_naruto_is_stackable_across_retriggers_and_resets_cleanly() -> None:
    sm = GestureStateMachine(StateMachineConfig(hold_seconds=0.4, cooldown_seconds=1.0))

    sm.update("naruto", 0.92, 0.0)
    first = sm.update("naruto", 0.92, 0.4)
    assert first.active_effect == "naruto"
    assert first.triggered_effect == "naruto"
    assert first.effect_trigger_count == 1

    # During cooldown, naruto does not stack prematurely.
    during = sm.update("naruto", 0.92, 0.9)
    assert during.triggered_effect is None
    assert during.effect_trigger_count == 1

    # After cooldown, performing naruto again increments clone trigger count to 2 (3 people total).
    sm.update("naruto", 0.92, 1.5)
    second = sm.update("naruto", 0.92, 1.9)
    assert second.active_effect == "naruto"
    assert second.triggered_effect == "naruto"
    assert second.effect_trigger_count == 2

    # Switching to gojo resets trigger count back to 1.
    sm.update("gojo", 0.92, 3.0)
    switched = sm.update("gojo", 0.92, 3.4)
    assert switched.active_effect == "gojo"
    assert switched.effect_trigger_count == 1

    # Manual reset clears everything to 0.
    reset_snap = sm.reset(timestamp=3.5)
    assert reset_snap.active_effect is None
    assert reset_snap.effect_trigger_count == 0
