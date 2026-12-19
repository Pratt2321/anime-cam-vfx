"""Unit tests for Gojo and Itachi VFX compositors."""

from __future__ import annotations

import numpy as np

from vfx.effects import (
    EffectContext,
    GojoDomainEffect,
    ItachiCrowFadeEffect,
    NarutoShadowCloneEffect,
    NeteroGuanyinEffect,
)


def _make_scene(width: int = 320, height: int = 180) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean_bg = np.full((height, width, 3), (185, 195, 200), dtype=np.uint8)
    frame = clean_bg.copy()
    mask = np.zeros((height, width), dtype=np.float32)

    # Synthetic person silhouette (bright warm torso + head).
    yy, xx = np.ogrid[:height, :width]
    head = ((xx - width * 0.5) ** 2 / (26 ** 2) + (yy - height * 0.34) ** 2 / (30 ** 2)) <= 1.0
    torso = ((xx - width * 0.5) ** 2 / (54 ** 2) + (yy - height * 0.78) ** 2 / (78 ** 2)) <= 1.0
    person = head | torso
    frame[person] = (45, 130, 220)
    mask[person] = 1.0
    return frame, mask, clean_bg


def test_gojo_effect_replaces_background_and_preserves_person() -> None:
    frame, mask, clean_bg = _make_scene()
    effect = GojoDomainEffect()
    ctx0 = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=0.0, elapsed=0.0, dt=0.033)
    effect.on_enter(ctx0)
    out0 = effect.render(ctx0)
    assert out0.shape == frame.shape
    assert out0.dtype == np.uint8

    ctx1 = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=1.0, elapsed=1.0, dt=0.033)
    out1 = effect.render(ctx1)
    assert out1.shape == frame.shape
    assert out1.dtype == np.uint8

    # Background corners should differ dramatically from the original uniform room.
    bg_region = mask < 0.01
    fg_center = mask > 0.99
    bg_diff = np.mean(np.abs(out1[bg_region].astype(np.float32) - frame[bg_region].astype(np.float32)))
    fg_diff = np.mean(np.abs(out1[fg_center].astype(np.float32) - frame[fg_center].astype(np.float32)))
    assert bg_diff > 40.0
    assert fg_diff < bg_diff

    # Animated swirl changes across frames.
    ctx2 = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=1.4, elapsed=1.4, dt=0.033)
    out2 = effect.render(ctx2)
    assert np.mean(np.abs(out2[bg_region].astype(np.float32) - out1[bg_region].astype(np.float32))) > 2.0


def test_itachi_effect_fades_silhouette_and_spawns_outward_crows() -> None:
    frame, mask, clean_bg = _make_scene()
    effect = ItachiCrowFadeEffect()

    ctx0 = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=0.0, elapsed=0.0, dt=0.0)
    effect.on_enter(ctx0)
    initial_count = len(effect._crows)
    assert initial_count >= 20
    mean_dist_0 = float(np.mean([np.hypot(c.x - 160.0, c.y - 90.0) for c in effect._crows]))

    out_start = effect.render(ctx0)
    assert out_start.shape == frame.shape
    assert out_start.dtype == np.uint8

    # Advance several frames past fade_duration_seconds.
    out_mid = out_start
    for step in range(1, 30):
        t = step * 0.033
        ctx = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=t, elapsed=t, dt=0.033)
        out_mid = effect.render(ctx)
        if step == 8:
            mean_dist_mid = float(np.mean([np.hypot(c.x - 160.0, c.y - 90.0) for c in effect._crows]))
            assert mean_dist_mid > mean_dist_0

    # After full dissolve, the person interior should resemble the empty clean background (minus vignette/crows).
    fg_diff_start = np.mean(np.abs(out_start[mask > 0.9].astype(np.float32) - clean_bg[mask > 0.9].astype(np.float32)))
    fg_diff_end = np.mean(np.abs(out_mid[mask > 0.9].astype(np.float32) - clean_bg[mask > 0.9].astype(np.float32)))
    assert fg_diff_end < fg_diff_start * 0.5


def test_itachi_effect_handles_missing_clean_background() -> None:
    frame, mask, _ = _make_scene()
    effect = ItachiCrowFadeEffect()
    ctx = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=None, timestamp=0.0, elapsed=0.0, dt=0.033)
    effect.on_enter(ctx)
    out = effect.render(ctx)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_naruto_effect_stacks_clones_and_renders_smoke_and_copies() -> None:
    frame, mask, clean_bg = _make_scene(width=480, height=270)
    effect = NarutoShadowCloneEffect()

    # First seal summons 1 clone -> 2 people total on screen.
    ctx0 = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=0.0, elapsed=0.0, dt=0.033)
    effect.on_enter(ctx0)
    assert effect.clone_count == 1
    puff_frame = effect.render(ctx0)
    assert puff_frame.shape == frame.shape
    assert puff_frame.dtype == np.uint8
    assert np.mean(np.abs(puff_frame.astype(np.float32) - frame.astype(np.float32))) > 1.0

    # Advance past pop-in and smoke fade -> clone sits cleanly to the left of center.
    out_2x = puff_frame
    for step in range(1, 28):
        t = step * 0.033
        out_2x = effect.render(EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=t, elapsed=t, dt=0.033))

    left_diff = np.mean(np.abs(out_2x[:, :190].astype(np.float32) - frame[:, :190].astype(np.float32)))
    right_diff = np.mean(np.abs(out_2x[:, 290:].astype(np.float32) - frame[:, 290:].astype(np.float32)))
    assert left_diff > 15.0
    assert right_diff < 2.0

    # Second seal summons a 2nd clone on the right -> 3 people total!
    t_re = 1.1
    ctx_re = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=t_re, elapsed=t_re, dt=0.033)
    effect.on_retrigger(ctx_re)
    assert effect.clone_count == 2
    out_3x = out_2x
    for step in range(1, 28):
        t = t_re + step * 0.033
        out_3x = effect.render(EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=t, elapsed=t, dt=0.033))

    right_diff_3x = np.mean(np.abs(out_3x[:, 290:].astype(np.float32) - frame[:, 290:].astype(np.float32)))
    assert right_diff_3x > 15.0

    effect.reset()
    assert effect.clone_count == 0


def test_netero_effect_replaces_background_with_golden_guanyin() -> None:
    frame, mask, clean_bg = _make_scene(width=480, height=270)
    effect = NeteroGuanyinEffect()
    ctx0 = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=0.0, elapsed=0.0, dt=0.033)
    effect.on_enter(ctx0)
    out0 = effect.render(ctx0)
    assert out0.shape == frame.shape
    assert out0.dtype == np.uint8

    ctx1 = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=1.0, elapsed=1.0, dt=0.033)
    out1 = effect.render(ctx1)
    assert out1.shape == frame.shape
    assert out1.dtype == np.uint8

    # Background should shift dramatically warm gold (R > B).
    bg_region = mask < 0.01
    bg_diff = np.mean(np.abs(out1[bg_region].astype(np.float32) - frame[bg_region].astype(np.float32)))
    assert bg_diff > 35.0
    assert float(out1[bg_region, 2].mean()) > float(out1[bg_region, 0].mean()) + 20.0


def test_procedural_backups_still_work_when_images_disabled() -> None:
    from vfx.config import GojoEffectConfig, NeteroEffectConfig

    frame, mask, clean_bg = _make_scene(width=320, height=180)
    gojo = GojoDomainEffect(GojoEffectConfig(use_background_image=False))
    netero = NeteroGuanyinEffect(NeteroEffectConfig(use_background_image=False))
    ctx = EffectContext(frame_bgr=frame, person_mask=mask, clean_background_bgr=clean_bg, timestamp=1.0, elapsed=1.0, dt=0.033)
    gojo.on_enter(ctx)
    netero.on_enter(ctx)
    out_g = gojo.render(ctx)
    out_n = netero.render(ctx)
    assert out_g.shape == frame.shape and out_g.dtype == np.uint8
    assert out_n.shape == frame.shape and out_n.dtype == np.uint8
    assert float(out_n[mask < 0.01, 2].mean()) > float(out_n[mask < 0.01, 0].mean()) + 40.0
