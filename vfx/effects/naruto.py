"""Naruto Shadow Clone (Kage Bunshin) effect: stackable clones + anime smoke bursts."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from vfx.config import NarutoEffectConfig
from vfx.effects.base import BaseEffect, EffectContext, MaskSmoother


@dataclass(frozen=True)
class CloneSlot:
    """Layout and animation metadata for one shadow clone position."""

    offset_x_frac: float  # Horizontal shift relative to person centroid (fraction of width)
    scale: float          # Height/width scale anchored at frame bottom
    mirror: bool          # Flip clone horizontally for symmetrical ninja flanking
    delay_frames: int     # Slight lag so clones react with a lively ripple
    depth: int            # Higher depth renders farther behind the real user
    opacity: float        # Mild opacity lift gives subtle chakra depth


@dataclass
class SmokePuff:
    """Single expanding anime smoke cloud particle drawn during clone summoning."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float
    growth_rate: float
    age: float
    max_age: float
    shade: int  # 205..245 BGR lightness


@dataclass
class ActiveClone:
    """Live state of one summoned shadow clone."""

    slot: CloneSlot
    spawn_time: float
    puffs: list[SmokePuff]


# Alternating flanking V-formation behind the real user (drawn farthest-first).
_DEFAULT_SLOTS: tuple[CloneSlot, ...] = (
    CloneSlot(offset_x_frac=-0.27, scale=0.94, mirror=True, delay_frames=3, depth=1, opacity=0.97),
    CloneSlot(offset_x_frac=0.27, scale=0.94, mirror=False, delay_frames=5, depth=1, opacity=0.97),
    CloneSlot(offset_x_frac=-0.43, scale=0.84, mirror=False, delay_frames=8, depth=2, opacity=0.93),
    CloneSlot(offset_x_frac=0.43, scale=0.84, mirror=True, delay_frames=11, depth=2, opacity=0.93),
    CloneSlot(offset_x_frac=-0.16, scale=0.78, mirror=True, delay_frames=14, depth=3, opacity=0.90),
    CloneSlot(offset_x_frac=0.16, scale=0.78, mirror=False, delay_frames=17, depth=3, opacity=0.90),
)


class NarutoShadowCloneEffect(BaseEffect):
    """Summons stackable live copies of the segmented user with smoke-puff bursts."""

    name = "naruto"

    def __init__(self, config: NarutoEffectConfig | None = None, seed: int = 21) -> None:
        self.config = config or NarutoEffectConfig()
        self._mask_smoother = MaskSmoother(
            ema_alpha=self.config.mask_ema_alpha,
            feather_px=self.config.mask_feather_px,
        )
        self._rng = np.random.default_rng(seed)
        self._history: deque[tuple[np.ndarray, np.ndarray, float]] = deque(
            maxlen=max(4, self.config.max_history_frames)
        )
        self._clones: list[ActiveClone] = []
        self._last_centroid_x: float = 0.5

    @property
    def clone_count(self) -> int:
        """Number of summoned clones (total people on screen = clone_count + 1)."""
        return len(self._clones)

    def _compute_centroid_x(self, mask: np.ndarray) -> float:
        h, w = mask.shape[:2]
        col_weights = np.sum(mask, axis=0)
        total = float(np.sum(col_weights))
        if total < 25.0:
            return self._last_centroid_x
        xs = np.arange(w, dtype=np.float32)
        cx_frac = float(np.sum(col_weights * xs) / (total * max(w, 1)))
        self._last_centroid_x = float(np.clip(cx_frac, 0.22, 0.78))
        return self._last_centroid_x

    def _clone_anchor_xy(self, slot: CloneSlot, centroid_x_frac: float, width: int, height: int) -> tuple[float, float]:
        raw_x = (centroid_x_frac + slot.offset_x_frac) * width
        margin_x = width * 0.11
        return float(np.clip(raw_x, margin_x, width - margin_x)), float(height * 0.62)

    def _spawn_smoke_puffs(self, cx: float, cy: float, width: int, height: int, scale: float) -> list[SmokePuff]:
        puffs: list[SmokePuff] = []
        base_r = min(width, height) * 0.068 * scale
        for i in range(self.config.smoke_puff_count):
            angle = float(self._rng.uniform(0.0, 2.0 * math.pi))
            radial = float(self._rng.uniform(0.0, base_r * 1.45))
            speed = float(self._rng.uniform(0.28, 1.05)) * min(width, height) * 0.19 * scale
            sx = cx + math.cos(angle) * radial * 0.95
            sy = cy + math.sin(angle) * radial * 1.35 + float(self._rng.uniform(-0.08, 0.12)) * height
            puffs.append(
                SmokePuff(
                    x=sx,
                    y=sy,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed * 0.75 - float(self._rng.uniform(0.04, 0.14)) * height,
                    radius=base_r * float(self._rng.uniform(0.55, 1.25)),
                    growth_rate=base_r * float(self._rng.uniform(1.15, 2.15)),
                    age=0.0,
                    max_age=self.config.smoke_duration_seconds * float(self._rng.uniform(0.75, 1.15)),
                    shade=int(self._rng.integers(208, 248)),
                )
            )
        return puffs

    def _summon_next_clone(self, ctx: EffectContext, mask: np.ndarray) -> None:
        max_allowed = min(self.config.max_clones, len(_DEFAULT_SLOTS))
        if len(self._clones) >= max_allowed:
            # At cap, replay smoke puff bursts on existing clones for feedback without over-cluttering.
            h, w = ctx.frame_bgr.shape[:2]
            cx_frac = self._compute_centroid_x(mask)
            for clone in self._clones[-2:]:
                px, py = self._clone_anchor_xy(clone.slot, cx_frac, w, h)
                clone.puffs = self._spawn_smoke_puffs(px, py, w, h, clone.slot.scale)
            return

        h, w = ctx.frame_bgr.shape[:2]
        cx_frac = self._compute_centroid_x(mask)
        slot = _DEFAULT_SLOTS[len(self._clones)]
        px, py = self._clone_anchor_xy(slot, cx_frac, w, h)
        self._clones.append(
            ActiveClone(
                slot=slot,
                spawn_time=ctx.timestamp,
                puffs=self._spawn_smoke_puffs(px, py, w, h, slot.scale),
            )
        )

    def on_enter(self, ctx: EffectContext) -> None:
        self._mask_smoother.reset()
        self._history.clear()
        self._clones.clear()
        mask = self._mask_smoother.process(ctx.person_mask)
        cx_frac = self._compute_centroid_x(mask)
        self._history.append((ctx.frame_bgr.copy(), mask.copy(), cx_frac))
        self._summon_next_clone(ctx, mask)

    def on_retrigger(self, ctx: EffectContext) -> None:
        mask = self._mask_smoother.process(ctx.person_mask)
        self._summon_next_clone(ctx, mask)

    def reset(self) -> None:
        self._mask_smoother.reset()
        self._history.clear()
        self._clones.clear()

    def _get_delayed_snapshot(self, delay_frames: int) -> tuple[np.ndarray, np.ndarray, float]:
        if not self._history:
            raise RuntimeError("NarutoShadowCloneEffect history buffer is empty.")
        idx = max(0, len(self._history) - 1 - max(0, delay_frames))
        return self._history[idx]

    @staticmethod
    def _composite_person_layer(
        canvas: np.ndarray,
        person_bgr: np.ndarray,
        person_mask: np.ndarray,
        shift_x: int,
        scale: float,
        mirror: bool,
        opacity: float,
        tint_bgr: tuple[float, float, float],
    ) -> None:
        h, w = canvas.shape[:2]
        src_bgr = cv2.flip(person_bgr, 1) if mirror else person_bgr
        src_mask = cv2.flip(person_mask, 1) if mirror else person_mask

        # Resize around bottom-center anchor so clone shoulders rest naturally at the frame bottom.
        nw = max(2, int(round(w * scale)))
        nh = max(2, int(round(h * scale)))
        scaled_bgr = cv2.resize(src_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        scaled_mask = cv2.resize(src_mask, (nw, nh), interpolation=cv2.INTER_LINEAR)

        # Horizontal destination center follows source center + requested shift.
        dst_x0 = int(round((w - nw) * 0.5)) + shift_x
        dst_y0 = h - nh
        dst_x1 = dst_x0 + nw
        dst_y1 = dst_y0 + nh

        # Intersect destination rect with canvas bounds.
        ix0 = max(0, dst_x0)
        iy0 = max(0, dst_y0)
        ix1 = min(w, dst_x1)
        iy1 = min(h, dst_y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return

        sx0 = ix0 - dst_x0
        sy0 = iy0 - dst_y0
        sx1 = sx0 + (ix1 - ix0)
        sy1 = sy0 + (iy1 - iy0)

        fg_roi = scaled_bgr[sy0:sy1, sx0:sx1].astype(np.float32) * np.array(tint_bgr, dtype=np.float32)
        alpha = (scaled_mask[sy0:sy1, sx0:sx1] * float(opacity))[..., None]
        bg_roi = canvas[iy0:iy1, ix0:ix1].astype(np.float32)
        canvas[iy0:iy1, ix0:ix1] = np.clip(fg_roi * alpha + bg_roi * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _update_and_draw_puffs(canvas: np.ndarray, clone: ActiveClone, dt: float) -> None:
        if not clone.puffs:
            return
        h, w = canvas.shape[:2]
        step = float(np.clip(dt, 0.0, 0.1))

        alive: list[SmokePuff] = []
        # Draw smoke onto a small half-res layer for soft organic blending and high FPS.
        smoke_scale = 0.5
        sw, sh = max(2, int(w * smoke_scale)), max(2, int(h * smoke_scale))
        smoke_color = np.full((sh, sw, 3), 222, dtype=np.uint8)
        smoke_alpha = np.zeros((sh, sw), dtype=np.float32)

        for puff in clone.puffs:
            puff.age += step
            if puff.age >= puff.max_age:
                continue
            life = puff.age / max(puff.max_age, 1e-4)
            puff.x += puff.vx * step
            puff.y += puff.vy * step
            puff.vx *= max(0.0, 1.0 - 2.8 * step)
            puff.vy *= max(0.0, 1.0 - 2.1 * step)
            puff.radius += puff.growth_rate * step * (1.0 - 0.65 * life)

            px = int(round(puff.x * smoke_scale))
            py = int(round(puff.y * smoke_scale))
            pr = max(2, int(round(puff.radius * smoke_scale)))

            # Explosive anime poof: instant thick burst fading smoothly as puffs disperse.
            if life < 0.26:
                env = 0.82 + 0.18 * math.sin((life / 0.26) * (math.pi * 0.5))
            else:
                env = max(0.0, 1.0 - (life - 0.26) / 0.74) ** 1.4
            alpha_val = float(np.clip(env * 0.92, 0.0, 1.0))

            # Subtle anime smoke shadow base + bright puffy top highlight.
            shadow_c = (puff.shade - 32, puff.shade - 26, puff.shade - 22)
            light_c = (min(255, puff.shade + 8), min(255, puff.shade + 6), min(255, puff.shade + 4))
            cv2.circle(smoke_color, (px, py + max(1, pr // 7)), pr, shadow_c, -1, cv2.LINE_AA)
            cv2.circle(smoke_color, (px, py), max(1, int(pr * 0.90)), light_c, -1, cv2.LINE_AA)
            cv2.circle(smoke_alpha, (px, py), pr, alpha_val, -1, cv2.LINE_AA)
            alive.append(puff)

        clone.puffs = alive
        if float(smoke_alpha.max()) <= 1e-3:
            return

        smoke_color = cv2.GaussianBlur(smoke_color, (19, 19), 0)
        smoke_alpha = cv2.GaussianBlur(smoke_alpha, (21, 21), 0)
        full_color = cv2.resize(smoke_color, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        full_alpha = cv2.resize(smoke_alpha, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        blended = full_color * full_alpha + canvas.astype(np.float32) * (1.0 - full_alpha)
        np.copyto(canvas, np.clip(blended, 0.0, 255.0).astype(np.uint8))

    def render(self, ctx: EffectContext) -> np.ndarray:
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]
        live_mask = self._mask_smoother.process(ctx.person_mask)
        live_cx_frac = self._compute_centroid_x(live_mask)
        self._history.append((frame.copy(), live_mask.copy(), live_cx_frac))

        canvas = frame.copy()

        # Render farthest clones first so closer clones and real user overlap naturally.
        ordered_clones = sorted(self._clones, key=lambda c: c.slot.depth, reverse=True)
        for clone in ordered_clones:
            age = max(0.0, ctx.timestamp - clone.spawn_time)
            if age < self.config.pop_in_delay_seconds:
                continue

            pop_t = float(
                np.clip(
                    (age - self.config.pop_in_delay_seconds) / max(self.config.pop_in_duration_seconds, 1e-4),
                    0.0,
                    1.0,
                )
            )
            # Crisp spring-like pop-in bounce (0.86 -> 1.04 -> 1.0).
            if pop_t < 1.0:
                pop_scale = 0.86 + 0.14 * (1.0 - (1.0 - pop_t) ** 3) + 0.04 * math.sin(pop_t * math.pi)
            else:
                pop_scale = 1.0

            scale_now = clone.slot.scale * pop_scale
            src_frame, src_mask, src_cx_frac = self._get_delayed_snapshot(clone.slot.delay_frames)
            actual_cx_frac = (1.0 - src_cx_frac) if clone.slot.mirror else src_cx_frac
            scaled_cx_frac = 0.5 + (actual_cx_frac - 0.5) * scale_now
            desired_cx_frac = float(np.clip(live_cx_frac + clone.slot.offset_x_frac, 0.12, 0.88))
            shift_x = int(round((desired_cx_frac - scaled_cx_frac) * w))

            # Mild cool shadow tint differentiates clones slightly from the real foreground you.
            cool_tint = (1.04, 1.00, 0.95)
            self._composite_person_layer(
                canvas=canvas,
                person_bgr=src_frame,
                person_mask=src_mask,
                shift_x=shift_x,
                scale=scale_now,
                mirror=clone.slot.mirror,
                opacity=clone.slot.opacity * min(1.0, 0.55 + 0.45 * pop_t),
                tint_bgr=cool_tint,
            )

        # Keep the real live user razor-sharp in front of every clone.
        self._composite_person_layer(
            canvas=canvas,
            person_bgr=frame,
            person_mask=live_mask,
            shift_x=0,
            scale=1.0,
            mirror=False,
            opacity=1.0,
            tint_bgr=(1.0, 1.0, 1.0),
        )

        # Render anime poof smoke puffs over newly spawned clones.
        for clone in self._clones:
            self._update_and_draw_puffs(canvas, clone, ctx.dt)

        return canvas
