"""Itachi crow-genjutsu effect: silhouette fade-out + outward-flying procedural crows."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from vfx.config import ItachiEffectConfig
from vfx.effects.base import BaseEffect, EffectContext, MaskSmoother


@dataclass
class CrowParticle:
    """Single procedural animated crow with flapping wings and drift."""

    x: float
    y: float
    vx: float
    vy: float
    ax: float
    ay: float
    scale: float
    growth_rate: float
    wing_phase: float
    flap_freq: float
    age: float
    max_age: float
    curve_bias: float
    darkness: int  # 8..28 BGR shade
    is_feather: bool = False


class ItachiCrowFadeEffect(BaseEffect):
    """Fades the user silhouette into a clean empty background as procedural crows burst outward."""

    name = "itachi"

    def __init__(self, config: ItachiEffectConfig | None = None, seed: int = 13) -> None:
        self.config = config or ItachiEffectConfig()
        self._mask_smoother = MaskSmoother(
            ema_alpha=self.config.mask_ema_alpha,
            feather_px=self.config.mask_feather_px,
        )
        self._rng = np.random.default_rng(seed)
        self._crows: list[CrowParticle] = []
        self._dissolve_noise: np.ndarray | None = None
        self._noise_size: tuple[int, int] | None = None
        self._fallback_bg: np.ndarray | None = None
        self._secondary_spawned: bool = False
        self._last_ambient_spawn: float = 0.0
        self._anchor_center: tuple[float, float] = (0.5, 0.52)

    def _ensure_dissolve_noise(self, width: int, height: int) -> np.ndarray:
        if self._dissolve_noise is not None and self._noise_size == (width, height):
            return self._dissolve_noise
        self._noise_size = (width, height)
        # Multi-scale organic cloud noise so the silhouette breaks apart patchily into crows.
        coarse = self._rng.random((max(8, height // 42), max(8, width // 42)), dtype=np.float32)
        fine = self._rng.random((max(16, height // 14), max(16, width // 14)), dtype=np.float32)
        coarse_up = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        fine_up = cv2.resize(fine, (width, height), interpolation=cv2.INTER_LINEAR)
        noise = 0.65 * coarse_up + 0.35 * fine_up
        noise = (noise - noise.min()) / max(float(noise.max() - noise.min()), 1e-6)
        self._dissolve_noise = np.clip(noise, 0.0, 1.0)
        return self._dissolve_noise

    def _build_fallback_bg(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Create a moody fallback background if the user has not captured one with 'b'."""
        blurred = cv2.GaussianBlur(frame_bgr, (51, 51), 0).astype(np.float32)
        darkened = blurred * np.array([0.28, 0.24, 0.36], dtype=np.float32)
        return np.clip(darkened, 0.0, 255.0).astype(np.uint8)

    def _sample_spawn_points(
        self,
        mask: np.ndarray,
        count: int,
    ) -> tuple[np.ndarray, float, float]:
        """Sample spawn positions inside the person silhouette (or fallback center ellipse)."""
        h, w = mask.shape[:2]
        ys, xs = np.where(mask > 0.42)
        if len(xs) >= 40:
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            self._anchor_center = (cx / max(w, 1), cy / max(h, 1))
            indices = self._rng.integers(0, len(xs), size=count)
            pts = np.stack([xs[indices].astype(np.float32), ys[indices].astype(np.float32)], axis=1)
            return pts, cx, cy

        cx = self._anchor_center[0] * w
        cy = self._anchor_center[1] * h
        angles = self._rng.uniform(0.0, 2.0 * math.pi, size=count)
        rad_x = self._rng.uniform(0.02, 0.14, size=count) * w
        rad_y = self._rng.uniform(0.02, 0.26, size=count) * h
        pts = np.stack([cx + np.cos(angles) * rad_x, cy + np.sin(angles) * rad_y], axis=1).astype(np.float32)
        return pts, cx, cy

    def _spawn_burst(self, mask: np.ndarray, count: int, speed_scale: float = 1.0) -> None:
        h, w = mask.shape[:2]
        diag = math.hypot(w, h)
        pts, cx, cy = self._sample_spawn_points(mask, count)

        for i in range(count):
            if len(self._crows) >= self.config.max_crows:
                break
            sx, sy = float(pts[i, 0]), float(pts[i, 1])
            dx = sx - cx
            dy = sy - cy
            base_angle = math.atan2(dy, dx) if (abs(dx) + abs(dy) > 4.0) else float(self._rng.uniform(0.0, 2.0 * math.pi))
            angle = base_angle + float(self._rng.uniform(-0.38, 0.38))
            speed = float(self._rng.uniform(0.24, 0.56)) * diag * speed_scale
            is_feather = (i % 6 == 0)

            self._crows.append(
                CrowParticle(
                    x=sx,
                    y=sy,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed - 0.06 * diag * speed_scale,
                    ax=math.cos(angle) * speed * 0.65,
                    ay=math.sin(angle) * speed * 0.55 - 0.04 * diag,
                    scale=float(self._rng.uniform(0.55, 1.35)) if not is_feather else float(self._rng.uniform(0.35, 0.7)),
                    growth_rate=float(self._rng.uniform(0.85, 1.65)),
                    wing_phase=float(self._rng.uniform(0.0, 2.0 * math.pi)),
                    flap_freq=float(self._rng.uniform(11.0, 18.0)),
                    age=0.0,
                    max_age=float(self._rng.uniform(1.35, 2.55)),
                    curve_bias=float(self._rng.uniform(-1.3, 1.3)),
                    darkness=int(self._rng.integers(8, 28)),
                    is_feather=is_feather,
                )
            )

    def on_enter(self, ctx: EffectContext) -> None:
        self._mask_smoother.reset()
        self._crows.clear()
        self._secondary_spawned = False
        self._last_ambient_spawn = ctx.elapsed
        h, w = ctx.frame_bgr.shape[:2]
        self._ensure_dissolve_noise(w, h)
        self._fallback_bg = self._build_fallback_bg(ctx.frame_bgr)
        mask = self._mask_smoother.process(ctx.person_mask)
        self._spawn_burst(mask, self.config.crow_burst_count, speed_scale=1.0)

    def reset(self) -> None:
        self._mask_smoother.reset()
        self._crows.clear()
        self._fallback_bg = None
        self._secondary_spawned = False
        self._last_ambient_spawn = 0.0

    def _update_crows(self, dt: float, width: int, height: int) -> None:
        step = float(np.clip(dt, 0.0, 0.1))
        if step <= 0.0:
            return
        margin = max(width, height) * 0.22
        survivors: list[CrowParticle] = []
        for crow in self._crows:
            crow.age += step
            if crow.age >= crow.max_age:
                continue
            # Slight perpendicular curve gives crows a natural swirling flight path.
            vx_prev, vy_prev = crow.vx, crow.vy
            crow.vx += (crow.ax - crow.curve_bias * vy_prev * 0.28) * step
            crow.vy += (crow.ay + crow.curve_bias * vx_prev * 0.28) * step
            crow.x += crow.vx * step
            crow.y += crow.vy * step
            crow.scale += crow.growth_rate * step
            crow.wing_phase += crow.flap_freq * step
            if -margin <= crow.x <= width + margin and -margin <= crow.y <= height + margin:
                survivors.append(crow)
        self._crows = survivors

    @staticmethod
    def _draw_crow(canvas: np.ndarray, crow: CrowParticle) -> None:
        angle = math.atan2(crow.vy, crow.vx)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        scale = crow.scale * 15.0

        def xform(local_pts: list[tuple[float, float]]) -> np.ndarray:
            arr = np.empty((len(local_pts), 2), dtype=np.int32)
            for idx, (lx, ly) in enumerate(local_pts):
                px = lx * scale
                py = ly * scale
                arr[idx, 0] = int(round(crow.x + px * cos_a - py * sin_a))
                arr[idx, 1] = int(round(crow.y + px * sin_a + py * cos_a))
            return arr

        body_color = (crow.darkness + 4, crow.darkness, crow.darkness + 2)
        sheen_color = (crow.darkness + 22, crow.darkness + 16, crow.darkness + 30)

        if crow.is_feather:
            feather_pts = xform([
                (1.15, 0.0),
                (0.45, -0.22),
                (-0.45, -0.18),
                (-1.25, 0.02),
                (-0.40, 0.20),
                (0.40, 0.14),
            ])
            cv2.fillPoly(canvas, [feather_pts], body_color, cv2.LINE_AA)
            return

        # Sleek crow silhouette with tapered beak and fanned wedge tail.
        body = xform([
            (1.22, 0.0),    # beak tip
            (0.76, -0.11),  # upper beak base
            (0.56, -0.19),  # crown
            (0.18, -0.23),  # upper shoulder
            (-0.42, -0.14), # rump
            (-1.18, -0.34), # tail top edge
            (-1.08, 0.0),   # tail center notch
            (-1.18, 0.34),  # tail bottom edge
            (-0.42, 0.14),
            (0.18, 0.23),
            (0.56, 0.19),
            (0.76, 0.11),
        ])

        # Organic swept feathered wings with tapered pointed primaries.
        flap = math.sin(crow.wing_phase)
        wing_span = 2.15 * (0.45 + 0.55 * abs(flap))
        wrist_x = 0.08 + 0.22 * flap
        tip_x = -0.95 - 0.42 * (1.0 - abs(flap))
        wing_arch = 0.55 * flap

        def make_wing(side: float) -> np.ndarray:
            return xform([
                (0.32, side * 0.10),                                # front wing root
                (wrist_x + 0.18, side * (wing_span * 0.46) + side * wing_arch * 0.22),  # leading curve
                (wrist_x - 0.08, side * (wing_span * 0.80) + side * wing_arch * 0.40),  # wrist bend
                (tip_x - 0.18, side * (wing_span * 1.04) + side * wing_arch * 0.55),    # outer primary tip
                (tip_x + 0.08, side * (wing_span * 0.82) + side * wing_arch * 0.42),    # primary notch 1
                (tip_x - 0.10, side * (wing_span * 0.72) + side * wing_arch * 0.35),    # primary tip 2
                (tip_x + 0.22, side * (wing_span * 0.54) + side * wing_arch * 0.24),    # trailing scallop
                (-0.34, side * (wing_span * 0.32) + side * wing_arch * 0.10),           # inner secondaries
                (-0.40, side * 0.11),                               # rear wing root
            ])

        upper_wing = make_wing(-1.0)
        lower_wing = make_wing(1.0)

        cv2.fillPoly(canvas, [upper_wing], body_color, cv2.LINE_AA)
        cv2.fillPoly(canvas, [lower_wing], body_color, cv2.LINE_AA)
        cv2.fillPoly(canvas, [body], body_color, cv2.LINE_AA)
        # Faint feather sheen along outer leading edges only (never crossing the body).
        cv2.polylines(canvas, [upper_wing[1:4], lower_wing[1:4]], False, sheen_color, 1, cv2.LINE_AA)

        # Subtle crimson glint for larger foreground crows only.
        if scale >= 24.0:
            eye_pt = xform([(0.62, -0.07)])[0]
            cv2.circle(canvas, (int(eye_pt[0]), int(eye_pt[1])), max(1, int(scale * 0.045)), (24, 18, 200), -1, cv2.LINE_AA)

    def _apply_crimson_vignette(self, canvas: np.ndarray, strength: float) -> np.ndarray:
        if strength <= 1e-3:
            return canvas
        h, w = canvas.shape[:2]
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        xv, yv = np.meshgrid(xs, ys)
        edge = np.clip((xv * xv + yv * yv - 0.35) / 1.45, 0.0, 1.0)
        tint = np.array([18.0, 10.0, 96.0], dtype=np.float32)  # Dark crimson BGR
        alpha = (edge * strength * 0.42)[..., None]
        out = canvas.astype(np.float32) * (1.0 - alpha) + tint * alpha
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def render(self, ctx: EffectContext) -> np.ndarray:
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]
        mask = self._mask_smoother.process(ctx.person_mask)
        noise = self._ensure_dissolve_noise(w, h)

        if ctx.clean_background_bgr is not None:
            empty_bg = ctx.clean_background_bgr
            if empty_bg.shape[:2] != (h, w):
                empty_bg = cv2.resize(empty_bg, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            if self._fallback_bg is None or self._fallback_bg.shape[:2] != (h, w):
                self._fallback_bg = self._build_fallback_bg(frame)
            empty_bg = self._fallback_bg

        # Spawn follow-up crow wave and sparse ambient stragglers for ongoing depth.
        if not self._secondary_spawned and ctx.elapsed >= self.config.secondary_burst_delay:
            self._secondary_spawned = True
            self._spawn_burst(mask, self.config.secondary_burst_count, speed_scale=1.18)

        if ctx.elapsed - self._last_ambient_spawn >= self.config.ambient_crow_interval:
            self._last_ambient_spawn = ctx.elapsed
            if len(self._crows) < self.config.max_crows:
                self._spawn_burst(mask, 2, speed_scale=0.82)

        # Dissolve silhouette smoothly from 1.0 -> 0.0 into empty background.
        fade_dur = max(self.config.fade_duration_seconds, 1e-4)
        fade_t = float(np.clip(ctx.elapsed / fade_dur, 0.0, 1.0))
        eased = fade_t * fade_t * (3.0 - 2.0 * fade_t)

        # Noise-driven organic edge dissolve so the silhouette scatters unevenly.
        dissolve_gate = np.clip(((noise - (eased * 1.38 - 0.19)) / 0.28), 0.0, 1.0)
        silhouette_visibility = mask * dissolve_gate * (1.0 - eased)

        # Darken disappearing silhouette slightly like dissolving shadow/feathers.
        shadow_darken = 1.0 - 0.72 * eased
        fg = frame.astype(np.float32) * shadow_darken
        bg = empty_bg.astype(np.float32)

        vis = silhouette_visibility[..., None]
        composited = fg * vis + bg * (1.0 - vis)

        # Brief deep-crimson dissolve rim at peak fade (blended so light walls never turn pink).
        peak_env = math.sin(fade_t * math.pi)
        if peak_env > 0.02:
            edge_band = np.clip(mask * (1.0 - dissolve_gate) * dissolve_gate * 4.0, 0.0, 1.0)
            edge_alpha = (edge_band * (0.78 * peak_env))[..., None]
            crimson = np.array([18.0, 10.0, 165.0], dtype=np.float32)
            composited = composited * (1.0 - edge_alpha) + crimson * edge_alpha

        canvas = np.clip(composited, 0.0, 255.0).astype(np.uint8)

        # Subtle genjutsu crimson vignette strongest during the crow burst, softening afterward.
        vignette_strength = max(0.28, 1.0 - 0.55 * fade_t)
        canvas = self._apply_crimson_vignette(canvas, vignette_strength)

        self._update_crows(ctx.dt, w, h)
        # Draw smaller distant crows first, larger close crows on top.
        for crow in sorted(self._crows, key=lambda c: c.scale):
            self._draw_crow(canvas, crow)

        return canvas
