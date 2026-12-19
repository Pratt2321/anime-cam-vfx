"""Gojo Domain Expansion effect: swirling segmented cosmic void behind the user."""

from __future__ import annotations

import math

import cv2
import numpy as np

from vfx.config import GojoEffectConfig
from vfx.effects.base import BaseEffect, EffectContext, MaskSmoother, load_cover_background


class GojoDomainEffect(BaseEffect):
    """Replaces the segmented background with an animated swirling Infinite Void vortex."""

    name = "gojo"

    def __init__(self, config: GojoEffectConfig | None = None, seed: int = 7) -> None:
        self.config = config or GojoEffectConfig()
        self._mask_smoother = MaskSmoother(
            ema_alpha=self.config.mask_ema_alpha,
            feather_px=self.config.mask_feather_px,
        )
        self._rng = np.random.default_rng(seed)
        self._cached_size: tuple[int, int] | None = None  # (W, H) full frame
        self._grid_r: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._grid_theta: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._grid_log_r: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._star_angles = self._rng.uniform(0.0, 2.0 * math.pi, size=self.config.star_count).astype(np.float32)
        self._star_radii = self._rng.uniform(0.10, 1.30, size=self.config.star_count).astype(np.float32)
        self._star_speeds = self._rng.uniform(0.35, 1.25, size=self.config.star_count).astype(np.float32)
        self._star_sizes = self._rng.integers(1, 3, size=self.config.star_count)
        self._star_bright = self._rng.uniform(0.55, 1.0, size=self.config.star_count).astype(np.float32)
        self._rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        self._erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._bg_image_cache: np.ndarray | None = None
        self._bg_image_size: tuple[int, int] | None = None

    def _get_image_background(self, width: int, height: int) -> np.ndarray | None:
        if not self.config.use_background_image or self.config.background_image_path is None:
            return None
        if self._bg_image_size == (width, height) and self._bg_image_cache is not None:
            return self._bg_image_cache
        loaded = load_cover_background(self.config.background_image_path, width, height)
        self._bg_image_size = (width, height)
        self._bg_image_cache = loaded
        return loaded

    def _render_image_void(self, base_bgr: np.ndarray, width: int, height: int, elapsed: float) -> np.ndarray:
        # Subtle breathing zoom + gentle vortex tilt so the black hole feels alive.
        zoom = 1.07 + 0.035 * math.sin(elapsed * 0.95)
        angle_deg = 2.0 * math.sin(elapsed * 0.55)
        mat = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), angle_deg, zoom)
        bg = cv2.warpAffine(
            base_bgr,
            mat,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return self._add_warp_stars(bg, width, height, elapsed)

    def _ensure_grids(self, width: int, height: int) -> None:
        if self._cached_size == (width, height):
            return
        self._cached_size = (width, height)
        rw = max(64, int(round(width * self.config.render_scale)))
        rh = max(36, int(round(height * self.config.render_scale)))

        aspect = float(width) / float(max(height, 1))
        xs = np.linspace(-aspect, aspect, rw, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, rh, dtype=np.float32)
        xv, yv = np.meshgrid(xs, ys)

        r = np.sqrt(xv * xv + yv * yv)
        self._grid_r = r
        self._grid_theta = np.arctan2(yv, xv)
        self._grid_log_r = np.log(r + 0.06)

    def on_enter(self, ctx: EffectContext) -> None:
        self._mask_smoother.reset()
        h, w = ctx.frame_bgr.shape[:2]
        self._ensure_grids(w, h)

    def reset(self) -> None:
        self._mask_smoother.reset()

    def _render_void_background(self, width: int, height: int, elapsed: float) -> np.ndarray:
        self._ensure_grids(width, height)
        t = elapsed * self.config.swirl_speed
        r = self._grid_r
        theta = self._grid_theta
        log_r = self._grid_log_r

        # Layered logarithmic spiral filaments for a deep swirling Infinite Void vortex.
        swirl_a = np.sin(6.0 * theta - 5.4 * log_r - 2.2 * t)
        swirl_b = np.sin(11.0 * theta - 7.8 * log_r + 1.55 * t)
        swirl_c = np.cos(3.0 * theta + 6.2 * log_r - 1.05 * t)
        fine_streak = np.sin(19.0 * theta - 12.0 * log_r - 3.1 * t)

        ribbon = np.clip(0.5 + 0.5 * (0.48 * swirl_a + 0.32 * swirl_b + 0.20 * swirl_c), 0.0, 1.0)
        filament = np.clip((0.5 + 0.5 * fine_streak), 0.0, 1.0) ** 4.0

        # Pulsing horizon ring and tight dark singularity behind the user.
        ring_radius = 0.54 + 0.03 * math.sin(t * 2.1)
        horizon_ring = np.exp(-((r - ring_radius) ** 2) / 0.016).astype(np.float32)
        outer_halo = np.exp(-((r - ring_radius) ** 2) / 0.095).astype(np.float32)
        ring_waves = 0.5 + 0.5 * np.sin(12.0 * log_r - 3.8 * t)

        # BGR palette: abyssal black-indigo, royal blue-violet, electric icy blue, crisp white core.
        nebula = (ribbon ** 2.4) * 0.85 + ring_waves * 0.14
        violet_glow = np.clip(0.5 + 0.5 * swirl_c, 0.0, 1.0) * (ribbon ** 1.4) * 0.75
        ice_highlight = np.clip(filament * ribbon * 1.4 + horizon_ring * 0.95, 0.0, 1.6)
        radial_vignette = np.clip(1.08 - 0.32 * r, 0.28, 1.0)

        b_ch = (
            14.0
            + nebula * 165.0
            + violet_glow * 120.0
            + outer_halo * 95.0
            + ice_highlight * 170.0
        ) * radial_vignette
        g_ch = (
            4.0
            + nebula * 58.0
            + violet_glow * 24.0
            + outer_halo * 38.0
            + ice_highlight * 122.0
        ) * radial_vignette
        r_ch = (
            10.0
            + nebula * 78.0
            + violet_glow * 112.0
            + outer_halo * 56.0
            + ice_highlight * 138.0
        ) * radial_vignette

        # Deepen inner singularity so the bright halo frames the user cleanly.
        void_suppress = 1.0 - 0.78 * np.exp(-(r * r) / 0.048)
        low_bgr = np.stack([b_ch, g_ch, r_ch], axis=-1) * void_suppress[..., None]
        low_bgr = np.clip(low_bgr, 0.0, 255.0).astype(np.uint8)
        bg = cv2.resize(low_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
        return self._add_warp_stars(bg, width, height, elapsed)

    def _add_warp_stars(self, bg: np.ndarray, width: int, height: int, elapsed: float) -> np.ndarray:
        # Additive glowing warp streaks radiating outward (never darken bright regions).
        star_layer = np.zeros_like(bg)
        cx, cy = width * 0.5, height * 0.5
        max_dim = max(width, height) * 0.70
        base_rad = ((self._star_radii + elapsed * 0.34 * self._star_speeds) % 1.25) + 0.08
        angle_twist = self._star_angles + 0.30 * np.log(base_rad + 0.12) - 0.22 * elapsed
        cos_a = np.cos(angle_twist)
        sin_a = np.sin(angle_twist)

        for i in range(self.config.star_count):
            rad = float(base_rad[i])
            fade_in = float(np.clip((rad - 0.10) / 0.25, 0.0, 1.0))
            if fade_in <= 0.05:
                continue
            tail_rad = max(0.06, rad - 0.052 * float(self._star_speeds[i]))
            x1 = int(cx + cos_a[i] * rad * max_dim)
            y1 = int(cy + sin_a[i] * rad * max_dim)
            if not (0 <= x1 < width and 0 <= y1 < height):
                continue
            x0 = int(cx + cos_a[i] * tail_rad * max_dim)
            y0 = int(cy + sin_a[i] * tail_rad * max_dim)
            b_val = float(self._star_bright[i]) * fade_in
            # Pure icy blue / lavender-white additive starlight (BGR).
            if i % 3 == 0:
                color = (int(255 * b_val), int(215 * b_val), int(235 * b_val))
            elif i % 3 == 1:
                color = (int(255 * b_val), int(185 * b_val), int(125 * b_val))
            else:
                color = (int(240 * b_val), int(225 * b_val), int(255 * b_val))
            cv2.line(star_layer, (x0, y0), (x1, y1), color, int(self._star_sizes[i]), cv2.LINE_AA)

        return cv2.add(bg, star_layer)

    def render(self, ctx: EffectContext) -> np.ndarray:
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]
        mask = self._mask_smoother.process(ctx.person_mask)
        self._ensure_grids(w, h)
        base_img = self._get_image_background(w, h)
        if base_img is not None:
            void_bg = self._render_image_void(base_img, w, h, ctx.elapsed)
        else:
            void_bg = self._render_void_background(w, h, ctx.elapsed)

        # Smooth radial Domain Expansion wipe-in during entry.
        expand_dur = max(self.config.expand_duration_seconds, 1e-4)
        progress = float(np.clip(ctx.elapsed / expand_dur, 0.0, 1.0))
        eased = 1.0 - (1.0 - progress) ** 3

        if progress < 0.999:
            max_radius = float(np.max(self._grid_r)) * 1.15
            cur_radius = eased * max_radius
            domain_alpha_low = np.clip((cur_radius - self._grid_r) / 0.16, 0.0, 1.0)
            domain_alpha = cv2.resize(domain_alpha_low, (w, h), interpolation=cv2.INTER_LINEAR)
            bg = (
                void_bg.astype(np.float32) * domain_alpha[..., None]
                + frame.astype(np.float32) * (1.0 - domain_alpha[..., None])
            )
        else:
            bg = void_bg.astype(np.float32)

        # Electric blue-violet rim halo along the silhouette boundary.
        mask_u8 = (mask * 255.0).astype(np.uint8)
        dilated = cv2.dilate(mask_u8, self._rim_kernel).astype(np.float32) / 255.0
        eroded = cv2.erode(mask_u8, self._erode_kernel).astype(np.float32) / 255.0
        rim = np.clip(dilated - eroded, 0.0, 1.0)
        rim = cv2.GaussianBlur(rim, (19, 19), 0)
        rim_strength = self.config.rim_glow_strength * (0.45 + 0.55 * eased)
        rim_color = np.array([255.0, 185.0, 145.0], dtype=np.float32)  # BGR icy blue-white
        bg = bg + rim[..., None] * rim_color * (rim_strength * 0.72)

        # Subtle cool cosmic color lift on foreground person to integrate with the void.
        fg = frame.astype(np.float32)
        fg_tinted = fg * np.array([1.07, 0.98, 0.96], dtype=np.float32)
        fg_tinted = fg_tinted + rim[..., None] * rim_color * (rim_strength * 0.22)

        alpha = mask[..., None]
        composited = fg_tinted * alpha + bg * (1.0 - alpha)
        return np.clip(composited, 0.0, 255.0).astype(np.uint8)
