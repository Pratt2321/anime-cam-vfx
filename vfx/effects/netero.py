"""Netero 100-Type Guanyin Bodhisattva effect: golden statue + mandala + divine aura."""

from __future__ import annotations

import math

import cv2
import numpy as np

from vfx.config import NeteroEffectConfig
from vfx.effects.base import BaseEffect, EffectContext, MaskSmoother, load_cover_background


class NeteroGuanyinEffect(BaseEffect):
    """Summons a colossal golden multi-armed Guanyin Bodhisattva behind the user."""

    name = "netero"

    def __init__(self, config: NeteroEffectConfig | None = None, seed: int = 100) -> None:
        self.config = config or NeteroEffectConfig()
        self._mask_smoother = MaskSmoother(
            ema_alpha=self.config.mask_ema_alpha,
            feather_px=self.config.mask_feather_px,
        )
        self._rng = np.random.default_rng(seed)
        self._cached_size: tuple[int, int] | None = None
        self._sun_r: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._sun_theta: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        self._erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        n = self.config.mote_count
        self._mote_x = self._rng.uniform(0.05, 0.95, size=n).astype(np.float32)
        self._mote_y = self._rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        self._mote_speed = self._rng.uniform(0.06, 0.18, size=n).astype(np.float32)
        self._mote_phase = self._rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)
        self._mote_size = self._rng.integers(2, 5, size=n)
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

    def _render_image_background(self, base_bgr: np.ndarray, width: int, height: int, elapsed: float, rise: float) -> np.ndarray:
        # Punchy impact zoom-out on trigger settling into a slow divine breathing pulse.
        zoom = 1.04 + 0.09 * (1.0 - rise) + 0.020 * math.sin(elapsed * 0.9)
        pan_y = -0.012 * height * math.sin(elapsed * 0.65)
        mat = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), 0.0, zoom)
        mat[1, 2] += pan_y
        warped = cv2.warpAffine(
            base_bgr,
            mat,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        ).astype(np.float32)

        # Subtle warm golden aura pulse on the anime frame.
        pulse = 1.0 + 0.08 * math.sin(elapsed * 2.4)
        warped *= np.array([0.96, 1.01 * pulse, 1.06 * pulse], dtype=np.float32)
        return np.clip(warped, 0.0, 255.0).astype(np.uint8)

    def _ensure_grids(self, width: int, height: int) -> None:
        if self._cached_size == (width, height):
            return
        self._cached_size = (width, height)
        rw = max(80, width // 2)
        rh = max(45, height // 2)
        aspect = float(width) / float(max(height, 1))
        xs = np.linspace(-aspect, aspect, rw, dtype=np.float32)
        ys = np.linspace(-1.08, 0.92, rh, dtype=np.float32)  # Center aura slightly above middle
        xv, yv = np.meshgrid(xs, ys)
        self._sun_r = np.sqrt(xv * xv + yv * yv)
        self._sun_theta = np.arctan2(yv, xv)

    def on_enter(self, ctx: EffectContext) -> None:
        self._mask_smoother.reset()
        h, w = ctx.frame_bgr.shape[:2]
        self._ensure_grids(w, h)

    def reset(self) -> None:
        self._mask_smoother.reset()

    def _render_golden_sky(self, width: int, height: int, elapsed: float, rise: float) -> np.ndarray:
        self._ensure_grids(width, height)
        r = self._sun_r
        theta = self._sun_theta

        rays_a = 0.5 + 0.5 * np.sin(14.0 * theta + elapsed * 0.22)
        rays_b = 0.5 + 0.5 * np.cos(24.0 * theta - elapsed * 0.15)
        sunburst = (rays_a ** 2.6) * 0.68 + (rays_b ** 3.2) * 0.32
        core = np.exp(-(r * r) / 0.36).astype(np.float32)
        outer = np.clip(1.08 - 0.42 * r, 0.18, 1.0)

        intensity = np.clip((core * 0.95 + sunburst * 0.42 * outer) * (0.45 + 0.55 * rise), 0.0, 1.35)
        # Warm radiant gold / amber / blazing white-gold BGR palette.
        b_ch = 8.0 + intensity * 72.0 + (core ** 2.2) * 125.0
        g_ch = 26.0 + intensity * 168.0 + (core ** 1.8) * 65.0
        r_ch = 44.0 + intensity * 228.0 + core * 48.0

        low = np.clip(np.stack([b_ch, g_ch, r_ch], axis=-1), 0.0, 255.0).astype(np.uint8)
        return cv2.resize(low, (width, height), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _draw_mandala(canvas: np.ndarray, cx: int, cy: int, base_r: float, elapsed: float, scale: float) -> None:
        r_outer = int(base_r * 1.18 * scale)
        r_mid = int(base_r * 0.92 * scale)
        r_inner = int(base_r * 0.66 * scale)
        if r_inner < 10:
            return

        gold_bright = (95, 228, 255)
        gold_mid = (50, 190, 245)
        gold_soft = (40, 155, 215)

        cv2.circle(canvas, (cx, cy), r_outer, gold_mid, 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), int(r_outer * 0.94), gold_soft, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r_mid, gold_bright, 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r_inner, gold_mid, 2, cv2.LINE_AA)

        # Counter-rotating lotus petal arcs & spokes around the sacred halo.
        petal_count = 16
        rot1 = elapsed * 0.14
        for i in range(petal_count):
            ang = rot1 + i * (2.0 * math.pi / petal_count)
            x1 = int(cx + math.cos(ang) * r_inner)
            y1 = int(cy + math.sin(ang) * r_inner)
            x2 = int(cx + math.cos(ang) * r_outer)
            y2 = int(cy + math.sin(ang) * r_outer)
            cv2.line(canvas, (x1, y1), (x2, y2), gold_soft, 1, cv2.LINE_AA)

            tip_x = int(cx + math.cos(ang) * (r_outer * 1.07))
            tip_y = int(cy + math.sin(ang) * (r_outer * 1.07))
            left_x = int(cx + math.cos(ang - 0.14) * r_mid)
            left_y = int(cy + math.sin(ang - 0.14) * r_mid)
            right_x = int(cx + math.cos(ang + 0.14) * r_mid)
            right_y = int(cy + math.sin(ang + 0.14) * r_mid)
            petal = np.array([[left_x, left_y], [tip_x, tip_y], [right_x, right_y]], dtype=np.int32)
            cv2.polylines(canvas, [petal], False, gold_bright, 2, cv2.LINE_AA)

        rot2 = -elapsed * 0.22
        for i in range(12):
            ang = rot2 + i * (2.0 * math.pi / 12.0)
            px = int(cx + math.cos(ang) * ((r_mid + r_inner) * 0.5))
            py = int(cy + math.sin(ang) * ((r_mid + r_inner) * 0.5))
            cv2.circle(canvas, (px, py), max(3, int(base_r * 0.032 * scale)), gold_bright, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_hand_palm(canvas: np.ndarray, hx: float, hy: float, angle: float, size: float, fill_bgr: tuple[int, int, int], edge_bgr: tuple[int, int, int]) -> None:
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        def xf(pts: list[tuple[float, float]]) -> np.ndarray:
            arr = np.empty((len(pts), 2), dtype=np.int32)
            for idx, (lx, ly) in enumerate(pts):
                px, py = lx * size, ly * size
                arr[idx, 0] = int(round(hx + px * cos_a - py * sin_a))
                arr[idx, 1] = int(round(hy + px * sin_a + py * cos_a))
            return arr

        # Palm oriented outward along +x axis with 5 fanned Bodhisattva fingers.
        palm = xf([
            (-0.45, -0.34),
            (0.20, -0.44),
            (0.45, -0.26),
            (0.45, 0.26),
            (0.20, 0.44),
            (-0.45, 0.34),
        ])
        cv2.fillPoly(canvas, [palm], fill_bgr, cv2.LINE_AA)
        cv2.polylines(canvas, [palm], True, edge_bgr, 1, cv2.LINE_AA)

        finger_specs = [
            (-0.55, 0.78, 0.14),   # thumb
            (-0.24, 1.18, 0.11),   # index
            (0.00, 1.32, 0.11),    # middle
            (0.24, 1.16, 0.11),    # ring
            (0.46, 0.90, 0.095),   # pinky
        ]
        for ang_off, length, half_w in finger_specs:
            fa = angle + ang_off
            fx, fy = math.cos(fa), math.sin(fa)
            nx, ny = -fy, fx
            bx = hx + fx * (size * 0.28)
            by = hy + fy * (size * 0.28)
            tx = hx + fx * (size * length)
            ty = hy + fy * (size * length)
            poly = np.array([
                [int(round(bx + nx * size * half_w)), int(round(by + ny * size * half_w))],
                [int(round(tx + nx * size * half_w * 0.55)), int(round(ty + ny * size * half_w * 0.55))],
                [int(round(tx - nx * size * half_w * 0.55)), int(round(ty - ny * size * half_w * 0.55))],
                [int(round(bx - nx * size * half_w)), int(round(by - ny * size * half_w))],
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [poly], fill_bgr, cv2.LINE_AA)
            cv2.polylines(canvas, [poly], True, edge_bgr, 1, cv2.LINE_AA)

    def _draw_guanyin_statue(self, width: int, height: int, elapsed: float, rise: float) -> tuple[np.ndarray, np.ndarray]:
        """Draw the golden Bodhisattva silhouette + bloom layer on half-res for speed."""
        sw, sh = max(64, width // 2), max(36, height // 2)
        statue_rgb = np.zeros((sh, sw, 3), dtype=np.uint8)
        statue_alpha = np.zeros((sh, sw), dtype=np.float32)

        cx = int(sw * 0.5)
        float_y = math.sin(elapsed * 1.45) * (sh * 0.010)
        rise_shift = (1.0 - rise) * (sh * 0.34)
        base_cy = int(sh * 0.46 + float_y + rise_shift)
        unit = min(sw, sh)

        # Draw sacred mandala halo first on statue layer.
        self._draw_mandala(statue_rgb, cx, int(base_cy - unit * 0.04), unit * 0.42, elapsed, scale=0.45 + 0.55 * rise)
        mandala_mask = np.clip(np.max(statue_rgb, axis=-1).astype(np.float32) / 255.0 * 0.85, 0.0, 1.0)
        statue_alpha = np.maximum(statue_alpha, mandala_mask)

        fill_gold = (48, 198, 255)    # Rich molten gold BGR
        mid_gold = (34, 148, 224)     # Shaded bronze-gold for back arms
        edge_gold = (145, 245, 255)   # Radiant white-gold rim

        # Draw multi-armed fan symmetrically (back-outer arms first -> inner arms).
        pairs = max(3, self.config.arm_pairs)
        arm_spread = 0.25 + 0.75 * rise
        for side in (-1.0, 1.0):
            for i in range(pairs - 1, -1, -1):
                frac = i / max(pairs - 1, 1)  # 0=bottom horizontal, 1=high crown arc
                base_ang = (-0.16 + frac * 1.24) * arm_spread
                wave = math.sin(elapsed * 2.1 + i * 0.7) * 0.040
                ang = (math.pi - base_ang - wave) if side < 0 else (base_ang + wave)
                reach_1 = unit * (0.28 + 0.14 * math.sin(frac * math.pi * 0.9))
                reach_2 = unit * (0.50 + 0.16 * math.sin(frac * math.pi * 0.85))
                if rise < 0.99:
                    reach_1 *= (0.45 + 0.55 * rise)
                    reach_2 *= (0.35 + 0.65 * rise)

                sh_x = cx + side * unit * 0.09
                sh_y = base_cy + unit * (0.14 - frac * 0.07)
                elbow_ang = ang - side * 0.28
                el_x = sh_x + math.cos(elbow_ang) * reach_1
                el_y = sh_y - math.sin(elbow_ang if side > 0 else math.pi - elbow_ang) * abs(reach_1 * 0.35) - (frac * unit * 0.12)
                ha_x = sh_x + math.cos(ang) * reach_2
                ha_y = sh_y - math.sin(base_ang + wave) * reach_2 * 0.70

                arm_w = max(5, int(unit * (0.042 - 0.011 * frac)))
                arm_color = fill_gold if (i % 2 == 0) else mid_gold
                p0 = (int(round(sh_x)), int(round(sh_y)))
                p1 = (int(round(el_x)), int(round(el_y)))
                p2 = (int(round(ha_x)), int(round(ha_y)))

                # Draw clean sculpted bronze limbs with rounded elbow/wrist joints (no harsh seam lines).
                cv2.line(statue_rgb, p0, p1, edge_gold, arm_w + 3, cv2.LINE_AA)
                cv2.line(statue_rgb, p1, p2, edge_gold, max(5, arm_w + 1), cv2.LINE_AA)
                cv2.line(statue_rgb, p0, p1, arm_color, arm_w, cv2.LINE_AA)
                cv2.line(statue_rgb, p1, p2, arm_color, max(4, arm_w - 2), cv2.LINE_AA)
                cv2.circle(statue_rgb, p1, max(3, arm_w // 2), arm_color, -1, cv2.LINE_AA)
                cv2.circle(statue_rgb, p2, max(3, (arm_w - 1) // 2), arm_color, -1, cv2.LINE_AA)

                cv2.line(statue_alpha, p0, p1, 0.90, arm_w + 2, cv2.LINE_AA)
                cv2.line(statue_alpha, p1, p2, 0.90, max(5, arm_w), cv2.LINE_AA)

                palm_dir = math.atan2(ha_y - el_y, ha_x - el_x)
                palm_size = unit * (0.048 + 0.008 * math.sin(frac * math.pi)) * (0.55 + 0.45 * rise)
                self._draw_hand_palm(statue_rgb, ha_x, ha_y, palm_dir, palm_size, arm_color, edge_gold)
                self._draw_hand_palm(statue_alpha, ha_x, ha_y, palm_dir, palm_size, (0.94, 0.94, 0.94), (0.94, 0.94, 0.94))

        # Colossal golden Guanyin torso, serene face, and tiered crown fully visible inside frame.
        torso = np.array([
            [cx - int(unit * 0.17), sh],
            [cx - int(unit * 0.22), base_cy + int(unit * 0.10)],
            [cx - int(unit * 0.10), base_cy - int(unit * 0.04)],
            [cx + int(unit * 0.10), base_cy - int(unit * 0.04)],
            [cx + int(unit * 0.22), base_cy + int(unit * 0.10)],
            [cx + int(unit * 0.17), sh],
        ], dtype=np.int32)
        cv2.fillPoly(statue_rgb, [torso], fill_gold, cv2.LINE_AA)
        cv2.polylines(statue_rgb, [torso], True, edge_gold, 2, cv2.LINE_AA)
        cv2.fillPoly(statue_alpha, [torso], 0.95, cv2.LINE_AA)

        head_cy = int(base_cy - unit * 0.23)
        head_rx = max(6, int(unit * 0.078))
        head_ry = max(8, int(unit * 0.098))
        cv2.ellipse(statue_rgb, (cx, head_cy), (head_rx, head_ry), 0, 0, 360, fill_gold, -1, cv2.LINE_AA)
        cv2.ellipse(statue_rgb, (cx, head_cy), (head_rx, head_ry), 0, 0, 360, edge_gold, 2, cv2.LINE_AA)
        cv2.ellipse(statue_alpha, (cx, head_cy), (head_rx, head_ry), 0, 0, 360, 0.97, -1, cv2.LINE_AA)

        # Tiered lotus crown / ushnisha topknot positioned cleanly below top border.
        crown = np.array([
            [cx - int(unit * 0.074), head_cy - int(unit * 0.055)],
            [cx - int(unit * 0.050), head_cy - int(unit * 0.145)],
            [cx - int(unit * 0.022), head_cy - int(unit * 0.175)],
            [cx, head_cy - int(unit * 0.205)],
            [cx + int(unit * 0.022), head_cy - int(unit * 0.175)],
            [cx + int(unit * 0.050), head_cy - int(unit * 0.145)],
            [cx + int(unit * 0.074), head_cy - int(unit * 0.055)],
        ], dtype=np.int32)
        cv2.fillPoly(statue_rgb, [crown], (72, 218, 255), cv2.LINE_AA)
        cv2.polylines(statue_rgb, [crown], True, edge_gold, 2, cv2.LINE_AA)
        cv2.fillPoly(statue_alpha, [crown], 0.98, cv2.LINE_AA)

        # Serene closed meditating eyes & glowing forehead urna jewel.
        eye_y = head_cy - int(unit * 0.008)
        eye_dx = int(unit * 0.030)
        for sx in (-1, 1):
            cv2.ellipse(
                statue_rgb,
                (cx + sx * eye_dx, eye_y),
                (max(2, int(unit * 0.015)), max(1, int(unit * 0.007))),
                0,
                15,
                165,
                (20, 88, 150),
                2,
                cv2.LINE_AA,
            )
        cv2.circle(statue_rgb, (cx, head_cy - int(unit * 0.044)), max(2, int(unit * 0.010)), (195, 252, 255), -1, cv2.LINE_AA)

        # Compute outer golden bloom on half-res before upsampling (2x faster + softer halo).
        bloom_low = cv2.GaussianBlur(statue_rgb, (21, 21), 0)
        full_rgb = cv2.resize(statue_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        full_bloom = cv2.resize(bloom_low, (width, height), interpolation=cv2.INTER_LINEAR)
        full_alpha = cv2.resize(statue_alpha, (width, height), interpolation=cv2.INTER_LINEAR)
        return full_rgb, full_bloom, np.clip(full_alpha, 0.0, 1.0)

    def _draw_heart_aura(self, canvas: np.ndarray, elapsed: float, rise: float) -> None:
        h, w = canvas.shape[:2]
        pulse = 1.0 + 0.07 * math.sin(elapsed * 4.2)
        scale = min(w, h) * 0.088 * pulse * min(1.0, rise * 1.4)
        if scale < 4.0:
            return
        # Render heart bloom on quarter-res layer for soft ethereal glow and speed.
        qw, qh = max(64, w // 3), max(36, h // 3)
        cx, cy = qw * 0.5, qh * 0.72
        qscale = scale / 3.0

        ts = np.linspace(0.0, 2.0 * math.pi, 48, dtype=np.float32)
        hx = 16.0 * (np.sin(ts) ** 3)
        hy = -(13.0 * np.cos(ts) - 5.0 * np.cos(2.0 * ts) - 2.0 * np.cos(3.0 * ts) - np.cos(4.0 * ts))
        pts = np.stack([cx + hx * (qscale / 16.0), cy + hy * (qscale / 16.0)], axis=1).astype(np.int32)

        glow_q = np.zeros((qh, qw, 3), dtype=np.uint8)
        cv2.fillPoly(glow_q, [pts], (215, 70, 255), cv2.LINE_AA)
        glow_q = cv2.GaussianBlur(glow_q, (25, 25), 0)
        core_q = np.zeros((qh, qw, 3), dtype=np.uint8)
        cv2.fillPoly(core_q, [pts], (250, 180, 255), cv2.LINE_AA)
        core_q = cv2.GaussianBlur(core_q, (9, 9), 0)

        glow = cv2.resize(glow_q, (w, h), interpolation=cv2.INTER_LINEAR)
        core = cv2.resize(core_q, (w, h), interpolation=cv2.INTER_LINEAR)
        overlay = cv2.addWeighted(canvas, 1.0, glow, 0.55, 0.0)
        overlay = cv2.addWeighted(overlay, 1.0, core, 0.34, 0.0)
        np.copyto(canvas, overlay)

    def render(self, ctx: EffectContext) -> np.ndarray:
        frame = ctx.frame_bgr
        h, w = frame.shape[:2]
        mask = self._mask_smoother.process(ctx.person_mask)

        rise_dur = max(self.config.rise_duration_seconds, 1e-4)
        progress = float(np.clip(ctx.elapsed / rise_dur, 0.0, 1.0))
        eased = 1.0 - (1.0 - progress) ** 3

        base_img = self._get_image_background(w, h)
        if base_img is not None:
            bg = self._render_image_background(base_img, w, h, ctx.elapsed, eased).astype(np.float32)
        else:
            sky = self._render_golden_sky(w, h, ctx.elapsed, eased).astype(np.float32)
            statue_rgb, bloom_rgb, statue_alpha = self._draw_guanyin_statue(w, h, ctx.elapsed, eased)

            # Additive golden bloom from the statue behind the user.
            bg = sky + bloom_rgb.astype(np.float32) * (0.52 * eased)
            sa = (statue_alpha * 0.92)[..., None]
            bg = statue_rgb.astype(np.float32) * sa + bg * (1.0 - sa)

        # Crossfade original room into golden shrine realm during rise animation.
        if progress < 0.999:
            orig = frame.astype(np.float32)
            bg = bg * eased + orig * (1.0 - eased)

        # Golden drifting light motes / nen sparks behind the user.
        bg_u8 = np.clip(bg, 0.0, 255.0).astype(np.uint8)
        mote_layer = np.zeros_like(bg_u8)
        for i in range(self.config.mote_count):
            my = int(((self._mote_y[i] - ctx.elapsed * self._mote_speed[i]) % 1.0) * h)
            mx = int((self._mote_x[i] + 0.018 * math.sin(ctx.elapsed * 1.8 + self._mote_phase[i])) * w) % w
            twinkle = 0.55 + 0.45 * math.sin(ctx.elapsed * 4.5 + self._mote_phase[i])
            col = (int(95 * twinkle), int(225 * twinkle), int(255 * twinkle))
            cv2.circle(mote_layer, (mx, my), int(self._mote_size[i]), col, -1, cv2.LINE_AA)
        bg = cv2.add(bg_u8, mote_layer).astype(np.float32)

        # Blazing golden rim halo hugging the user's silhouette.
        mask_u8 = (mask * 255.0).astype(np.uint8)
        dilated = cv2.dilate(mask_u8, self._rim_kernel).astype(np.float32) / 255.0
        eroded = cv2.erode(mask_u8, self._erode_kernel).astype(np.float32) / 255.0
        rim = cv2.GaussianBlur(np.clip(dilated - eroded, 0.0, 1.0), (19, 19), 0)
        rim_strength = self.config.rim_glow_strength * (0.4 + 0.6 * eased)
        gold_rim = np.array([105.0, 228.0, 255.0], dtype=np.float32)
        bg = bg + rim[..., None] * gold_rim * (rim_strength * 0.72)

        # Warm divine lighting lift on the foreground user.
        fg = frame.astype(np.float32) * np.array([0.94, 1.03, 1.08], dtype=np.float32)
        fg = fg + rim[..., None] * gold_rim * (rim_strength * 0.24)

        alpha = mask[..., None]
        composited = np.clip(fg * alpha + bg * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)

        if self.config.show_heart_aura:
            self._draw_heart_aura(composited, ctx.elapsed, eased)

        return composited
