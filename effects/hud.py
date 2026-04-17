"""Iron Man-style holographic HUD with 3D animated cheek devices.

Visual elements per frame
─────────────────────────
Frame level:
  1.  Corner targeting brackets          (always)
  2.  Sweeping scan line                 (always)
  3.  Atmospheric blue haze              (always, subtle)

Face-locked (when face detected):
  4.  Face reticle – outer ring + 3 rotating arcs + crosshair
  5a. Left-cheek 3-D device
  5b. Right-cheek 3-D device
      Each device has:
        • 3 depth-shaded rings (brightness = cos(angle) → 3-D illusion)
        • Perspective squish  (ry = r × TILT)
        • 6 spokes depth-faded
        • 8 z-sorted nodes (bigger + brighter toward viewer)
        • Counter-rotating inner ring
        • Specular highlight arc (metal glint)
        • Bloom glow
  6.  Face-cast blue light on cheeks     (soft alpha blend)

HUD text:
  7.  Fake telemetry data panel          (bottom-right)

Toggle with key T in main.py.
"""

import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ── Colour palette (BGR) ────────────────────────────────────────────────────
C_CYAN    = (220, 200,  40)   # main teal-cyan
C_BRIGHT  = (255, 248, 160)   # near-white highlight
C_DIM     = (100,  90,  15)   # shadow / secondary
C_WHITE   = (255, 255, 255)
C_AMBER   = ( 30, 170, 255)   # amber accent
C_BLUE_HZ = ( 80,  40,   8)   # atmospheric haze (very dim BGR blue)

# ── Device geometry ──────────────────────────────────────────────────────────
R_OUTER   = 44      # outer ring radius (px)
R_MID     = 31      # mid ring
R_INNER   = 19      # inner ring
TILT      = 0.62    # ry = R × TILT  (perspective squish)
N_NODES   = 8       # dots on outer ring
N_SPOKES  = 6       # spoke lines
N_SEGS    = 72      # arc segments per ring (more = smoother shading)

# ── Face-mesh landmark indices ───────────────────────────────────────────────
LM_NOSE   = 1
LM_L_CHK  = 234
LM_R_CHK  = 454
LM_FORE   = 10
LM_CHIN   = 152

# ── Other constants ──────────────────────────────────────────────────────────
BRACKET_LEN = 40
SCAN_SPEED  = 200   # px / second
RETICLE_R   = 92    # face reticle outer radius (scales to face)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _lm_px(lms, idx: int, fw: int, fh: int) -> Optional[Tuple[int, int]]:
    if idx >= len(lms):
        return None
    lm = lms[idx]
    return (int(lm.x * fw), int(lm.y * fh))


def _scale(color, factor: float) -> Tuple[int, int, int]:
    return tuple(max(0, min(255, int(c * factor))) for c in color)


# ── Frame-level elements ─────────────────────────────────────────────────────

def _draw_brackets(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    arms = [
        ((0,     0),     (BRACKET_LEN, 0),  (0,  BRACKET_LEN)),
        ((w - 1, 0),     (-BRACKET_LEN, 0), (0,  BRACKET_LEN)),
        ((0,     h - 1), (BRACKET_LEN, 0),  (0, -BRACKET_LEN)),
        ((w - 1, h - 1), (-BRACKET_LEN, 0), (0, -BRACKET_LEN)),
    ]
    for (cx, cy), (dx1, dy1), (dx2, dy2) in arms:
        cv2.line(frame, (cx, cy), (cx + dx1, cy + dy1), C_CYAN, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx + dx2, cy + dy2), C_CYAN, 2, cv2.LINE_AA)
    for ox, oy in [(4, 4), (w - 5, 4), (4, h - 5), (w - 5, h - 5)]:
        cv2.circle(frame, (ox, oy), 3, C_BRIGHT, -1, cv2.LINE_AA)


def _draw_scan_line(frame: np.ndarray, t: float) -> None:
    h, w = frame.shape[:2]
    y = int((t * SCAN_SPEED) % h)
    overlay = frame.copy()
    cv2.line(overlay, (0, y),     (w, y),     C_BRIGHT, 1, cv2.LINE_AA)
    if y > 2:
        cv2.line(overlay, (0, y - 2), (w, y - 2), C_DIM,   1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, dst=frame)


def _draw_haze(frame: np.ndarray) -> None:
    """Atmospheric blue-teal tint (≈4 % opacity)."""
    overlay = np.full(frame.shape, C_BLUE_HZ, dtype=np.uint8)
    cv2.addWeighted(overlay, 0.04, frame, 0.96, 0, dst=frame)


# ── 3-D cheek device ─────────────────────────────────────────────────────────

def _draw_3d_device(
    frame: np.ndarray,
    center: Tuple[int, int],
    t: float,
    flip: bool = False,
) -> None:
    """Full 3-D spinning device anchored to a cheek landmark.

    flip=False → left cheek  (bright side faces screen-right)
    flip=True  → right cheek (bright side faces screen-left)
    """
    cx, cy = center

    rot_outer =  t * 38          # degrees / second (outer CW)
    rot_inner = -t * 62          # inner CCW, faster

    # ── depth shading helper ──
    def _depth(angle_rad: float) -> float:
        """0 = deep back, 1 = front face."""
        c = math.cos(angle_rad)
        return ((-c if flip else c) + 1) / 2

    # ── draw one shaded ring ──
    def _ring(radius: int, rot_deg: float, thickness: int, base) -> None:
        rx = radius
        ry = int(radius * TILT)
        seg = 360 / N_SEGS
        for i in range(N_SEGS):
            a1 = rot_deg + i * seg
            a2 = a1 + seg + 0.5        # tiny overlap avoids gaps
            mid = math.radians(a1 + seg / 2)
            d   = _depth(mid)
            bri = 0.06 + 0.94 * d
            cv2.ellipse(
                frame, (cx, cy), (rx, ry), 0, a1, a2,
                _scale(base, bri), thickness, cv2.LINE_AA,
            )

    _ring(R_OUTER, rot_outer,          3, C_CYAN)
    _ring(R_MID,   rot_inner,          2, _scale(C_CYAN, 0.85))
    _ring(R_INNER, rot_outer * 1.7,    1, _scale(C_CYAN, 0.70))

    # ── depth-sorted nodes on outer ring ──
    nodes: List[Tuple[float, int, int]] = []
    for i in range(N_NODES):
        a_rad = math.radians(rot_outer + i * (360 / N_NODES))
        nx = cx + int(R_OUTER * math.cos(a_rad))
        ny = cy + int(R_OUTER * TILT * math.sin(a_rad))
        nodes.append((_depth(a_rad), nx, ny))
    nodes.sort(key=lambda n: n[0])   # back → front (painter's algo)
    for d, nx, ny in nodes:
        bri  = 0.05 + 0.95 * d
        size = max(1, int(1 + 3.5 * d))
        cv2.circle(frame, (nx, ny), size, _scale(C_BRIGHT, bri), -1, cv2.LINE_AA)

    # ── depth-faded spokes ──
    for i in range(N_SPOKES):
        a_rad = math.radians(rot_outer + i * (360 / N_SPOKES))
        ex = cx + int(R_OUTER * 0.82 * math.cos(a_rad))
        ey = cy + int(R_OUTER * TILT * 0.82 * math.sin(a_rad))
        d = _depth(a_rad)
        bri = 0.03 + 0.55 * d
        cv2.line(frame, (cx, cy), (ex, ey), _scale(C_DIM, bri * 3), 1, cv2.LINE_AA)

    # ── centre hub (pulsing) ──
    pulse = 0.55 + 0.45 * math.sin(t * 4.5)
    cv2.circle(frame, (cx, cy), 7, _scale(C_CYAN, pulse),  -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 3, C_WHITE,                -1, cv2.LINE_AA)

    # ── specular highlight (static front glint) ──
    front_a = 180 if flip else 0
    ry_out  = int(R_OUTER * TILT)
    cv2.ellipse(
        frame, (cx, cy), (R_OUTER, ry_out), 0,
        front_a - 12, front_a + 12,
        C_WHITE, 2, cv2.LINE_AA,
    )

    # ── bloom glow ──
    glow = np.zeros_like(frame)
    glow_r = R_OUTER + 14
    cv2.ellipse(glow, (cx, cy), (glow_r, int(glow_r * TILT)),
                0, 0, 360, _scale(C_CYAN, 0.55), -1)
    blurred = cv2.GaussianBlur(glow, (45, 45), 0)
    cv2.addWeighted(blurred, 0.60, frame, 1.0, 0, dst=frame)


def _draw_face_glow(
    frame: np.ndarray,
    center: Tuple[int, int],
    radius: int,
) -> None:
    """Soft blue light cast onto the cheek by the nearby device (element 8)."""
    glow = np.zeros_like(frame)
    cv2.circle(glow, center, radius, _scale(C_CYAN, 0.4), -1)
    blurred = cv2.GaussianBlur(glow, (radius | 1, radius | 1), 0)
    cv2.addWeighted(blurred, 0.18, frame, 1.0, 0, dst=frame)


# ── Face reticle ─────────────────────────────────────────────────────────────

def _draw_reticle(
    frame: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    t: float,
) -> None:
    cx, cy = center
    cv2.circle(frame, (cx, cy), radius, C_DIM, 1, cv2.LINE_AA)

    rot = t * 55 % 360
    for i in range(3):
        sa = int(rot + i * 120) % 360
        cv2.ellipse(frame, (cx, cy), (radius, radius), 0, sa, sa + 65,
                    C_CYAN, 2, cv2.LINE_AA)

    gap, arm = 12, 26
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        x0 = cx + dx * gap;  y0 = cy + dy * gap
        x1 = cx + dx * (gap + arm); y1 = cy + dy * (gap + arm)
        cv2.line(frame, (x0, y0), (x1, y1), C_CYAN, 1, cv2.LINE_AA)

    for deg in (0, 90, 180, 270):
        rad = math.radians(deg)
        for sign, r in [(-1, radius - 6), (1, radius + 6)]:
            px = cx + int(r * math.cos(rad)) if sign == 1 else cx + int((radius - 6) * math.cos(rad))
            py = cy + int(r * math.sin(rad)) if sign == 1 else cy + int((radius - 6) * math.sin(rad))
        x0 = cx + int((radius - 6) * math.cos(rad))
        y0 = cy + int((radius - 6) * math.sin(rad))
        x1 = cx + int((radius + 6) * math.cos(rad))
        y1 = cy + int((radius + 6) * math.sin(rad))
        cv2.line(frame, (x0, y0), (x1, y1), C_BRIGHT, 1, cv2.LINE_AA)

    cv2.circle(frame, (cx, cy), 3, C_BRIGHT, -1, cv2.LINE_AA)


# ── Data panel ───────────────────────────────────────────────────────────────

def _draw_data_panel(
    frame: np.ndarray,
    face_detected: bool,
    fps: float,
    t: float,
) -> None:
    h, w = frame.shape[:2]
    blink = int(t * 2) % 2 == 0

    if face_detected:
        lines = [
            f"IDENTITY  {'LOCKED \u25a0' if blink else 'LOCKED \u25a1'}",
            "TRACKING  ACTIVE",
            "BIOMETRIC ONLINE",
            f"FPS       {fps:05.1f}",
            "STATUS    NOMINAL",
        ]
        col = C_CYAN
    else:
        lines = [
            "IDENTITY  SCANNING...",
            "TRACKING  SEARCHING",
            f"FPS       {fps:05.1f}",
            "STATUS    STANDBY",
        ]
        col = C_AMBER

    font, scale, lh, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.42, 18, 8
    max_w    = max(cv2.getTextSize(l, font, scale, 1)[0][0] for l in lines)
    panel_w  = max_w + pad * 2
    panel_h  = len(lines) * lh + pad * 2
    x0       = w - panel_w - 12
    y0       = h - panel_h - 38

    sub = frame[y0:y0 + panel_h, x0:x0 + panel_w]
    if sub.size:
        bg = np.zeros_like(sub)
        cv2.addWeighted(bg, 0.55, sub, 0.45, 0, dst=sub)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), C_DIM, 1)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x0 + pad, y0 + pad + lh * (i + 1) - 4),
                    font, scale, col, 1, cv2.LINE_AA)


# ── Public class ─────────────────────────────────────────────────────────────

class IronManHUD:
    """Full Iron Man HUD. Call render() once per frame."""

    def __init__(self) -> None:
        self.enabled = True

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def render(
        self,
        frame: np.ndarray,
        face_landmarks_list,
        fps: float = 0.0,
    ) -> np.ndarray:
        if not self.enabled:
            return frame

        t  = time.time()
        h, w = frame.shape[:2]

        # ── Frame-level ──
        _draw_haze(frame)
        _draw_brackets(frame)
        _draw_scan_line(frame, t)

        face_detected = bool(face_landmarks_list)

        if face_detected:
            lms = face_landmarks_list[0].landmark

            nose  = _lm_px(lms, LM_NOSE,  w, h)
            l_chk = _lm_px(lms, LM_L_CHK, w, h)
            r_chk = _lm_px(lms, LM_R_CHK, w, h)
            fore  = _lm_px(lms, LM_FORE,  w, h)
            chin  = _lm_px(lms, LM_CHIN,  w, h)

            # Face reticle
            if fore and chin and nose:
                face_cy = (fore[1] + chin[1]) // 2
                face_cx = nose[0]
                face_r  = max(60, int((chin[1] - fore[1]) * 0.72))
            else:
                face_cx, face_cy, face_r = w // 2, h // 2, RETICLE_R
            _draw_reticle(frame, (face_cx, face_cy), face_r, t)

            # 3-D devices + face glow
            if l_chk:
                _draw_face_glow(frame, l_chk, R_OUTER + 20)
                _draw_3d_device(frame, l_chk, t, flip=False)
            if r_chk:
                _draw_face_glow(frame, r_chk, R_OUTER + 20)
                _draw_3d_device(frame, r_chk, t, flip=True)

        _draw_data_panel(frame, face_detected, fps, t)
        return frame
