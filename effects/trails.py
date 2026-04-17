"""Neon fingertip trail effect.

Each of the five fingertips on each tracked hand leaves a fading, glowing
polyline behind it. Trails are drawn on a separate black canvas and then
additively blended onto the frame so the brightness stacks like real neon.

Phase 5 polish:
    * Exponential-moving-average smoothing on landmark positions to kill jitter.
    * Speed-based color lerp toward white: fast movements "flare" white.
"""

import math
from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np


# MediaPipe Hand landmark IDs for the five fingertips (thumb..pinky).
FINGERTIP_IDS = [4, 8, 12, 16, 20]
INDEX_FINGER_IDX = 1  # position of landmark 8 inside FINGERTIP_IDS

# One distinct neon color per finger, indexed to match FINGERTIP_IDS.
# Values are BGR (OpenCV order).
FINGER_COLORS = [
    (255, 0, 255),    # thumb  - magenta
    (255, 255, 0),    # index  - cyan (BGR of (0,255,255) RGB)
    (0, 255, 0),      # middle - green
    (0, 165, 255),    # ring   - orange (BGR of (255,165,0) RGB)
    (100, 0, 255),    # pinky  - pink (BGR of (255,0,100) RGB)
]

DEFAULT_TRAIL_LEN = 40  # deque maxlen per fingertip at startup
MIN_TRAIL_LEN = 5
MAX_TRAIL_LEN = 150
GLOW_KERNEL = (21, 21)  # GaussianBlur kernel for the glow pass
GLOW_WEIGHT = 0.9       # how much blurred copy to add on top of sharp
MAX_THICKNESS = 5       # thickness at the newest trail segment

EMA_ALPHA = 0.5           # smoothing factor; 1.0 = no smoothing, 0 = frozen
SPEED_MIN_PX = 15.0       # segments slower than this stay fully colored
SPEED_MAX_PX = 45.0       # segments at/above this are fully white


def _lerp_to_white(color: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    """Blend `color` toward white by fraction `t` in [0, 1]."""
    return tuple(int(c + (255 - c) * t) for c in color)


class TrailRenderer:
    """Tracks per-fingertip position history and renders neon trails."""

    def __init__(
        self, max_hands: int = 2, trail_len: int = DEFAULT_TRAIL_LEN
    ) -> None:
        self.max_hands = max_hands
        self.trail_len = max(MIN_TRAIL_LEN, min(MAX_TRAIL_LEN, trail_len))
        self.index_only = False
        # trails[hand_idx][finger_idx] -> deque of (x, y) int tuples
        self.trails: List[List[deque]] = [
            [deque(maxlen=self.trail_len) for _ in FINGERTIP_IDS]
            for _ in range(max_hands)
        ]
        # EMA state: smoothed[hand_idx][finger_idx] -> (x, y) float or None.
        self.smoothed: List[List[Optional[Tuple[float, float]]]] = [
            [None for _ in FINGERTIP_IDS] for _ in range(max_hands)
        ]

    def clear(self) -> None:
        """Wipe all trail history (used by the Fist gesture in Phase 3)."""
        for hand in self.trails:
            for d in hand:
                d.clear()
        for hand in self.smoothed:
            for i in range(len(hand)):
                hand[i] = None

    def set_index_only(self, enabled: bool) -> None:
        """Toggle rendering of only the index fingertip trail."""
        self.index_only = bool(enabled)

    def toggle_index_only(self) -> bool:
        self.index_only = not self.index_only
        return self.index_only

    def adjust_trail_length(self, delta: int) -> int:
        """Grow or shrink trail duration by `delta` points, clamped."""
        new_len = max(
            MIN_TRAIL_LEN, min(MAX_TRAIL_LEN, self.trail_len + delta)
        )
        if new_len == self.trail_len:
            return self.trail_len
        self.trail_len = new_len
        for hand_idx in range(self.max_hands):
            for f_idx in range(len(FINGERTIP_IDS)):
                old = self.trails[hand_idx][f_idx]
                self.trails[hand_idx][f_idx] = deque(old, maxlen=new_len)
        return self.trail_len

    def update(self, hands: list) -> None:
        """Append smoothed fingertip positions; drop history for missing hands."""
        for hand_idx in range(self.max_hands):
            if hand_idx >= len(hands):
                # Hand left the frame — clear its trails AND EMA state so
                # they don't snap back to a stale position when it reappears.
                for d in self.trails[hand_idx]:
                    d.clear()
                for f_idx in range(len(FINGERTIP_IDS)):
                    self.smoothed[hand_idx][f_idx] = None
                continue

            lm_list = hands[hand_idx].get("lmList", [])
            if not lm_list:
                continue

            for f_idx, landmark_id in enumerate(FINGERTIP_IDS):
                if landmark_id >= len(lm_list):
                    continue
                raw_x = float(lm_list[landmark_id][0])
                raw_y = float(lm_list[landmark_id][1])

                prev = self.smoothed[hand_idx][f_idx]
                if prev is None:
                    sx, sy = raw_x, raw_y
                else:
                    sx = EMA_ALPHA * raw_x + (1 - EMA_ALPHA) * prev[0]
                    sy = EMA_ALPHA * raw_y + (1 - EMA_ALPHA) * prev[1]
                self.smoothed[hand_idx][f_idx] = (sx, sy)
                self.trails[hand_idx][f_idx].append((int(sx), int(sy)))

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Return `frame` with neon trails additively blended on top."""
        canvas = np.zeros_like(frame)

        for hand in self.trails:
            for f_idx, points in enumerate(hand):
                if self.index_only and f_idx != INDEX_FINGER_IDX:
                    continue
                if len(points) < 2:
                    continue
                color = FINGER_COLORS[f_idx]
                pts = list(points)
                n = len(pts)
                for i in range(1, n):
                    # Older segments fade: alpha in (0, 1], newest = 1.
                    alpha = i / n
                    thickness = max(1, int(MAX_THICKNESS * alpha))

                    # Speed-based lerp toward white.
                    seg_dist = math.hypot(
                        pts[i][0] - pts[i - 1][0],
                        pts[i][1] - pts[i - 1][1],
                    )
                    if seg_dist <= SPEED_MIN_PX:
                        speed_t = 0.0
                    else:
                        speed_t = min(
                            1.0,
                            (seg_dist - SPEED_MIN_PX)
                            / (SPEED_MAX_PX - SPEED_MIN_PX),
                        )
                    lerped = _lerp_to_white(color, speed_t)
                    faded = tuple(int(c * alpha) for c in lerped)

                    cv2.line(
                        canvas,
                        pts[i - 1],
                        pts[i],
                        faded,
                        thickness,
                        cv2.LINE_AA,
                    )

        # Glow pass: blur the canvas and weighted-add it back onto the sharp
        # lines, giving a soft halo around each trail.
        blurred = cv2.GaussianBlur(canvas, GLOW_KERNEL, 0)
        glow = cv2.addWeighted(canvas, 1.0, blurred, GLOW_WEIGHT, 0)

        # Additive blend onto the camera frame for a true neon look.
        return cv2.add(frame, glow)
