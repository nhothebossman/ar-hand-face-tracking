"""Persistent paint canvas driven by the Pinch gesture.

When paint mode is on and a hand is pinching (thumb tip close to index tip),
the midpoint of thumb/index is connected to the previous pinch point on a
separate layer. That layer is additively blended onto the frame each frame,
so strokes persist until cleared.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np


PINCH_THRESHOLD_PX = 40  # mirror of gesture_engine.PINCH_THRESHOLD_PX
STROKE_THICKNESS = 6
STROKE_COLOR = (255, 255, 0)  # cyan (BGR)
# If two consecutive pinch points are farther than this, treat as a new
# stroke (pen-up) — avoids long straight lines across the frame when the
# pinch is released and re-engaged at a new location.
MAX_SEGMENT_PX = 120


class PaintCanvas:
    """Pinch-driven stroke canvas."""

    def __init__(self, max_hands: int = 2) -> None:
        self.max_hands = max_hands
        self.enabled = False
        self.canvas: Optional[np.ndarray] = None
        # Last pinch midpoint per hand (or None if not pinching last frame).
        self._last_points: List[Optional[Tuple[int, int]]] = [
            None for _ in range(max_hands)
        ]

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        # Reset pen-down state so toggling on doesn't draw a line from an
        # old pinch point.
        self._last_points = [None for _ in range(self.max_hands)]
        return self.enabled

    def clear(self) -> None:
        if self.canvas is not None:
            self.canvas[:] = 0
        self._last_points = [None for _ in range(self.max_hands)]

    def update(self, frame: np.ndarray, hands: list) -> None:
        """Extend the stroke(s) for any hand currently pinching."""
        if self.canvas is None or self.canvas.shape != frame.shape:
            self.canvas = np.zeros_like(frame)

        if not self.enabled:
            # In disabled mode we do not draw, but we also reset last points
            # so strokes don't jump when re-enabled.
            self._last_points = [None for _ in range(self.max_hands)]
            return

        for hand_idx in range(self.max_hands):
            if hand_idx >= len(hands):
                self._last_points[hand_idx] = None
                continue

            lm_list = hands[hand_idx].get("lmList", [])
            if len(lm_list) < 21:
                self._last_points[hand_idx] = None
                continue

            thumb = lm_list[4]
            index = lm_list[8]
            dist = (
                (thumb[0] - index[0]) ** 2 + (thumb[1] - index[1]) ** 2
            ) ** 0.5

            if dist >= PINCH_THRESHOLD_PX:
                # Pen up.
                self._last_points[hand_idx] = None
                continue

            pt = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)
            prev = self._last_points[hand_idx]
            if prev is not None:
                # Skip unrealistically long segments (usually a re-engaged
                # pinch across the frame).
                jump = ((pt[0] - prev[0]) ** 2 + (pt[1] - prev[1]) ** 2) ** 0.5
                if jump <= MAX_SEGMENT_PX:
                    cv2.line(
                        self.canvas,
                        prev,
                        pt,
                        STROKE_COLOR,
                        STROKE_THICKNESS,
                        cv2.LINE_AA,
                    )
            else:
                # Single-point pen-down: draw a dot so tapping registers.
                cv2.circle(
                    self.canvas, pt, STROKE_THICKNESS // 2, STROKE_COLOR, -1
                )
            self._last_points[hand_idx] = pt

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Additively blend the canvas onto `frame` (always — strokes persist
        even when paint mode is toggled off)."""
        if self.canvas is None:
            return frame
        return cv2.add(frame, self.canvas)
