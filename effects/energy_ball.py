"""Two-hand energy ball effect.

When two hands are detected and both palms face the camera, a glowing orb
is rendered at the midpoint between the two palms. The orb grows as the
hands move closer together (condensing energy) and shrinks as they move apart.
"""

import math
from typing import Optional, Tuple

import cv2
import numpy as np


# Palm-center landmark: middle-finger MCP joint (landmark 9) is a stable
# proxy for the center of the palm.
PALM_CENTER_ID = 9

# Orb sizing: radius scales inversely with distance.
ORB_MAX_RADIUS = 110   # px — palms touching
ORB_MIN_RADIUS = 18    # px — palms far apart
ORB_SCALE_DIST = 350   # reference distance (px) at which radius = min

# Colors (BGR): inner glow → outer halo
ORB_CORE_COLOR = (255, 255, 255)
ORB_MID_COLOR = (255, 180, 80)
ORB_OUTER_COLOR = (60, 80, 255)
GLOW_KERNEL = (61, 61)


def _palm_center(lm_list: list) -> Optional[Tuple[int, int]]:
    if len(lm_list) <= PALM_CENTER_ID:
        return None
    return (int(lm_list[PALM_CENTER_ID][0]), int(lm_list[PALM_CENTER_ID][1]))


def _orb_radius(dist_px: float) -> int:
    t = 1.0 - min(1.0, dist_px / ORB_SCALE_DIST)      # 1 = close, 0 = far
    return int(ORB_MIN_RADIUS + (ORB_MAX_RADIUS - ORB_MIN_RADIUS) * t)


def render_energy_ball(
    frame: np.ndarray,
    hands: list,
    palm_facing_fn,
) -> np.ndarray:
    """Draw the energy ball onto `frame` if both-palm condition is met.

    `palm_facing_fn(lm_list, hand_type) -> bool` is injected from
    gesture_engine so this module has no circular dependency.
    """
    if len(hands) < 2:
        return frame

    # Require both palms facing the camera.
    palms = []
    for hand in hands[:2]:
        lm_list = hand.get("lmList", [])
        hand_type = hand.get("type", "Right")
        if not palm_facing_fn(lm_list, hand_type):
            return frame
        center = _palm_center(lm_list)
        if center is None:
            return frame
        palms.append(center)

    (x0, y0), (x1, y1) = palms
    mid = ((x0 + x1) // 2, (y0 + y1) // 2)
    dist = math.hypot(x1 - x0, y1 - y0)
    radius = _orb_radius(dist)

    canvas = np.zeros_like(frame)

    # Layered circles: outer halo → mid glow → bright core.
    cv2.circle(canvas, mid, radius,          ORB_OUTER_COLOR, -1, cv2.LINE_AA)
    cv2.circle(canvas, mid, int(radius * 0.65), ORB_MID_COLOR,   -1, cv2.LINE_AA)
    cv2.circle(canvas, mid, int(radius * 0.35), ORB_CORE_COLOR,  -1, cv2.LINE_AA)

    # Blur for bloom.
    blurred = cv2.GaussianBlur(canvas, GLOW_KERNEL, 0)
    glow = cv2.addWeighted(canvas, 0.8, blurred, 1.0, 0)

    # Connecting arcs along the hands: draw dim lines from each palm center
    # to the orb midpoint to suggest energy channeling.
    for px, py in [(x0, y0), (x1, y1)]:
        cv2.line(canvas, (px, py), mid, (80, 80, 200), 2, cv2.LINE_AA)

    return cv2.add(frame, glow)
