"""Rule-based hand gesture detection using MediaPipe landmark geometry.

No ML, no training — gesture names are derived from finger up/down state
plus thumb-to-index distance. Returns one of:
    "Open Palm", "Fist", "Point", "Peace", "Pinch", or "" (none matched).
"""

import math
from typing import List


# Landmark IDs (MediaPipe Hands).
# Fingertips:        thumb=4, index=8, middle=12, ring=16, pinky=20
# PIP / IP joints:   thumb=3, index=6, middle=10, ring=14, pinky=18
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]

PINCH_THRESHOLD_PX = 40


def _fingers_up(lm_list: list, hand_type: str) -> List[int]:
    """Return a 5-element list [thumb, index, middle, ring, pinky], 1=up.

    For index..pinky: tip.y < pip.y means the tip is above the joint
    (image y grows downward) → finger is extended.

    For the thumb: rotation matters, so we compare x-coords. The frame is
    mirror-flipped in main.py, so cvzone reports `hand_type` in natural
    left/right terms from the user's perspective:
      - Right hand: thumb extended = tip is to the LEFT of the IP joint.
      - Left hand:  thumb extended = tip is to the RIGHT of the IP joint.
    """
    states = [0] * 5

    # Thumb
    tip_x = lm_list[FINGER_TIPS[0]][0]
    ip_x = lm_list[FINGER_PIPS[0]][0]
    if hand_type == "Right":
        states[0] = 1 if tip_x < ip_x else 0
    else:
        states[0] = 1 if tip_x > ip_x else 0

    # Index..pinky
    for i in range(1, 5):
        tip_y = lm_list[FINGER_TIPS[i]][1]
        pip_y = lm_list[FINGER_PIPS[i]][1]
        states[i] = 1 if tip_y < pip_y else 0

    return states


def _distance(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def is_palm_facing(lm_list: list, hand_type: str) -> bool:
    """True if the palm is facing the camera (not the back of the hand).

    Uses horizontal ordering of the index-MCP (5) and pinky-MCP (17) knuckles.
    The frame is mirror-flipped, so in the user's natural view:
      - Right hand palm-forward: index knuckle is to the LEFT of pinky knuckle.
      - Left hand palm-forward:  index knuckle is to the RIGHT of pinky knuckle.
    Flipping the hand reverses that ordering.
    """
    index_mcp_x = lm_list[5][0]
    pinky_mcp_x = lm_list[17][0]
    if hand_type == "Right":
        return index_mcp_x < pinky_mcp_x
    return index_mcp_x > pinky_mcp_x


def detect_gesture(hand: dict) -> str:
    """Classify a single hand dict from cvzone's findHands() into a gesture.

    Returns the gesture name, or "" if no rule matched.
    """
    lm_list = hand.get("lmList", [])
    if len(lm_list) < 21:
        return ""

    hand_type = hand.get("type", "Right")
    fingers = _fingers_up(lm_list, hand_type)

    # Pinch beats everything — thumb+index tips touching is a deliberate
    # gesture and should win over "Open Palm" or "Peace" when they coexist.
    thumb_to_index = _distance(lm_list[4], lm_list[8])
    if thumb_to_index < PINCH_THRESHOLD_PX:
        return "Pinch"

    if fingers == [1, 1, 1, 1, 1]:
        return "Open Palm"
    if fingers == [0, 0, 0, 0, 0]:
        return "Fist"
    if fingers == [0, 1, 0, 0, 0]:
        return "Point"
    if fingers == [0, 1, 1, 0, 0]:
        return "Peace"
    if fingers == [1, 1, 1, 0, 0] and is_palm_facing(lm_list, hand_type):
        return "YVL"

    return ""
