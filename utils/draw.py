"""Drawing helpers: vignette overlay, translucent panels."""

from typing import Tuple

import cv2
import numpy as np


def make_vignette_mask(
    width: int, height: int, strength: float = 0.45
) -> np.ndarray:
    """Radial darkening mask the same size as the frame.

    Returned as a float32 HxWx3 array in [1 - strength, 1]. Multiply it
    elementwise against a uint8 BGR frame (via float cast) for a subtle
    cinematic vignette.
    """
    ky = cv2.getGaussianKernel(height, height * 0.55)
    kx = cv2.getGaussianKernel(width, width * 0.55)
    mask = ky * kx.T
    mask /= mask.max()
    mask = (1.0 - strength) + strength * mask
    return np.dstack([mask, mask, mask]).astype(np.float32)


def apply_vignette(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Multiply `frame` by a precomputed vignette `mask`."""
    return np.clip(frame.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def draw_translucent_panel(
    frame: np.ndarray,
    top_left: Tuple[int, int],
    bottom_right: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 0, 0),
    alpha: float = 0.55,
) -> None:
    """Overlay a semi-transparent filled rectangle in-place on `frame`."""
    x0, y0 = top_left
    x1, y1 = bottom_right
    sub = frame[y0:y1, x0:x1]
    if sub.size == 0:
        return
    overlay = np.full(sub.shape, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, sub, 1 - alpha, 0, dst=sub)
