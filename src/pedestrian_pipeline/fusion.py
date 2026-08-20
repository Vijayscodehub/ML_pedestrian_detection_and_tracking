from __future__ import annotations

import numpy as np


def estimate_depth_and_position(
    box: np.ndarray | list[float],
    pixels: np.ndarray,
    camera_points: np.ndarray,
) -> tuple[float | None, np.ndarray | None]:
    """Estimate robust camera-frame position from projected points in a box."""
    left, top, right, bottom = np.asarray(box, dtype=float)
    inside = (
        (pixels[:, 0] >= left)
        & (pixels[:, 0] <= right)
        & (pixels[:, 1] >= top)
        & (pixels[:, 1] <= bottom)
    )
    selected = camera_points[inside]
    if len(selected) == 0:
        return None, None
    position = np.median(selected, axis=0)
    return float(position[2]), position
