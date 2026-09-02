from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LidarAssociation:
    """Robust LiDAR estimate associated with one camera detection."""

    depth: float
    range_m: float
    position: np.ndarray
    point_count: int


def associate_lidar_points(
    box: np.ndarray | list[float],
    pixels: np.ndarray,
    camera_points: np.ndarray,
) -> LidarAssociation | None:
    """Associate and robustly filter camera-frame LiDAR points in a box."""
    left, top, right, bottom = np.asarray(box, dtype=float)
    inside = (
        (pixels[:, 0] >= left)
        & (pixels[:, 0] <= right)
        & (pixels[:, 1] >= top)
        & (pixels[:, 1] <= bottom)
    )
    selected = camera_points[inside]
    if len(selected) == 0:
        return None

    depths = selected[:, 2]
    median_depth = np.median(depths)
    median_absolute_deviation = np.median(np.abs(depths - median_depth))
    tolerance = max(0.5, 3.0 * 1.4826 * median_absolute_deviation)
    filtered = selected[np.abs(depths - median_depth) <= tolerance]
    position = np.median(filtered, axis=0)
    return LidarAssociation(
        depth=float(position[2]),
        range_m=float(np.linalg.norm(position)),
        position=position,
        point_count=len(filtered),
    )


def estimate_depth_and_position(
    box: np.ndarray | list[float],
    pixels: np.ndarray,
    camera_points: np.ndarray,
) -> tuple[float | None, np.ndarray | None]:
    """Estimate robust camera-frame position from projected points in a box."""
    association = associate_lidar_points(box, pixels, camera_points)
    if association is None:
        return None, None
    return association.depth, association.position
