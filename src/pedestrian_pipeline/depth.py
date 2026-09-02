from __future__ import annotations

import cv2
import numpy as np


def rasterize_camera_depth(
    pixels: np.ndarray,
    camera_points: np.ndarray,
    image_shape: tuple[int, ...],
) -> np.ndarray:
    """Create a sparse camera-view depth map using the closest point per pixel."""
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2)")
    if camera_points.ndim != 2 or camera_points.shape[0] != pixels.shape[0] or camera_points.shape[1] < 3:
        raise ValueError("camera_points must have shape (N, 3) matching pixels")

    height, width = image_shape[:2]
    depth_map = np.full((height, width), np.inf, dtype=np.float32)
    pixel_coordinates = np.rint(pixels).astype(np.intp)
    depths = camera_points[:, 2]
    valid = (
        np.isfinite(depths)
        & (depths > 0)
        & (pixel_coordinates[:, 0] >= 0)
        & (pixel_coordinates[:, 0] < width)
        & (pixel_coordinates[:, 1] >= 0)
        & (pixel_coordinates[:, 1] < height)
    )
    np.minimum.at(
        depth_map,
        (pixel_coordinates[valid, 1], pixel_coordinates[valid, 0]),
        depths[valid],
    )
    depth_map[~np.isfinite(depth_map)] = 0
    return depth_map


def colorize_depth(depth_map: np.ndarray, max_depth: float = 80.0) -> np.ndarray:
    """Render a sparse depth map as a three-channel image for detector input."""
    if depth_map.ndim != 2:
        raise ValueError("depth_map must have shape (height, width)")
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")

    valid = depth_map > 0
    intensity = np.zeros_like(depth_map, dtype=np.uint8)
    scaled = np.clip(1 - depth_map[valid] / max_depth, 0, 1)
    intensity[valid] = np.rint(scaled * 255).astype(np.uint8)
    colored = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored