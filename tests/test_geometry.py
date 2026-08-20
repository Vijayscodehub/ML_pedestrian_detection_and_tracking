from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.fusion import estimate_depth_and_position


def test_depth_uses_points_inside_box() -> None:
    pixels = np.array([[10, 10], [20, 20], [100, 100]], dtype=float)
    camera_points = np.array([[1, 0, 10], [2, 0, 12], [9, 0, 50]], dtype=float)
    depth, position = estimate_depth_and_position([0, 0, 30, 30], pixels, camera_points)
    assert depth == 11.0
    np.testing.assert_allclose(position, [1.5, 0, 11])


def test_depth_is_missing_without_lidar_points() -> None:
    depth, position = estimate_depth_and_position([0, 0, 10, 10], np.empty((0, 2)), np.empty((0, 3)))
    assert depth is None
    assert position is None
