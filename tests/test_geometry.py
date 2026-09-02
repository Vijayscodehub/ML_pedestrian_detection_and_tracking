from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.depth import colorize_depth, rasterize_camera_depth
from pedestrian_pipeline.fusion import associate_lidar_points, estimate_depth_and_position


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


def test_lidar_association_rejects_depth_outlier_and_reports_metric_range() -> None:
    pixels = np.array([[10, 10], [15, 15], [20, 20], [25, 25]], dtype=float)
    camera_points = np.array(
        [[1, 0, 10], [2, 0, 10.1], [2, 0, 9.9], [20, 0, 50]], dtype=float
    )

    association = associate_lidar_points([0, 0, 30, 30], pixels, camera_points)

    assert association is not None
    assert association.point_count == 3
    assert association.depth == 10.0
    np.testing.assert_allclose(association.position, [2, 0, 10])
    np.testing.assert_allclose(association.range_m, np.sqrt(104))


def test_raster_depth_keeps_closest_point_per_pixel() -> None:
    pixels = np.array([[1.2, 2.1], [1.4, 2.2], [3.0, 1.0]], dtype=float)
    camera_points = np.array([[0, 0, 15], [0, 0, 8], [0, 0, 20]], dtype=float)

    depth_map = rasterize_camera_depth(pixels, camera_points, (4, 5, 3))

    assert depth_map.shape == (4, 5)
    assert depth_map[2, 1] == 8
    assert depth_map[1, 3] == 20
    assert depth_map[0, 0] == 0


def test_colorized_depth_is_three_channel_with_black_empty_pixels() -> None:
    image = colorize_depth(np.array([[0, 10], [30, 80]], dtype=np.float32), max_depth=80)

    assert image.shape == (2, 2, 3)
    np.testing.assert_array_equal(image[0, 0], [0, 0, 0])
    assert np.any(image[0, 1] != 0)
