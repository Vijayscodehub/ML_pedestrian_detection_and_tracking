from pathlib import Path
import sys
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.evaluation import (
    TrackObservation,
    evaluate_lidar_distance,
    evaluate_lidar_distance_set,
    evaluate_pedestrian_tracking,
    write_tracking_predictions,
)


def test_evaluation_counts_id_switch_and_identity_score(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.txt"
    predictions_path = tmp_path / "predictions.txt"
    labels_path.write_text(
        "0 1 Pedestrian 0 0 0 0 0 10 10\n"
        "1 1 Pedestrian 0 0 0 0 0 10 10\n"
        "2 2 Pedestrian 0 0 0 0 0 10 10\n",
        encoding="utf-8",
    )
    write_tracking_predictions(
        predictions_path,
        [
            TrackObservation(0, 11, np.array([0, 0, 10, 10])),
            TrackObservation(1, 12, np.array([0, 0, 10, 10])),
        ],
    )

    metrics = evaluate_pedestrian_tracking(labels_path, predictions_path, start_frame=0, end_frame=2)

    assert metrics.ground_truth_detections == 2
    assert metrics.predicted_detections == 2
    assert metrics.false_negatives == 0
    assert metrics.false_positives == 0
    assert metrics.id_switches == 1
    assert metrics.mota == 0.5
    assert metrics.idf1 == 0.5


def test_distance_evaluation_matches_boxes_and_measures_lidar_error(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.txt"
    fused_detections_path = tmp_path / "fused_detections.json"
    labels_path.write_text(
        "0 1 Pedestrian 0 0 0 0 0 10 10 1.8 0.6 0.9 3 4 12 0\n"
        "0 2 Pedestrian 0 0 0 20 0 30 10 1.8 0.6 0.9 0 0 8 0\n",
        encoding="utf-8",
    )
    fused_detections_path.write_text(
        json.dumps(
            [
                {
                    "frame_id": "000000",
                    "box_xyxy": [0, 0, 10, 10],
                    "camera_position_m": [3, 4, 10],
                    "depth_m": 10,
                    "range_m": np.sqrt(125),
                    "lidar_point_count": 25,
                },
                {
                    "frame_id": "000000",
                    "box_xyxy": [20, 0, 30, 10],
                    "camera_position_m": None,
                    "depth_m": None,
                    "range_m": None,
                    "lidar_point_count": 0,
                },
            ]
        ),
        encoding="utf-8",
    )

    metrics = evaluate_lidar_distance(labels_path, fused_detections_path)

    assert metrics.matched_detections == 2
    assert metrics.matched_with_lidar == 1
    assert metrics.lidar_coverage == 0.5
    assert metrics.overall.count == 1
    assert metrics.overall.mean_absolute_depth_error_m == 2.0
    assert metrics.overall.depth_bias_m == -2.0
    np.testing.assert_allclose(metrics.overall.mean_absolute_range_error_m, 13 - np.sqrt(125))
    assert metrics.by_distance_band["10-20 m"].count == 1
    assert metrics.by_point_count["20+ points"].count == 1


def test_distance_evaluation_set_aggregates_all_matched_samples(tmp_path: Path) -> None:
    first_labels = tmp_path / "first_labels.txt"
    first_detections = tmp_path / "first_detections.json"
    second_labels = tmp_path / "second_labels.txt"
    second_detections = tmp_path / "second_detections.json"
    first_labels.write_text("0 1 Pedestrian 0 0 0 0 0 10 10 1 1 1 0 0 10 0\n", encoding="utf-8")
    second_labels.write_text("0 1 Pedestrian 0 0 0 0 0 10 10 1 1 1 0 0 20 0\n", encoding="utf-8")
    first_detections.write_text(
        json.dumps([{"frame_id": "000000", "box_xyxy": [0, 0, 10, 10], "camera_position_m": [0, 0, 11], "lidar_point_count": 20}]),
        encoding="utf-8",
    )
    second_detections.write_text(
        json.dumps([{"frame_id": "000000", "box_xyxy": [0, 0, 10, 10], "camera_position_m": [0, 0, 23], "lidar_point_count": 20}]),
        encoding="utf-8",
    )

    metrics = evaluate_lidar_distance_set(((first_labels, first_detections), (second_labels, second_detections)))

    assert metrics.matched_detections == 2
    assert metrics.matched_with_lidar == 2
    assert metrics.overall.mean_absolute_range_error_m == 2.0
    assert metrics.overall.median_absolute_range_error_m == 2.0