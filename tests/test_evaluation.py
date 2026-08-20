from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.evaluation import TrackObservation, evaluate_pedestrian_tracking, write_tracking_predictions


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