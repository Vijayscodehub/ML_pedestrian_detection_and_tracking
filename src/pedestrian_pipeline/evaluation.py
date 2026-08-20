from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import lap
import numpy as np


@dataclass(frozen=True)
class TrackObservation:
    frame_id: int
    track_id: int
    box: np.ndarray
    confidence: float = 1.0


@dataclass(frozen=True)
class TrackingMetrics:
    ground_truth_detections: int
    predicted_detections: int
    false_negatives: int
    false_positives: int
    id_switches: int
    id_true_positives: int
    mota: float
    idf1: float


def write_tracking_predictions(path: str | Path, observations: Iterable[TrackObservation]) -> None:
    """Write detections as frame,id,left,top,width,height,confidence rows."""
    destination = Path(path)
    with destination.open("w", encoding="utf-8") as file:
        for observation in observations:
            left, top, right, bottom = observation.box
            file.write(
                f"{observation.frame_id},{observation.track_id},{left:.3f},{top:.3f},"
                f"{right - left:.3f},{bottom - top:.3f},{observation.confidence:.6f}\n"
            )


def evaluate_pedestrian_tracking(
    labels_path: str | Path,
    predictions_path: str | Path,
    iou_threshold: float = 0.5,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> TrackingMetrics:
    """Evaluate all KITTI Pedestrian labels with frame-level IoU matching.

    This is a reproducible baseline metric, not the official KITTI benchmark protocol.
    """
    if end_frame is not None and end_frame <= start_frame:
        raise ValueError("end_frame must be greater than start_frame")
    ground_truth = _filter_frames(_read_kitti_pedestrians(Path(labels_path)), start_frame, end_frame)
    predictions = _filter_frames(_read_predictions(Path(predictions_path)), start_frame, end_frame)
    previous_matches: dict[int, int] = {}
    associations: dict[tuple[int, int], int] = defaultdict(int)
    false_negatives = 0
    false_positives = 0
    id_switches = 0

    for frame_id in sorted(set(ground_truth) | set(predictions)):
        frame_ground_truth = ground_truth.get(frame_id, [])
        frame_predictions = predictions.get(frame_id, [])
        matches = _match_frame(frame_ground_truth, frame_predictions, iou_threshold)
        false_negatives += len(frame_ground_truth) - len(matches)
        false_positives += len(frame_predictions) - len(matches)
        for ground_truth_index, prediction_index in matches:
            ground_truth_track = frame_ground_truth[ground_truth_index]
            prediction_track = frame_predictions[prediction_index]
            if ground_truth_track.track_id in previous_matches:
                id_switches += previous_matches[ground_truth_track.track_id] != prediction_track.track_id
            previous_matches[ground_truth_track.track_id] = prediction_track.track_id
            associations[(ground_truth_track.track_id, prediction_track.track_id)] += 1

    ground_truth_count = sum(len(records) for records in ground_truth.values())
    prediction_count = sum(len(records) for records in predictions.values())
    id_true_positives = _global_identity_matches(associations)
    mota = 0.0 if not ground_truth_count else 1.0 - (false_negatives + false_positives + id_switches) / ground_truth_count
    idf1_denominator = ground_truth_count + prediction_count
    idf1 = 0.0 if not idf1_denominator else 2.0 * id_true_positives / idf1_denominator
    return TrackingMetrics(
        ground_truth_detections=ground_truth_count,
        predicted_detections=prediction_count,
        false_negatives=false_negatives,
        false_positives=false_positives,
        id_switches=id_switches,
        id_true_positives=id_true_positives,
        mota=mota,
        idf1=idf1,
    )


def _read_kitti_pedestrians(path: Path) -> dict[int, list[TrackObservation]]:
    observations: dict[int, list[TrackObservation]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 10 or fields[2] != "Pedestrian":
            continue
        observations[int(fields[0])].append(
            TrackObservation(int(fields[0]), int(fields[1]), np.array(fields[6:10], dtype=float))
        )
    return observations


def _read_predictions(path: Path) -> dict[int, list[TrackObservation]]:
    observations: dict[int, list[TrackObservation]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split(",")
        if len(fields) != 7:
            raise ValueError(f"Expected seven comma-separated fields in prediction row: {line}")
        frame_id, track_id = (int(fields[0]), int(fields[1]))
        left, top, width, height, confidence = map(float, fields[2:])
        observations[frame_id].append(
            TrackObservation(frame_id, track_id, np.array([left, top, left + width, top + height]), confidence)
        )
    return observations


def _filter_frames(
    observations: dict[int, list[TrackObservation]], start_frame: int, end_frame: int | None
) -> dict[int, list[TrackObservation]]:
    return {
        frame_id: frame_observations
        for frame_id, frame_observations in observations.items()
        if frame_id >= start_frame and (end_frame is None or frame_id < end_frame)
    }


def _match_frame(
    ground_truth: list[TrackObservation], predictions: list[TrackObservation], iou_threshold: float
) -> list[tuple[int, int]]:
    candidates = [
        (_intersection_over_union(gt.box, prediction.box), gt_index, prediction_index)
        for gt_index, gt in enumerate(ground_truth)
        for prediction_index, prediction in enumerate(predictions)
    ]
    matches: list[tuple[int, int]] = []
    matched_ground_truth: set[int] = set()
    matched_predictions: set[int] = set()
    for iou, gt_index, prediction_index in sorted(candidates, reverse=True):
        if iou < iou_threshold or gt_index in matched_ground_truth or prediction_index in matched_predictions:
            continue
        matches.append((gt_index, prediction_index))
        matched_ground_truth.add(gt_index)
        matched_predictions.add(prediction_index)
    return matches


def _intersection_over_union(first: np.ndarray, second: np.ndarray) -> float:
    left_top = np.maximum(first[:2], second[:2])
    right_bottom = np.minimum(first[2:], second[2:])
    intersection_size = np.maximum(right_bottom - left_top, 0)
    intersection = float(np.prod(intersection_size))
    first_area = float(np.prod(np.maximum(first[2:] - first[:2], 0)))
    second_area = float(np.prod(np.maximum(second[2:] - second[:2], 0)))
    union = first_area + second_area - intersection
    return 0.0 if union <= 0 else intersection / union


def _global_identity_matches(associations: dict[tuple[int, int], int]) -> int:
    if not associations:
        return 0
    ground_truth_ids = sorted({pair[0] for pair in associations})
    prediction_ids = sorted({pair[1] for pair in associations})
    counts = np.zeros((len(ground_truth_ids), len(prediction_ids)))
    for (ground_truth_id, prediction_id), count in associations.items():
        counts[ground_truth_ids.index(ground_truth_id), prediction_ids.index(prediction_id)] = count
    _, assignment, _ = lap.lapjv(counts.max() - counts, extend_cost=True)
    return int(sum(counts[index, prediction_index] for index, prediction_index in enumerate(assignment) if prediction_index >= 0))