from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.evaluation import _match_frame, _read_fused_detections, _read_kitti_pedestrian_positions
from pedestrian_pipeline.kitti import KittiTrackingSequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare raw-LiDAR association candidates on KITTI validation detections")
    parser.add_argument("--kitti-root", required=True)
    parser.add_argument("--fused-root", required=True, help="Directory containing one fused_detections.json per sequence")
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser.parse_args()


def _labels_path(kitti_root: Path, sequence: str) -> Path:
    for path in (
        kitti_root / "training" / "label_02" / f"{sequence}.txt",
        kitti_root / "data_tracking_label_2" / "training" / "label_02" / f"{sequence}.txt",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing KITTI Tracking labels for sequence {sequence}")


def _estimate_position(
    box: np.ndarray, pixels: np.ndarray, camera_points: np.ndarray, quantile: float
) -> np.ndarray | None:
    left, top, right, bottom = box
    inside = (
        (pixels[:, 0] >= left)
        & (pixels[:, 0] <= right)
        & (pixels[:, 1] >= top)
        & (pixels[:, 1] <= bottom)
    )
    selected = camera_points[inside]
    if len(selected) == 0:
        return None
    target_depth = np.quantile(selected[:, 2], quantile)
    tolerance = max(0.5, 0.02 * target_depth)
    cluster = selected[np.abs(selected[:, 2] - target_depth) <= tolerance]
    if len(cluster) == 0:
        cluster = selected[[np.argmin(np.abs(selected[:, 2] - target_depth))]]
    return np.median(cluster, axis=0)


def _summary(errors: list[float]) -> dict[str, float | int | None]:
    if not errors:
        return {"count": 0, "mean_absolute_range_error_m": None, "median_absolute_range_error_m": None, "p90_absolute_range_error_m": None}
    values = np.asarray(errors)
    return {
        "count": len(values),
        "mean_absolute_range_error_m": float(np.mean(values)),
        "median_absolute_range_error_m": float(np.median(values)),
        "p90_absolute_range_error_m": float(np.quantile(values, 0.9)),
    }


def main() -> None:
    args = parse_args()
    kitti_root = Path(args.kitti_root)
    fused_root = Path(args.fused_root)
    candidates = {"p10_depth_cluster": 0.10, "p25_depth_cluster": 0.25, "median_depth_cluster": 0.50}
    errors = {name: [] for name in candidates}

    for sequence_argument in args.sequences:
        sequence = f"{int(sequence_argument):04d}"
        labels = _read_kitti_pedestrian_positions(_labels_path(kitti_root, sequence))
        fused_path = fused_root / sequence / "fused_detections.json"
        predictions = _read_fused_detections(fused_path)
        dataset = KittiTrackingSequence(kitti_root, sequence)
        for frame_id in sorted(set(labels) & set(predictions)):
            matches = _match_frame(labels[frame_id], predictions[frame_id], args.iou_threshold)
            if not matches:
                continue
            frame = dataset[frame_id]
            pixels, camera_points = frame.calibration.project_velodyne(frame.lidar, frame.image.shape[:2])
            for ground_truth_index, prediction_index in matches:
                ground_truth_position = labels[frame_id][ground_truth_index].position
                predicted_box = predictions[frame_id][prediction_index].box
                ground_truth_range = np.linalg.norm(ground_truth_position)
                for name, quantile in candidates.items():
                    position = _estimate_position(predicted_box, pixels, camera_points, quantile)
                    if position is not None:
                        errors[name].append(float(abs(np.linalg.norm(position) - ground_truth_range)))

    report = {name: _summary(candidate_errors) for name, candidate_errors in errors.items()}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, metrics in report.items():
        print(
            f"{name}: median={metrics['median_absolute_range_error_m']} m, "
            f"p90={metrics['p90_absolute_range_error_m']} m, count={metrics['count']}"
        )
    print(f"Association comparison report -> {destination}")


if __name__ == "__main__":
    main()