from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedestrian_pipeline.evaluation import evaluate_lidar_distance_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LiDAR pedestrian-distance estimates across KITTI sequences")
    parser.add_argument("--kitti-root", required=True)
    parser.add_argument("--fused-root", required=True, help="Directory containing one subdirectory per sequence")
    parser.add_argument("--sequences", nargs="+", required=True, help="KITTI Tracking sequence IDs, for example 0015 0016")
    parser.add_argument("--output", required=True, help="JSON report destination")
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


def main() -> None:
    args = parse_args()
    kitti_root = Path(args.kitti_root)
    fused_root = Path(args.fused_root)
    sequences = [f"{int(sequence):04d}" for sequence in args.sequences]
    evaluation_files = []
    for sequence in sequences:
        fused_detections = fused_root / sequence / "fused_detections.json"
        if not fused_detections.is_file():
            raise FileNotFoundError(f"Missing fused detections for sequence {sequence}: {fused_detections}")
        evaluation_files.append((_labels_path(kitti_root, sequence), fused_detections))

    metrics = evaluate_lidar_distance_set(evaluation_files, args.iou_threshold)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8")
    print(f"Sequences: {', '.join(sequences)}")
    print(f"Matched pedestrian detections: {metrics.matched_detections}")
    print(f"Matched detections with LiDAR: {metrics.matched_with_lidar} ({metrics.lidar_coverage:.1%})")
    print(f"Median absolute range error: {metrics.overall.median_absolute_range_error_m} m")
    print(f"90th percentile range error: {metrics.overall.p90_absolute_range_error_m} m")
    print(f"Distance evaluation report -> {destination}")


if __name__ == "__main__":
    main()